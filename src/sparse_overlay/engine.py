"""Multi-patch execution engine with prefill layer forking for standard and hybrid LLMs."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from sparse_overlay.linear import OverlayBackend, OverlayContext, SparseOverlayLinear
from sparse_overlay.packing import PackedPatchBatch, pack_patches
from sparse_overlay.patch import CSRPatch, LowRankPatch, ModelPatch, Patch, RowPatch

_LAYER_CONTAINER_PATHS: tuple[tuple[str, ...], ...] = (
    ("model", "layers"),
    ("model", "language_model", "layers"),
    ("language_model", "model", "layers"),
    ("language_model", "layers"),
    ("layers",),
)

_FORK_AUX_KWARG_NAMES: tuple[str, ...] = (
    "attention_mask",
    "position_embeddings",
    "position_ids",
)


@dataclass(frozen=True)
class ScoreStats:
    """Execution statistics returned by ``MultiPatchEngine.score_patches``."""

    total_layers: int
    first_edited_layer: int | None
    skipped_layer_evals: int


def resolve_decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList] | None:
    """Locate the decoder layer ``nn.ModuleList`` across standard and multimodal/hybrid layouts.

    Supports ``model.model.layers``, ``model.model.language_model.layers`` (e.g., Qwen3.5),
    ``model.language_model.model.layers``, ``model.language_model.layers``, and ``model.layers``.
    """
    for path in _LAYER_CONTAINER_PATHS:
        cur: Any = model
        found = True
        for attr in path:
            if not hasattr(cur, attr):
                found = False
                break
            cur = getattr(cur, attr)
        if found and isinstance(cur, nn.ModuleList):
            return ".".join(path), cur
    return None


def _patch_device(patch: Patch) -> torch.device:
    if isinstance(patch, LowRankPatch):
        return patch.u.device
    return patch.values.device


def _make_empty_patch(
    patch_cls: type[Patch],
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Patch:
    if patch_cls is RowPatch:
        return RowPatch.empty(out_features, in_features, dtype=dtype, device=device)
    if patch_cls is CSRPatch:
        return CSRPatch.empty(out_features, in_features, dtype=dtype, device=device)
    if patch_cls is LowRankPatch:
        return LowRankPatch.empty(out_features, in_features, dtype=dtype, device=device)
    raise TypeError(f"Unsupported patch class: {patch_cls}")


def _repeat_batch_tensor(
    obj: Any,
    m: int,
    k: int,
    cache: dict[tuple[int, int], torch.Tensor],
    *,
    is_position_ids: bool = False,
) -> Any:
    """Repeat-interleave tensors whose batch dimension equals ``m`` by factor ``k``."""
    if isinstance(obj, torch.Tensor):
        if is_position_ids and obj.ndim == 3 and obj.shape[0] == 3 and obj.shape[1] == m:
            key = (id(obj), 1)
            cached = cache.get(key)
            if cached is None:
                cached = obj.repeat_interleave(k, dim=1)
                cache[key] = cached
            return cached
        if obj.ndim >= 1 and obj.shape[0] == m:
            key = (id(obj), 0)
            cached = cache.get(key)
            if cached is None:
                cached = obj.repeat_interleave(k, dim=0)
                cache[key] = cached
            return cached
        return obj
    if isinstance(obj, tuple):
        return tuple(
            _repeat_batch_tensor(item, m, k, cache, is_position_ids=is_position_ids)
            for item in obj
        )
    if isinstance(obj, list):
        return [
            _repeat_batch_tensor(item, m, k, cache, is_position_ids=is_position_ids)
            for item in obj
        ]
    if isinstance(obj, dict):
        return {
            key: _repeat_batch_tensor(val, m, k, cache, is_position_ids=is_position_ids)
            for key, val in obj.items()
        }
    return obj


def _layer_positional_param_map(layer: nn.Module) -> dict[int, str]:
    """Map positional argument index (0-based, excluding self) to parameter name."""
    sig = inspect.signature(layer.forward)
    mapping: dict[int, str] = {}
    idx = 0
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            mapping[idx] = name
            idx += 1
        elif param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.VAR_KEYWORD,
        ):
            break
    return mapping


class MultiPatchEngine:
    """Attaches ``K`` heterogeneous sparse ``ModelPatch`` candidates to a frozen model.

    Wraps only the union of edited ``nn.Linear`` submodules with ``SparseOverlayLinear``,
    auto-fills empty identity patches for candidates that omit a layer in the union,
    supports prefill layer forking at the first edited decoder layer, and restores all
    original ``nn.Linear`` instances cleanly on ``detach()`` or context-manager exit.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        patches: Sequence[ModelPatch] | None = None,
        backend: OverlayBackend = "auto",
        *,
        use_autotune: bool = False,
    ) -> None:
        self._model: nn.Module | None = None
        self._num_patches: int = 0
        self._backend: OverlayBackend = backend
        self._use_autotune: bool = use_autotune
        self._wrapped_records: list[tuple[nn.Module, str, nn.Linear, str]] = []
        self._layers_prefix: str | None = None
        self._decoder_layers: nn.ModuleList | None = None
        self._first_edited_layer: int | None = None
        self._can_fork: bool = False

        if model is not None or patches is not None:
            if model is None or patches is None:
                raise ValueError("Both model and patches must be provided together to __init__.")
            self.attach(model, patches, backend=backend, use_autotune=use_autotune)

    @property
    def is_attached(self) -> bool:
        return self._model is not None

    @property
    def num_patches(self) -> int:
        return self._num_patches

    @property
    def edited_module_names(self) -> tuple[str, ...]:
        return tuple(record[3] for record in self._wrapped_records)

    @property
    def total_layers(self) -> int:
        return 0 if self._decoder_layers is None else len(self._decoder_layers)

    @property
    def first_edited_layer(self) -> int | None:
        return self._first_edited_layer

    def attach(
        self,
        model: nn.Module,
        patches: Sequence[ModelPatch],
        backend: OverlayBackend = "auto",
        *,
        use_autotune: bool = False,
    ) -> Self:
        """Wrap the union of edited ``nn.Linear`` modules in ``model`` with overlays."""
        if self._model is not None:
            raise RuntimeError("MultiPatchEngine is already attached; call detach() first.")
        if len(patches) == 0:
            raise ValueError("Cannot attach an empty sequence of patches (K must be >= 1).")
        if backend not in ("auto", "reference", "triton"):
            raise ValueError(f"backend must be 'auto', 'reference', or 'triton', got {backend!r}")

        named_modules: dict[str, nn.Module] = dict(model.named_modules())

        def _canonicalize_name(raw_name: str) -> str:
            mod = named_modules.get(raw_name)
            if isinstance(mod, nn.Linear):
                return raw_name
            if raw_name.endswith(".weight"):
                stripped = raw_name[: -len(".weight")]
                mod_stripped = named_modules.get(stripped)
                if isinstance(mod_stripped, nn.Linear):
                    return stripped
            if mod is not None:
                raise ValueError(
                    f"Patch target {raw_name!r} resolved to {type(mod).__name__}, "
                    "expected nn.Linear."
                )
            raise ValueError(f"Patch target {raw_name!r} not found as an nn.Linear in model.")

        normalized_patches: list[dict[str, Patch]] = []
        union_names_ordered: list[str] = []
        union_seen: set[str] = set()

        for patch_idx, model_patch in enumerate(patches):
            if not isinstance(model_patch, Mapping):
                raise TypeError(
                    f"Expected ModelPatch (Mapping[str, Patch]) at index {patch_idx}, "
                    f"got {type(model_patch)}"
                )
            norm_map: dict[str, Patch] = {}
            for raw_name, layer_patch in model_patch.items():
                canonical = _canonicalize_name(raw_name)
                if canonical in norm_map:
                    raise ValueError(
                        f"Duplicate target layer {canonical!r} in patch index {patch_idx}."
                    )
                norm_map[canonical] = layer_patch
                if canonical not in union_seen:
                    union_seen.add(canonical)
                    union_names_ordered.append(canonical)
            normalized_patches.append(norm_map)

        # Validate per-layer uniform patch class and build packed batches BEFORE mutating model.
        layer_packed_batches: list[tuple[str, nn.Linear, PackedPatchBatch]] = []
        for mod_name in union_names_ordered:
            base_mod = named_modules[mod_name]
            assert isinstance(base_mod, nn.Linear)
            out_f, in_f = base_mod.out_features, base_mod.in_features

            present_patches: list[Patch] = [
                np[mod_name] for np in normalized_patches if mod_name in np
            ]
            assert len(present_patches) > 0
            first_patch = present_patches[0]
            patch_cls: type[Patch] = type(first_patch)
            patch_dtype = first_patch.dtype
            patch_dev = _patch_device(first_patch)

            for p in present_patches:
                if type(p) is not patch_cls:
                    raise ValueError(
                        f"Layer {mod_name!r} mixes patch classes {patch_cls.__name__} and "
                        f"{type(p).__name__}; all patches targeting a layer must share one type."
                    )
                if p.shape != (out_f, in_f):
                    raise ValueError(
                        f"Layer {mod_name!r} patch shape {p.shape} does not match "
                        f"nn.Linear shape {(out_f, in_f)}."
                    )

            filled: list[Patch] = []
            for np in normalized_patches:
                if mod_name in np:
                    filled.append(np[mod_name])
                else:
                    filled.append(
                        _make_empty_patch(
                            patch_cls,
                            out_f,
                            in_f,
                            dtype=patch_dtype,
                            device=patch_dev,
                        )
                    )

            packed = pack_patches(filled)
            packed.to(device=base_mod.weight.device, dtype=base_mod.weight.dtype)
            layer_packed_batches.append((mod_name, base_mod, packed))

        # Wrap targeted nn.Linear modules atomically (rolling back on error).
        wrapped_records: list[tuple[nn.Module, str, nn.Linear, str]] = []
        try:
            for mod_name, base_linear, packed in layer_packed_batches:
                parent_name, _, attr_name = mod_name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                overlay_mod = SparseOverlayLinear(
                    base_linear,
                    packed,
                    backend=backend,
                    use_autotune=use_autotune,
                )
                setattr(parent, attr_name, overlay_mod)
                wrapped_records.append((parent, attr_name, base_linear, mod_name))
        except Exception:
            for parent, attr_name, orig_linear, _ in reversed(wrapped_records):
                setattr(parent, attr_name, orig_linear)
            raise

        resolved = resolve_decoder_layers(model)
        layers_prefix: str | None = None
        decoder_layers: nn.ModuleList | None = None
        first_edited_layer: int | None = None
        can_fork = False

        if resolved is not None:
            layers_prefix, decoder_layers = resolved
            prefix_dot = f"{layers_prefix}."
            edited_indices: list[int] = []
            all_inside_decoder_layers = True
            for mod_name in union_names_ordered:
                if mod_name.startswith(prefix_dot):
                    rest = mod_name[len(prefix_dot) :]
                    idx_str = rest.split(".", 1)[0]
                    if idx_str.isdigit():
                        edited_indices.append(int(idx_str))
                    else:
                        all_inside_decoder_layers = False
                else:
                    all_inside_decoder_layers = False

            if edited_indices:
                first_edited_layer = min(edited_indices)
                can_fork = all_inside_decoder_layers and first_edited_layer > 0

        self._model = model
        self._num_patches = len(patches)
        self._backend = backend
        self._use_autotune = use_autotune
        self._wrapped_records = wrapped_records
        self._layers_prefix = layers_prefix
        self._decoder_layers = decoder_layers
        self._first_edited_layer = first_edited_layer
        self._can_fork = can_fork
        return self

    def detach(self) -> None:
        """Restore all wrapped ``nn.Linear`` submodules back to their original instances."""
        for parent, attr_name, orig_linear, _ in reversed(self._wrapped_records):
            setattr(parent, attr_name, orig_linear)
        self._wrapped_records.clear()
        self._model = None
        self._num_patches = 0
        self._layers_prefix = None
        self._decoder_layers = None
        self._first_edited_layer = None
        self._can_fork = False

    def __enter__(self) -> Self:
        if self._model is None:
            raise RuntimeError("MultiPatchEngine must be attached before entering context.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.detach()

    def score_patches(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        fork_at_first_edit: bool = True,
        logits_to_keep: int = 0,
    ) -> tuple[torch.Tensor, ScoreStats]:
        """Run a single-pass batched forward over ``M`` shared prompts x ``K`` attached patches.

        Returns:
            ``(logits, stats)`` where ``logits`` has shape ``(M, K, S_out, vocab_size)``
            and ``stats`` records ``total_layers``, ``first_edited_layer``, and
            ``skipped_layer_evals``.
        """
        if self._model is None:
            raise RuntimeError("MultiPatchEngine is not attached to a model.")
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [M, S], got shape {tuple(input_ids.shape)}")
        if logits_to_keep < 0:
            raise ValueError(f"logits_to_keep must be >= 0, got {logits_to_keep}")
        if attention_mask is not None and attention_mask.shape[0] != input_ids.shape[0]:
            raise ValueError(
                f"attention_mask batch size ({attention_mask.shape[0]}) must match "
                f"input_ids batch size ({input_ids.shape[0]})"
            )

        m = int(input_ids.shape[0])
        k = self._num_patches
        device = input_ids.device

        patch_ids = torch.arange(k, dtype=torch.int32, device=device).repeat(m)

        sig = inspect.signature(self._model.forward)
        accepts_use_cache = "use_cache" in sig.parameters
        accepts_logits_to_keep = "logits_to_keep" in sig.parameters
        accepts_attention_mask = "attention_mask" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

        should_fork = (
            fork_at_first_edit
            and self._can_fork
            and k > 1
            and self._decoder_layers is not None
            and self._first_edited_layer is not None
            and self._first_edited_layer > 0
        )

        handles: list[RemovableHandle] = []
        expanded_cache: dict[tuple[int, int], torch.Tensor] = {}

        try:
            if should_fork:
                assert self._decoder_layers is not None
                assert self._first_edited_layer is not None
                l_min = self._first_edited_layer

                for layer_idx in range(l_min, len(self._decoder_layers)):
                    layer = self._decoder_layers[layer_idx]
                    pos_map = _layer_positional_param_map(layer)
                    is_fork_layer = layer_idx == l_min

                    def _make_pre_hook(
                        *,
                        expand_hidden: bool,
                        positional_names: dict[int, str],
                    ) -> Any:
                        def _pre_hook(
                            _module: nn.Module,
                            args: tuple[Any, ...],
                            kwargs: dict[str, Any],
                        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                            new_args = list(args)
                            new_kwargs = dict(kwargs)

                            if expand_hidden:
                                if "hidden_states" in new_kwargs and isinstance(
                                    new_kwargs["hidden_states"], torch.Tensor
                                ):
                                    hs = new_kwargs["hidden_states"]
                                    if hs.ndim >= 1 and hs.shape[0] == m:
                                        new_kwargs["hidden_states"] = hs.repeat_interleave(
                                            k, dim=0
                                        )
                                elif len(new_args) >= 1 and isinstance(new_args[0], torch.Tensor):
                                    hs = new_args[0]
                                    if hs.ndim >= 1 and hs.shape[0] == m:
                                        new_args[0] = hs.repeat_interleave(k, dim=0)

                            # Expand auxiliary kwargs (attention_mask, position_embeddings,
                            # position_ids) whose batch dim equals M.
                            for aux_name in _FORK_AUX_KWARG_NAMES:
                                if aux_name in new_kwargs and new_kwargs[aux_name] is not None:
                                    new_kwargs[aux_name] = _repeat_batch_tensor(
                                        new_kwargs[aux_name],
                                        m,
                                        k,
                                        expanded_cache,
                                        is_position_ids=(aux_name == "position_ids"),
                                    )

                            # Also handle auxiliary arguments passed positionally.
                            for pos_idx, param_name in positional_names.items():
                                if pos_idx == 0 or pos_idx >= len(new_args):
                                    continue
                                if (
                                    param_name in _FORK_AUX_KWARG_NAMES
                                    and new_args[pos_idx] is not None
                                ):
                                    new_args[pos_idx] = _repeat_batch_tensor(
                                        new_args[pos_idx],
                                        m,
                                        k,
                                        expanded_cache,
                                        is_position_ids=(param_name == "position_ids"),
                                    )

                            return tuple(new_args), new_kwargs

                        return _pre_hook

                    handle = layer.register_forward_pre_hook(
                        _make_pre_hook(expand_hidden=is_fork_layer, positional_names=pos_map),
                        with_kwargs=True,
                    )
                    handles.append(handle)

                run_input_ids = input_ids
                run_attention_mask = attention_mask
                skipped_layer_evals = l_min * m * (k - 1)
            else:
                run_input_ids = input_ids.repeat_interleave(k, dim=0)
                run_attention_mask = (
                    None if attention_mask is None else attention_mask.repeat_interleave(k, dim=0)
                )
                skipped_layer_evals = 0

            fwd_kwargs: dict[str, Any] = {}
            if run_attention_mask is not None and accepts_attention_mask:
                fwd_kwargs["attention_mask"] = run_attention_mask
            if accepts_use_cache:
                fwd_kwargs["use_cache"] = False
            if logits_to_keep > 0 and accepts_logits_to_keep:
                fwd_kwargs["logits_to_keep"] = logits_to_keep

            with torch.no_grad(), OverlayContext(patch_ids):
                output = self._model(run_input_ids, **fwd_kwargs)
        finally:
            for handle in handles:
                handle.remove()

        logits = output.logits if hasattr(output, "logits") else output
        if not isinstance(logits, torch.Tensor):
            raise TypeError(
                f"Expected model output or output.logits to be torch.Tensor, got {type(logits)}"
            )

        if logits_to_keep > 0 and logits.shape[1] > logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]

        s_out = int(logits.shape[1])
        vocab_size = int(logits.shape[2])
        reshaped = logits.reshape(m, k, s_out, vocab_size)

        stats = ScoreStats(
            total_layers=self.total_layers,
            first_edited_layer=self._first_edited_layer,
            skipped_layer_evals=skipped_layer_evals,
        )
        return reshaped, stats
