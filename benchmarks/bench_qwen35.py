"""End-to-end Qwen/Qwen3.5-0.8B multi-patch candidate scoring benchmark.

Loads Qwen/Qwen3.5-0.8B in BF16 (trying AutoModelForCausalLM, falling back to
AutoModelForImageTextToText), dynamically locates layers 15 and 19, synthesizes
0.016% sparse Row and CSR patches, and benchmarks K in [1, 8, 16, 32, 64]
with logits_to_keep=1 comparing sequential mutate/revert vs MultiPatchEngine
(fork_at_first_edit=False and fork_at_first_edit=True).
"""

from __future__ import annotations

import argparse
import functools
import gc
import inspect
import json
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from sparse_overlay.engine import MultiPatchEngine, resolve_decoder_layers
from sparse_overlay.kernels import is_triton_available
from sparse_overlay.patch import CSRPatch, ModelPatch, RowPatch

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
DEFAULT_DENSITY = 0.00016  # 0.016%
TARGET_LAYER_INDICES = (15, 19)
FULL_K_VALUES = (1, 8, 16, 32, 64)
SMOKE_K_VALUES = (1, 8, 16)


@dataclass
class QwenBenchEntry:
    patch_kind: str
    k: int
    seq_len: int
    seq_ms: float | None
    seq_peak_mb: float | None
    nofork_ms: float | None
    nofork_peak_mb: float | None
    nofork_speedup: float | None
    fork_ms: float | None
    fork_peak_mb: float | None
    fork_speedup: float | None
    fork_skipped_layer_evals: int
    total_layers: int
    first_edited_layer: int | None
    max_abs_diff_vs_seq: float | None = None
    argmax_match_pct: float | None = None
    mean_kl_div: float | None = None


def compute_logit_parity_metrics(
    overlay_logits: torch.Tensor,
    seq_logits: torch.Tensor,
) -> tuple[float, float, float]:
    """Compute (max_abs_diff, argmax_match_pct, mean_kl_div) in FP32.

    ``mean_kl_div`` computes ``KL(P_seq || P_overlay)`` in nats using FP32
    log-softmax probabilities via ``F.kl_div(..., log_target=True)``, summed
    over the vocabulary dimension and averaged across ``(M, K, T)``.
    """
    ov_f32 = overlay_logits.detach().to(torch.float32)
    seq_f32 = seq_logits.detach().to(torch.float32)

    max_abs_diff = float((ov_f32 - seq_f32).abs().max().item())

    ov_top1 = ov_f32.argmax(dim=-1)
    seq_top1 = seq_f32.argmax(dim=-1)
    argmax_match_pct = float((ov_top1 == seq_top1).to(torch.float32).mean().item() * 100.0)

    ov_log_probs = F.log_softmax(ov_f32, dim=-1)
    seq_log_probs = F.log_softmax(seq_f32, dim=-1)
    kl_per_pos = (
        F.kl_div(
            ov_log_probs,
            seq_log_probs,
            log_target=True,
            reduction="none",
        )
        .sum(dim=-1)
        .clamp_min(0.0)
    )
    mean_kl_div = float(kl_per_pos.mean().item())
    return max_abs_diff, argmax_match_pct, mean_kl_div


def _is_oom_error(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _load_qwen_model(model_id: str, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    try:
        model: nn.Module = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as causal_exc:
        print(
            f"AutoModelForCausalLM failed for {model_id!r} ({type(causal_exc).__name__}); "
            "falling back to AutoModelForImageTextToText...",
            flush=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

    model.to(device=device, dtype=torch.bfloat16)
    model.eval()
    return model


def _build_prompt_ids(model_id: str, seq_len: int, device: torch.device) -> torch.Tensor:
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        prompt = (
            "Explain how additive sparse weight overlays accelerate multi-candidate LLM "
            "evaluation on modern GPUs without duplicating frozen base checkpoints. "
        ) * 16
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=seq_len)
        input_ids: torch.Tensor = encoded["input_ids"].to(device=device, dtype=torch.long)
        if input_ids.shape[1] < seq_len:
            repeats = (seq_len + input_ids.shape[1] - 1) // input_ids.shape[1]
            input_ids = input_ids.repeat(1, repeats)[:, :seq_len].contiguous()
        return input_ids
    except (ValueError, KeyError, OSError, TypeError, ImportError):
        return torch.randint(10, 1000, (1, seq_len), dtype=torch.long, device=device)


def _select_target_linear_in_layer(
    layers_prefix: str,
    layer_idx: int,
    layer: nn.Module,
) -> tuple[str, nn.Linear]:
    preferred = ("mlp.down_proj", "mlp.up_proj", "mlp.gate_proj")
    named = dict(layer.named_modules())
    for rel_name in preferred:
        mod = named.get(rel_name)
        if isinstance(mod, nn.Linear):
            return f"{layers_prefix}.{layer_idx}.{rel_name}", mod

    best_name: str | None = None
    best_mod: nn.Linear | None = None
    best_numel = -1
    for rel_name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.numel() > best_numel:
            best_name = rel_name
            best_mod = mod
            best_numel = mod.weight.numel()

    if best_name is None or best_mod is None:
        raise RuntimeError(f"No nn.Linear module found inside {layers_prefix}.{layer_idx}")
    return f"{layers_prefix}.{layer_idx}.{best_name}", best_mod


def _synthesize_model_patches(
    *,
    targets: list[tuple[str, nn.Linear]],
    kind: str,
    k: int,
    density: float,
    device: torch.device,
    seed: int = 2026,
) -> list[ModelPatch]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    patches: list[ModelPatch] = [ModelPatch()]  # Candidate 0: base identity model

    for idx in range(1, k):
        mp = ModelPatch()
        for mod_name, linear in targets:
            out_f, in_f = linear.out_features, linear.in_features
            dtype = linear.weight.dtype
            scale = (in_f**-0.5) * 0.05
            if kind == "row":
                num_rows = max(1, round(density * out_f))
                r_idx = torch.randperm(out_f, generator=gen)[:num_rows].to(
                    device=device, dtype=torch.int32
                )
                r_vals = (torch.randn((num_rows, in_f), generator=gen) * scale).to(
                    device=device, dtype=dtype
                )
                mp[mod_name] = RowPatch(out_f, in_f, r_idx, r_vals)
            elif kind == "csr":
                nnz = max(1, round(density * out_f * in_f))
                rows = torch.randint(0, out_f, (nnz,), generator=gen, dtype=torch.int32).to(device)
                cols = torch.randint(0, in_f, (nnz,), generator=gen, dtype=torch.int32).to(device)
                vals = (torch.randn((nnz,), generator=gen) * scale).to(device=device, dtype=dtype)
                vals[vals == 0] = 1e-3
                mp[mod_name] = CSRPatch.from_coo(rows, cols, vals, (out_f, in_f))
            else:
                raise ValueError(f"Unsupported patch kind: {kind!r}")
        patches.append(mp)
    return patches


def _cuda_time_ms(fn: Callable[[], Any], *, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))

    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return float(statistics.median(times)), float(peak_mb)


def _sequential_score_patches(
    model: nn.Module,
    input_ids: torch.Tensor,
    patches: list[ModelPatch],
    target_linears: dict[str, nn.Linear],
    orig_weights: dict[str, torch.Tensor],
    *,
    logits_to_keep: int = 1,
) -> torch.Tensor:
    sig = inspect.signature(model.forward)
    fwd_kwargs: dict[str, Any] = {}
    if "use_cache" in sig.parameters:
        fwd_kwargs["use_cache"] = False
    if "logits_to_keep" in sig.parameters:
        fwd_kwargs["logits_to_keep"] = logits_to_keep

    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for mp in patches:
            for name, patch in mp.items():
                lin = target_linears[name]
                if isinstance(patch, RowPatch) and patch.num_rows > 0:
                    lin.weight.data.index_add_(0, patch.row_indices.to(torch.int64), patch.values)
                elif isinstance(patch, CSRPatch) and patch.nnz > 0:
                    lin.weight.data.add_(
                        patch.to_dense(dtype=lin.weight.dtype, device=lin.weight.device)
                    )
            out = model(input_ids, **fwd_kwargs)
            logits = out.logits if hasattr(out, "logits") else out
            if logits.shape[1] > logits_to_keep:
                logits = logits[:, -logits_to_keep:, :]
            outs.append(logits)
            # Exact restoration from frozen snapshot prevents BF16 drift across iterations
            for name in mp:
                target_linears[name].weight.data.copy_(orig_weights[name])

    return torch.stack(outs, dim=1)  # (M, K, logits_to_keep, V)


def format_qwen_markdown(
    entries: list[QwenBenchEntry],
    model_id: str,
    gpu_name: str,
    target_names: list[str],
) -> str:
    lines = [
        f"# End-to-End `{model_id}` Multi-Patch Scoring ({gpu_name})",
        "",
        f"- Edited layers (`0.016%` sparse): `{', '.join(target_names)}`",
        "- Precision: `bfloat16`, `use_cache=False`, `logits_to_keep=1`",
        "",
        (
            "| Kind | K | Seq (ms) | Overlay No-Fork (ms) | No-Fork Speedup "
            "| Overlay Fork (ms) | Fork Speedup | Peak VRAM Fork (MB) "
            "| Max Logit Diff | Argmax Match (%) | Mean KL Div |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        seq_s = f"{e.seq_ms:.2f}" if e.seq_ms is not None else "OOM"
        nf_s = f"{e.nofork_ms:.2f}" if e.nofork_ms is not None else "OOM"
        nf_sp = f"{e.nofork_speedup:.2f}x" if e.nofork_speedup is not None else "-"
        fk_s = f"{e.fork_ms:.2f}" if e.fork_ms is not None else "OOM"
        fk_sp = f"{e.fork_speedup:.2f}x" if e.fork_speedup is not None else "-"
        fk_mb = f"{e.fork_peak_mb:.1f}" if e.fork_peak_mb is not None else "OOM"
        diff_s = f"{e.max_abs_diff_vs_seq:.4e}" if e.max_abs_diff_vs_seq is not None else "-"
        argmax_s = f"{e.argmax_match_pct:.1f}%" if e.argmax_match_pct is not None else "-"
        kl_s = f"{e.mean_kl_div:.4e}" if e.mean_kl_div is not None else "-"
        lines.append(
            f"| {e.patch_kind} | {e.k} | {seq_s} | {nf_s} | {nf_sp} "
            f"| {fk_s} | {fk_sp} | {fk_mb} | {diff_s} | {argmax_s} | {kl_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    smoke: bool = False,
    seq_len: int = 128,
    density: float = DEFAULT_DENSITY,
    output_dir: Path = Path("benchmarks/results"),
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("bench_qwen35.py requires a CUDA GPU.")
    if not is_triton_available():
        raise RuntimeError("bench_qwen35.py requires Triton.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Loading {model_id} in BF16 on {gpu_name}...", flush=True)
    model = _load_qwen_model(model_id, device)

    resolved = resolve_decoder_layers(model)
    if resolved is None:
        raise RuntimeError(f"Could not dynamically locate decoder layers for {model_id}")
    layers_prefix, layers = resolved
    total_layers = len(layers)
    print(f"Resolved {total_layers} decoder layers at '{layers_prefix}'.", flush=True)

    target_indices = [idx for idx in TARGET_LAYER_INDICES if idx < total_layers]
    if not target_indices:
        target_indices = [max(0, total_layers - 2), total_layers - 1]

    targets: list[tuple[str, nn.Linear]] = [
        _select_target_linear_in_layer(layers_prefix, idx, layers[idx]) for idx in target_indices
    ]
    target_names = [name for name, _ in targets]
    target_linears = dict(targets)
    orig_weights = {name: lin.weight.detach().clone() for name, lin in targets}
    print(f"Target edited linears: {target_names}", flush=True)

    input_ids = _build_prompt_ids(model_id, seq_len=seq_len, device=device)
    k_values = SMOKE_K_VALUES if smoke else FULL_K_VALUES
    warmup = 2 if smoke else 5
    iters = 5 if smoke else 15

    entries: list[QwenBenchEntry] = []
    for kind in ("row", "csr"):
        for k in k_values:
            patches = _synthesize_model_patches(
                targets=targets,
                kind=kind,
                k=k,
                density=density,
                device=device,
                seed=1000 + k,
            )

            # 1. Sequential baseline
            seq_logits: torch.Tensor | None = None
            seq_ms: float | None = None
            seq_peak_mb: float | None = None
            try:
                seq_fn = functools.partial(
                    _sequential_score_patches,
                    model,
                    input_ids,
                    patches,
                    target_linears,
                    orig_weights,
                    logits_to_keep=1,
                )
                seq_logits = seq_fn().detach().cpu()
                seq_ms, seq_peak_mb = _cuda_time_ms(seq_fn, warmup=warmup, iters=iters)
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom_error(exc):
                    raise
                gc.collect()
                torch.cuda.empty_cache()

            # 2 & 3. MultiPatchEngine (fork=False and fork=True)
            nofork_ms: float | None = None
            nofork_peak_mb: float | None = None
            fork_ms: float | None = None
            fork_peak_mb: float | None = None
            skipped_evals = 0
            first_edited: int | None = None
            max_abs_diff: float | None = None
            argmax_match_pct: float | None = None
            mean_kl_div: float | None = None

            with MultiPatchEngine().attach(
                model, patches, backend="triton", use_autotune=True
            ) as engine:
                first_edited = engine.first_edited_layer
                nofork_fn = functools.partial(
                    engine.score_patches,
                    input_ids,
                    fork_at_first_edit=False,
                    logits_to_keep=1,
                )
                fork_fn = functools.partial(
                    engine.score_patches,
                    input_ids,
                    fork_at_first_edit=True,
                    logits_to_keep=1,
                )
                # No-fork
                try:
                    nofork_ms, nofork_peak_mb = _cuda_time_ms(
                        nofork_fn, warmup=warmup, iters=iters
                    )
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if not _is_oom_error(exc):
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()

                # Fork at first edit
                try:
                    fork_logits, stats = fork_fn()
                    skipped_evals = stats.skipped_layer_evals
                    if seq_logits is not None:
                        max_abs_diff, argmax_match_pct, mean_kl_div = compute_logit_parity_metrics(
                            fork_logits.detach().cpu(),
                            seq_logits,
                        )
                    del fork_logits
                    fork_ms, fork_peak_mb = _cuda_time_ms(fork_fn, warmup=warmup, iters=iters)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if not _is_oom_error(exc):
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()

            nf_speedup = (
                (seq_ms / nofork_ms)
                if (seq_ms is not None and nofork_ms is not None and nofork_ms > 0)
                else None
            )
            fk_speedup = (
                (seq_ms / fork_ms)
                if (seq_ms is not None and fork_ms is not None and fork_ms > 0)
                else None
            )

            entry = QwenBenchEntry(
                patch_kind=kind,
                k=k,
                seq_len=seq_len,
                seq_ms=seq_ms,
                seq_peak_mb=seq_peak_mb,
                nofork_ms=nofork_ms,
                nofork_peak_mb=nofork_peak_mb,
                nofork_speedup=nf_speedup,
                fork_ms=fork_ms,
                fork_peak_mb=fork_peak_mb,
                fork_speedup=fk_speedup,
                fork_skipped_layer_evals=skipped_evals,
                total_layers=total_layers,
                first_edited_layer=first_edited,
                max_abs_diff_vs_seq=max_abs_diff,
                argmax_match_pct=argmax_match_pct,
                mean_kl_div=mean_kl_div,
            )
            entries.append(entry)
            print(
                f"[{kind:3s} K={k:2d}] seq={seq_ms}ms nofork={nofork_ms}ms "
                f"fork={fork_ms}ms speedup={fk_speedup} "
                f"argmax={argmax_match_pct}% kl={mean_kl_div}",
                flush=True,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_id": model_id,
        "gpu_name": gpu_name,
        "layers_prefix": layers_prefix,
        "total_layers": total_layers,
        "target_linears": target_names,
        "density": density,
        "seq_len": seq_len,
        "smoke": smoke,
        "entries": [asdict(e) for e in entries],
    }

    json_path = output_dir / "qwen35.json"
    md_path = output_dir / "qwen35.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(
        format_qwen_markdown(entries, model_id, gpu_name, target_names),
        encoding="utf-8",
    )
    print(f"Wrote {json_path} and {md_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3.5-0.8B multi-patch scoring benchmark.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--smoke", action="store_true", help="Run reduced K subset and iterations.")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--density", type=float, default=DEFAULT_DENSITY)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    run_benchmark(
        model_id=args.model_id,
        smoke=args.smoke,
        seq_len=args.seq_len,
        density=args.density,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
