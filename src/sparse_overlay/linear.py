"""Context-scoped sparse overlay linear wrapper."""

from __future__ import annotations

from contextvars import ContextVar, Token
from types import TracebackType
from typing import Literal, Self

import torch
import torch.nn.functional as F
from torch import nn

from sparse_overlay.kernels import apply_overlay_triton, is_triton_available
from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedPatchBatch,
    PackedRowBatch,
)
from sparse_overlay.reference import compute_overlay_delta_reference

type OverlayBackend = Literal["auto", "reference", "triton"]

_OVERLAY_PATCH_IDS: ContextVar[torch.Tensor | None] = ContextVar(
    "_OVERLAY_PATCH_IDS",
    default=None,
)


def get_active_patch_ids() -> torch.Tensor | None:
    """Return the active ``int32[B]`` patch-ID tensor from ``OverlayContext``, or ``None``."""
    return _OVERLAY_PATCH_IDS.get()


class OverlayContext:
    """Context manager binding a pre-allocated ``int32[B]`` ``patch_ids`` tensor to execution.

    Backed by ``contextvars.ContextVar`` so nested contexts restore the prior binding on exit
    without any per-call tensor allocations or host synchronization.
    """

    def __init__(self, patch_ids: torch.Tensor) -> None:
        if not isinstance(patch_ids, torch.Tensor):
            raise TypeError(f"patch_ids must be a torch.Tensor, got {type(patch_ids)}")
        if patch_ids.ndim != 1:
            raise ValueError(f"patch_ids must be 1D [B], got shape {tuple(patch_ids.shape)}")
        if patch_ids.dtype != torch.int32:
            raise ValueError(f"patch_ids must have dtype torch.int32, got {patch_ids.dtype}")
        self.patch_ids: torch.Tensor = patch_ids
        self._token: Token[torch.Tensor | None] | None = None

    def __enter__(self) -> Self:
        if self._token is not None:
            raise RuntimeError("OverlayContext instance is already active; create a new instance.")
        self._token = _OVERLAY_PATCH_IDS.set(self.patch_ids)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._token is not None:
            _OVERLAY_PATCH_IDS.reset(self._token)
            self._token = None


class SparseOverlayLinear(nn.Module):
    """Drop-in ``nn.Linear`` wrapper that runs a frozen base projection plus additive overlays.

    Stores ``base_linear`` and ``packed_batch`` as submodules without copying or mutating
    ``base_linear.weight``, so ``.to(device=..., dtype=...)`` keeps weights and packed patches
    synchronized automatically.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        packed_batch: PackedPatchBatch,
        backend: OverlayBackend = "auto",
        *,
        use_autotune: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"base_linear must be an nn.Linear, got {type(base_linear)}")
        if not isinstance(packed_batch, (PackedRowBatch, PackedCSRBatch, PackedLowRankBatch)):
            raise TypeError(
                "packed_batch must be PackedRowBatch, PackedCSRBatch, or PackedLowRankBatch, "
                f"got {type(packed_batch)}"
            )
        if backend not in ("auto", "reference", "triton"):
            raise ValueError(f"backend must be 'auto', 'reference', or 'triton', got {backend!r}")

        base_shape = (base_linear.out_features, base_linear.in_features)
        if packed_batch.shape != base_shape:
            raise ValueError(
                f"packed_batch shape {packed_batch.shape} does not match "
                f"base_linear shape {base_shape}"
            )

        self.base_linear: nn.Linear = base_linear
        self.packed_batch: PackedPatchBatch = packed_batch
        self.backend: OverlayBackend = backend
        self.use_autotune: bool = use_autotune

    @property
    def in_features(self) -> int:
        return self.base_linear.in_features

    @property
    def out_features(self) -> int:
        return self.base_linear.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run single base projection ``F.linear(x, W, b)`` and add active sparse overlay delta.

        Performs only host-sync-free metadata validation; passes through untouched when no
        ``OverlayContext`` is active.
        """
        base_out = F.linear(x, self.base_linear.weight, self.base_linear.bias)
        patch_ids = get_active_patch_ids()
        if patch_ids is None:
            return base_out

        # Host-sync-free metadata validation only (no .item(), .tolist(), or value checks).
        if x.ndim not in (2, 3):
            raise ValueError(
                f"SparseOverlayLinear expects 2D [B, D_in] or 3D [B, S, D_in] input, "
                f"got shape {tuple(x.shape)}"
            )
        if patch_ids.ndim != 1 or patch_ids.dtype != torch.int32:
            raise ValueError(
                f"Active patch_ids must be 1D torch.int32, got shape {tuple(patch_ids.shape)} "
                f"and dtype {patch_ids.dtype}"
            )
        if patch_ids.shape[0] != x.shape[0]:
            raise ValueError(
                f"Active patch_ids batch size ({patch_ids.shape[0]}) does not match "
                f"input batch size ({x.shape[0]})"
            )
        if patch_ids.device != x.device:
            raise ValueError(
                f"Active patch_ids device ({patch_ids.device}) must match input device ({x.device})"
            )
        if self.packed_batch.device != x.device:
            raise ValueError(
                f"packed_batch device ({self.packed_batch.device}) must match "
                f"input device ({x.device})"
            )

        if self.backend == "triton":
            if not x.is_cuda:
                raise RuntimeError(
                    f"Triton backend requested, but input tensor is on device {x.device} "
                    "(CUDA is required)."
                )
            if not is_triton_available():
                raise RuntimeError(
                    "Triton backend requested, but Triton is not available in this environment."
                )
            return apply_overlay_triton(
                x,
                base_out,
                self.packed_batch,
                patch_ids,
                use_autotune=self.use_autotune,
            )

        if self.backend == "auto" and x.is_cuda and is_triton_available():
            return apply_overlay_triton(
                x,
                base_out,
                self.packed_batch,
                patch_ids,
                use_autotune=self.use_autotune,
            )

        delta = compute_overlay_delta_reference(x, patch_ids, self.packed_batch, fp64=False)
        return base_out + delta
