"""Typed dispatcher for Triton sparse weight-overlay kernels."""

from __future__ import annotations

import importlib.util

import torch

from sparse_overlay.kernels.triton.csr import apply_csr_overlay_triton
from sparse_overlay.kernels.triton.lowrank import apply_low_rank_overlay_triton
from sparse_overlay.kernels.triton.row import apply_row_overlay_triton
from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedPatchBatch,
    PackedRowBatch,
)


def is_triton_available() -> bool:
    """Return ``True`` if Triton and ``triton.language`` are importable."""
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        import triton
        import triton.language as tl
    except (ImportError, OSError):
        return False
    return hasattr(triton, "jit") and hasattr(tl, "load")


def apply_overlay_triton(
    x: torch.Tensor,
    y: torch.Tensor,
    packed_batch: PackedPatchBatch,
    patch_ids: torch.Tensor,
    *,
    use_autotune: bool = False,
) -> torch.Tensor:
    """Apply a packed sparse overlay in-place onto ``y`` via the corresponding Triton kernel.

    Raises ``RuntimeError`` loudly if Triton is unavailable or inputs are not CUDA tensors.
    """
    if not is_triton_available():
        raise RuntimeError(
            "Triton backend requested, but Triton is not available in this environment."
        )
    if not (x.is_cuda and y.is_cuda and patch_ids.is_cuda and packed_batch.device.type == "cuda"):
        raise RuntimeError(
            "Triton backend requires CUDA tensors "
            f"(got x={x.device}, y={y.device}, patch_ids={patch_ids.device}, "
            f"packed_batch={packed_batch.device})."
        )

    if isinstance(packed_batch, PackedRowBatch):
        return apply_row_overlay_triton(x, y, packed_batch, patch_ids, use_autotune=use_autotune)
    if isinstance(packed_batch, PackedCSRBatch):
        return apply_csr_overlay_triton(x, y, packed_batch, patch_ids, use_autotune=use_autotune)
    if isinstance(packed_batch, PackedLowRankBatch):
        return apply_low_rank_overlay_triton(
            x, y, packed_batch, patch_ids, use_autotune=use_autotune
        )
    raise TypeError(f"Unsupported packed batch type for Triton dispatch: {type(packed_batch)}")


__all__ = [
    "apply_csr_overlay_triton",
    "apply_low_rank_overlay_triton",
    "apply_overlay_triton",
    "apply_row_overlay_triton",
    "is_triton_available",
]
