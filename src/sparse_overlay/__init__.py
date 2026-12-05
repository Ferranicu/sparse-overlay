"""Triton Batched Ultra-Sparse Weight-Overlay Engine."""

from sparse_overlay.engine import MultiPatchEngine, ScoreStats, resolve_decoder_layers
from sparse_overlay.kernels import apply_overlay_triton, is_triton_available
from sparse_overlay.linear import (
    OverlayBackend,
    OverlayContext,
    SparseOverlayLinear,
    get_active_patch_ids,
)
from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedPatchBatch,
    PackedRowBatch,
    pack_patches,
)
from sparse_overlay.patch import (
    CSRPatch,
    LowRankPatch,
    ModelPatch,
    Patch,
    RowPatch,
    diff_state_dicts,
    load_spatch,
    save_spatch,
)
from sparse_overlay.reference import (
    apply_overlay_reference,
    compute_overlay_delta_reference,
)

__all__ = [
    "CSRPatch",
    "LowRankPatch",
    "ModelPatch",
    "MultiPatchEngine",
    "OverlayBackend",
    "OverlayContext",
    "PackedCSRBatch",
    "PackedLowRankBatch",
    "PackedPatchBatch",
    "PackedRowBatch",
    "Patch",
    "RowPatch",
    "ScoreStats",
    "SparseOverlayLinear",
    "apply_overlay_reference",
    "apply_overlay_triton",
    "compute_overlay_delta_reference",
    "diff_state_dicts",
    "get_active_patch_ids",
    "is_triton_available",
    "load_spatch",
    "pack_patches",
    "resolve_decoder_layers",
    "save_spatch",
]
