"""Exact FP64/FP32 reference engine for batched sparse weight overlays."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedPatchBatch,
    PackedRowBatch,
)


def _validate_reference_inputs(
    x: torch.Tensor,
    patch_ids: torch.Tensor,
    packed_batch: PackedPatchBatch,
) -> None:
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2D [B, D_in] or 3D [B, S, D_in], got shape {tuple(x.shape)}")
    if x.shape[-1] != packed_batch.in_features:
        raise ValueError(
            f"x last dimension ({x.shape[-1]}) does not match "
            f"packed_batch.in_features ({packed_batch.in_features})"
        )
    if patch_ids.ndim != 1:
        raise ValueError(f"patch_ids must be 1D [B], got shape {tuple(patch_ids.shape)}")
    if patch_ids.dtype != torch.int32:
        raise ValueError(f"patch_ids must have dtype torch.int32, got {patch_ids.dtype}")
    if patch_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"patch_ids length ({patch_ids.shape[0]}) must match batch size B ({x.shape[0]})"
        )
    if patch_ids.device != x.device:
        raise ValueError(
            f"patch_ids device ({patch_ids.device}) must match x device ({x.device})"
        )
    if packed_batch.device != x.device:
        raise ValueError(
            f"packed_batch device ({packed_batch.device}) must match x device ({x.device})"
        )


def compute_overlay_delta_reference(
    x: torch.Tensor,
    patch_ids: torch.Tensor,
    packed_batch: PackedPatchBatch,
    *,
    fp64: bool = False,
) -> torch.Tensor:
    """Compute the exact per-sample sparse overlay delta ``x @ dW_p.T``.

    Accepts ``x`` of shape ``(B, D_in)`` or ``(B, S, D_in)`` and ``patch_ids`` of shape
    ``int32[B]``. When ``fp64=True``, all arithmetic and output use ``torch.float64``;
    otherwise accumulation runs in at least ``torch.float32`` and returns ``x.dtype``.
    """
    _validate_reference_inputs(x, patch_ids, packed_batch)

    was_2d = x.ndim == 2
    x_3d = x.unsqueeze(1) if was_2d else x
    batch_size, seq_len, _ = x_3d.shape
    out_features = packed_batch.out_features

    if fp64 or x.dtype == torch.float64:
        compute_dtype = torch.float64
        out_dtype = torch.float64
    else:
        compute_dtype = torch.float32
        out_dtype = x.dtype

    delta = torch.zeros(
        (batch_size, seq_len, out_features),
        dtype=compute_dtype,
        device=x.device,
    )

    num_patches = packed_batch.num_patches

    if isinstance(packed_batch, PackedRowBatch):
        for b in range(batch_size):
            pid = int(patch_ids[b].item())
            if pid < 0 or pid >= num_patches:
                raise ValueError(
                    f"patch_ids[{b}]={pid} out of range [0, {num_patches})"
                )
            start = int(packed_batch.patch_row_offsets[pid].item())
            end = int(packed_batch.patch_row_offsets[pid + 1].item())
            if start == end:
                continue
            rows = packed_batch.row_indices[start:end].to(torch.int64)
            vals = packed_batch.values[start:end].to(compute_dtype)  # [R_p, D_in]
            x_b = x_3d[b].to(compute_dtype)  # [S, D_in]
            delta[b, :, rows] += x_b @ vals.transpose(0, 1)  # [S, R_p]

    elif isinstance(packed_batch, PackedCSRBatch):
        for b in range(batch_size):
            pid = int(patch_ids[b].item())
            if pid < 0 or pid >= num_patches:
                raise ValueError(
                    f"patch_ids[{b}]={pid} out of range [0, {num_patches})"
                )
            a_start = int(packed_batch.patch_active_row_offsets[pid].item())
            a_end = int(packed_batch.patch_active_row_offsets[pid + 1].item())
            if a_start == a_end:
                continue
            x_b = x_3d[b].to(compute_dtype)  # [S, D_in]
            for a in range(a_start, a_end):
                row = int(packed_batch.active_rows[a].item())
                nz_start = int(packed_batch.active_row_nnz_offsets[a].item())
                nz_end = int(packed_batch.active_row_nnz_offsets[a + 1].item())
                cols = packed_batch.col_indices[nz_start:nz_end].to(torch.int64)
                vals = packed_batch.values[nz_start:nz_end].to(compute_dtype)
                delta[b, :, row] += x_b[:, cols] @ vals

    elif isinstance(packed_batch, PackedLowRankBatch):
        for b in range(batch_size):
            pid = int(patch_ids[b].item())
            if pid < 0 or pid >= num_patches:
                raise ValueError(
                    f"patch_ids[{b}]={pid} out of range [0, {num_patches})"
                )
            r_start = int(packed_batch.patch_rank_offsets[pid].item())
            r_end = int(packed_batch.patch_rank_offsets[pid + 1].item())
            if r_start == r_end:
                continue
            u_p = packed_batch.u[r_start:r_end].to(compute_dtype)  # [r_p, D_out]
            v_p = packed_batch.v[r_start:r_end].to(compute_dtype)  # [r_p, D_in]
            x_b = x_3d[b].to(compute_dtype)  # [S, D_in]
            delta[b] += (x_b @ v_p.transpose(0, 1)) @ u_p

    else:
        raise TypeError(f"Unsupported packed batch type: {type(packed_batch)}")

    result = delta.to(out_dtype)
    return result.squeeze(1) if was_2d else result


def apply_overlay_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed_batch: PackedPatchBatch,
    patch_ids: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    fp64: bool = False,
) -> torch.Tensor:
    """Compute the full reference linear projection plus sparse overlay ``F.linear(x, W, b) + delta``.

    Runs the base linear projection once and adds the per-sample sparse overlay delta without
    cloning or mutating ``weight``.
    """
    if fp64:
        x_f64 = x.to(torch.float64)
        w_f64 = weight.to(torch.float64)
        b_f64 = None if bias is None else bias.to(torch.float64)
        base_out = F.linear(x_f64, w_f64, b_f64)
        delta = compute_overlay_delta_reference(x, patch_ids, packed_batch, fp64=True)
        return base_out + delta

    base_out = F.linear(x, weight, bias)
    delta = compute_overlay_delta_reference(x, patch_ids, packed_batch, fp64=False)
    return base_out + delta
