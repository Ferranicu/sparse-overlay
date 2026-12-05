"""Zero-atomic, S-tiled Triton kernel for PackedRowBatch overlays (sm_89 / sm_80 safe)."""

from __future__ import annotations

import torch

from sparse_overlay.packing import PackedRowBatch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except (ImportError, OSError):
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
    _ROW_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_S": 1, "BLOCK_K": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 1, "BLOCK_K": 512}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 16, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 16, "BLOCK_K": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_K": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_S": 64, "BLOCK_K": 64}, num_warps=8, num_stages=2),
    ]

    @triton.jit
    def _row_overlay_kernel(
        x_ptr,
        y_ptr,
        patch_ids_ptr,
        patch_row_offsets_ptr,
        row_indices_ptr,
        values_ptr,
        S,
        D_in,
        stride_xb,
        stride_xs,
        stride_xk,
        stride_yb,
        stride_ys,
        stride_yd,
        stride_pid,
        stride_vr,
        stride_vk,
        BLOCK_S: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_r = tl.program_id(2)

        b_i64 = pid_b.to(tl.int64)
        patch_id = tl.load(patch_ids_ptr + b_i64 * stride_pid).to(tl.int64)

        row_start = tl.load(patch_row_offsets_ptr + patch_id)
        row_end = tl.load(patch_row_offsets_ptr + patch_id + 1)
        num_rows = row_end - row_start
        if pid_r >= num_rows:
            return

        slot = (row_start + pid_r).to(tl.int64)
        out_row = tl.load(row_indices_ptr + slot).to(tl.int64)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        offs_s_i64 = offs_s.to(tl.int64)

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)

        x_base = x_ptr + b_i64 * stride_xb + offs_s_i64[:, None] * stride_xs
        w_base = values_ptr + slot * stride_vr

        for k_start in range(0, D_in, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D_in
            offs_k_i64 = offs_k.to(tl.int64)

            w_tile = tl.load(
                w_base + offs_k_i64 * stride_vk,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            x_tile = tl.load(
                x_base + offs_k_i64[None, :] * stride_xk,
                mask=mask_s[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x_tile * w_tile[None, :], axis=1)

        y_ptrs = y_ptr + b_i64 * stride_yb + offs_s_i64 * stride_ys + out_row * stride_yd
        y_old_raw = tl.load(y_ptrs, mask=mask_s, other=0.0)
        y_new = (y_old_raw.to(tl.float32) + acc).to(y_old_raw.dtype)
        tl.store(y_ptrs, y_new, mask=mask_s)

    _row_overlay_kernel_autotuned = triton.autotune(
        configs=_ROW_AUTOTUNE_CONFIGS,
        key=["S", "D_in"],
        restore_value=["y_ptr"],
    )(_row_overlay_kernel)


def apply_row_overlay_triton(
    x: torch.Tensor,
    y: torch.Tensor,
    packed: PackedRowBatch,
    patch_ids: torch.Tensor,
    *,
    use_autotune: bool = False,
) -> torch.Tensor:
    """Add a ``PackedRowBatch`` sparse overlay in-place into ``y`` using Triton.

    Accepts 2D ``(B, D_in)`` or 3D ``(B, S, D_in)`` inputs with arbitrary strides,
    views 2D inputs as ``(B, 1, D_in)``, performs zero host synchronizations
    (CUDA Graph safe), and uses zero atomic operations.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment.")
    if not (x.is_cuda and y.is_cuda and patch_ids.is_cuda and packed.device.type == "cuda"):
        raise RuntimeError(
            "Triton row overlay kernel requires CUDA tensors "
            f"(got x={x.device}, y={y.device}, patch_ids={patch_ids.device}, packed={packed.device})."
        )
    if not (x.device == y.device == patch_ids.device == packed.device):
        raise ValueError(
            "All tensors must reside on the same CUDA device "
            f"(got x={x.device}, y={y.device}, patch_ids={patch_ids.device}, packed={packed.device})."
        )
    if x.ndim not in (2, 3) or y.ndim != x.ndim:
        raise ValueError(
            f"x and y must both be 2D or 3D, got x={tuple(x.shape)}, y={tuple(y.shape)}"
        )
    if x.shape[:-1] != y.shape[:-1]:
        raise ValueError(
            f"x and y leading dimensions must match, got x={tuple(x.shape)}, y={tuple(y.shape)}"
        )
    if x.shape[-1] != packed.in_features or y.shape[-1] != packed.out_features:
        raise ValueError(
            f"Tensor feature dims ({x.shape[-1]} -> {y.shape[-1]}) do not match "
            f"packed shape ({packed.in_features} -> {packed.out_features})"
        )
    if patch_ids.ndim != 1 or patch_ids.dtype != torch.int32 or patch_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"patch_ids must be 1D torch.int32 of length {x.shape[0]}, "
            f"got shape {tuple(patch_ids.shape)} and dtype {patch_ids.dtype}"
        )

    if packed.max_edited_rows == 0:
        return y

    x_3d = x.unsqueeze(1) if x.ndim == 2 else x
    y_3d = y.unsqueeze(1) if y.ndim == 2 else y
    batch_size, seq_len, d_in = x_3d.shape

    if batch_size == 0 or seq_len == 0:
        return y

    max_edited_rows = packed.max_edited_rows

    if use_autotune:

        def _grid(meta: dict[str, int]) -> tuple[int, int, int]:
            return (batch_size, triton.cdiv(seq_len, meta["BLOCK_S"]), max_edited_rows)

        _row_overlay_kernel_autotuned[_grid](
            x_3d,
            y_3d,
            patch_ids,
            packed.patch_row_offsets,
            packed.row_indices,
            packed.values,
            seq_len,
            d_in,
            x_3d.stride(0),
            x_3d.stride(1),
            x_3d.stride(2),
            y_3d.stride(0),
            y_3d.stride(1),
            y_3d.stride(2),
            patch_ids.stride(0),
            packed.values.stride(0),
            packed.values.stride(1),
        )
    else:
        if seq_len == 1:
            block_s = 1
            block_k = 256
        elif seq_len <= 16:
            block_s = 16
            block_k = 128
        else:
            block_s = 32
            block_k = 128
        det_grid = (batch_size, triton.cdiv(seq_len, block_s), max_edited_rows)
        _row_overlay_kernel[det_grid](
            x_3d,
            y_3d,
            patch_ids,
            packed.patch_row_offsets,
            packed.row_indices,
            packed.values,
            seq_len,
            d_in,
            x_3d.stride(0),
            x_3d.stride(1),
            x_3d.stride(2),
            y_3d.stride(0),
            y_3d.stride(1),
            y_3d.stride(2),
            patch_ids.stride(0),
            packed.values.stride(0),
            packed.values.stride(1),
            BLOCK_S=block_s,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )

    return y
