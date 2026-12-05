"""Zero-atomic, S-tiled Triton kernel for PackedCSRBatch overlays (sm_89 / sm_80 safe)."""

from __future__ import annotations

import torch

from sparse_overlay.packing import PackedCSRBatch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except (ImportError, OSError):
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
    _CSR_DECODE_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_S": 1, "BLOCK_NNZ": 16}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_S": 1, "BLOCK_NNZ": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_S": 1, "BLOCK_NNZ": 64}, num_warps=4, num_stages=2),
    ]

    _CSR_PREFILL_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_S": 16, "BLOCK_NNZ": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_NNZ": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_NNZ": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_NNZ": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_NNZ": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_NNZ": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_NNZ": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_NNZ": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_S": 64, "BLOCK_NNZ": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_S": 128, "BLOCK_NNZ": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 128, "BLOCK_NNZ": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 128, "BLOCK_NNZ": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_S": 128, "BLOCK_NNZ": 32}, num_warps=8, num_stages=3),
    ]

    @triton.jit
    def _csr_overlay_kernel(
        x_ptr,
        y_ptr,
        patch_ids_ptr,
        patch_active_row_offsets_ptr,
        active_rows_ptr,
        active_row_nnz_offsets_ptr,
        col_indices_ptr,
        values_ptr,
        S,
        D_in,
        nnz_bucket,
        stride_xb,
        stride_xs,
        stride_xk,
        stride_yb,
        stride_ys,
        stride_yd,
        stride_pid,
        BLOCK_S: tl.constexpr,
        BLOCK_NNZ: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_a = tl.program_id(2)

        b_i64 = pid_b.to(tl.int64)
        patch_id = tl.load(patch_ids_ptr + b_i64 * stride_pid).to(tl.int64)

        a_start = tl.load(patch_active_row_offsets_ptr + patch_id)
        a_end = tl.load(patch_active_row_offsets_ptr + patch_id + 1)
        num_active = a_end - a_start
        if pid_a >= num_active:
            return

        active_slot = (a_start + pid_a).to(tl.int64)
        out_row = tl.load(active_rows_ptr + active_slot).to(tl.int64)

        nz_start = tl.load(active_row_nnz_offsets_ptr + active_slot)
        nz_end = tl.load(active_row_nnz_offsets_ptr + active_slot + 1)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        offs_s_i64 = offs_s.to(tl.int64)

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)

        x_base = x_ptr + b_i64 * stride_xb + offs_s_i64[:, None] * stride_xs

        for nz in range(nz_start, nz_end, BLOCK_NNZ):
            offs_nz = nz + tl.arange(0, BLOCK_NNZ)
            mask_nz = offs_nz < nz_end
            offs_nz_i64 = offs_nz.to(tl.int64)

            cols = tl.load(col_indices_ptr + offs_nz_i64, mask=mask_nz, other=0).to(tl.int64)
            vals = tl.load(values_ptr + offs_nz_i64, mask=mask_nz, other=0.0).to(tl.float32)

            x_tile = tl.load(
                x_base + cols[None, :] * stride_xk,
                mask=mask_s[:, None] & mask_nz[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x_tile * vals[None, :], axis=1)

        y_ptrs = y_ptr + b_i64 * stride_yb + offs_s_i64 * stride_ys + out_row * stride_yd
        y_old_raw = tl.load(y_ptrs, mask=mask_s, other=0.0)
        y_new = (y_old_raw.to(tl.float32) + acc).to(y_old_raw.dtype)
        tl.store(y_ptrs, y_new, mask=mask_s)

    @triton.jit
    def _csr_prefill_kernel(
        x_t_ptr,
        y_ptr,
        patch_ids_ptr,
        patch_active_row_offsets_ptr,
        active_rows_ptr,
        active_row_nnz_offsets_ptr,
        col_indices_ptr,
        values_ptr,
        S,
        D_in,
        nnz_bucket,
        stride_xb,
        stride_xk,
        stride_xs,
        stride_yb,
        stride_ys,
        stride_yd,
        stride_pid,
        BLOCK_S: tl.constexpr,
        BLOCK_NNZ: tl.constexpr,
    ):
        """Prefill kernel reading S-contiguous x_t (B, D_in, S) with coalesced BLOCK_S loads."""
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_a = tl.program_id(2)

        b_i64 = pid_b.to(tl.int64)
        patch_id = tl.load(patch_ids_ptr + b_i64 * stride_pid).to(tl.int64)

        a_start = tl.load(patch_active_row_offsets_ptr + patch_id)
        a_end = tl.load(patch_active_row_offsets_ptr + patch_id + 1)
        num_active = a_end - a_start
        if pid_a >= num_active:
            return

        active_slot = (a_start + pid_a).to(tl.int64)
        out_row = tl.load(active_rows_ptr + active_slot).to(tl.int64)

        nz_start = tl.load(active_row_nnz_offsets_ptr + active_slot)
        nz_end = tl.load(active_row_nnz_offsets_ptr + active_slot + 1)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        offs_s_i64 = offs_s.to(tl.int64)

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)

        # x_t is (B, D_in, S) contiguous so stride_xs == 1; placing S on axis 1 coalesces loads.
        x_t_base = x_t_ptr + b_i64 * stride_xb + offs_s_i64[None, :] * stride_xs

        for nz in range(nz_start, nz_end, BLOCK_NNZ):
            offs_nz = nz + tl.arange(0, BLOCK_NNZ)
            mask_nz = offs_nz < nz_end
            offs_nz_i64 = offs_nz.to(tl.int64)

            cols = tl.load(col_indices_ptr + offs_nz_i64, mask=mask_nz, other=0).to(tl.int64)
            vals = tl.load(values_ptr + offs_nz_i64, mask=mask_nz, other=0.0).to(tl.float32)

            x_tile = tl.load(
                x_t_base + cols[:, None] * stride_xk,
                mask=mask_nz[:, None] & mask_s[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x_tile * vals[:, None], axis=0)

        y_ptrs = y_ptr + b_i64 * stride_yb + offs_s_i64 * stride_ys + out_row * stride_yd
        y_old_raw = tl.load(y_ptrs, mask=mask_s, other=0.0)
        y_new = (y_old_raw.to(tl.float32) + acc).to(y_old_raw.dtype)
        tl.store(y_ptrs, y_new, mask=mask_s)

    _csr_overlay_kernel_autotuned = triton.autotune(
        configs=_CSR_DECODE_AUTOTUNE_CONFIGS,
        key=["S", "D_in", "nnz_bucket"],
        restore_value=["y_ptr"],
    )(_csr_overlay_kernel)

    _csr_prefill_kernel_autotuned = triton.autotune(
        configs=_CSR_PREFILL_AUTOTUNE_CONFIGS,
        key=["S", "D_in", "nnz_bucket"],
        restore_value=["y_ptr"],
    )(_csr_prefill_kernel)


def _nnz_bucket(max_row_nnz: int) -> int:
    if max_row_nnz <= 8:
        return 8
    if max_row_nnz <= 16:
        return 16
    if max_row_nnz <= 32:
        return 32
    if max_row_nnz <= 64:
        return 64
    return 128


def apply_csr_overlay_triton(
    x: torch.Tensor,
    y: torch.Tensor,
    packed: PackedCSRBatch,
    patch_ids: torch.Tensor,
    *,
    use_autotune: bool = False,
) -> torch.Tensor:
    """Add a ``PackedCSRBatch`` sparse overlay in-place into ``y`` using Triton.

    Iterates exclusively over packed active rows so each ``(b, s_block, out_row)``
    slice is owned by a single CTA with zero atomic operations (safe for BF16/FP16 on sm_89).
    For decode (``S == 1``), reads ``x`` directly without extra allocations. For prefill
    (``S > 1``), materializes an S-contiguous ``x_t`` view ``(B, D_in, S)`` so gathers
    ``x_t[b, col_idx, s_block]`` are 100% coalesced along ``BLOCK_S``.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment.")
    if not (x.is_cuda and y.is_cuda and patch_ids.is_cuda and packed.device.type == "cuda"):
        raise RuntimeError(
            "Triton CSR overlay kernel requires CUDA tensors "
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

    if packed.max_active_rows == 0:
        return y

    x_3d = x.unsqueeze(1) if x.ndim == 2 else x
    y_3d = y.unsqueeze(1) if y.ndim == 2 else y
    batch_size, seq_len, d_in = x_3d.shape

    if batch_size == 0 or seq_len == 0:
        return y

    max_active_rows = packed.max_active_rows
    bucket = _nnz_bucket(packed.max_row_nnz)

    if seq_len == 1:
        # Decode fast path: zero extra allocations, unchanged S == 1 kernel.
        if use_autotune:

            def _decode_grid(meta: dict[str, int]) -> tuple[int, int, int]:
                return (batch_size, triton.cdiv(seq_len, meta["BLOCK_S"]), max_active_rows)

            _csr_overlay_kernel_autotuned[_decode_grid](
                x_3d,
                y_3d,
                patch_ids,
                packed.patch_active_row_offsets,
                packed.active_rows,
                packed.active_row_nnz_offsets,
                packed.col_indices,
                packed.values,
                seq_len,
                d_in,
                bucket,
                x_3d.stride(0),
                x_3d.stride(1),
                x_3d.stride(2),
                y_3d.stride(0),
                y_3d.stride(1),
                y_3d.stride(2),
                patch_ids.stride(0),
            )
        else:
            block_s = 1
            block_nnz = 16 if packed.max_row_nnz <= 16 else (32 if packed.max_row_nnz <= 32 else 64)
            num_warps = 2 if block_nnz <= 32 else 4
            det_grid = (batch_size, 1, max_active_rows)
            _csr_overlay_kernel[det_grid](
                x_3d,
                y_3d,
                patch_ids,
                packed.patch_active_row_offsets,
                packed.active_rows,
                packed.active_row_nnz_offsets,
                packed.col_indices,
                packed.values,
                seq_len,
                d_in,
                bucket,
                x_3d.stride(0),
                x_3d.stride(1),
                x_3d.stride(2),
                y_3d.stride(0),
                y_3d.stride(1),
                y_3d.stride(2),
                patch_ids.stride(0),
                BLOCK_S=block_s,
                BLOCK_NNZ=block_nnz,
                num_warps=num_warps,
                num_stages=2,
            )
        return y

    # Prefill path (S > 1): transpose x to (B, D_in, S) contiguous so loads along S are coalesced.
    x_t = x_3d.transpose(1, 2).contiguous()

    if use_autotune:

        def _prefill_grid(meta: dict[str, int]) -> tuple[int, int, int]:
            return (batch_size, triton.cdiv(seq_len, meta["BLOCK_S"]), max_active_rows)

        _csr_prefill_kernel_autotuned[_prefill_grid](
            x_t,
            y_3d,
            patch_ids,
            packed.patch_active_row_offsets,
            packed.active_rows,
            packed.active_row_nnz_offsets,
            packed.col_indices,
            packed.values,
            seq_len,
            d_in,
            bucket,
            x_t.stride(0),
            x_t.stride(1),
            x_t.stride(2),
            y_3d.stride(0),
            y_3d.stride(1),
            y_3d.stride(2),
            patch_ids.stride(0),
        )
    else:
        if seq_len <= 16:
            block_s = 16
        elif seq_len <= 32:
            block_s = 32
        elif seq_len <= 64:
            block_s = 64
        else:
            block_s = 128
        block_nnz = 8 if packed.max_row_nnz <= 8 else (16 if packed.max_row_nnz <= 16 else 32)
        num_warps = 8 if (block_s >= 128 and block_nnz >= 32) else 4
        det_grid = (batch_size, triton.cdiv(seq_len, block_s), max_active_rows)
        _csr_prefill_kernel[det_grid](
            x_t,
            y_3d,
            patch_ids,
            packed.patch_active_row_offsets,
            packed.active_rows,
            packed.active_row_nnz_offsets,
            packed.col_indices,
            packed.values,
            seq_len,
            d_in,
            bucket,
            x_t.stride(0),
            x_t.stride(1),
            x_t.stride(2),
            y_3d.stride(0),
            y_3d.stride(1),
            y_3d.stride(2),
            patch_ids.stride(0),
            BLOCK_S=block_s,
            BLOCK_NNZ=block_nnz,
            num_warps=num_warps,
            num_stages=2,
        )

    return y
