"""Zero-atomic, 2-stage S-tiled Triton kernel for PackedLowRankBatch overlays (sm_89 / sm_80)."""

from __future__ import annotations

import torch

from sparse_overlay.packing import PackedLowRankBatch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except (ImportError, OSError):
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
    _LOWRANK_STAGE1_CONFIGS = [
        triton.Config({"BLOCK_S": 1, "BLOCK_K": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 1, "BLOCK_K": 512}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 16, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 16, "BLOCK_K": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 64, "BLOCK_K": 64}, num_warps=8, num_stages=2),
    ]

    _LOWRANK_STAGE2_CONFIGS = [
        triton.Config({"BLOCK_S": 1, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 1, "BLOCK_N": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 1, "BLOCK_N": 512}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_S": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 16, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 16, "BLOCK_N": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_S": 32, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ]

    @triton.jit
    def _lowrank_stage1_kernel(
        x_ptr,
        alpha_ptr,
        patch_ids_ptr,
        patch_rank_offsets_ptr,
        v_ptr,
        S,
        D_in,
        stride_xb,
        stride_xs,
        stride_xk,
        stride_ab,
        stride_as,
        stride_ar,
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

        r_start = tl.load(patch_rank_offsets_ptr + patch_id)
        r_end = tl.load(patch_rank_offsets_ptr + patch_id + 1)
        rank = r_end - r_start
        if pid_r >= rank:
            return

        slot = (r_start + pid_r).to(tl.int64)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        offs_s_i64 = offs_s.to(tl.int64)

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)

        x_base = x_ptr + b_i64 * stride_xb + offs_s_i64[:, None] * stride_xs
        v_base = v_ptr + slot * stride_vr

        for k_start in range(0, D_in, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D_in
            offs_k_i64 = offs_k.to(tl.int64)

            v_tile = tl.load(
                v_base + offs_k_i64 * stride_vk,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            x_tile = tl.load(
                x_base + offs_k_i64[None, :] * stride_xk,
                mask=mask_s[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x_tile * v_tile[None, :], axis=1)

        a_ptrs = (
            alpha_ptr
            + b_i64 * stride_ab
            + offs_s_i64 * stride_as
            + pid_r.to(tl.int64) * stride_ar
        )
        tl.store(a_ptrs, acc, mask=mask_s)

    @triton.jit
    def _lowrank_stage2_kernel(
        alpha_ptr,
        y_ptr,
        patch_ids_ptr,
        patch_rank_offsets_ptr,
        u_ptr,
        S,
        D_out,
        stride_ab,
        stride_as,
        stride_ar,
        stride_yb,
        stride_ys,
        stride_yd,
        stride_pid,
        stride_ur,
        stride_un,
        BLOCK_S: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_n = tl.program_id(2)

        b_i64 = pid_b.to(tl.int64)
        patch_id = tl.load(patch_ids_ptr + b_i64 * stride_pid).to(tl.int64)

        r_start = tl.load(patch_rank_offsets_ptr + patch_id)
        r_end = tl.load(patch_rank_offsets_ptr + patch_id + 1)
        rank = r_end - r_start
        if rank == 0:
            return

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        offs_s_i64 = offs_s.to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < D_out
        offs_n_i64 = offs_n.to(tl.int64)

        acc = tl.zeros((BLOCK_S, BLOCK_N), dtype=tl.float32)

        a_base = alpha_ptr + b_i64 * stride_ab + offs_s_i64 * stride_as

        for r in range(rank):
            slot = (r_start + r).to(tl.int64)
            a_vec = tl.load(a_base + r * stride_ar, mask=mask_s, other=0.0)
            u_vec = tl.load(
                u_ptr + slot * stride_ur + offs_n_i64 * stride_un,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
            acc += a_vec[:, None] * u_vec[None, :]

        y_ptrs = (
            y_ptr
            + b_i64 * stride_yb
            + offs_s_i64[:, None] * stride_ys
            + offs_n_i64[None, :] * stride_yd
        )
        mask_sn = mask_s[:, None] & mask_n[None, :]
        y_old_raw = tl.load(y_ptrs, mask=mask_sn, other=0.0)
        y_new = (y_old_raw.to(tl.float32) + acc).to(y_old_raw.dtype)
        tl.store(y_ptrs, y_new, mask=mask_sn)

    _lowrank_stage1_kernel_autotuned = triton.autotune(
        configs=_LOWRANK_STAGE1_CONFIGS,
        key=["S", "D_in"],
    )(_lowrank_stage1_kernel)

    _lowrank_stage2_kernel_autotuned = triton.autotune(
        configs=_LOWRANK_STAGE2_CONFIGS,
        key=["S", "D_out"],
        restore_value=["y_ptr"],
    )(_lowrank_stage2_kernel)


def apply_low_rank_overlay_triton(
    x: torch.Tensor,
    y: torch.Tensor,
    packed: PackedLowRankBatch,
    patch_ids: torch.Tensor,
    *,
    use_autotune: bool = False,
) -> torch.Tensor:
    """Add a ``PackedLowRankBatch`` factored overlay ``(x @ v.T) @ u`` in-place into ``y``.

    Uses a clean 2-stage zero-atomic Triton pipeline:
      1. ``alpha[b, s, r] = dot(x[b, s, :], v[p, r, :])`` in FP32.
      2. ``y[b, s, n] += sum_{r < rank_p} alpha[b, s, r] * u[p, r, n]`` with coalesced ``BLOCK_N``.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment.")
    if not (x.is_cuda and y.is_cuda and patch_ids.is_cuda and packed.device.type == "cuda"):
        raise RuntimeError(
            "Triton low-rank overlay kernel requires CUDA tensors "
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

    if packed.max_rank == 0:
        return y

    x_3d = x.unsqueeze(1) if x.ndim == 2 else x
    y_3d = y.unsqueeze(1) if y.ndim == 2 else y
    batch_size, seq_len, d_in = x_3d.shape
    d_out = y_3d.shape[2]

    if batch_size == 0 or seq_len == 0:
        return y

    max_rank = packed.max_rank
    alpha = torch.empty((batch_size, seq_len, max_rank), dtype=torch.float32, device=x.device)

    if use_autotune:

        def _grid1(meta: dict[str, int]) -> tuple[int, int, int]:
            return (batch_size, triton.cdiv(seq_len, meta["BLOCK_S"]), max_rank)

        _lowrank_stage1_kernel_autotuned[_grid1](
            x_3d,
            alpha,
            patch_ids,
            packed.patch_rank_offsets,
            packed.v,
            seq_len,
            d_in,
            x_3d.stride(0),
            x_3d.stride(1),
            x_3d.stride(2),
            alpha.stride(0),
            alpha.stride(1),
            alpha.stride(2),
            patch_ids.stride(0),
            packed.v.stride(0),
            packed.v.stride(1),
        )

        def _grid2(meta: dict[str, int]) -> tuple[int, int, int]:
            return (
                batch_size,
                triton.cdiv(seq_len, meta["BLOCK_S"]),
                triton.cdiv(d_out, meta["BLOCK_N"]),
            )

        _lowrank_stage2_kernel_autotuned[_grid2](
            alpha,
            y_3d,
            patch_ids,
            packed.patch_rank_offsets,
            packed.u,
            seq_len,
            d_out,
            alpha.stride(0),
            alpha.stride(1),
            alpha.stride(2),
            y_3d.stride(0),
            y_3d.stride(1),
            y_3d.stride(2),
            patch_ids.stride(0),
            packed.u.stride(0),
            packed.u.stride(1),
        )
    else:
        if seq_len == 1:
            block_s = 1
            block_k = 256
            block_n = 256
        elif seq_len <= 16:
            block_s = 16
            block_k = 128
            block_n = 128
        else:
            block_s = 32
            block_k = 128
            block_n = 128

        det_grid1 = (batch_size, triton.cdiv(seq_len, block_s), max_rank)
        _lowrank_stage1_kernel[det_grid1](
            x_3d,
            alpha,
            patch_ids,
            packed.patch_rank_offsets,
            packed.v,
            seq_len,
            d_in,
            x_3d.stride(0),
            x_3d.stride(1),
            x_3d.stride(2),
            alpha.stride(0),
            alpha.stride(1),
            alpha.stride(2),
            patch_ids.stride(0),
            packed.v.stride(0),
            packed.v.stride(1),
            BLOCK_S=block_s,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )

        det_grid2 = (
            batch_size,
            triton.cdiv(seq_len, block_s),
            triton.cdiv(d_out, block_n),
        )
        _lowrank_stage2_kernel[det_grid2](
            alpha,
            y_3d,
            patch_ids,
            packed.patch_rank_offsets,
            packed.u,
            seq_len,
            d_out,
            alpha.stride(0),
            alpha.stride(1),
            alpha.stride(2),
            y_3d.stride(0),
            y_3d.stride(1),
            y_3d.stride(2),
            patch_ids.stride(0),
            packed.u.stride(0),
            packed.u.stride(1),
            BLOCK_S=block_s,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )

    return y
