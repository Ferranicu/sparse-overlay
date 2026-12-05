"""Tests for FP64/FP32 reference engine, OverlayContext, and SparseOverlayLinear."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from sparse_overlay.linear import OverlayContext, SparseOverlayLinear, get_active_patch_ids
from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedRowBatch,
    pack_patches,
)
from sparse_overlay.patch import CSRPatch, LowRankPatch, Patch, RowPatch
from sparse_overlay.reference import apply_overlay_reference


def _make_patches(
    kind: str,
    num_patches: int,
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    include_empty: bool = True,
) -> list[Patch]:
    gen = torch.Generator().manual_seed(seed)
    patches: list[Patch] = []
    for k in range(num_patches):
        if include_empty and k == 0:
            if kind == "row":
                patches.append(RowPatch.empty(out_features, in_features, dtype=dtype))
            elif kind == "csr":
                patches.append(CSRPatch.empty(out_features, in_features, dtype=dtype))
            elif kind == "low_rank":
                patches.append(LowRankPatch.empty(out_features, in_features, dtype=dtype))
            else:
                raise ValueError(f"Unknown kind {kind!r}")
            continue

        scale = (in_features**-0.5) * 0.5
        if kind == "row":
            r = min(out_features, (k % 4) + 1)
            idx = torch.randperm(out_features, generator=gen)[:r].to(torch.int32)
            vals = (torch.randn((r, in_features), generator=gen) * scale).to(dtype)
            patches.append(RowPatch(out_features, in_features, idx, vals))
        elif kind == "csr":
            nnz_raw = min(out_features * in_features, 8 + (k % 12))
            rows = torch.randint(0, out_features, (nnz_raw,), generator=gen, dtype=torch.int32)
            cols = torch.randint(0, in_features, (nnz_raw,), generator=gen, dtype=torch.int32)
            vals = (torch.randn((nnz_raw,), generator=gen) * scale).to(dtype)
            vals[vals == 0] = 0.25
            patches.append(CSRPatch.from_coo(rows, cols, vals, (out_features, in_features)))
        elif kind == "low_rank":
            rank = (k % 8) + 1
            u = (torch.randn((rank, out_features), generator=gen) * (scale**0.5)).to(dtype)
            v = (torch.randn((rank, in_features), generator=gen) * (scale**0.5)).to(dtype)
            patches.append(LowRankPatch(out_features, in_features, u, v))
        else:
            raise ValueError(f"Unknown kind {kind!r}")
    return patches


def _naive_dense_overlay(
    x: torch.Tensor,
    base_linear: nn.Linear,
    patches: Sequence[Patch],
    patch_ids: torch.Tensor,
    *,
    fp64: bool = False,
) -> torch.Tensor:
    """Slow ground-truth oracle: explicitly clones W + dW_dense for each batch item."""
    work_dtype = torch.float64 if fp64 else x.dtype
    w_base = base_linear.weight.detach().to(work_dtype)
    b_base = None if base_linear.bias is None else base_linear.bias.detach().to(work_dtype)
    x_work = x.to(work_dtype)

    outs: list[torch.Tensor] = []
    for b in range(x.shape[0]):
        pid = int(patch_ids[b].item())
        dw = patches[pid].to_dense(dtype=work_dtype, device=x.device)
        w_eff = w_base + dw
        outs.append(F.linear(x_work[b], w_eff, b_base))
    return torch.stack(outs, dim=0)


@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("is_3d", [False, True])
def test_equivalence_against_naive_dense_fp32_and_fp64(
    kind: str,
    bias: bool,
    is_3d: bool,
) -> None:
    torch.manual_seed(123)
    out_f, in_f = 48, 32
    num_patches = 6
    batch_size = 8
    seq_len = 5

    # Standard Kaiming-scaled nn.Linear
    base_linear = nn.Linear(in_f, out_f, bias=bias)
    orig_ptr = base_linear.weight.data_ptr()
    orig_weight_snapshot = base_linear.weight.detach().clone()

    patches = _make_patches(kind, num_patches, out_f, in_f, dtype=torch.float32, seed=42)
    packed = pack_patches(patches)

    layer = SparseOverlayLinear(base_linear, packed, backend="auto")
    assert layer.weight.data_ptr() == orig_ptr

    x = (
        torch.randn((batch_size, seq_len, in_f), dtype=torch.float32)
        if is_3d
        else torch.randn((batch_size, in_f), dtype=torch.float32)
    )
    patch_ids = torch.tensor([0, 1, 2, 0, 5, 3, 4, 1], dtype=torch.int32)

    # FP32 parity via SparseOverlayLinear + OverlayContext
    with OverlayContext(patch_ids):
        out_fp32 = layer(x)
    naive_fp32 = _naive_dense_overlay(x, base_linear, patches, patch_ids, fp64=False)
    assert out_fp32.shape == naive_fp32.shape
    assert out_fp32.dtype == torch.float32
    torch.testing.assert_close(out_fp32, naive_fp32, rtol=1e-4, atol=1e-5)

    # FP64 parity via apply_overlay_reference(..., fp64=True)
    out_fp64 = apply_overlay_reference(
        x,
        base_linear.weight,
        packed,
        patch_ids,
        bias=base_linear.bias,
        fp64=True,
    )
    naive_fp64 = _naive_dense_overlay(x, base_linear, patches, patch_ids, fp64=True)
    assert out_fp64.dtype == torch.float64
    torch.testing.assert_close(out_fp64, naive_fp64, rtol=1e-12, atol=1e-12)

    # Base weight was never copied or mutated
    assert base_linear.weight.data_ptr() == orig_ptr
    assert torch.equal(base_linear.weight.detach(), orig_weight_snapshot)


@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_non_contiguous_inputs_2d_and_3d(kind: str) -> None:
    torch.manual_seed(99)
    out_f, in_f = 24, 16
    base_linear = nn.Linear(in_f, out_f, bias=True)
    patches = _make_patches(kind, 4, out_f, in_f, dtype=torch.float32, seed=11)
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed, backend="reference")

    patch_ids = torch.tensor([0, 1, 2, 3, 1], dtype=torch.int32)

    # Non-contiguous 3D tensor via transpose
    x_3d_raw = torch.randn((5, in_f, 7), dtype=torch.float32)
    x_3d = x_3d_raw.transpose(1, 2)  # (5, 7, in_f), non-contiguous
    assert not x_3d.is_contiguous()

    with OverlayContext(patch_ids):
        out_3d = layer(x_3d)
    naive_3d = _naive_dense_overlay(x_3d, base_linear, patches, patch_ids, fp64=False)
    torch.testing.assert_close(out_3d, naive_3d, rtol=1e-4, atol=1e-5)

    # Non-contiguous 2D tensor via slicing
    x_2d_raw = torch.randn((10, in_f * 2), dtype=torch.float32)
    x_2d = x_2d_raw[::2, ::2]  # (5, in_f), non-contiguous
    assert not x_2d.is_contiguous()

    with OverlayContext(patch_ids):
        out_2d = layer(x_2d)
    naive_2d = _naive_dense_overlay(x_2d, base_linear, patches, patch_ids, fp64=False)
    torch.testing.assert_close(out_2d, naive_2d, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_all_empty_patches_equal_base_linear(kind: str) -> None:
    torch.manual_seed(5)
    out_f, in_f = 20, 12
    base_linear = nn.Linear(in_f, out_f, bias=True)
    if kind == "row":
        patches: list[Patch] = [RowPatch.empty(out_f, in_f) for _ in range(3)]
    elif kind == "csr":
        patches = [CSRPatch.empty(out_f, in_f) for _ in range(3)]
    else:
        patches = [LowRankPatch.empty(out_f, in_f) for _ in range(3)]
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed)

    x = torch.randn((4, 3, in_f), dtype=torch.float32)
    patch_ids = torch.tensor([0, 1, 2, 0], dtype=torch.int32)

    with OverlayContext(patch_ids):
        out = layer(x)
    assert torch.equal(out, base_linear(x))


def test_missing_and_nested_overlay_context() -> None:
    torch.manual_seed(17)
    out_f, in_f = 16, 10
    base_linear = nn.Linear(in_f, out_f, bias=True)
    patches = _make_patches("row", 3, out_f, in_f, dtype=torch.float32, seed=21, include_empty=False)
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed)

    x = torch.randn((3, 4, in_f), dtype=torch.float32)
    expected_base = base_linear(x)

    # No active OverlayContext -> exact pass-through
    assert get_active_patch_ids() is None
    assert torch.equal(layer(x), expected_base)

    outer_ids = torch.tensor([0, 0, 0], dtype=torch.int32)
    inner_ids = torch.tensor([2, 1, 2], dtype=torch.int32)
    expected_outer = _naive_dense_overlay(x, base_linear, patches, outer_ids)
    expected_inner = _naive_dense_overlay(x, base_linear, patches, inner_ids)

    with OverlayContext(outer_ids):
        assert get_active_patch_ids() is outer_ids
        out_outer_before = layer(x)
        torch.testing.assert_close(out_outer_before, expected_outer, rtol=1e-4, atol=1e-5)

        with OverlayContext(inner_ids):
            assert get_active_patch_ids() is inner_ids
            out_inner = layer(x)
            torch.testing.assert_close(out_inner, expected_inner, rtol=1e-4, atol=1e-5)

        # Restored to outer after inner exit
        assert get_active_patch_ids() is outer_ids
        out_outer_after = layer(x)
        assert torch.equal(out_outer_before, out_outer_after)

        # Also restores outer even if inner raises an exception
        with pytest.raises(ValueError, match="boom"), OverlayContext(inner_ids):
            assert get_active_patch_ids() is inner_ids
            raise ValueError("boom")
        assert get_active_patch_ids() is outer_ids

    # Restored to None after outer exit
    assert get_active_patch_ids() is None
    assert torch.equal(layer(x), expected_base)


@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_sparse_overlay_linear_to_bfloat16_sync(kind: str) -> None:
    torch.manual_seed(31)
    out_f, in_f = 24, 16
    base_linear = nn.Linear(in_f, out_f, bias=True)
    patches = _make_patches(kind, 4, out_f, in_f, dtype=torch.float32, seed=33)
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed)

    # Convert the whole module to bfloat16 in-place
    layer.to(dtype=torch.bfloat16)

    assert layer.base_linear.weight.dtype == torch.bfloat16
    assert layer.base_linear.bias is not None and layer.base_linear.bias.dtype == torch.bfloat16
    assert layer.packed_batch.dtype == torch.bfloat16

    # Verify all index/offset buffers remained int32
    if isinstance(layer.packed_batch, PackedRowBatch):
        assert layer.packed_batch.patch_row_offsets.dtype == torch.int32
        assert layer.packed_batch.row_indices.dtype == torch.int32
        assert layer.packed_batch.values.dtype == torch.bfloat16
    elif isinstance(layer.packed_batch, PackedCSRBatch):
        assert layer.packed_batch.patch_active_row_offsets.dtype == torch.int32
        assert layer.packed_batch.active_rows.dtype == torch.int32
        assert layer.packed_batch.active_row_nnz_offsets.dtype == torch.int32
        assert layer.packed_batch.col_indices.dtype == torch.int32
        assert layer.packed_batch.values.dtype == torch.bfloat16
    elif isinstance(layer.packed_batch, PackedLowRankBatch):
        assert layer.packed_batch.patch_rank_offsets.dtype == torch.int32
        assert layer.packed_batch.u.dtype == torch.bfloat16
        assert layer.packed_batch.v.dtype == torch.bfloat16

    # state_dict() must only contain base_linear parameters, never packed patch buffers
    assert set(layer.state_dict().keys()) == {"base_linear.weight", "base_linear.bias"}

    x_bf16 = torch.randn((4, 3, in_f), dtype=torch.bfloat16)
    patch_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    with OverlayContext(patch_ids):
        out_bf16 = layer(x_bf16)

    assert out_bf16.dtype == torch.bfloat16
    # Compare against FP64 reference computed on the bfloat16 tensors
    ref_fp64 = apply_overlay_reference(
        x_bf16,
        layer.base_linear.weight,
        layer.packed_batch,
        patch_ids,
        bias=layer.base_linear.bias,
        fp64=True,
    )
    torch.testing.assert_close(out_bf16.to(torch.float32), ref_fp64.to(torch.float32), rtol=2e-2, atol=2e-2)


def test_triton_backend_raises_explicitly() -> None:
    base_linear = nn.Linear(8, 12, bias=False)
    packed = PackedRowBatch([RowPatch.empty(12, 8)])
    layer = SparseOverlayLinear(base_linear, packed, backend="triton")

    x = torch.randn((2, 8), dtype=torch.float32)
    # Without active OverlayContext, pass-through still works cleanly
    assert torch.equal(layer(x), base_linear(x))

    # With active OverlayContext, backend="triton" MUST raise loudly (never silently fall back)
    patch_ids = torch.tensor([0, 0], dtype=torch.int32)
    with OverlayContext(patch_ids), pytest.raises(RuntimeError, match="Triton"):
        layer(x)


@pytest.mark.parametrize(
    ("out_f", "in_f"),
    [
        (3584, 1024),  # Qwen3.5-0.8B gate_proj / up_proj
        (1024, 3584),  # Qwen3.5-0.8B down_proj
        (1024, 1024),  # Qwen3.5-0.8B q_proj / o_proj
    ],
)
@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_qwen3_5_0_8b_dimensions(out_f: int, in_f: int, kind: str) -> None:
    torch.manual_seed(2026)
    base_linear = nn.Linear(in_f, out_f, bias=False)
    patches = _make_patches(kind, 4, out_f, in_f, dtype=torch.float32, seed=out_f + in_f)
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed, backend="auto")

    x = torch.randn((4, 3, in_f), dtype=torch.float32)
    patch_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    with OverlayContext(patch_ids):
        out_fp32 = layer(x)

    # Compare FP32 against FP64 oracle (exact, fast without materializing 4 dense 3584x1024 clones)
    out_fp64 = apply_overlay_reference(
        x,
        base_linear.weight,
        packed,
        patch_ids,
        bias=None,
        fp64=True,
    )
    torch.testing.assert_close(out_fp32, out_fp64.to(torch.float32), rtol=1e-4, atol=1e-5)

    # Also verify exact dense equivalence for one representative non-empty sample
    sample_idx = 2
    dw_dense = patches[sample_idx].to_dense(dtype=torch.float64)
    w_eff = base_linear.weight.detach().to(torch.float64) + dw_dense
    expected_sample_fp64 = F.linear(x[sample_idx].to(torch.float64), w_eff)
    torch.testing.assert_close(out_fp64[sample_idx], expected_sample_fp64, rtol=1e-12, atol=1e-12)
