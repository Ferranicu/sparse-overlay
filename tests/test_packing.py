"""Tests for contiguous GPU-ready PackedRowBatch, PackedCSRBatch, and PackedLowRankBatch."""

from __future__ import annotations

import pytest
import torch

from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedRowBatch,
    pack_patches,
)
from sparse_overlay.patch import CSRPatch, LowRankPatch, RowPatch


def _make_heterogeneous_row_patches(
    k: int, out_features: int, in_features: int, dtype: torch.dtype, seed: int = 0
) -> list[RowPatch]:
    gen = torch.Generator().manual_seed(seed)
    patches: list[RowPatch] = []
    for i in range(k):
        if i % 4 == 0:
            patches.append(RowPatch.empty(out_features, in_features, dtype=dtype))
        else:
            num_rows = int(torch.randint(1, min(6, out_features) + 1, (1,), generator=gen).item())
            perm = torch.randperm(out_features, generator=gen)[:num_rows].to(torch.int32)
            vals = torch.randn((num_rows, in_features), generator=gen, dtype=torch.float32).to(dtype)
            patches.append(RowPatch(out_features, in_features, perm, vals))
    return patches


def _make_heterogeneous_csr_patches(
    k: int, out_features: int, in_features: int, dtype: torch.dtype, seed: int = 0
) -> list[CSRPatch]:
    gen = torch.Generator().manual_seed(seed)
    patches: list[CSRPatch] = []
    for i in range(k):
        if i % 4 == 0:
            patches.append(CSRPatch.empty(out_features, in_features, dtype=dtype))
        else:
            nnz_raw = int(torch.randint(1, 20, (1,), generator=gen).item())
            rows = torch.randint(0, out_features, (nnz_raw,), generator=gen, dtype=torch.int32)
            cols = torch.randint(0, in_features, (nnz_raw,), generator=gen, dtype=torch.int32)
            vals = torch.randn((nnz_raw,), generator=gen, dtype=torch.float32).to(dtype)
            vals[vals == 0] = 1.0
            patches.append(CSRPatch.from_coo(rows, cols, vals, (out_features, in_features)))
    return patches


def _make_heterogeneous_low_rank_patches(
    k: int, out_features: int, in_features: int, dtype: torch.dtype, seed: int = 0
) -> list[LowRankPatch]:
    gen = torch.Generator().manual_seed(seed)
    patches: list[LowRankPatch] = []
    for i in range(k):
        if i % 4 == 0:
            patches.append(LowRankPatch.empty(out_features, in_features, dtype=dtype))
        else:
            rank = (i % 8) + 1
            u = torch.randn((rank, out_features), generator=gen, dtype=torch.float32).to(dtype)
            v = torch.randn((rank, in_features), generator=gen, dtype=torch.float32).to(dtype)
            patches.append(LowRankPatch(out_features, in_features, u, v))
    return patches


def test_validation_empty_list_shape_and_dtype_mismatch() -> None:
    # K == 0 rejected
    with pytest.raises(ValueError, match="empty"):
        PackedRowBatch([])
    with pytest.raises(ValueError, match="empty"):
        PackedCSRBatch([])
    with pytest.raises(ValueError, match="empty"):
        PackedLowRankBatch([])
    with pytest.raises(ValueError, match="empty"):
        pack_patches([])

    # Mismatched shape rejected
    with pytest.raises(ValueError, match="shape mismatch"):
        PackedRowBatch([RowPatch.empty(8, 4), RowPatch.empty(8, 5)])
    with pytest.raises(ValueError, match="shape mismatch"):
        PackedCSRBatch([CSRPatch.empty(8, 4), CSRPatch.empty(9, 4)])
    with pytest.raises(ValueError, match="shape mismatch"):
        PackedLowRankBatch([LowRankPatch.empty(8, 4), LowRankPatch.empty(4, 8)])

    # Mismatched dtype rejected
    with pytest.raises(ValueError, match="dtype mismatch"):
        PackedRowBatch([RowPatch.empty(8, 4, dtype=torch.float32), RowPatch.empty(8, 4, dtype=torch.float16)])
    with pytest.raises(ValueError, match="dtype mismatch"):
        PackedCSRBatch([CSRPatch.empty(8, 4, dtype=torch.float32), CSRPatch.empty(8, 4, dtype=torch.bfloat16)])
    with pytest.raises(ValueError, match="dtype mismatch"):
        PackedLowRankBatch([LowRankPatch.empty(8, 4, dtype=torch.float16), LowRankPatch.empty(8, 4, dtype=torch.bfloat16)])

    # Mixed concrete patch types rejected
    with pytest.raises(TypeError, match="Mixed patch types"):
        pack_patches([RowPatch.empty(8, 4), CSRPatch.empty(8, 4)])


def test_all_empty_patch_batches() -> None:
    k = 5
    row_batch = PackedRowBatch([RowPatch.empty(16, 8, dtype=torch.float32) for _ in range(k)])
    assert row_batch.num_patches == k
    assert row_batch.max_edited_rows == 0
    assert row_batch.total_edited_rows == 0
    assert row_batch.patch_row_offsets.tolist() == [0] * (k + 1)
    assert row_batch.row_indices.shape == (0,)
    assert row_batch.values.shape == (0, 8)
    assert row_batch.state_dict() == {}

    csr_batch = PackedCSRBatch([CSRPatch.empty(16, 8, dtype=torch.float16) for _ in range(k)])
    assert csr_batch.num_patches == k
    assert csr_batch.max_active_rows == 0
    assert csr_batch.total_active_rows == 0
    assert csr_batch.total_nnz == 0
    assert csr_batch.patch_active_row_offsets.tolist() == [0] * (k + 1)
    assert csr_batch.active_rows.shape == (0,)
    assert csr_batch.active_row_nnz_offsets.tolist() == [0]
    assert csr_batch.col_indices.shape == (0,)
    assert csr_batch.values.shape == (0,)
    assert csr_batch.state_dict() == {}

    lr_batch = PackedLowRankBatch([LowRankPatch.empty(16, 8, dtype=torch.bfloat16) for _ in range(k)])
    assert lr_batch.num_patches == k
    assert lr_batch.max_rank == 0
    assert lr_batch.total_rank == 0
    assert lr_batch.patch_rank_offsets.tolist() == [0] * (k + 1)
    assert lr_batch.u.shape == (0, 16)
    assert lr_batch.v.shape == (0, 8)
    assert lr_batch.state_dict() == {}


def test_to_bfloat16_preserves_int32_and_empty_state_dict() -> None:
    row_batch = PackedRowBatch(_make_heterogeneous_row_patches(4, 12, 8, torch.float32, seed=1))
    csr_batch = PackedCSRBatch(_make_heterogeneous_csr_patches(4, 12, 8, torch.float32, seed=2))
    lr_batch = PackedLowRankBatch(_make_heterogeneous_low_rank_patches(4, 12, 8, torch.float32, seed=3))

    row_batch.to(dtype=torch.bfloat16)
    assert row_batch.dtype == torch.bfloat16
    assert row_batch.values.dtype == torch.bfloat16
    assert row_batch.patch_row_offsets.dtype == torch.int32
    assert row_batch.row_indices.dtype == torch.int32
    assert row_batch.state_dict() == {}

    csr_batch.to(dtype=torch.bfloat16)
    assert csr_batch.dtype == torch.bfloat16
    assert csr_batch.values.dtype == torch.bfloat16
    assert csr_batch.patch_active_row_offsets.dtype == torch.int32
    assert csr_batch.active_rows.dtype == torch.int32
    assert csr_batch.active_row_nnz_offsets.dtype == torch.int32
    assert csr_batch.col_indices.dtype == torch.int32
    assert csr_batch.state_dict() == {}

    lr_batch.to(dtype=torch.bfloat16)
    assert lr_batch.dtype == torch.bfloat16
    assert lr_batch.u.dtype == torch.bfloat16
    assert lr_batch.v.dtype == torch.bfloat16
    assert lr_batch.patch_rank_offsets.dtype == torch.int32
    assert lr_batch.state_dict() == {}


@pytest.mark.parametrize("k", [1, 2, 7, 32, 128])
def test_heterogeneous_packing_invariants_k_1_to_128(k: int) -> None:
    out_f, in_f = 24, 16

    # Row batch
    row_patches = _make_heterogeneous_row_patches(k, out_f, in_f, torch.float32, seed=100 + k)
    row_packed = pack_patches(row_patches)
    assert isinstance(row_packed, PackedRowBatch)
    assert row_packed.num_patches == k
    assert row_packed.max_edited_rows == max(p.num_rows for p in row_patches)
    assert row_packed.patch_row_offsets.is_contiguous()
    assert row_packed.row_indices.is_contiguous()
    assert row_packed.values.is_contiguous()
    assert row_packed.patch_row_offsets[0].item() == 0
    assert row_packed.patch_row_offsets[-1].item() == row_packed.row_indices.shape[0]
    for i, patch in enumerate(row_patches):
        start = int(row_packed.patch_row_offsets[i].item())
        end = int(row_packed.patch_row_offsets[i + 1].item())
        assert end - start == patch.num_rows
        assert torch.equal(row_packed.row_indices[start:end], patch.row_indices)
        assert torch.equal(row_packed.values[start:end], patch.values)

    # CSR batch
    csr_patches = _make_heterogeneous_csr_patches(k, out_f, in_f, torch.float32, seed=200 + k)
    csr_packed = pack_patches(csr_patches)
    assert isinstance(csr_packed, PackedCSRBatch)
    assert csr_packed.num_patches == k
    assert csr_packed.patch_active_row_offsets.is_contiguous()
    assert csr_packed.active_rows.is_contiguous()
    assert csr_packed.active_row_nnz_offsets.is_contiguous()
    assert csr_packed.col_indices.is_contiguous()
    assert csr_packed.values.is_contiguous()
    assert csr_packed.patch_active_row_offsets[0].item() == 0
    assert csr_packed.patch_active_row_offsets[-1].item() == csr_packed.active_rows.shape[0]
    assert csr_packed.active_row_nnz_offsets[0].item() == 0
    assert csr_packed.active_row_nnz_offsets[-1].item() == csr_packed.col_indices.shape[0]

    expected_max_active = 0
    for i, patch in enumerate(csr_patches):
        a_start = int(csr_packed.patch_active_row_offsets[i].item())
        a_end = int(csr_packed.patch_active_row_offsets[i + 1].item())
        num_active = a_end - a_start
        expected_max_active = max(expected_max_active, num_active)

        # Reconstruct dense matrix from active rows and compare against patch.to_dense()
        reconstructed = torch.zeros((out_f, in_f), dtype=torch.float32)
        prev_row = -1
        for a in range(a_start, a_end):
            row = int(csr_packed.active_rows[a].item())
            assert row > prev_row  # Strictly increasing -> zero atomics
            prev_row = row
            nz_start = int(csr_packed.active_row_nnz_offsets[a].item())
            nz_end = int(csr_packed.active_row_nnz_offsets[a + 1].item())
            assert nz_end > nz_start  # Strictly non-empty rows stored
            cols = csr_packed.col_indices[nz_start:nz_end].to(torch.int64)
            vals = csr_packed.values[nz_start:nz_end]
            reconstructed[row, cols] += vals
        assert torch.equal(reconstructed, patch.to_dense())
    assert csr_packed.max_active_rows == expected_max_active

    # LowRank batch
    lr_patches = _make_heterogeneous_low_rank_patches(k, out_f, in_f, torch.float32, seed=300 + k)
    lr_packed = pack_patches(lr_patches)
    assert isinstance(lr_packed, PackedLowRankBatch)
    assert lr_packed.num_patches == k
    assert lr_packed.max_rank == max(p.rank for p in lr_patches)
    assert lr_packed.patch_rank_offsets.is_contiguous()
    assert lr_packed.u.is_contiguous()
    assert lr_packed.v.is_contiguous()
    assert lr_packed.patch_rank_offsets[0].item() == 0
    assert lr_packed.patch_rank_offsets[-1].item() == lr_packed.u.shape[0]
    for i, patch in enumerate(lr_patches):
        r_start = int(lr_packed.patch_rank_offsets[i].item())
        r_end = int(lr_packed.patch_rank_offsets[i + 1].item())
        assert r_end - r_start == patch.rank
        assert torch.equal(lr_packed.u[r_start:r_end], patch.u)
        assert torch.equal(lr_packed.v[r_start:r_end], patch.v)
