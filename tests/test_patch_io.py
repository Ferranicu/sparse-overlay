"""Tests for patch schemas, state-dict diffing, and .spatch binary codec."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sparse_overlay.patch import (
    SPATCH_MAGIC,
    CSRPatch,
    LowRankPatch,
    ModelPatch,
    RowPatch,
    diff_state_dicts,
    load_spatch,
    save_spatch,
)

PAYLOAD_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _assert_patches_equal(a: RowPatch | CSRPatch | LowRankPatch, b: RowPatch | CSRPatch | LowRankPatch) -> None:
    assert type(a) is type(b)
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    if isinstance(a, RowPatch) and isinstance(b, RowPatch):
        assert a.row_indices.dtype == torch.int32
        assert b.row_indices.dtype == torch.int32
        assert torch.equal(a.row_indices, b.row_indices)
        assert torch.equal(a.values, b.values)
    elif isinstance(a, CSRPatch) and isinstance(b, CSRPatch):
        assert a.row_ptr.dtype == torch.int32
        assert a.col_indices.dtype == torch.int32
        assert b.row_ptr.dtype == torch.int32
        assert b.col_indices.dtype == torch.int32
        assert torch.equal(a.row_ptr, b.row_ptr)
        assert torch.equal(a.col_indices, b.col_indices)
        assert torch.equal(a.values, b.values)
    elif isinstance(a, LowRankPatch) and isinstance(b, LowRankPatch):
        assert torch.equal(a.u, b.u)
        assert torch.equal(a.v, b.v)
    else:
        raise TypeError(f"Unsupported patch types: {type(a)}, {type(b)}")


@pytest.mark.parametrize("dtype", PAYLOAD_DTYPES)
def test_spatch_roundtrip_all_patch_types(tmp_path: Path, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    row_patch = RowPatch(
        out_features=16,
        in_features=12,
        row_indices=torch.tensor([1, 5, 14], dtype=torch.int32),
        values=torch.randn((3, 12), dtype=dtype),
    )
    csr_patch = CSRPatch.from_coo(
        rows=torch.tensor([0, 3, 3, 9], dtype=torch.int32),
        cols=torch.tensor([2, 1, 7, 4], dtype=torch.int32),
        vals=torch.tensor([1.25, -0.5, 2.0, 0.75], dtype=dtype),
        shape=(10, 8),
    )
    low_rank_patch = LowRankPatch(
        out_features=14,
        in_features=9,
        u=torch.randn((3, 14), dtype=dtype),
        v=torch.randn((3, 9), dtype=dtype),
    )

    model_patch = ModelPatch(
        {
            "layers.0.mlp.gate_proj.weight": row_patch,
            "layers.1.self_attn.q_proj.weight": csr_patch,
            "layers.2.mlp.down_proj.weight": low_rank_patch,
        }
    )

    out_file = tmp_path / f"roundtrip_{dtype}.spatch"
    save_spatch(model_patch, out_file)

    raw = out_file.read_bytes()
    assert raw[:8] == SPATCH_MAGIC

    loaded = load_spatch(out_file)
    assert isinstance(loaded, ModelPatch)
    assert isinstance(loaded, dict)
    assert list(loaded.keys()) == list(model_patch.keys())
    for name, orig in model_patch.items():
        _assert_patches_equal(orig, loaded[name])


@pytest.mark.parametrize("dtype", PAYLOAD_DTYPES)
def test_spatch_roundtrip_empty_identity_patches(tmp_path: Path, dtype: torch.dtype) -> None:
    model_patch = ModelPatch(
        {
            "empty.row": RowPatch.empty(8, 16, dtype=dtype),
            "empty.csr": CSRPatch.empty(8, 16, dtype=dtype),
            "empty.lr": LowRankPatch.empty(8, 16, dtype=dtype),
        }
    )
    assert model_patch["empty.row"].is_empty
    assert model_patch["empty.csr"].is_empty
    assert model_patch["empty.lr"].is_empty

    out_file = tmp_path / f"empty_{dtype}.spatch"
    save_spatch(model_patch, out_file)
    loaded = load_spatch(out_file)
    assert list(loaded.keys()) == list(model_patch.keys())
    for name, orig in model_patch.items():
        _assert_patches_equal(orig, loaded[name])
        assert loaded[name].is_empty


@pytest.mark.parametrize("dtype", PAYLOAD_DTYPES)
def test_spatch_slice_does_not_leak_parent_storage(tmp_path: Path, dtype: torch.dtype) -> None:
    big_vals = torch.randn((32, 64), dtype=dtype)
    sliced_vals = big_vals[2:8:2, 4:20:2]  # non-contiguous view of shape (3, 8)
    assert not sliced_vals.is_contiguous()

    big_idx = torch.arange(32, dtype=torch.int32)
    sliced_idx = big_idx[1:7:2]  # non-contiguous view of shape (3,)
    assert not sliced_idx.is_contiguous()

    patch = RowPatch(out_features=16, in_features=8, row_indices=sliced_idx, values=sliced_vals)
    out_file = tmp_path / f"slice_{dtype}.spatch"
    save_spatch({"sliced": patch}, out_file)

    # File size must only reflect the 3x8 slice, not the 32x64 parent buffer.
    assert out_file.stat().st_size < 256

    loaded = load_spatch(out_file)
    _assert_patches_equal(patch, loaded["sliced"])


def test_spatch_corrupted_checksum_and_header_rejected(tmp_path: Path) -> None:
    patch = ModelPatch(
        {
            "layer.weight": RowPatch(
                out_features=6,
                in_features=4,
                row_indices=torch.tensor([0, 3], dtype=torch.int32),
                values=torch.ones((2, 4), dtype=torch.float32),
            )
        }
    )
    out_file = tmp_path / "valid.spatch"
    save_spatch(patch, out_file)
    valid_bytes = bytearray(out_file.read_bytes())

    # Flip a payload byte -> CRC32 mismatch
    corrupted_payload = bytearray(valid_bytes)
    corrupted_payload[-1] ^= 0xFF
    bad_payload_file = tmp_path / "bad_payload.spatch"
    bad_payload_file.write_bytes(bytes(corrupted_payload))
    with pytest.raises(ValueError, match="CRC32"):
        load_spatch(bad_payload_file)

    # Corrupt magic header
    corrupted_magic = bytearray(valid_bytes)
    corrupted_magic[0] = ord("X")
    bad_magic_file = tmp_path / "bad_magic.spatch"
    bad_magic_file.write_bytes(bytes(corrupted_magic))
    with pytest.raises(ValueError, match="magic"):
        load_spatch(bad_magic_file)

    # Truncated file
    trunc_file = tmp_path / "truncated.spatch"
    trunc_file.write_bytes(bytes(valid_bytes[:10]))
    with pytest.raises(ValueError, match="too short"):
        load_spatch(trunc_file)


def test_row_patch_validation() -> None:
    # Duplicate row indices must be rejected (prevents GPU write races)
    with pytest.raises(ValueError, match="unique"):
        RowPatch(
            out_features=8,
            in_features=4,
            row_indices=torch.tensor([2, 5, 2], dtype=torch.int32),
            values=torch.ones((3, 4), dtype=torch.float32),
        )

    # Out-of-bounds negative index
    with pytest.raises(ValueError, match="bounds"):
        RowPatch(
            out_features=8,
            in_features=4,
            row_indices=torch.tensor([-1, 0], dtype=torch.int32),
            values=torch.ones((2, 4), dtype=torch.float32),
        )

    # Out-of-bounds >= out_features
    with pytest.raises(ValueError, match="bounds"):
        RowPatch(
            out_features=8,
            in_features=4,
            row_indices=torch.tensor([0, 8], dtype=torch.int32),
            values=torch.ones((2, 4), dtype=torch.float32),
        )

    # Wrong index dtype (int64 instead of int32)
    with pytest.raises(ValueError, match="int32"):
        RowPatch(
            out_features=8,
            in_features=4,
            row_indices=torch.tensor([0, 1], dtype=torch.int64),
            values=torch.ones((2, 4), dtype=torch.float32),
        )

    # Unsupported payload dtype (float64)
    with pytest.raises(ValueError, match="dtype"):
        RowPatch(
            out_features=8,
            in_features=4,
            row_indices=torch.tensor([0], dtype=torch.int32),
            values=torch.ones((1, 4), dtype=torch.float64),
        )


def test_low_rank_patch_validation() -> None:
    # Valid rank == 0, rank == 1, rank == 8
    empty_lr = LowRankPatch.empty(6, 5, dtype=torch.bfloat16)
    assert empty_lr.rank == 0
    assert torch.equal(empty_lr.to_dense(), torch.zeros((6, 5), dtype=torch.bfloat16))

    r1 = LowRankPatch(
        out_features=6,
        in_features=5,
        u=torch.randn((1, 6), dtype=torch.float32),
        v=torch.randn((1, 5), dtype=torch.float32),
    )
    assert r1.rank == 1
    assert torch.allclose(r1.to_dense(), torch.outer(r1.u[0], r1.v[0]))

    r8 = LowRankPatch(
        out_features=6,
        in_features=5,
        u=torch.randn((8, 6), dtype=torch.float32),
        v=torch.randn((8, 5), dtype=torch.float32),
    )
    assert r8.rank == 8

    # Rank > 8 rejected
    with pytest.raises(ValueError, match="rank"):
        LowRankPatch(
            out_features=6,
            in_features=5,
            u=torch.randn((9, 6), dtype=torch.float32),
            v=torch.randn((9, 5), dtype=torch.float32),
        )

    # Mismatched u/v dtypes rejected
    with pytest.raises(ValueError, match="dtype"):
        LowRankPatch(
            out_features=6,
            in_features=5,
            u=torch.randn((2, 6), dtype=torch.float32),
            v=torch.randn((2, 5), dtype=torch.float16),
        )


@pytest.mark.parametrize("dtype", PAYLOAD_DTYPES)
def test_csr_from_coo_coalescing_sorting_and_zero_dropping(dtype: torch.dtype) -> None:
    # Unsorted entries, duplicate coordinates, and exact cancellation to zero
    rows = torch.tensor([3, 1, 3, 0, 1, 2], dtype=torch.int32)
    cols = torch.tensor([2, 4, 2, 1, 4, 0], dtype=torch.int32)
    vals = torch.tensor([1.5, 2.0, -0.5, 0.0, -2.0, 3.25], dtype=dtype)

    csr = CSRPatch.from_coo(rows, cols, vals, shape=(5, 6))

    # Expected non-zero entries after sorting & coalescing:
    # (0, 1): 0.0 -> dropped
    # (1, 4): 2.0 + (-2.0) = 0.0 -> dropped
    # (2, 0): 3.25
    # (3, 2): 1.5 + (-0.5) = 1.0
    assert csr.nnz == 2
    assert csr.row_ptr.dtype == torch.int32
    assert csr.col_indices.dtype == torch.int32
    assert csr.values.dtype == dtype
    assert csr.row_ptr.tolist() == [0, 0, 0, 1, 2, 2]
    assert csr.col_indices.tolist() == [0, 2]
    assert torch.equal(csr.values, torch.tensor([3.25, 1.0], dtype=dtype))

    # All entries cancel -> empty CSRPatch
    empty_csr = CSRPatch.from_coo(
        rows=torch.tensor([1, 1], dtype=torch.int32),
        cols=torch.tensor([2, 2], dtype=torch.int32),
        vals=torch.tensor([1.25, -1.25], dtype=dtype),
        shape=(4, 4),
    )
    assert empty_csr.is_empty
    assert empty_csr.row_ptr.tolist() == [0, 0, 0, 0, 0]


def test_csr_from_coo_bounds_validation() -> None:
    with pytest.raises(ValueError, match="row indices out of bounds"):
        CSRPatch.from_coo(
            rows=torch.tensor([4], dtype=torch.int32),
            cols=torch.tensor([0], dtype=torch.int32),
            vals=torch.tensor([1.0], dtype=torch.float32),
            shape=(4, 4),
        )

    with pytest.raises(ValueError, match="col indices out of bounds"):
        CSRPatch.from_coo(
            rows=torch.tensor([0], dtype=torch.int32),
            cols=torch.tensor([-1], dtype=torch.int32),
            vals=torch.tensor([1.0], dtype=torch.float32),
            shape=(4, 4),
        )


def test_diff_state_dicts_csr_and_row_skips_1d_and_unchanged() -> None:
    torch.manual_seed(7)
    base_sd = {
        "norm.weight": torch.ones((8,), dtype=torch.float32),
        "layer0.bias": torch.zeros((8,), dtype=torch.float32),
        "layer0.weight": torch.randn((8, 6), dtype=torch.float32),
        "layer1.weight": torch.randn((4, 6), dtype=torch.float32),
        "extra_base_only.weight": torch.randn((4, 4), dtype=torch.float32),
    }
    edited_sd = {k: v.clone() for k, v in base_sd.items() if k != "extra_base_only.weight"}
    edited_sd["extra_edited_only.weight"] = torch.randn((4, 4), dtype=torch.float32)

    # Modify 1D norm and bias (must be skipped!)
    edited_sd["norm.weight"] += 0.5
    edited_sd["layer0.bias"] += 1.0

    # Keep layer1.weight unchanged (must be skipped!)
    # Edit layer0.weight: row 1 has a small noise 1e-4 and a large edit 0.5; row 5 has only 5e-5
    edited_sd["layer0.weight"][1, 0] += 1e-4
    edited_sd["layer0.weight"][1, 3] += 0.5
    edited_sd["layer0.weight"][5, 2] += 5e-5

    # Mode = "csr" with threshold = 1e-3 -> only (1, 3) survives
    csr_diff = diff_state_dicts(base_sd, edited_sd, mode="csr", threshold=1e-3)
    assert list(csr_diff.keys()) == ["layer0.weight"]
    layer0_csr = csr_diff["layer0.weight"]
    assert isinstance(layer0_csr, CSRPatch)
    assert layer0_csr.nnz == 1
    assert layer0_csr.col_indices.tolist() == [3]
    assert layer0_csr.row_ptr[1].item() == 0 and layer0_csr.row_ptr[2].item() == 1
    expected_delta = edited_sd["layer0.weight"] - base_sd["layer0.weight"]
    assert torch.equal(layer0_csr.values, expected_delta[1, 3:4])

    # Mode = "row" with threshold = 1e-3 -> row 1 survives WITH its exact full row delta
    row_diff = diff_state_dicts(base_sd, edited_sd, mode="row", threshold=1e-3)
    assert list(row_diff.keys()) == ["layer0.weight"]
    layer0_row = row_diff["layer0.weight"]
    assert isinstance(layer0_row, RowPatch)
    assert layer0_row.row_indices.tolist() == [1]
    assert torch.equal(layer0_row.values[0], expected_delta[1])

    # Mode = "csr" with threshold = 0.0 -> all 3 edited coordinates survive
    csr_diff_all = diff_state_dicts(base_sd, edited_sd, mode="csr", threshold=0.0)
    assert list(csr_diff_all.keys()) == ["layer0.weight"]
    p_all = csr_diff_all["layer0.weight"]
    assert isinstance(p_all, CSRPatch)
    assert p_all.nnz == 3
    assert torch.equal(p_all.to_dense(), expected_delta)
