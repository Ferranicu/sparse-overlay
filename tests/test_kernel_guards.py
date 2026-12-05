"""CPU guard tests and static AST invariants for Triton sparse overlay kernels."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest
import torch
from torch import nn

from sparse_overlay.kernels import (
    apply_csr_overlay_triton,
    apply_low_rank_overlay_triton,
    apply_overlay_triton,
    apply_row_overlay_triton,
    is_triton_available,
)
from sparse_overlay.linear import OverlayContext, SparseOverlayLinear
from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedPatchBatch,
    PackedRowBatch,
)
from sparse_overlay.patch import CSRPatch, LowRankPatch, RowPatch
from sparse_overlay.reference import apply_overlay_reference

TRITON_KERNEL_DIR = (
    Path(__file__).resolve().parent.parent / "src" / "sparse_overlay" / "kernels" / "triton"
)


def _make_cpu_packed_batch(kind: str, out_f: int = 16, in_f: int = 12) -> PackedPatchBatch:
    if kind == "row":
        p0 = RowPatch.empty(out_f, in_f)
        p1 = RowPatch(
            out_f,
            in_f,
            torch.tensor([1, 5], dtype=torch.int32),
            torch.ones((2, in_f), dtype=torch.float32) * 0.25,
        )
        return PackedRowBatch([p0, p1])
    if kind == "csr":
        p0 = CSRPatch.empty(out_f, in_f)
        p1 = CSRPatch.from_coo(
            torch.tensor([0, 3, 3], dtype=torch.int32),
            torch.tensor([2, 1, 7], dtype=torch.int32),
            torch.tensor([0.5, -0.25, 0.75], dtype=torch.float32),
            (out_f, in_f),
        )
        return PackedCSRBatch([p0, p1])
    if kind == "low_rank":
        p0 = LowRankPatch.empty(out_f, in_f)
        p1 = LowRankPatch(
            out_f,
            in_f,
            torch.ones((2, out_f), dtype=torch.float32) * 0.1,
            torch.ones((2, in_f), dtype=torch.float32) * 0.2,
        )
        return PackedLowRankBatch([p0, p1])
    raise ValueError(f"Unknown kind: {kind!r}")


def test_triton_modules_import_cleanly_on_cpu() -> None:
    for mod_name in (
        "sparse_overlay.kernels",
        "sparse_overlay.kernels.triton",
        "sparse_overlay.kernels.triton.row",
        "sparse_overlay.kernels.triton.csr",
        "sparse_overlay.kernels.triton.lowrank",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None
    assert isinstance(is_triton_available(), bool)


@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_triton_backend_raises_runtime_error_on_cpu(kind: str) -> None:
    out_f, in_f = 16, 12
    base_linear = nn.Linear(in_f, out_f, bias=True)
    packed = _make_cpu_packed_batch(kind, out_f=out_f, in_f=in_f)
    layer = SparseOverlayLinear(base_linear, packed, backend="triton")

    x = torch.randn((2, 3, in_f), dtype=torch.float32)
    y = torch.zeros((2, 3, out_f), dtype=torch.float32)
    patch_ids = torch.tensor([0, 1], dtype=torch.int32)

    with OverlayContext(patch_ids), pytest.raises(RuntimeError, match="Triton"):
        layer(x)

    with pytest.raises(RuntimeError, match="Triton"):
        apply_overlay_triton(x, y, packed, patch_ids)

    if isinstance(packed, PackedRowBatch):
        with pytest.raises(RuntimeError, match="Triton"):
            apply_row_overlay_triton(x, y, packed, patch_ids)
    elif isinstance(packed, PackedCSRBatch):
        with pytest.raises(RuntimeError, match="Triton"):
            apply_csr_overlay_triton(x, y, packed, patch_ids)
    elif isinstance(packed, PackedLowRankBatch):
        with pytest.raises(RuntimeError, match="Triton"):
            apply_low_rank_overlay_triton(x, y, packed, patch_ids)


@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_auto_backend_routes_to_reference_on_cpu(kind: str) -> None:
    torch.manual_seed(7)
    out_f, in_f = 16, 12
    base_linear = nn.Linear(in_f, out_f, bias=True)
    packed = _make_cpu_packed_batch(kind, out_f=out_f, in_f=in_f)
    layer = SparseOverlayLinear(base_linear, packed, backend="auto")

    x = torch.randn((2, 4, in_f), dtype=torch.float32)
    patch_ids = torch.tensor([0, 1], dtype=torch.int32)

    with OverlayContext(patch_ids):
        out = layer(x)

    expected = apply_overlay_reference(
        x, base_linear.weight, packed, patch_ids, bias=base_linear.bias, fp64=False
    )
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_zero_atomic_add_and_zero_host_syncs_in_triton_kernels() -> None:
    py_files = sorted(TRITON_KERNEL_DIR.glob("*.py"))
    assert len(py_files) >= 4  # __init__.py, row.py, csr.py, lowrank.py

    forbidden_attrs = {"atomic_add", "item", "tolist"}
    violations: list[str] = []

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in forbidden_attrs:
                    violations.append(f"{path.name}:{node.lineno}: forbidden call .{func.attr}()")
                elif isinstance(func, ast.Name) and func.id in forbidden_attrs:
                    violations.append(f"{path.name}:{node.lineno}: forbidden call {func.id}()")

    assert violations == [], "Forbidden calls found in Triton kernels:\n" + "\n".join(violations)
