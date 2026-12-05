"""CUDA / Triton parity, mutation-safety, and CUDA Graph tests (NVIDIA L4 sm_89 / A100 sm_80)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from sparse_overlay.kernels import apply_overlay_triton, is_triton_available
from sparse_overlay.linear import OverlayContext, SparseOverlayLinear
from sparse_overlay.packing import (
    PackedCSRBatch,
    PackedLowRankBatch,
    PackedPatchBatch,
    PackedRowBatch,
    pack_patches,
)
from sparse_overlay.patch import CSRPatch, LowRankPatch, Patch, RowPatch
from sparse_overlay.reference import apply_overlay_reference

pytestmark = pytest.mark.gpu


def _require_cuda_triton() -> torch.device:
    if not torch.cuda.is_available():
        pytest.fail("GPU test invoked, but torch.cuda.is_available() is False.")
    if not is_triton_available():
        pytest.fail("GPU test invoked, but Triton is not available.")
    return torch.device("cuda")


def _tolerances_for_dtype(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return (1e-4, 1e-4)
    if dtype == torch.float16:
        return (1e-2, 1e-2)
    if dtype == torch.bfloat16:
        return (2e-2, 2e-2)
    raise ValueError(f"Unsupported dtype: {dtype}")


def _make_cuda_patches(
    kind: str,
    num_patches: int,
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int = 0,
    include_empty: bool = True,
) -> list[Patch]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    patches: list[Patch] = []
    scale = (in_features**-0.5) * 0.5

    for k in range(num_patches):
        if include_empty and k == 0:
            if kind == "row":
                patches.append(
                    RowPatch.empty(out_features, in_features, dtype=dtype, device=device)
                )
            elif kind == "csr":
                patches.append(
                    CSRPatch.empty(out_features, in_features, dtype=dtype, device=device)
                )
            elif kind == "low_rank":
                patches.append(
                    LowRankPatch.empty(out_features, in_features, dtype=dtype, device=device)
                )
            else:
                raise ValueError(f"Unknown kind: {kind!r}")
            continue

        if kind == "row":
            r = min(out_features, (k % 5) + 1)
            idx = torch.randperm(out_features, generator=gen)[:r].to(
                device=device, dtype=torch.int32
            )
            vals = (torch.randn((r, in_features), generator=gen) * scale).to(
                device=device, dtype=dtype
            )
            patches.append(RowPatch(out_features, in_features, idx, vals))
        elif kind == "csr":
            nnz_raw = min(out_features * in_features, 12 + (k % 20))
            rows = torch.randint(0, out_features, (nnz_raw,), generator=gen, dtype=torch.int32).to(
                device
            )
            cols = torch.randint(0, in_features, (nnz_raw,), generator=gen, dtype=torch.int32).to(
                device
            )
            vals = (torch.randn((nnz_raw,), generator=gen) * scale).to(device=device, dtype=dtype)
            vals[vals == 0] = 0.25
            patches.append(CSRPatch.from_coo(rows, cols, vals, (out_features, in_features)))
        elif kind == "low_rank":
            rank = (k % 8) + 1
            u = (torch.randn((rank, out_features), generator=gen) * (scale**0.5)).to(
                device=device, dtype=dtype
            )
            v = (torch.randn((rank, in_features), generator=gen) * (scale**0.5)).to(
                device=device, dtype=dtype
            )
            patches.append(LowRankPatch(out_features, in_features, u, v))
        else:
            raise ValueError(f"Unknown kind: {kind!r}")

    return patches


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seq_len", [1, 128])
@pytest.mark.parametrize("use_autotune", [False, True])
def test_triton_parity_vs_fp64_reference(
    kind: str,
    dtype: torch.dtype,
    seq_len: int,
    use_autotune: bool,
) -> None:
    device = _require_cuda_triton()
    torch.manual_seed(1234)
    out_f, in_f = 256, 128
    num_patches = 8
    batch_size = 8

    base_linear = nn.Linear(in_f, out_f, bias=True, device=device, dtype=dtype)
    orig_ptr = base_linear.weight.data_ptr()
    orig_weight = base_linear.weight.detach().clone()

    patches = _make_cuda_patches(
        kind,
        num_patches,
        out_f,
        in_f,
        dtype=dtype,
        device=device,
        seed=42,
        include_empty=True,
    )
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed, backend="triton", use_autotune=use_autotune)

    x = (torch.randn((batch_size, seq_len, in_f), device=device, dtype=torch.float32) * 0.5).to(
        dtype
    )
    patch_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=device, dtype=torch.int32)

    with torch.no_grad(), OverlayContext(patch_ids):
        out = layer(x)

    ref_fp64 = apply_overlay_reference(
        x,
        base_linear.weight,
        packed,
        patch_ids,
        bias=base_linear.bias,
        fp64=True,
    )

    rtol, atol = _tolerances_for_dtype(dtype)
    assert out.dtype == dtype
    assert out.shape == (batch_size, seq_len, out_f)
    torch.testing.assert_close(
        out.to(torch.float32),
        ref_fp64.to(torch.float32),
        rtol=rtol,
        atol=atol,
    )

    # Verify zero base-weight mutation or reallocation
    assert base_linear.weight.data_ptr() == orig_ptr
    assert torch.equal(base_linear.weight.detach(), orig_weight)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
@pytest.mark.parametrize(
    ("out_f", "in_f"),
    [
        (3584, 1024),  # Qwen3.5-0.8B gate_proj / up_proj
        (1024, 3584),  # Qwen3.5-0.8B down_proj
        (1024, 1024),  # Qwen3.5-0.8B q_proj / o_proj
    ],
)
@pytest.mark.parametrize("seq_len", [1, 128])
def test_triton_qwen35_shapes_bf16(
    kind: str,
    out_f: int,
    in_f: int,
    seq_len: int,
) -> None:
    device = _require_cuda_triton()
    torch.manual_seed(2026)
    dtype = torch.bfloat16
    batch_size = 6

    base_linear = nn.Linear(in_f, out_f, bias=False, device=device, dtype=dtype)
    patches = _make_cuda_patches(
        kind,
        batch_size,
        out_f,
        in_f,
        dtype=dtype,
        device=device,
        seed=out_f + in_f,
        include_empty=True,
    )
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed, backend="triton", use_autotune=False)

    x = (torch.randn((batch_size, seq_len, in_f), device=device, dtype=torch.float32) * 0.25).to(
        dtype
    )
    patch_ids = torch.arange(batch_size, device=device, dtype=torch.int32)

    with torch.no_grad(), OverlayContext(patch_ids):
        out = layer(x)

    ref_fp64 = apply_overlay_reference(
        x,
        base_linear.weight,
        packed,
        patch_ids,
        bias=None,
        fp64=True,
    )
    rtol, atol = _tolerances_for_dtype(dtype)
    torch.testing.assert_close(
        out.to(torch.float32),
        ref_fp64.to(torch.float32),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_triton_non_contiguous_2d_and_3d_inputs(kind: str) -> None:
    device = _require_cuda_triton()
    torch.manual_seed(99)
    dtype = torch.float32
    out_f, in_f = 96, 64

    base_linear = nn.Linear(in_f, out_f, bias=True, device=device, dtype=dtype)
    patches = _make_cuda_patches(kind, 4, out_f, in_f, dtype=dtype, device=device, seed=11)
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed, backend="triton")

    patch_ids = torch.tensor([0, 1, 2, 3, 1], device=device, dtype=torch.int32)

    # Non-contiguous 3D input (B, S, D_in) via transpose
    x_3d = torch.randn((5, in_f, 19), device=device, dtype=dtype).transpose(1, 2)
    assert not x_3d.is_contiguous()
    with torch.no_grad(), OverlayContext(patch_ids):
        out_3d = layer(x_3d)
    ref_3d = apply_overlay_reference(
        x_3d, base_linear.weight, packed, patch_ids, bias=base_linear.bias, fp64=True
    )
    torch.testing.assert_close(out_3d, ref_3d.to(dtype), rtol=1e-4, atol=1e-4)

    # Non-contiguous 2D input (B, D_in) via slicing
    x_2d = torch.randn((10, in_f * 2), device=device, dtype=dtype)[::2, ::2]
    assert not x_2d.is_contiguous()
    with torch.no_grad(), OverlayContext(patch_ids):
        out_2d = layer(x_2d)
    ref_2d = apply_overlay_reference(
        x_2d, base_linear.weight, packed, patch_ids, bias=base_linear.bias, fp64=True
    )
    torch.testing.assert_close(out_2d, ref_2d.to(dtype), rtol=1e-4, atol=1e-4)

    # Non-contiguous y passed directly to apply_overlay_triton
    y_3d_buf = torch.zeros((5, out_f, 19), device=device, dtype=dtype).transpose(1, 2)
    assert not y_3d_buf.is_contiguous()
    y_3d_out = apply_overlay_triton(x_3d, y_3d_buf, packed, patch_ids)
    expected_delta = ref_3d.to(dtype) - base_linear(x_3d)
    torch.testing.assert_close(y_3d_out, expected_delta, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
def test_triton_all_empty_patch_batch_early_return(kind: str) -> None:
    device = _require_cuda_triton()
    torch.manual_seed(5)
    dtype = torch.bfloat16
    out_f, in_f = 64, 48

    base_linear = nn.Linear(in_f, out_f, bias=True, device=device, dtype=dtype)
    packed: PackedPatchBatch
    if kind == "row":
        packed = PackedRowBatch(
            [RowPatch.empty(out_f, in_f, dtype=dtype, device=device) for _ in range(4)]
        )
    elif kind == "csr":
        packed = PackedCSRBatch(
            [CSRPatch.empty(out_f, in_f, dtype=dtype, device=device) for _ in range(4)]
        )
    else:
        packed = PackedLowRankBatch(
            [LowRankPatch.empty(out_f, in_f, dtype=dtype, device=device) for _ in range(4)]
        )

    layer = SparseOverlayLinear(base_linear, packed, backend="triton")
    x = torch.randn((4, 16, in_f), device=device, dtype=dtype)
    patch_ids = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)

    with torch.no_grad(), OverlayContext(patch_ids):
        out = layer(x)
    assert torch.equal(out, base_linear(x))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["row", "csr", "low_rank"])
@pytest.mark.parametrize("use_autotune", [False, True])
def test_triton_cuda_graph_capture_and_replay(kind: str, use_autotune: bool) -> None:
    device = _require_cuda_triton()
    torch.manual_seed(314)
    dtype = torch.bfloat16
    out_f, in_f = 256, 128
    batch_size = 8
    seq_len = 32

    base_linear = nn.Linear(in_f, out_f, bias=False, device=device, dtype=dtype)
    patches = _make_cuda_patches(
        kind,
        batch_size,
        out_f,
        in_f,
        dtype=dtype,
        device=device,
        seed=314,
        include_empty=True,
    )
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed, backend="triton", use_autotune=use_autotune)

    static_x = (torch.randn((batch_size, seq_len, in_f), device=device) * 0.5).to(dtype)
    static_patch_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
    static_out = torch.empty((batch_size, seq_len, out_f), device=device, dtype=dtype)

    # Warmup outside CUDA Graph capture (also completes autotune caching if enabled)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad(), OverlayContext(static_patch_ids):
        for _ in range(3):
            static_out.copy_(layer(static_x))
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Capture CUDA Graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad(), OverlayContext(static_patch_ids):
        static_out.copy_(layer(static_x))
    torch.cuda.synchronize()

    # Mutate inputs in-place and replay graph
    new_x = (torch.randn((batch_size, seq_len, in_f), device=device) * 0.5).to(dtype)
    new_patch_ids = torch.tensor([7, 0, 5, 2, 1, 6, 3, 4], device=device, dtype=torch.int32)
    static_x.copy_(new_x)
    static_patch_ids.copy_(new_patch_ids)

    graph.replay()
    torch.cuda.synchronize()

    expected = apply_overlay_reference(
        new_x,
        base_linear.weight,
        packed,
        new_patch_ids,
        bias=None,
        fp64=True,
    )
    rtol, atol = _tolerances_for_dtype(dtype)
    torch.testing.assert_close(
        static_out.to(torch.float32),
        expected.to(torch.float32),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("seq_len", [128, 137])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_autotune", [False, True])
def test_csr_prefill_coalesced_parity(
    seq_len: int,
    dtype: torch.dtype,
    use_autotune: bool,
) -> None:
    """Verify coalesced S-major CSR prefill path on power-of-two (128) and tail-masked (137) S."""
    device = _require_cuda_triton()
    torch.manual_seed(2026 + seq_len)
    out_f, in_f = 384, 256
    batch_size = 8

    base_linear = nn.Linear(in_f, out_f, bias=True, device=device, dtype=dtype)
    orig_ptr = base_linear.weight.data_ptr()
    orig_weight = base_linear.weight.detach().clone()

    # Include empty patch 0 and patches with multi-tile row nnz (> 32 nonzeros on active rows)
    gen = torch.Generator(device="cpu").manual_seed(777 + seq_len)
    scale = (in_f**-0.5) * 0.5
    patches: list[CSRPatch] = [CSRPatch.empty(out_f, in_f, dtype=dtype, device=device)]
    for k in range(1, batch_size):
        # Concentrate entries on a subset of rows so some rows exceed BLOCK_NNZ
        num_hot_rows = 4 + (k % 5)
        hot_rows = torch.randperm(out_f, generator=gen)[:num_hot_rows]
        nnz_raw = 48 * num_hot_rows
        rows = hot_rows[torch.randint(0, num_hot_rows, (nnz_raw,), generator=gen)].to(
            device=device, dtype=torch.int32
        )
        cols = torch.randint(0, in_f, (nnz_raw,), generator=gen, dtype=torch.int32).to(device)
        vals = (torch.randn((nnz_raw,), generator=gen) * scale).to(device=device, dtype=dtype)
        vals[vals == 0] = 0.25
        patches.append(CSRPatch.from_coo(rows, cols, vals, (out_f, in_f)))

    packed = PackedCSRBatch(patches)
    assert packed.max_row_nnz > 32
    layer = SparseOverlayLinear(base_linear, packed, backend="triton", use_autotune=use_autotune)

    x = (torch.randn((batch_size, seq_len, in_f), device=device, dtype=torch.float32) * 0.4).to(
        dtype
    )
    patch_ids = torch.tensor([0, 3, 1, 7, 2, 5, 4, 6], device=device, dtype=torch.int32)

    with torch.no_grad(), OverlayContext(patch_ids):
        out = layer(x)

    ref_fp64 = apply_overlay_reference(
        x,
        base_linear.weight,
        packed,
        patch_ids,
        bias=base_linear.bias,
        fp64=True,
    )
    rtol, atol = _tolerances_for_dtype(dtype)
    assert out.dtype == dtype
    assert out.shape == (batch_size, seq_len, out_f)
    torch.testing.assert_close(
        out.to(torch.float32),
        ref_fp64.to(torch.float32),
        rtol=rtol,
        atol=atol,
    )
    assert base_linear.weight.data_ptr() == orig_ptr
    assert torch.equal(base_linear.weight.detach(), orig_weight)


@pytest.mark.gpu
@pytest.mark.parametrize("use_autotune", [False, True])
def test_csr_prefill_cuda_graph_capture_and_replay_s128(use_autotune: bool) -> None:
    """Verify CUDA Graph capture and replay specifically exercises the S=128 CSR x_t path."""
    device = _require_cuda_triton()
    torch.manual_seed(1280)
    dtype = torch.bfloat16
    out_f, in_f = 512, 256
    batch_size = 8
    seq_len = 128

    base_linear = nn.Linear(in_f, out_f, bias=False, device=device, dtype=dtype)
    patches = _make_cuda_patches(
        "csr",
        batch_size,
        out_f,
        in_f,
        dtype=dtype,
        device=device,
        seed=1280,
        include_empty=True,
    )
    packed = pack_patches(patches)
    layer = SparseOverlayLinear(base_linear, packed, backend="triton", use_autotune=use_autotune)

    static_x = (torch.randn((batch_size, seq_len, in_f), device=device) * 0.5).to(dtype)
    static_patch_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
    static_out = torch.empty((batch_size, seq_len, out_f), device=device, dtype=dtype)

    # Warmup outside capture so Triton compilation/autotuning completes before graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad(), OverlayContext(static_patch_ids):
        for _ in range(3):
            static_out.copy_(layer(static_x))
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad(), OverlayContext(static_patch_ids):
        static_out.copy_(layer(static_x))
    torch.cuda.synchronize()

    new_x = (torch.randn((batch_size, seq_len, in_f), device=device) * 0.5).to(dtype)
    new_patch_ids = torch.tensor([6, 0, 4, 2, 7, 1, 5, 3], device=device, dtype=torch.int32)
    static_x.copy_(new_x)
    static_patch_ids.copy_(new_patch_ids)

    graph.replay()
    torch.cuda.synchronize()

    expected = apply_overlay_reference(
        new_x,
        base_linear.weight,
        packed,
        new_patch_ids,
        bias=None,
        fp64=True,
    )
    rtol, atol = _tolerances_for_dtype(dtype)
    torch.testing.assert_close(
        static_out.to(torch.float32),
        expected.to(torch.float32),
        rtol=rtol,
        atol=atol,
    )
