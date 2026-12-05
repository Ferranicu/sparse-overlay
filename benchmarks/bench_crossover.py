"""Roofline crossover benchmark comparing sparse-overlay Triton kernels against PyTorch baselines.

Benchmarks both decode (S=1) and prefill (S=128) on Qwen3.5-0.8B MLP shape (1024 -> 3584)
across candidate counts K and edited-parameter densities, measuring CUDA-event latency,
peak VRAM, and effective HBM bandwidth vs GPU theoretical peak.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from sparse_overlay.kernels import (
    apply_csr_overlay_triton,
    apply_low_rank_overlay_triton,
    apply_row_overlay_triton,
    is_triton_available,
)
from sparse_overlay.packing import PackedCSRBatch, PackedLowRankBatch, PackedRowBatch
from sparse_overlay.patch import MAX_LOW_RANK, CSRPatch, LowRankPatch, RowPatch

DEFAULT_D_IN = 1024
DEFAULT_D_OUT = 3584
FULL_K_VALUES = (1, 8, 16, 32, 64, 128)
FULL_DENSITIES_PCT = (0.001, 0.01, 0.1, 0.5, 1.0, 5.0)
SMOKE_K_VALUES = (1, 8, 32)
SMOKE_DENSITIES_PCT = (0.01, 0.5)
SEQ_LENS = (1, 128)


def lookup_gpu_peak_bw_gb_s(gpu_name: str) -> float | None:
    """Return theoretical HBM bandwidth (GB/s) for known NVIDIA datacenter/Colab GPUs."""
    upper = gpu_name.upper()
    if "A100" in upper:
        if "80GB" in upper or "80G" in upper:
            return 2039.0
        return 1555.0
    if "T4" in upper:
        return 320.0
    if "L4" in upper and "L40" not in upper:
        return 300.0
    return None


@dataclass
class MethodTiming:
    status: str  # "OK" or "OOM"
    latency_ms: float | None
    peak_mem_mb: float | None
    effective_bw_gb_s: float | None
    pct_peak_bw: float | None
    overlay_only_ms: float | None = None
    overlay_bw_gb_s: float | None = None
    overlay_pct_peak_bw: float | None = None


@dataclass
class CrossoverPoint:
    seq_len: int
    k: int
    density_pct: float
    d_in: int
    d_out: int
    dtype: str
    row_num_rows: int
    csr_nnz: int
    lowrank_rank: int
    base_only_ms: float
    methods: dict[str, MethodTiming]


def _cuda_time_ms(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
) -> tuple[float, float]:
    """Measure median CUDA-event latency (ms) and peak allocated VRAM (MB)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))

    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return float(statistics.median(times_ms)), float(peak_mb)


def _is_oom_error(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _calc_bw(
    min_bytes: float,
    latency_ms: float | None,
    peak_bw: float | None,
) -> tuple[float | None, float | None]:
    if latency_ms is None or latency_ms <= 0.0:
        return None, None
    bw = (min_bytes / 1e9) / (latency_ms / 1e3)
    pct = None if peak_bw is None else (100.0 * bw / peak_bw)
    return bw, pct


def _synthesize_patches(
    *,
    k: int,
    d_out: int,
    d_in: int,
    density_pct: float,
    dtype: torch.dtype,
    device: torch.device,
    seed: int = 2026,
) -> tuple[
    PackedRowBatch,
    PackedCSRBatch,
    PackedLowRankBatch,
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    int,
]:
    """Build matched Row, CSR, LowRank patches and baseline tensors for a density point."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    density = density_pct / 100.0
    total_params = d_out * d_in

    num_rows = max(1, min(d_out, round(density * d_out)))
    nnz = max(1, min(total_params, round(density * total_params)))
    rank = max(1, min(MAX_LOW_RANK, round(density * total_params / (d_out + d_in))))

    scale = (d_in**-0.5) * 0.25

    row_patches: list[RowPatch] = []
    csr_patches: list[CSRPatch] = []
    lr_patches: list[LowRankPatch] = []
    coo_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    u_stack = torch.empty((k, rank, d_out), dtype=dtype, device=device)
    v_stack = torch.empty((k, rank, d_in), dtype=dtype, device=device)

    for idx in range(k):
        # RowPatch
        r_idx = torch.randperm(d_out, generator=gen)[:num_rows].to(device=device, dtype=torch.int32)
        r_vals = (torch.randn((num_rows, d_in), generator=gen) * scale).to(
            device=device, dtype=dtype
        )
        row_patches.append(RowPatch(d_out, d_in, r_idx, r_vals))

        # CSRPatch (unique linear indices to guarantee exact target nnz)
        if nnz <= total_params // 4:
            # Fast unique sampling with rejection/unique trim
            raw_r = torch.randint(0, d_out, (nnz,), generator=gen, dtype=torch.int32).to(device)
            raw_c = torch.randint(0, d_in, (nnz,), generator=gen, dtype=torch.int32).to(device)
        else:
            perm = torch.randperm(total_params, generator=gen)[:nnz]
            raw_r = (perm // d_in).to(device=device, dtype=torch.int32)
            raw_c = (perm % d_in).to(device=device, dtype=torch.int32)
        raw_v = (torch.randn((nnz,), generator=gen) * scale).to(device=device, dtype=dtype)
        raw_v[raw_v == 0] = 0.05
        csr_patch = CSRPatch.from_coo(raw_r, raw_c, raw_v, (d_out, d_in))
        csr_patches.append(csr_patch)

        # Store coalesced COO indices for fair sequential mutate/revert baseline
        rp = csr_patch.row_ptr.to(torch.int64)
        counts = rp[1:] - rp[:-1]
        c_rows = torch.repeat_interleave(
            torch.arange(d_out, dtype=torch.int64, device=device), counts
        )
        c_cols = csr_patch.col_indices.to(torch.int64)
        coo_list.append((c_rows, c_cols, csr_patch.values))

        # LowRankPatch
        u = (torch.randn((rank, d_out), generator=gen) * (scale**0.5)).to(
            device=device, dtype=dtype
        )
        v = (torch.randn((rank, d_in), generator=gen) * (scale**0.5)).to(
            device=device, dtype=dtype
        )
        lr_patches.append(LowRankPatch(d_out, d_in, u, v))
        u_stack[idx] = u
        v_stack[idx] = v

    return (
        PackedRowBatch(row_patches),
        PackedCSRBatch(csr_patches),
        PackedLowRankBatch(lr_patches),
        coo_list,
        u_stack,
        v_stack,
        num_rows,
        nnz,
        rank,
    )


def _run_point(
    *,
    seq_len: int,
    k: int,
    density_pct: float,
    d_in: int,
    d_out: int,
    dtype: torch.dtype,
    device: torch.device,
    peak_bw: float | None,
    warmup: int,
    iters: int,
    use_autotune: bool,
) -> CrossoverPoint:
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    weight = (torch.randn((d_out, d_in), device=device) * (d_in**-0.5)).to(dtype)
    x = (torch.randn((k, seq_len, d_in), device=device) * 0.5).to(dtype)
    patch_ids = torch.arange(k, dtype=torch.int32, device=device)
    patch_ids_i64 = patch_ids.to(torch.int64)

    (
        packed_row,
        packed_csr,
        packed_lr,
        coo_list,
        u_stack,
        v_stack,
        num_rows,
        nnz,
        rank,
    ) = _synthesize_patches(
        k=k,
        d_out=d_out,
        d_in=d_in,
        density_pct=density_pct,
        dtype=dtype,
        device=device,
        seed=int(seq_len * 10000 + k * 100 + density_pct * 1000),
    )

    # Minimum HBM traffic estimates (bytes) for roofline calculation:
    # Base GEMM reads W once + X (K*S*D_in) + writes Y (K*S*D_out)
    base_bytes = (d_out * d_in + k * seq_len * (d_in + d_out)) * elem_bytes

    # Row overlay reads X + row_indices + row values + reads/writes touched Y rows
    row_overlay_bytes = (
        k * seq_len * d_in * elem_bytes
        + packed_row.total_edited_rows * (4 + d_in * elem_bytes)
        + 2 * packed_row.total_edited_rows * seq_len * elem_bytes
    )
    # CSR overlay reads X + col_indices/values + reads/writes touched Y active rows
    csr_overlay_bytes = (
        k * seq_len * d_in * elem_bytes
        + packed_csr.total_nnz * (4 + elem_bytes)
        + packed_csr.total_active_rows * 8
        + 2 * packed_csr.total_active_rows * seq_len * elem_bytes
    )
    # LowRank overlay reads X + v + u + alpha(fp32 R/W) + reads/writes Y
    lr_overlay_bytes = (
        k * seq_len * d_in * elem_bytes
        + packed_lr.total_rank * (d_in + d_out) * elem_bytes
        + 2 * k * seq_len * packed_lr.max_rank * 4
        + 2 * k * seq_len * d_out * elem_bytes
    )

    methods: dict[str, MethodTiming] = {}
    bias: torch.Tensor | None = None

    # 0. Base-only projection F.linear(x, W, bias)
    def _base_only() -> torch.Tensor:
        return F.linear(x, weight, bias)

    with torch.no_grad():
        base_only_ms, base_peak_mb = _cuda_time_ms(_base_only, warmup=warmup, iters=iters)
    base_bw, base_pct = _calc_bw(base_bytes, base_only_ms, peak_bw)
    methods["base_only"] = MethodTiming("OK", base_only_ms, base_peak_mb, base_bw, base_pct)

    # 1. Sequential PyTorch weight mutate/revert
    def _run_seq_mutate_bench() -> tuple[float, float]:
        w_work = weight.clone()

        def _seq_mutate() -> torch.Tensor:
            outs: list[torch.Tensor] = []
            for idx in range(k):
                r_idx, c_idx, vals = coo_list[idx]
                w_work[r_idx, c_idx] += vals
                outs.append(F.linear(x[idx], w_work))
                w_work[r_idx, c_idx] -= vals
            return torch.stack(outs, dim=0)

        with torch.no_grad():
            return _cuda_time_ms(_seq_mutate, warmup=warmup, iters=iters)

    seq_bytes = k * (d_out * d_in * elem_bytes + seq_len * (d_in + d_out) * elem_bytes)
    lat_ms, peak_mb = _run_seq_mutate_bench()
    bw, pct = _calc_bw(seq_bytes, lat_ms, peak_bw)
    methods["seq_mutate"] = MethodTiming("OK", lat_ms, peak_mb, bw, pct)

    # 2. Batched dense torch.bmm baseline (OOM-safe)
    dense_bytes = (
        k * d_out * d_in * elem_bytes * 2  # materialize + read W_eff
        + k * seq_len * (d_in + d_out) * elem_bytes
    )
    try:

        def _batched_dense_bmm() -> torch.Tensor:
            w_eff = weight.unsqueeze(0).expand(k, d_out, d_in).clone()
            for idx in range(k):
                r_idx, c_idx, vals = coo_list[idx]
                w_eff[idx, r_idx, c_idx] += vals
            return torch.bmm(x, w_eff.transpose(1, 2))

        with torch.no_grad():
            lat_ms, peak_mb = _cuda_time_ms(_batched_dense_bmm, warmup=warmup, iters=iters)
        bw, pct = _calc_bw(dense_bytes, lat_ms, peak_bw)
        methods["batched_dense_bmm"] = MethodTiming("OK", lat_ms, peak_mb, bw, pct)
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if not _is_oom_error(exc):
            raise
        gc.collect()
        torch.cuda.empty_cache()
        methods["batched_dense_bmm"] = MethodTiming("OOM", None, None, None, None)

    # 3. Factored PyTorch index_select + torch.bmm baseline for LowRank
    def _pytorch_lowrank_bmm() -> torch.Tensor:
        base = F.linear(x, weight)
        v_sel = torch.index_select(v_stack, 0, patch_ids_i64)
        u_sel = torch.index_select(u_stack, 0, patch_ids_i64)
        alpha = torch.bmm(x, v_sel.transpose(1, 2))
        return base + torch.bmm(alpha, u_sel)

    with torch.no_grad():
        lat_ms, peak_mb = _cuda_time_ms(_pytorch_lowrank_bmm, warmup=warmup, iters=iters)
    bw, pct = _calc_bw(base_bytes + lr_overlay_bytes, lat_ms, peak_bw)
    methods["pytorch_lowrank_bmm"] = MethodTiming("OK", lat_ms, peak_mb, bw, pct)

    # 4. Triton Row (end-to-end + overlay-only)
    y_scratch = torch.zeros((k, seq_len, d_out), dtype=dtype, device=device)

    def _triton_row_e2e() -> torch.Tensor:
        base = F.linear(x, weight)
        return apply_row_overlay_triton(x, base, packed_row, patch_ids, use_autotune=use_autotune)

    def _triton_row_only() -> torch.Tensor:
        return apply_row_overlay_triton(
            x, y_scratch, packed_row, patch_ids, use_autotune=use_autotune
        )

    with torch.no_grad():
        lat_ms, peak_mb = _cuda_time_ms(_triton_row_e2e, warmup=warmup, iters=iters)
        ov_ms, _ = _cuda_time_ms(_triton_row_only, warmup=warmup, iters=iters)
    bw, pct = _calc_bw(base_bytes + row_overlay_bytes, lat_ms, peak_bw)
    ov_bw, ov_pct = _calc_bw(row_overlay_bytes, ov_ms, peak_bw)
    methods["triton_row"] = MethodTiming("OK", lat_ms, peak_mb, bw, pct, ov_ms, ov_bw, ov_pct)

    # 5. Triton CSR (end-to-end + overlay-only)
    def _triton_csr_e2e() -> torch.Tensor:
        base = F.linear(x, weight)
        return apply_csr_overlay_triton(x, base, packed_csr, patch_ids, use_autotune=use_autotune)

    def _triton_csr_only() -> torch.Tensor:
        return apply_csr_overlay_triton(
            x, y_scratch, packed_csr, patch_ids, use_autotune=use_autotune
        )

    with torch.no_grad():
        lat_ms, peak_mb = _cuda_time_ms(_triton_csr_e2e, warmup=warmup, iters=iters)
        ov_ms, _ = _cuda_time_ms(_triton_csr_only, warmup=warmup, iters=iters)
    bw, pct = _calc_bw(base_bytes + csr_overlay_bytes, lat_ms, peak_bw)
    ov_bw, ov_pct = _calc_bw(csr_overlay_bytes, ov_ms, peak_bw)
    methods["triton_csr"] = MethodTiming("OK", lat_ms, peak_mb, bw, pct, ov_ms, ov_bw, ov_pct)

    # 6. Triton LowRank (end-to-end + overlay-only)
    def _triton_lr_e2e() -> torch.Tensor:
        base = F.linear(x, weight)
        return apply_low_rank_overlay_triton(
            x, base, packed_lr, patch_ids, use_autotune=use_autotune
        )

    def _triton_lr_only() -> torch.Tensor:
        return apply_low_rank_overlay_triton(
            x, y_scratch, packed_lr, patch_ids, use_autotune=use_autotune
        )

    with torch.no_grad():
        lat_ms, peak_mb = _cuda_time_ms(_triton_lr_e2e, warmup=warmup, iters=iters)
        ov_ms, _ = _cuda_time_ms(_triton_lr_only, warmup=warmup, iters=iters)
    bw, pct = _calc_bw(base_bytes + lr_overlay_bytes, lat_ms, peak_bw)
    ov_bw, ov_pct = _calc_bw(lr_overlay_bytes, ov_ms, peak_bw)
    methods["triton_lowrank"] = MethodTiming("OK", lat_ms, peak_mb, bw, pct, ov_ms, ov_bw, ov_pct)

    return CrossoverPoint(
        seq_len=seq_len,
        k=k,
        density_pct=density_pct,
        d_in=d_in,
        d_out=d_out,
        dtype=str(dtype).removeprefix("torch."),
        row_num_rows=num_rows,
        csr_nnz=nnz,
        lowrank_rank=rank,
        base_only_ms=base_only_ms,
        methods=methods,
    )


def _fmt_ms(m: MethodTiming) -> str:
    if m.status != "OK" or m.latency_ms is None:
        return m.status
    return f"{m.latency_ms:.3f}"


def _fmt_ov_ms(m: MethodTiming) -> str:
    if m.status != "OK" or m.overlay_only_ms is None:
        return "-"
    return f"{m.overlay_only_ms:.3f}"


def _fmt_bw(m: MethodTiming) -> str:
    if m.status != "OK" or m.overlay_bw_gb_s is None:
        if m.effective_bw_gb_s is None:
            return "-"
        return f"{m.effective_bw_gb_s:.1f}"
    pct_str = f" ({m.overlay_pct_peak_bw:.1f}%)" if m.overlay_pct_peak_bw is not None else ""
    return f"{m.overlay_bw_gb_s:.1f}{pct_str}"


def format_crossover_markdown(
    points: list[CrossoverPoint],
    gpu_name: str,
    peak_bw: float | None,
) -> str:
    lines: list[str] = [
        f"# Roofline Crossover Benchmark ({gpu_name})",
        "",
        f"- Theoretical HBM Peak: `{peak_bw:.1f} GB/s`"
        if peak_bw is not None
        else "- Theoretical HBM Peak: `unknown`",
        "",
    ]

    for seq_len in sorted({p.seq_len for p in points}):
        mode = "Decode" if seq_len == 1 else "Prefill"
        lines.append(f"## {mode} (`S={seq_len}`)")
        lines.append("")
        lines.append(
            "| K | Density (%) | Base (ms) | Seq Mutate (ms) | Dense BMM (ms) "
            "| PyTorch LR BMM (ms) | Triton Row (ms) | Row Ov (ms) "
            "| Triton CSR (ms) | CSR Ov (ms) | Triton LR (ms) | LR Ov (ms) "
            "| Row Ov BW (GB/s) | CSR Ov BW (GB/s) | LR Ov BW (GB/s) |"
        )
        lines.append(
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for p in [pt for pt in points if pt.seq_len == seq_len]:
            m = p.methods
            lines.append(
                f"| {p.k} | {p.density_pct:g} "
                f"| {p.base_only_ms:.3f} "
                f"| {_fmt_ms(m['seq_mutate'])} "
                f"| {_fmt_ms(m['batched_dense_bmm'])} "
                f"| {_fmt_ms(m['pytorch_lowrank_bmm'])} "
                f"| {_fmt_ms(m['triton_row'])} "
                f"| {_fmt_ov_ms(m['triton_row'])} "
                f"| {_fmt_ms(m['triton_csr'])} "
                f"| {_fmt_ov_ms(m['triton_csr'])} "
                f"| {_fmt_ms(m['triton_lowrank'])} "
                f"| {_fmt_ov_ms(m['triton_lowrank'])} "
                f"| {_fmt_bw(m['triton_row'])} "
                f"| {_fmt_bw(m['triton_csr'])} "
                f"| {_fmt_bw(m['triton_lowrank'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_benchmark(
    *,
    smoke: bool = False,
    dtype_str: str = "bf16",
    d_in: int = DEFAULT_D_IN,
    d_out: int = DEFAULT_D_OUT,
    output_dir: Path = Path("benchmarks/results"),
    use_autotune: bool = True,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("bench_crossover.py requires a CUDA GPU.")
    if not is_triton_available():
        raise RuntimeError("bench_crossover.py requires Triton.")

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; expected one of {list(dtype_map)}")
    dtype = dtype_map[dtype_str]
    device = torch.device("cuda")

    gpu_name = torch.cuda.get_device_name(device)
    cc_major, cc_minor = torch.cuda.get_device_capability(device)
    peak_bw = lookup_gpu_peak_bw_gb_s(gpu_name)

    k_values = SMOKE_K_VALUES if smoke else FULL_K_VALUES
    densities = SMOKE_DENSITIES_PCT if smoke else FULL_DENSITIES_PCT
    warmup = 5 if smoke else 15
    iters = 15 if smoke else 40

    points: list[CrossoverPoint] = []
    for seq_len in SEQ_LENS:
        for density_pct in densities:
            for k in k_values:
                pt = _run_point(
                    seq_len=seq_len,
                    k=k,
                    density_pct=density_pct,
                    d_in=d_in,
                    d_out=d_out,
                    dtype=dtype,
                    device=device,
                    peak_bw=peak_bw,
                    warmup=warmup,
                    iters=iters,
                    use_autotune=use_autotune,
                )
                points.append(pt)
                print(
                    f"[S={seq_len:3d} K={k:3d} d={density_pct:6g}%] "
                    f"base={pt.base_only_ms:.3f}ms "
                    f"seq={_fmt_ms(pt.methods['seq_mutate'])}ms "
                    f"dense={_fmt_ms(pt.methods['batched_dense_bmm'])}ms "
                    f"pt_lr={_fmt_ms(pt.methods['pytorch_lowrank_bmm'])}ms "
                    f"row={_fmt_ms(pt.methods['triton_row'])}"
                    f"(ov={_fmt_ov_ms(pt.methods['triton_row'])})ms "
                    f"csr={_fmt_ms(pt.methods['triton_csr'])}"
                    f"(ov={_fmt_ov_ms(pt.methods['triton_csr'])})ms "
                    f"lr={_fmt_ms(pt.methods['triton_lowrank'])}"
                    f"(ov={_fmt_ov_ms(pt.methods['triton_lowrank'])})ms",
                    flush=True,
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "gpu_name": gpu_name,
        "compute_capability": f"sm_{cc_major}{cc_minor}",
        "peak_bw_gb_s": peak_bw,
        "d_in": d_in,
        "d_out": d_out,
        "dtype": dtype_str,
        "smoke": smoke,
        "points": [asdict(pt) for pt in points],
    }

    json_path = output_dir / "crossover.json"
    md_path = output_dir / "crossover.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = format_crossover_markdown(points, gpu_name, peak_bw)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Sparse-overlay roofline crossover benchmark.")
    parser.add_argument("--smoke", action="store_true", help="Run a small fast subset.")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--d-in", type=int, default=DEFAULT_D_IN)
    parser.add_argument("--d-out", type=int, default=DEFAULT_D_OUT)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--no-autotune", action="store_true", help="Disable Triton autotuning.")
    args = parser.parse_args()

    run_benchmark(
        smoke=args.smoke,
        dtype_str=args.dtype,
        d_in=args.d_in,
        d_out=args.d_out,
        output_dir=args.output_dir,
        use_autotune=not args.no_autotune,
    )


if __name__ == "__main__":
    main()
