"""Generate dark-mode README figures from crossover and Qwen3.5 benchmark JSONs.

Optional matplotlib plotting utility: cleanly exits with status 0 if ``matplotlib``
is not installed in the current environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# GitHub-dark palette
_BG_COLOR = "#0d1117"
_PANEL_COLOR = "#161b22"
_GRID_COLOR = "#30363d"
_TEXT_COLOR = "#e6edf3"
_MUTED_COLOR = "#8b949e"

_COLORS = {
    "base_only": "#8b949e",
    "seq_mutate": "#f85149",
    "batched_dense_bmm": "#d29922",
    "pytorch_lowrank_bmm": "#a371f7",
    "triton_row": "#58a6ff",
    "triton_csr": "#3fb950",
    "triton_lowrank": "#f778ba",
    "row_nofork": "#79c0ff",
    "row_fork": "#58a6ff",
    "csr_nofork": "#56d364",
    "csr_fork": "#3fb950",
}


def _configure_dark_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": _BG_COLOR,
            "axes.facecolor": _PANEL_COLOR,
            "axes.edgecolor": _GRID_COLOR,
            "axes.labelcolor": _TEXT_COLOR,
            "axes.titlecolor": _TEXT_COLOR,
            "xtick.color": _MUTED_COLOR,
            "ytick.color": _MUTED_COLOR,
            "text.color": _TEXT_COLOR,
            "grid.color": _GRID_COLOR,
            "grid.linestyle": "--",
            "grid.alpha": 0.55,
            "legend.facecolor": _PANEL_COLOR,
            "legend.edgecolor": _GRID_COLOR,
            "legend.labelcolor": _TEXT_COLOR,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "savefig.facecolor": _BG_COLOR,
            "savefig.edgecolor": _BG_COLOR,
        }
    )


def _style_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_GRID_COLOR)
    ax.spines["bottom"].set_color(_GRID_COLOR)
    ax.grid(True, which="major", color=_GRID_COLOR, linestyle="--", alpha=0.55)
    ax.set_axisbelow(True)


def _select_nearest_density(densities: list[float], target: float = 0.1) -> float:
    return min(densities, key=lambda d: abs(d - target))


def plot_crossover(
    crossover_json: Path,
    output_path: Path,
    *,
    dpi: int = 200,
) -> bool:
    """Plot decode/prefill latency vs K and overlay-only scaling vs density."""
    if not crossover_json.exists():
        print(f"Skipping crossover plot: {crossover_json} not found.")
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_dark_style(plt)

    payload: dict[str, Any] = json.loads(crossover_json.read_text(encoding="utf-8"))
    points: list[dict[str, Any]] = payload.get("points", [])
    if not points:
        print(f"Skipping crossover plot: no points in {crossover_json}.")
        return False

    gpu_name = payload.get("gpu_name", "CUDA GPU")
    d_in = payload.get("d_in", "?")
    d_out = payload.get("d_out", "?")
    dtype = payload.get("dtype", "bf16")
    peak_bw = payload.get("peak_bw_gb_s")

    seq_lens = sorted({int(p["seq_len"]) for p in points})
    decode_s = 1 if 1 in seq_lens else seq_lens[0]
    prefill_s = max(seq_lens)

    all_densities = sorted({float(p["density_pct"]) for p in points})
    all_ks = sorted({int(p["k"]) for p in points})
    rep_density = _select_nearest_density(all_densities, target=0.1)
    max_k = max(all_ks)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)

    # Top row: Total latency vs K at representative density (Decode left, Prefill right)
    top_specs = [
        (axes[0, 0], decode_s, f"Decode (S={decode_s}) — Total Latency vs K @ {rep_density:g}%"),
        (
            axes[0, 1],
            prefill_s,
            f"Prefill (S={prefill_s}) — Total Latency vs K @ {rep_density:g}%",
        ),
    ]
    total_series = [
        ("seq_mutate", "Seq Mutate/Revert", "--", "x", 1.8),
        ("batched_dense_bmm", "Batched Dense BMM", ":", "D", 1.8),
        ("pytorch_lowrank_bmm", "PyTorch LowRank BMM", "-.", "^", 1.7),
        ("triton_row", "Triton Row", "-", "o", 2.3),
        ("triton_csr", "Triton CSR", "-", "s", 2.3),
        ("triton_lowrank", "Triton LowRank", "-", "v", 2.3),
    ]

    for ax, s_val, title in top_specs:
        _style_axis(ax)
        subset = sorted(
            [
                p
                for p in points
                if int(p["seq_len"]) == s_val and float(p["density_pct"]) == rep_density
            ],
            key=lambda p: int(p["k"]),
        )
        # Base GEMM reference curve
        base_ks = [int(p["k"]) for p in subset if p.get("base_only_ms") is not None]
        base_ms = [float(p["base_only_ms"]) for p in subset if p.get("base_only_ms") is not None]
        if base_ks:
            ax.plot(
                base_ks,
                base_ms,
                label="Base GEMM Only",
                color=_COLORS["base_only"],
                linestyle=":",
                linewidth=1.8,
                marker=".",
                markersize=5,
            )

        for key, label, ls, marker, lw in total_series:
            xs: list[int] = []
            ys: list[float] = []
            for p in subset:
                m = p.get("methods", {}).get(key)
                if m and m.get("status") == "OK" and m.get("latency_ms") is not None:
                    xs.append(int(p["k"]))
                    ys.append(float(m["latency_ms"]))
            if xs:
                ax.plot(
                    xs,
                    ys,
                    label=label,
                    color=_COLORS[key],
                    linestyle=ls,
                    linewidth=lw,
                    marker=marker,
                    markersize=6,
                )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Candidate Count (K)")
        ax.set_ylabel("Median Latency (ms)")
        ax.set_yscale("log")
        ax.set_xticks(all_ks)
        ax.legend(loc="upper left", fontsize=8.5, ncol=2)

    # Bottom row: Overlay-only latency vs Density (%) at max K
    bot_specs = [
        (axes[1, 0], decode_s, f"Decode (S={decode_s}) — Overlay-Only Scaling vs Density (K={max_k})"),
        (
            axes[1, 1],
            prefill_s,
            f"Prefill (S={prefill_s}) — Overlay-Only Scaling vs Density (K={max_k})",
        ),
    ]
    overlay_series = [
        ("triton_row", "Triton Row (overlay only)", "o"),
        ("triton_csr", "Triton CSR (overlay only)", "s"),
        ("triton_lowrank", "Triton LowRank (overlay only)", "v"),
    ]

    for ax, s_val, title in bot_specs:
        _style_axis(ax)
        subset = sorted(
            [p for p in points if int(p["seq_len"]) == s_val and int(p["k"]) == max_k],
            key=lambda p: float(p["density_pct"]),
        )
        base_vals = [float(p["base_only_ms"]) for p in subset if p.get("base_only_ms") is not None]
        if base_vals:
            ref_base = sum(base_vals) / len(base_vals)
            ax.axhline(
                ref_base,
                color=_COLORS["base_only"],
                linestyle=":",
                linewidth=1.8,
                label=f"Base GEMM ({ref_base:.3f} ms)",
            )

        for key, label, marker in overlay_series:
            xs_d: list[float] = []
            ys_ms: list[float] = []
            for p in subset:
                m = p.get("methods", {}).get(key)
                if not m or m.get("status") != "OK":
                    continue
                val = m.get("overlay_only_ms")
                if val is None:
                    val = m.get("latency_ms")
                if val is not None:
                    xs_d.append(float(p["density_pct"]))
                    ys_ms.append(float(val))
            if xs_d:
                ax.plot(
                    xs_d,
                    ys_ms,
                    label=label,
                    color=_COLORS[key],
                    linewidth=2.3,
                    marker=marker,
                    markersize=6.5,
                )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Edited Parameter Density (%)")
        ax.set_ylabel("Overlay-Only Latency (ms)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(loc="upper left", fontsize=8.5)

    bw_str = f" | Peak HBM {peak_bw:.0f} GB/s" if peak_bw is not None else ""
    fig.suptitle(
        f"sparse-overlay Roofline Crossover — {gpu_name} ({d_in} -> {d_out}, {dtype}{bw_str})",
        fontsize=13.5,
        fontweight="bold",
        color=_TEXT_COLOR,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")
    return True


def plot_qwen35(
    qwen_json: Path,
    output_path: Path,
    *,
    dpi: int = 200,
) -> bool:
    """Plot Qwen3.5-0.8B end-to-end latency and speedup scaling vs K."""
    if not qwen_json.exists():
        print(f"Skipping Qwen3.5 plot: {qwen_json} not found.")
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_dark_style(plt)

    payload: dict[str, Any] = json.loads(qwen_json.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = payload.get("entries", [])
    if not entries:
        print(f"Skipping Qwen3.5 plot: no entries in {qwen_json}.")
        return False

    model_id = payload.get("model_id", "Qwen/Qwen3.5-0.8B")
    gpu_name = payload.get("gpu_name", "CUDA GPU")
    seq_len = payload.get("seq_len", 128)
    density = float(payload.get("density", 0.00016)) * 100.0
    all_ks = sorted({int(e["k"]) for e in entries})

    fig, (ax_lat, ax_sp) = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
    _style_axis(ax_lat)
    _style_axis(ax_sp)

    # Sequential baseline (use row entries, falling back to csr)
    seq_entries = sorted(
        [e for e in entries if e.get("patch_kind") == "row" and e.get("seq_ms") is not None],
        key=lambda e: int(e["k"]),
    )
    if not seq_entries:
        seq_entries = sorted(
            [e for e in entries if e.get("seq_ms") is not None],
            key=lambda e: int(e["k"]),
        )
    if seq_entries:
        ax_lat.plot(
            [int(e["k"]) for e in seq_entries],
            [float(e["seq_ms"]) for e in seq_entries],
            label="Sequential Mutate/Revert",
            color=_COLORS["seq_mutate"],
            linestyle="--",
            linewidth=2.2,
            marker="x",
            markersize=7,
        )

    kind_styles = [
        ("row", "Row", _COLORS["row_nofork"], _COLORS["row_fork"], "o"),
        ("csr", "CSR", _COLORS["csr_nofork"], _COLORS["csr_fork"], "s"),
    ]

    for kind, label, nf_color, fk_color, marker in kind_styles:
        subset = sorted(
            [e for e in entries if e.get("patch_kind") == kind],
            key=lambda e: int(e["k"]),
        )
        nf_ks = [int(e["k"]) for e in subset if e.get("nofork_ms") is not None]
        nf_ms = [float(e["nofork_ms"]) for e in subset if e.get("nofork_ms") is not None]
        fk_ks = [int(e["k"]) for e in subset if e.get("fork_ms") is not None]
        fk_ms = [float(e["fork_ms"]) for e in subset if e.get("fork_ms") is not None]

        if nf_ks:
            ax_lat.plot(
                nf_ks,
                nf_ms,
                label=f"Overlay {label} (No-Fork)",
                color=nf_color,
                linestyle="-.",
                linewidth=1.9,
                marker=marker,
                markersize=5.5,
                alpha=0.85,
            )
        if fk_ks:
            ax_lat.plot(
                fk_ks,
                fk_ms,
                label=f"Overlay {label} (Fork @ Edit)",
                color=fk_color,
                linestyle="-",
                linewidth=2.4,
                marker=marker,
                markersize=6.5,
            )

        nf_sp_ks = [int(e["k"]) for e in subset if e.get("nofork_speedup") is not None]
        nf_sp = [float(e["nofork_speedup"]) for e in subset if e.get("nofork_speedup") is not None]
        fk_sp_ks = [int(e["k"]) for e in subset if e.get("fork_speedup") is not None]
        fk_sp = [float(e["fork_speedup"]) for e in subset if e.get("fork_speedup") is not None]

        if nf_sp_ks:
            ax_sp.plot(
                nf_sp_ks,
                nf_sp,
                label=f"{label} No-Fork",
                color=nf_color,
                linestyle="-.",
                linewidth=1.9,
                marker=marker,
                markersize=5.5,
                alpha=0.85,
            )
        if fk_sp_ks:
            ax_sp.plot(
                fk_sp_ks,
                fk_sp,
                label=f"{label} Fork @ Edit",
                color=fk_color,
                linestyle="-",
                linewidth=2.4,
                marker=marker,
                markersize=6.5,
            )
            ax_sp.annotate(
                f"{fk_sp[-1]:.1f}x",
                xy=(fk_sp_ks[-1], fk_sp[-1]),
                xytext=(-6, 7),
                textcoords="offset points",
                color=fk_color,
                fontsize=9.5,
                fontweight="bold",
                ha="right",
            )

    ax_lat.set_title("End-to-End Scoring Latency vs K", fontweight="bold")
    ax_lat.set_xlabel("Candidate Patches (K)")
    ax_lat.set_ylabel("Median Latency (ms)")
    ax_lat.set_xticks(all_ks)
    ax_lat.legend(loc="upper left", fontsize=8.8)

    ax_sp.axhline(1.0, color=_MUTED_COLOR, linestyle=":", linewidth=1.4, label="1.0x Baseline")
    ax_sp.set_title("Speedup vs Sequential Mutate/Revert", fontweight="bold")
    ax_sp.set_xlabel("Candidate Patches (K)")
    ax_sp.set_ylabel("Speedup (x)")
    ax_sp.set_xticks(all_ks)
    ax_sp.legend(loc="upper left", fontsize=8.8)

    # Optional parity badge when argmax/KL metrics are present
    argmax_vals = [
        float(e["argmax_match_pct"]) for e in entries if e.get("argmax_match_pct") is not None
    ]
    kl_vals = [float(e["mean_kl_div"]) for e in entries if e.get("mean_kl_div") is not None]
    if argmax_vals and kl_vals:
        badge = (
            f"BF16 Parity vs Seq\n"
            f"Top-1 Match: {min(argmax_vals):.1f}%–{max(argmax_vals):.1f}%\n"
            f"Max Mean KL: {max(kl_vals):.2e}"
        )
        ax_sp.text(
            0.97,
            0.06,
            badge,
            transform=ax_sp.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color=_TEXT_COLOR,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": _BG_COLOR, "edgecolor": _GRID_COLOR},
        )

    fig.suptitle(
        f"{model_id} Multi-Patch Scoring — {gpu_name} (S={seq_len}, {density:.3g}% sparse, BF16)",
        fontsize=13,
        fontweight="bold",
        color=_TEXT_COLOR,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate dark-mode README figures from sparse-overlay benchmark JSONs."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory containing crossover.json and qwen35.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/figures"),
        help="Directory to write generated PNG figures.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Output PNG DPI.")
    args = parser.parse_args()

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib is not installed; skipping figure generation.")
        return

    plot_crossover(
        args.results_dir / "crossover.json",
        args.output_dir / "crossover_decode_prefill.png",
        dpi=args.dpi,
    )
    plot_qwen35(
        args.results_dir / "qwen35.json",
        args.output_dir / "qwen35_scaling.png",
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
