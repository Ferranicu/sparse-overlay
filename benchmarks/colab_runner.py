"""Single-command Colab L4 / GPU verification and benchmark runner."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from sparse_overlay.kernels import is_triton_available


def _environment_summary() -> dict[str, str]:
    triton_version = "not installed"
    if is_triton_available():
        import triton  # type: ignore[import-not-found]

        triton_version = getattr(triton, "__version__", "unknown")

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(dev)
        cc_major, cc_minor = torch.cuda.get_device_capability(dev)
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0**3)
        compute_cap = f"sm_{cc_major}{cc_minor}"
        vram_str = f"{vram_gb:.1f} GB"
    else:
        gpu_name = "None (CUDA unavailable)"
        compute_cap = "N/A"
        vram_str = "N/A"

    return {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu_name": gpu_name,
        "compute_capability": compute_cap,
        "vram": vram_str,
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "N/A",
        "triton": triton_version,
    }


def _run_step(cmd: list[str], label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run GPU parity tests, roofline crossover benchmarks, and Qwen3.5 scoring."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast smoke run (reduced sweeps).")
    mode.add_argument("--full", action="store_true", help="Full benchmark sweep (default).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory for JSON and Markdown outputs.",
    )
    parser.add_argument(
        "--skip-qwen",
        action="store_true",
        help="Skip Qwen/Qwen3.5-0.8B model download & end-to-end benchmark.",
    )
    args = parser.parse_args()
    is_smoke = bool(args.smoke)

    env = _environment_summary()
    print("=== sparse-overlay GPU Environment ===")
    for key, val in env.items():
        print(f"  {key}: {val}")

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU is required to run benchmarks/colab_runner.py.")
    if not is_triton_available():
        raise SystemExit("ERROR: Triton is required to run benchmarks/colab_runner.py.")

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. GPU parity & CUDA Graph test suite
    _run_step(
        [sys.executable, "-m", "pytest", "-m", "gpu", "-v"],
        "GPU Parity & CUDA Graph Suite",
    )

    # 2. Roofline crossover benchmark
    crossover_cmd = [
        sys.executable,
        str(repo_root / "benchmarks" / "bench_crossover.py"),
        "--output-dir",
        str(out_dir),
    ]
    if is_smoke:
        crossover_cmd.append("--smoke")
    _run_step(crossover_cmd, "Roofline Crossover Benchmark")

    # 3. End-to-end Qwen3.5-0.8B multi-patch scoring benchmark
    if not args.skip_qwen:
        qwen_cmd = [
            sys.executable,
            str(repo_root / "benchmarks" / "bench_qwen35.py"),
            "--output-dir",
            str(out_dir),
        ]
        if is_smoke:
            qwen_cmd.append("--smoke")
        _run_step(qwen_cmd, "Qwen3.5-0.8B End-to-End Scoring Benchmark")

    # 4. Assemble consolidated Markdown report
    report_lines = [
        "# `sparse-overlay` GPU Verification & Benchmark Report",
        "",
        "## Environment",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for key, val in env.items():
        report_lines.append(f"| `{key}` | `{val}` |")
    report_lines.extend(
        [
            f"| `mode` | `{'smoke' if is_smoke else 'full'}` |",
            "| `pytest -m gpu` | `PASSED` |",
            "",
        ]
    )

    crossover_md = out_dir / "crossover.md"
    if crossover_md.exists():
        report_lines.append(crossover_md.read_text(encoding="utf-8").strip())
        report_lines.append("")

    qwen_md = out_dir / "qwen35.md"
    if not args.skip_qwen and qwen_md.exists():
        report_lines.append(qwen_md.read_text(encoding="utf-8").strip())
        report_lines.append("")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nWrote consolidated report to {report_path}")


if __name__ == "__main__":
    main()
