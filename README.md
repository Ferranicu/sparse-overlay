# sparse-overlay

Triton Batched Ultra-Sparse Weight-Overlay Engine for concurrently evaluating `K` heterogeneous sparse weight patches over a single frozen LLM checkpoint in one batched forward pass.

## Headline Results (NVIDIA L4 `sm_89`, BF16)

All numbers below are measured on a single NVIDIA L4 (`22.0 GB` VRAM, `300.0 GB/s` theoretical HBM peak, `torch 2.14.1+cu130`, `triton 3.8.0`) with the full `pytest -m gpu` parity suite passing.

- **End-to-End `Qwen/Qwen3.5-0.8B` (`K=64`, `0.016%` sparse, `S=128`, `logits_to_keep=1`)**: **`14.06x`** speedup (`5337.52 ms` sequential mutate/revert down to `379.75 ms` with fork-at-first-edit), **`100.0%`** argmax match, **`4.67e-7`** mean KL divergence, and **`+1.14 GB`** peak VRAM over `K=1` (`1500.1 -> 2640.2 MB`).
- **Decode Microbenchmark (`S=1`, `1024 -> 3584`, `K=128`, `0.001%` sparse)**: **`82.1x`** speedup with Triton `Row` (`14.371 ms -> 0.175 ms`; `80.3x` with Triton `CSR` at `0.179 ms`).
- **Prefill Microbenchmark (`S=128`, `1024 -> 3584`, `K=128`, `0.01%` sparse)**: **`5.58x`** speedup with Triton `Row` (`15.375 ms -> 2.756 ms`, with `0.157 ms` overlay time over a `2.408 ms` base GEMM).

![NVIDIA L4 Roofline Crossover (Decode S=1 and Prefill S=128)](docs/figures/crossover_decode_prefill.png)

![Qwen/Qwen3.5-0.8B Multi-Patch Scaling on NVIDIA L4](docs/figures/qwen35_scaling.png)

For a deeper technical breakdown of the kernel design, the CSR prefill coalescing fix, and the roofline analysis, see [docs/writeup.md](docs/writeup.md).

## Architecture

- **Single Base Projection, Additive Sparse Overlays**: Frozen base weights `W` are never mutated or duplicated. Every wrapped linear layer computes the dense base projection once (`Y = X @ W^T + b`) and accumulates per-candidate sparse deltas (`X @ dW_p^T`) directly into `Y` according to the active `OverlayContext(patch_ids)`.
- **Zero-Atomic, S-Tiled `sm_89`-Safe Triton Kernels**:
  - `Row` (`PackedRowBatch`): 3D grid `(B, cdiv(S, BLOCK_S), max_edited_rows)` loads each edited delta row once across `BLOCK_S` tokens in `tl.float32`, early-exits padded slots, and accumulates directly into `y[b, s_block, out_row]` with zero atomic operations.
  - `CSR` (`PackedCSRBatch`): packs strictly non-empty rows per patch (`active_rows`) and launches a 3D grid `(B, cdiv(S, BLOCK_S), max_active_rows)`. Each CTA owns one unique `(b, s_block, out_row)` output slice, avoiding `atomic_add` so BF16/FP16 execution is natively safe on Ada Lovelace (`sm_89`). For `S > 1`, it transposes `x` into an `S`-contiguous `(B, D_in, S)` view so gathers along `BLOCK_S` are coalesced; decode (`S == 1`) reads `x` directly with zero extra allocations.
  - `LowRank` (`PackedLowRankBatch`, `rank <= 8`): zero-atomic 2-stage pipeline where Stage 1 projects `alpha[b, s, r] = dot(x[b, s, :], v[p, r, :])` in FP32 and Stage 2 accumulates `sum_{r < rank_p} alpha[b, s, r] * u[p, r, d_out]` with coalesced `BLOCK_N` tiles.
  - All kernel wrappers pass explicit strides (supporting non-contiguous 2D/3D views), skip empty batches before launch, perform zero host synchronizations (CUDA Graph safe), and raise loudly if `backend="triton"` is requested without CUDA/Triton.
- **Hybrid-Safe `MultiPatchEngine` with Prefill Layer Forking**:
  - Dynamically resolves decoder layers across standard CausalLM (`model.model.layers`), multimodal/hybrid VLM (`model.model.language_model.layers`, e.g., `Qwen/Qwen3.5-0.8B` 3:1 Gated DeltaNet + Attention), and bare backbone (`model.layers`) layouts.
  - Wraps only the union of edited `nn.Linear` submodules, auto-fills empty identity patches where a candidate omits a layer, and restores all original modules on `detach()` or context exit.
  - With `fork_at_first_edit=True`, layers `0 .. L_min - 1` execute once at batch size `M`, and forward pre-hooks on `layers[L_min:]` expand `hidden_states` (at `L_min`) plus `attention_mask`, `position_embeddings`, and `position_ids` (including 3D mRoPE) to `M * K`.

## Local Setup & Verification (CPU)

```bash
uv sync
uv run ruff check src tests benchmarks
uv run mypy src
uv run pytest -m "not gpu" -v
```

## Google Colab L4 (`sm_89`, 24 GB VRAM) Quickstart

```bash
git clone https://github.com/Ferranicu/sparse-overlay.git
cd sparse-overlay
pip install --no-deps -e . && pip install -q transformers safetensors accelerate pytest

# Quick sanity check (GPU parity suite + smoke crossover & Qwen3.5 benchmarks)
python benchmarks/colab_runner.py --smoke

# Full roofline crossover & Qwen/Qwen3.5-0.8B sweep
python benchmarks/colab_runner.py --full
```

Consolidated reports are written to `benchmarks/results/report.md` alongside raw JSON outputs (`crossover.json`, `qwen35.json`).

## Verified Benchmarks (NVIDIA L4 `sm_89`, BF16)

### 1. Roofline Crossover: Decode (`S=1`, `1024 -> 3584` MLP Projection)

| K | Density (%) | Base (ms) | Seq Mutate (ms) | Dense BMM (ms) | PyTorch LR BMM (ms) | Triton Row (ms) | Triton CSR (ms) | Triton LR (ms) | Row Ov BW (GB/s) | CSR Ov BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.001 | 0.050 | 3.642 | 2.422 | 0.390 | 0.184 | 0.185 | 0.271 | 1.5 (0.5%) | 1.0 (0.3%) |
| 128 | 0.001 | 0.046 | 14.371 | 9.606 | 0.375 | 0.175 | 0.179 | 0.265 | 6.0 (2.0%) | 3.8 (1.3%) |
| 32 | 0.01 | 0.049 | 3.642 | 2.429 | 0.378 | 0.176 | 0.181 | 0.266 | 1.5 (0.5%) | 2.9 (1.0%) |
| 128 | 0.01 | 0.046 | 14.482 | 9.581 | 0.386 | 0.177 | 0.182 | 0.263 | 5.9 (2.0%) | 9.9 (3.3%) |
| 128 | 0.1 | 0.046 | 14.416 | 9.719 | 0.370 | 0.171 | 0.378 | 0.260 | 14.8 (4.9%) | 22.0 (7.3%) |
| 128 | 1.0 | 0.046 | 14.303 | 10.993 | 0.240 | 0.170 | 0.515 | 0.260 | 109.2 (36.4%) | 74.3 (24.8%) |
| 32 | 5.0 | 0.049 | 3.664 | 3.667 | 0.235 | 0.179 | 0.294 | 0.268 | 134.5 (44.8%) | 169.7 (56.6%) |
| 128 | 5.0 | 0.046 | 14.368 | 14.655 | 0.243 | 0.339 | 1.094 | 0.270 | 345.2 (115.1%) | 120.1 (40.0%) |

### 2. Roofline Crossover: Prefill (`S=128`, `1024 -> 3584` MLP Projection)

| K | Density (%) | Base (ms) | Seq Mutate (ms) | Dense BMM (ms) | PyTorch LR BMM (ms) | Triton Row (ms) | Triton CSR (ms) | Triton LR (ms) | Row Ov BW (GB/s) | CSR Ov BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.001 | 0.426 | 3.793 | 2.810 | 0.920 | 0.528 | 0.693 | 0.575 | 94.5 (31.5%) | 48.1 (16.0%) |
| 128 | 0.001 | 2.412 | 15.256 | 10.402 | 4.055 | 2.768 | 3.423 | 3.281 | 220.6 (73.5%) | 37.0 (12.3%) |
| 32 | 0.01 | 0.426 | 3.788 | 2.805 | 0.930 | 0.547 | 0.997 | 0.539 | 91.9 (30.6%) | 36.8 (12.3%) |
| 128 | 0.01 | 2.408 | 15.375 | 10.535 | 4.092 | 2.756 | 4.702 | 3.246 | 216.3 (72.1%) | 24.1 (8.0%) |
| 128 | 0.1 | 2.412 | 15.222 | 10.970 | 4.092 | 2.939 | 7.269 | 3.515 | 94.8 (31.6%) | 38.1 (12.7%) |
| 128 | 0.5 | 2.333 | 15.232 | 11.582 | 4.450 | 3.983 | 9.108 | 3.815 | 30.2 (10.1%) | 41.7 (13.9%) |
| 128 | 1.0 | 2.446 | 15.344 | 12.221 | 4.324 | 5.081 | 9.952 | 3.988 | 19.0 (6.3%) | 38.0 (12.7%) |
| 128 | 5.0 | 2.394 | 15.886 | 15.677 | 4.270 | 14.556 | 14.775 | 4.068 | 7.8 (2.6%) | 32.6 (10.9%) |

### 3. Before vs. After CSR Prefill Coalescing (`S=128`, `K=128`)

Transposing `x` from `(B, S, D_in)` into an `S`-contiguous `(B, D_in, S)` tensor (`x_t`) before the CSR prefill kernel turns strided `stride_xs = 1024` activation gathers into coalesced `BLOCK_S` loads:

| Density (%) | CSR Ov Before (ms) | CSR Ov After (ms) | Ov Speedup | CSR BW Before (GB/s) | CSR BW After (GB/s) | Total CSR Before (ms) | Total CSR After (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 0.614 | 0.974 | 0.63x | 58.6 (19.5%) | 37.0 (12.3%) | 3.304 | 3.423 |
| 0.01 | 2.092 | 2.363 | 0.89x | 27.3 (9.1%) | 24.1 (8.0%) | 5.098 | 4.702 |
| 0.1 | 9.103 | 4.976 | 1.83x | 20.8 (6.9%) | 38.1 (12.7%) | 11.399 | 7.269 |
| 0.5 | 14.966 | 6.825 | 2.19x | 19.0 (6.3%) | 41.7 (13.9%) | 18.044 | 9.108 |
| 1.0 | 19.755 | 7.903 | 2.50x | 15.2 (5.1%) | 38.0 (12.7%) | 22.258 | 9.952 |
| 5.0 | 42.969 | 12.551 | 3.42x | 9.5 (3.2%) | 32.6 (10.9%) | 45.513 | 14.775 |

### 4. End-to-End `Qwen/Qwen3.5-0.8B` Multi-Patch Scoring (`S=128`, `logits_to_keep=1`, `0.016%` edits on Layers 15 & 19)

| Kind | K | Sequential (ms) | Overlay No-Fork (ms) | No-Fork Speedup | Overlay Fork (ms) | Fork Speedup | Peak VRAM Fork (MB) | Max Logit Diff | Argmax Match (%) | Mean KL Div |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `row` | 1 | 79.80 | 80.65 | 0.99x | 79.71 | 1.00x | 1500.1 | `0.0000e+00` | 100.0% | `0.0000e+00` |
| `row` | 8 | 636.01 | 85.75 | 7.42x | 81.30 | 7.82x | 1627.2 | `1.8750e-01` | 100.0% | `6.6587e-07` |
| `row` | 16 | 1273.77 | 185.50 | 6.87x | 110.77 | 11.50x | 1771.1 | `2.5000e-01` | 100.0% | `7.0830e-07` |
| `row` | 32 | 2558.94 | 417.53 | 6.13x | 192.74 | 13.28x | 2060.8 | `2.5000e-01` | 100.0% | `1.2587e-06` |
| `row` | 64 | 5134.06 | 939.81 | 5.46x | 374.71 | 13.70x | 2640.1 | `2.5000e-01` | 100.0% | `6.3784e-07` |
| `csr` | 1 | 82.52 | 80.54 | 1.02x | 81.62 | 1.01x | 1500.1 | `0.0000e+00` | 100.0% | `0.0000e+00` |
| `csr` | 8 | 650.43 | 91.81 | 7.08x | 83.01 | 7.84x | 1627.2 | `1.8750e-01` | 100.0% | `2.4528e-07` |
| `csr` | 16 | 1324.36 | 194.55 | 6.81x | 113.14 | 11.71x | 1771.2 | `2.5000e-01` | 100.0% | `3.9175e-07` |
| `csr` | 32 | 2668.38 | 436.18 | 6.12x | 199.94 | 13.35x | 2060.9 | `2.5000e-01` | 100.0% | `9.8974e-07` |
| `csr` | 64 | 5337.52 | 953.46 | 5.60x | 379.75 | 14.06x | 2640.2 | `1.9531e-01` | 100.0% | `4.6657e-07` |

## Crossover & Limitations

- **`x_t` transpose crossover below `~0.02%` density on CSR prefill**: Materializing the `S`-contiguous transpose `x_t` `(B, D_in, S)` reads and writes the full activation tensor (`67.1 MB` total HBM traffic for `(128, 128, 1024)` BF16, costing `~0.27-0.36 ms` on L4). At `0.001%` and `0.01%` density, there are too few nonzeros per row to amortize that copy (`0.614 -> 0.974 ms` and `2.092 -> 2.363 ms` overlay time). Above `~0.02%`, coalesced gathers win decisively (`1.83x` at `0.1%`, up to `3.42x` at `5.0%`). Gating `x_t` on a pack-time `max_row_nnz` / density threshold is a clean follow-up.
- **`Row` re-reading `x` across edited rows near `d >= 5%` prefill**: The `Row` kernel assigns one CTA per `(b, s_block, edited_row)`. When `d = 5%` (`180` edited rows out of `3584`), 180 CTAs redundantly stream `x[b, s_block, :]` without sharing activations across rows, dragging `Row` prefill overlay bandwidth down to `7.8 GB/s` (`11.796 ms` overlay; `14.556 ms` total vs `15.677 ms` Dense BMM). At high density, tiling across `BLOCK_R` edited rows with `tl.dot` (or switching to `LowRank`, which stays at `4.068 ms` / `162.6 GB/s` at `d = 5%`) is the right next step.
- **Static 3D grid vs. skewed-sparsity worklists**: All Triton kernels launch a static 3D grid sized by `max_edited_rows` or `max_active_rows` (known at pack time) with early exit for shorter candidates. This keeps launches completely free of host synchronizations and CUDA Graph compatible, at the expense of wasted CTA launches when a batch mixes one dense candidate with many near-empty ones. For heavily skewed candidate distributions, a precomputed tile worklist would eliminate those idle CTAs.
