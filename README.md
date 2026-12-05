# sparse-overlay

Triton Batched Ultra-Sparse Weight-Overlay Engine for concurrently evaluating `K` heterogeneous sparse weight patches over a single frozen LLM checkpoint in one batched forward pass.

## Architecture

- **Single Base Projection, Additive Sparse Overlays**: Frozen base weights `W` are never mutated or duplicated. Every wrapped linear layer computes the dense base projection once (`Y = X @ W^T + b`) and accumulates per-candidate sparse deltas (`X @ dW_p^T`) directly into `Y` according to the active `OverlayContext(patch_ids)`.
- **Zero-Atomic, S-Tiled `sm_89`-Safe Triton Kernels**:
  - `Row` (`PackedRowBatch`): 3D grid `(B, cdiv(S, BLOCK_S), max_edited_rows)` loads each edited delta row once across `BLOCK_S` tokens in `tl.float32`, early-exits padded slots, and accumulates directly into `y[b, s_block, out_row]` with zero atomic operations.
  - `CSR` (`PackedCSRBatch`): packs strictly non-empty rows per patch (`active_rows`) and launches a 3D grid `(B, cdiv(S, BLOCK_S), max_active_rows)`. Each CTA owns one unique `(b, s_block, out_row)` output slice—completely avoiding `atomic_add` so BF16/FP16 execution is natively safe on Ada Lovelace (`sm_89`).
  - `LowRank` (`PackedLowRankBatch`, `rank <= 8`): zero-atomic 2-stage pipeline—Stage 1 projects `alpha[b, s, r] = dot(x[b, s, :], v[p, r, :])` in FP32 and Stage 2 accumulates `sum_{r < rank_p} alpha[b, s, r] * u[p, r, d_out]` with coalesced `BLOCK_N` tiles.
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

## Benchmarks (NVIDIA L4 `sm_89`, BF16)

### 1. Roofline Crossover (`1024 -> 3584` MLP Projection)

| Mode | K | Density (%) | Seq Mutate (ms) | Dense BMM (ms) | PyTorch LR BMM (ms) | Triton Row (ms) | Triton CSR (ms) | Triton LR (ms) | Peak HBM BW (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Decode (`S=1`) | 32 | 0.01 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |
| Decode (`S=1`) | 128 | 0.10 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |
| Prefill (`S=128`) | 32 | 0.01 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |
| Prefill (`S=128`) | 128 | 0.10 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |

### 2. End-to-End `Qwen/Qwen3.5-0.8B` Multi-Patch Scoring (`S=128`, `logits_to_keep=1`, `0.016%` edits on Layers 15 & 19)

| Patch Kind | K | Sequential (ms) | Overlay No-Fork (ms) | Overlay Fork (ms) | Fork Speedup | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `row` | 8 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |
| `row` | 64 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |
| `csr` | 8 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |
| `csr` | 64 | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` | `[pending Colab L4 run]` |
