# sparse-overlay

Triton Batched Ultra-Sparse Weight-Overlay Engine for concurrently evaluating `K` heterogeneous sparse weight patches over a single frozen LLM checkpoint in one batched forward pass.

## Setup

```bash
# Core (CPU development & testing)
uv sync

# GPU / Triton extras (NVIDIA L4 / CUDA Linux)
uv sync --extra gpu
```

## Verification

```bash
uv run ruff check src tests
uv run pytest -m "not gpu"
```
