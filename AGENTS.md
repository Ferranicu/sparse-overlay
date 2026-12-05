# AGENTS.md

Guidelines for coding agents working in `sparse-overlay`.

## Architecture

- **Single base projection, additive sparse overlays**: Run the frozen base projection once (`X @ W.T`) and accumulate per-patch sparse deltas (`X @ dW_p.T`) as overlays. Never mutate or duplicate base weights.
- **Shared-prefix execution**: When evaluating `K` heterogeneous sparse patches on shared prompts, run shared unedited prefix layers once and fork at the first edited layer.
- **Minimal, explicit codebase**: Keep modules small and focused (`src/sparse_overlay/`, `src/sparse_overlay/kernels/`, `tests/`, `benchmarks/`, `docs/`).

## Testing Contract

- **CPU tests**: `uv run pytest -m "not gpu"` must always pass locally without CUDA.
- **GPU / Triton parity tests**: Mark every CUDA/Triton test with `@pytest.mark.gpu`. All GPU tests must run cleanly on a single NVIDIA L4 (`sm_89`, 24 GB VRAM) and assert numerical parity against the reference path.
- **No silent fallbacks**: If a Triton kernel fails to compile, launch, or meet expectations, raise loudly. Never silently fall back to PyTorch/CPU in a way that masks broken kernels.

## Code Quality & Restrictions

- No heavy framework bloat; prefer pure PyTorch, NumPy, and Triton primitives.
- No Jupyter notebooks (`.ipynb`) as source code.
- Keep `uv run ruff check` clean before committing.

## Commit Hygiene

- Use granular, atomic [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `test:`, `bench:`, `docs:`, `refactor:`, `fix:`, `chore:`.
- One commit per logical milestone; never bundle unrelated changes together.
