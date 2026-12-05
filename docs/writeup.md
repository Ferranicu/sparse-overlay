# Evaluating 64 Sparse Weight Patches in One Forward Pass on an NVIDIA L4

Weight-editing methods such as ROME, MEMIT, and sparse weight-subspace search (WSP) share an awkward systems bottleneck: evaluating `K` candidate edits on a shared prompt set is still almost universally implemented as a sequential Python loop. You apply delta `dW_p` in place to the frozen base weights `W`, run a forward pass, subtract `dW_p` to restore `W`, and repeat `K` times.

That loop leaves nearly all of the GPU idle. For decode or short-prefill scoring on a 1B-scale model, a batch size of 1 reads the entire base checkpoint from HBM `K` separate times. The obvious naive alternatives are no better: cloning `K` full copies of the model explodes VRAM linearly, while materializing dense per-candidate weight tensors (`torch.bmm`) multiplies HBM traffic by `K` even when each patch touches fewer than `0.02%` of parameters. Meanwhile, multi-LoRA serving kernels like Punica and SGMV assume every adapter is a low-rank product `U V^T`; they cannot natively execute arbitrary coordinate edits (`CSR`) or sparse row edits (`Row`).

`sparse-overlay` solves this with two principles: run the frozen base projection once, and accumulate per-candidate sparse deltas additively in place without ever mutating or duplicating `W`.

## Zero-Atomic `sm_89` Kernels and Layer Forking

For any wrapped `nn.Linear`, the forward pass computes the dense base GEMM once (`Y = X @ W^T + b`) and dispatches a Triton overlay kernel indexed by `OverlayContext(patch_ids)` that computes `Y[b] += X[b] @ dW_{patch_ids[b]}^T`.

All three patch formats (`Row`, `CSR`, `LowRank` with `rank <= 8`) are packed into flat contiguous GPU buffers with CSR-style offset arrays and launched on static 3D grids:

- **`Row`**: grid `(B, cdiv(S, BLOCK_S), max_edited_rows)`. Each CTA loads one edited weight row across a `BLOCK_S` token tile in FP32 and accumulates directly into `y[b, s_block, out_row]`.
- **`CSR`**: packs strictly non-empty rows per patch into `active_rows` and launches `(B, cdiv(S, BLOCK_S), max_active_rows)`. Because each `(b, s_block, out_row)` output slice is owned by exactly one CTA, the kernel needs zero `tl.atomic_add` operations. That makes BF16 and FP16 accumulation natively safe on Ada Lovelace (`sm_89`) without atomic serialization or precision traps.
- **`LowRank`**: a two-stage zero-atomic pipeline that first computes `alpha[b, s, r] = dot(x[b, s, :], v[p, r, :])` in FP32 and then adds `sum_r alpha[b, s, r] * u[p, r, d_out]` with coalesced `BLOCK_N` stores.

All wrappers pass explicit tensor strides (supporting non-contiguous views), perform zero host synchronizations so they remain CUDA Graph safe, and raise explicitly if Triton is requested without CUDA.

At the model level, `MultiPatchEngine` wraps only the union of edited `nn.Linear` submodules and dynamically resolves decoder layer lists across standard CausalLM (`model.model.layers`), multimodal/hybrid (`model.model.language_model.layers`), and bare backbone (`model.layers`) layouts. When `fork_at_first_edit=True`, layers `0 .. L_min - 1` execute once at batch size `M`. Forward pre-hooks on `layers[L_min:]` expand `hidden_states` at `L_min` along with `attention_mask`, `position_embeddings`, and `position_ids` (including 3D mRoPE tensors) to batch size `M * K`.

On `Qwen/Qwen3.5-0.8B` (24 decoder layers in a 3:1 Gated DeltaNet + Attention hybrid layout) with `0.016%` sparse edits targeting `mlp.down_proj` on layers 15 and 19 (`S=128`, `logits_to_keep=1`, BF16, NVIDIA L4):

![Qwen/Qwen3.5-0.8B Multi-Patch Scaling on NVIDIA L4](figures/qwen35_scaling.png)

At `K=64`, sequential mutate/revert takes `5337.52 ms` (`csr`) and `5134.06 ms` (`row`). Batching through the overlay engine without forking drops latency to `953.46 ms` (`5.60x`) and `939.81 ms` (`5.46x`). Enabling layer forking skips `15 * 63 = 945` redundant layer evaluations across the unedited prefix, cutting end-to-end runtime to **`379.75 ms` (`14.06x`)** for `csr` and **`374.71 ms` (`13.70x`)** for `row`. Numerical parity against the sequential BF16 loop holds across every `K` tested: **`100.0%` argmax match** and **`4.67e-7` mean KL divergence** (`6.38e-7` for `row`) at `K=64`, while peak VRAM grows by **`+1.14 GB`** over `K=1` (`1500.1 -> 2640.2 MB`).

## Fixing the CSR Prefill Coalescing Bottleneck

Profiling the initial `1024 -> 3584` prefill sweep (`S=128`, `K=128`) exposed a textbook memory-layout failure in the first CSR kernel. Reading `x` directly in `(B, S, D_in)` layout meant `stride_xs = D_in = 1024`. For each column index `col` in a sparse row, loading `x[b, s_block, col]` stepped by `2,048` bytes between consecutive tokens in `BLOCK_S`. Every lane pulled a different cache sector, throttling the kernel to **`9.5 GB/s`** (`3.2%` of the L4's `300.0 GB/s` HBM peak) and **`42.97 ms`** of overlay time at `d = 5%`.

The fix is straightforward: for prefill (`S > 1`), transpose `x` once into an `S`-contiguous buffer `x_t = x.transpose(1, 2).contiguous()` of shape `(B, D_in, S)`. Now `stride_xs == 1`, and placing `S` on the inner axis of `x_t[b, col, s_block]` makes every gather 100% coalesced across `BLOCK_S`, while `S == 1` decode stays on the zero-allocation path.

On the same L4 (`K=128`, `S=128`), the layout change cut CSR overlay time at `5.0%` density from `42.969 ms` to **`12.551 ms` (`3.42x` overlay speedup, `3.08x` end-to-end)** and lifted effective HBM bandwidth from **`9.5 GB/s` to `32.6 GB/s`** (peaking at `41.7 GB/s` at `0.5%` density).

| Density (`K=128, S=128`) | CSR Ov Before | CSR Ov After | Speedup | BW Before -> After |
|---:|---:|---:|---:|---:|
| `0.001%` | `0.614 ms` | `0.974 ms` | `0.63x` | `58.6 -> 37.0 GB/s` |
| `0.01%` | `2.092 ms` | `2.363 ms` | `0.89x` | `27.3 -> 24.1 GB/s` |
| `0.1%` | `9.103 ms` | `4.976 ms` | `1.83x` | `20.8 -> 38.1 GB/s` |
| `0.5%` | `14.966 ms` | `6.825 ms` | `2.19x` | `19.0 -> 41.7 GB/s` |
| `1.0%` | `19.755 ms` | `7.903 ms` | `2.50x` | `15.2 -> 38.0 GB/s` |
| `5.0%` | `42.969 ms` | `12.551 ms` | `3.42x` | `9.5 -> 32.6 GB/s` |

The top two rows reveal the exact crossover. At `(128, 128, 1024)` BF16, `x` is `33.55 MB`; materializing `x_t` moves `67.1 MB` through HBM, adding `~0.27-0.36 ms` of fixed overhead. Below `~0.02%` density (`~37` to `367` nonzeros per patch across 3,584 rows), the uncoalesced reads cost less than copying the entire activation tensor. Because `packed.max_row_nnz` and total nonzeros are known at pack time, gating `x_t` on a static density threshold preserves CUDA Graph safety while capturing the best of both regimes.

## Roofline Takeaways and Where Overlays Break Down

![NVIDIA L4 Roofline Crossover (Decode S=1 and Prefill S=128)](figures/crossover_decode_prefill.png)

Three regimes emerge clearly from the full L4 sweep (`1024 -> 3584` MLP projection):

1. **Decode (`S=1`) is overwhelmingly latency- and weight-bandwidth-bound.** Triton `Row` stays flat at `0.170-0.186 ms` from `K=1` to `K=128` across `0.001%` to `1.0%` density (`82.1x` over `14.371 ms` sequential mutate at `0.001%`, `84.1x` at `1.0%`), hitting `345.2 GB/s` (`115.1%` effective bandwidth via L2 reuse) at `K=128, 5%`. Triton `CSR` matches `Row` at ultra-low density (`0.179 ms` at `0.001%`, `0.182 ms` at `0.01%`) and reaches `169.7 GB/s` (`56.6%` peak) at `K=32, 5%`.
2. **Prefill (`S=128`) exposes activation re-reads at high density.** At `0.01%` density (`K=128`), `Row` adds only `0.157 ms` (`216.3 GB/s`, `72.1%` peak) onto the `2.408 ms` base GEMM for `2.756 ms` total (`5.58x` over `15.375 ms` sequential). By `5.0%` density (`180` edited rows), launching one CTA per edited row forces 180 redundant streams of `x` without cross-row sharing; `Row` overlay bandwidth collapses to `7.8 GB/s` (`11.796 ms` overlay; `14.556 ms` total, barely ahead of `15.677 ms` Dense BMM). At that density, tiling `BLOCK_R` edited rows with `tl.dot` is the clear next optimization.
3. **Factored overlays dominate dense regimes.** Across `0.5%` to `5.0%` prefill density at `K=128`, `LowRank` (`rank <= 8`) holds `162.6-184.9 GB/s` (`54-62%` peak) and finishes in `3.815-4.068 ms` (`3.91x` over sequential at `5.0%`), beating both `Row` and `CSR` by over `3.5x`.
4. **Static grids trade skew tolerance for graph capture.** Sizing the 3D grid by `max_edited_rows` or `max_active_rows` keeps launches zero-sync and CUDA Graph compatible, but a single dense outlier in a batch of sparse patches will spawn early-exiting CTAs across the other candidates. Worklist-based scheduling is the natural extension if highly skewed batches become common.
