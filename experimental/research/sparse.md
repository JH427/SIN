# 01 · When expert reuse is worth the dispatch

**Recommendation:** compare a first-occurrence scan against stable grouping, not just sorting against the existing code. Keep single-position decode unchanged. A good 32-position prefill result would not establish profitable four-position verification.

## What the model actually reads

The tested Qwen3-Coder-30B-A3B-Instruct Q4_K_M is not a uniform four-bit bank. Reading the [GGUF tensor descriptors](../../qwen/gguf.py) for all 48 blocks gives 128 experts, eight selected, hidden width 2,048 and expert width 768. Each expert has three matrices of 1,572,864 values. Q4_K uses 144 bytes per 256 values and Q6_K uses 210. Gate and up are Q4_K; **24 down matrices are Q4_K and 24 are Q6_K**. Thus one selected expert costs 2,654,208 or 3,059,712 logical bytes depending on layer, not one global average applied to the route histogram.

For verification, define `E = 8 × Σ layer_expert_bytes = 1,097,072,640` and `S = 822,523,904` bytes for the rest of one pass. `S` includes the output head; excludes the input embedding table, KV, temporary activations and allocator padding. Compute it by summing `rows × cols / block_values × block_bytes` over `g.tensors[1:]` in the [reader](../../qwen/gguf.py), multiplying expert tensors by eight, then subtracting `E`. This is a payload accounting model, not a hardware counter. The head is required for each verifier row but generally not for every prefill row.

For a tile of `m` positions, let `U` be the sum over layers of **distinct** experts times that layer's expert size. Imagine perfect sharing of all weights inside the tile, no sharing across ordinary calls and equal bandwidth. The tile then costs `(S + U)/(S + E)` ordinary weight traversals. From the [existing 128-token cycled fixtures](../README.md#02--count-the-weights-worth-sharing), using each [route record](../routes.py)'s `by_layer`:

| Positions | U, decimal GB (range) | Ideal whole-pass equivalents | Interpret as |
|---:|---:|---:|---|
| 2 | 1.794–1.875 | 1.36–1.41 | one proposal |
| 4 | 2.801–3.141 | 1.89–2.06 | three proposals |
| 8 | 4.059–4.694 | 2.54–2.87 | seven proposals |
| 32 | 6.441–8.637 | 3.78–4.93 | illustrative only; not a supported verifier width |

At four positions even a free drafter needs roughly **two emitted tokens per round** just to break even under these assumptions. With no expert sharing but perfect shared-weight reuse the same ratio is `(S + 4E)/(S + E) ≈ 2.71`. Draft cost raises both thresholds. Real rejected proposals may route very differently from these forced inputs. Cache residency, launch costs, arithmetic and KV reads can move the result either way. Do not use these figures to disable a lane without measuring its wall time.

## Prior work that changes the design

- [MegaBlocks](https://arxiv.org/abs/2211.15841) uses block-sparse computation to avoid dropping tokens or padding every expert to a capacity in training. Its routing insight transfers, its batch sizes do not. Here four positions often give only one or two rows per active expert. Padding every expert to a 16-row WMMA tile can erase the benefit.
- A particularly useful counterexample is [hipEngine's December gfx1151 experiments](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/benchmarks/EXPERIMENTS.md#L171). On NemoChonk MXFP4 verification, scanning three to eight rows and processing each expert at its first occurrence improved adaptive speed from 56.14 to 59.55 tokens/s in a **24-token** test. [Two rows](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/benchmarks/EXPERIMENTS.md#L331) were neutral in a controlled test, 24.52 vs 24.49 ms. Same GPU, different quantization, model and drafter. These are design leads, not SIN results.
- [SIN's dispatch](../../src/qwen.hip) already reuses dense weights for small tiles. Indexed experts instead expand the launch by `used`. [SHNF](../../src/paired.hpp) pairs gate and up **within** a row. It does not group identical expert IDs across tokens. These optimizations are orthogonal.

## Disproof test

Freeze real accepted **and rejected** verification routes; stratify by tile length, layer type and multiplicity, including all-distinct and all-identical controls. For 2–8 rows, give the earliest occurrence ownership, gather matching activations and reuse decoded strips. For 16–32, compare compact counts + offsets + stable scatter against that scan. Keep output indexed by original token and top-k rank, then reduce in original order. Never merge coefficients across tokens. Test split and paired layouts separately and charge the gather and down projection too.

Collect live rows per group, padded operations, time in grouping, matrix work and scatter. Under matched precision require identical ordered IDs and no greedy divergence. If route bookkeeping consumes the projection savings or only synthetic cycles win, stop. Advance prefill and verification independently under the [paired gates](../RESEARCH.md).
