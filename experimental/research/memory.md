# 03 · Where context overtakes weights

**Recommendation:** test grouped-query KV reuse and online softmax before changing precision. Benchmark a branching session separately from a fresh prompt. At a few thousand positions, the answer differs by model.

## An explicit memory budget

[Batch attention](../../src/batch.hpp) launches a block per query head and token. It maps several query heads to one KV head, uses local scores through 1,024 positions, then global score scratch. [Allocation](../../src/qwen.hip) reserves FP32 keys and values and `32 × context × query_heads` FP32 score entries up front. The scratch maximum is 64 MiB for 32 heads at 16,384; eliminating it does not eliminate the KV cache.

For the tested GGUFs, `bytes/position = 2 × layers × KV heads × 128 × 4`. The two rightmost columns compare **one logical read of each stored element** per output with the read requests implied by each query head doing its own scan, before hardware cache effects. These are not measured DRAM bytes.

| Model | Layers · Q/KV heads | Per position | At 4,096 | At 16,384 | Independent scans at 16,384 |
|---|---|---:|---:|---:|---:|
| Qwen3 8B | 36 · 32/8 | 288 KiB | 1.125 GiB | 4.5 GiB | 18 GiB |
| Qwen3 Coder | 48 · 32/4 | 192 KiB | 0.75 GiB | 3 GiB | 24 GiB |

Compare with 4,852,842,496 and 1,919,596,544 logical active weight bytes, respectively, under the [same tensor accounting](sparse.md). One KV scan equals that payload at approximately **16,455** and **9,764** positions. With no reuse between sibling query heads, the corresponding request volumes cross around **4,114** and **1,220**. Neither is a latency prediction. Measure the slopes; shared cache hits, launch overhead and bandwidth contention matter. This makes a 1,024 → 2,048 → 4,096 Coder sweep unusually informative even without extending context.

## Three separate interventions

1. **Change execution, retain the math.** [FlashAttention-2](https://arxiv.org/abs/2307.08691) emphasizes work partition and non-matmul overhead. In SIN keep a running maximum, normalizer and weighted-value vector per tile; rescale both prior accumulators when the maximum changes. Compare one query per block with two and four sibling queries sharing K/V loads. Grouping may increase register pressure enough to lose occupancy. Compare serial and partitioned KV reduction at high depth. The [hipEngine split-merge audit](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/benchmarks/EXPERIMENTS.md#L31) found little headroom for its reducer at 4K; its retained long-depth path starts at 32K, beyond SIN's limit. Don't port that threshold. Online softmax changes floating-point order; compare logits and greedy histories before calling it an exact path.
2. **Store fewer bits.** [KIVI](https://arxiv.org/abs/2402.02750) separates per-channel keys from per-token values. Its reported throughput includes the ability to run larger batches; that is not our one-slot goal. [TurboQuant](https://arxiv.org/abs/2504.19874) studies rotated vector quantization and inner-product error. Its quality findings do not guarantee ID parity for Qwen code. Compare FP32, FP16, INT8, then rotated low-bit variants, charging scales, alignment, residual windows and dequantization. An independent [Strix Halo Vulkan fork](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/06e66d856ca925679f490aea53876ee9924f4ba8/README.md#L18-L31) reports Coder Q6_K_XL at depth 65,536 improving from 23 to 32 decode tok/s with Q8_0 versus FP16 KV on the patched path, both 69 at depth zero. Different weights, context and backend: evidence for depth controls, not a SIN forecast.
3. **Read fewer positions.** [Quest](https://arxiv.org/abs/2406.10774) estimates page relevance from key extrema and queries. Skipping pages changes the attention distribution even if remaining KV is FP32. Keep this separate from compression and test identifiers, repeated near-matches and evidence split across page boundaries. Defer until full scans demonstrably dominate.

## Reuse across requests

[RadixAttention](https://arxiv.org/abs/2312.07104) addresses prefix sharing; [PagedAttention](https://arxiv.org/abs/2309.06180) addresses physical allocation. Neither makes a divergent recurrent state rewindable. [Gufo's October cache report](https://github.com/gufo-org/gufo/blob/761e355807f70606b0c7d498ce937e42b93384a9/docs/cache.md) reports 280.4 vs 2.4 seconds on a reused 101,545-token Qwen3.8 27B second turn. That is a checkpoint hit versus recomputation, not faster cold prefill. SIN already reuses one prefix; the real challenger must win on **alternating branches**.

Start with two roots under a byte cap, not a general server cache. Share only completed pages. Use copy-on-write for partial pages and quantization groups; rejected guesses cannot change a committed scale. Compare single-slot, two roots, then bounded radix reuse on `A→B→A`, early edits and cache pollution. Count priming, eviction and recomputed suffixes. Use exact token comparisons and session isolation; never publish partial branch state. Require the [quality and latency gates](../RESEARCH.md) separately for each intervention.
