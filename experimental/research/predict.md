# 02 · Predict the value of the next proposal

**Recommendation:** estimate the probability that the entire proposed prefix survives. Treat width zero as a first-class action. Do not buy a new trained drafter until the measured verifier can use it profitably.

## What changed in the literature and reference engine

[DISCO](https://arxiv.org/abs/2405.04304) makes lookahead dynamic rather than committing to a fixed number of guesses. That is useful for an autoregressive draft: stopping saves both the next draft step and verification work. For [DFlash](https://arxiv.org/abs/2602.06036), a target-conditioned diffusion drafter emits a block in one pass. Cutting its output **after** that pass mainly saves target work. These two decisions need separate cost models. [EAGLE-3](https://arxiv.org/abs/2503.01840) is another distinct option: an autoregressive feature-conditioned model, with target feature extraction and potentially different vocabulary mapping costs.

The [December llama.cpp implementation inventory](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/speculative.md) now distinguishes several ways to recover left-to-right consistency from parallel proposals:

| Method | Information added | What SIN would need |
|---|---|---|
| [DFlash 2](https://inco.ai/blog/dflash2/) | Local convolution and a selector over candidates, not independent argmax at each position | A trained selector and block-compatible checkpoint. The authors' 4.27 → 6.79 acceptance-length example is a top-16 **oracle**, not deployed speed. |
| [DSpark](https://arxiv.org/abs/2607.05147) | A low-rank Markov dependency within the block plus confidence-based scheduling | Chained head, confidence calibration, trained weights. The paper's 60–85% per-user gain is over MTP-1 at matched throughput in DeepSeek-V4 live serving, not over batch-one greedy on an APU. |
| [LiLiCorr](https://arxiv.org/abs/2608.20530) | Jointly represents top-k alternatives and scores compatibility across positions | Candidate scorer and matching draft; measure extra vocabulary reads, top-k and selection. No reason to assume those are cheap on shared memory. |

These are not flags that convert Qwen3-0.6B into a feature-conditioned head. A Qwen3-8B EAGLE-3 checkpoint listed upstream is a plausible **external control** after confirming target revision, tokenizer, layer indices, conversion, license and memory. A similarly sized MoE draft is not necessarily compatible with **Coder**. The upstream [synthetic acceptance mode](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/speculative.md#synthetic-acceptance) bypasses true acceptance; exclude it from all generation comparisons.

## A concrete policy hypothesis for SIN

[Today](../../qwen/policy.py) two plain steps calibrate cost; source and suffix hits have priority, neural width grows or shrinks after streaks, and an expensive lane cools down after observations. The first neural sample is excluded from the steady estimate. That makes the estimate less noisy but cannot recover startup cost on a short answer. [The initial race](../README.md) also combines source access with adaptation. It does **not** isolate the value of the controller.

For `k` proposals and prefix survival `s_i = P(first i guesses all match)`, expected emitted count away from EOS is `1 + Σ s_i`. A third guess that is often right **after a wrong second guess** adds no value. At the margin, add position `i` only when its estimated additional cost is less than `s_i × current expected seconds/output`. Compare the resulting whole round against plain and fixed lanes too. At EOS or the output cap use realized emitted counts. Never fit survival to unobserved suffixes as if they were verified.

Example, not a benchmark: with conditional hit rates 0.8, 0.7, 0.6 the survival probabilities are 0.8, 0.56, 0.336. Expected emissions are 2.696, not 3.1. On the [Coder payload model](sparse.md), a four-position pass without cross-token expert reuse could already cost 2.71 ordinary traversals, leaving **nothing** for a neural drafter. Dense weights have no such expert-union term.

For an unused draft, estimate catch-up from missing prompt positions. If a lane saves `d` seconds per emitted token once active and catch-up costs `F`, it needs more than `F/d` remaining tokens even with stable acceptance. Skip when `d ≤ 0`; treat the request cap as an upper bound, not a promise. CPU suffix and explicit source lookup have different costs. A source match supplies guesses, not evidence that the edit should be copied.

## How to falsify it

Use a development-only randomized width sweep including zero. Separate fresh files, near copies with a changed identifier, repeated boilerplate, divergent edits, novel prose and tool JSON. Split repositories before tuning. Compare ordinary, fixed, adaptive without source, source-only and adaptive with source at matched residency and again with unused allocations removed. Account for tokenizing and indexing on the first request; amortize only across a declared session. Compare survival calibration by position, wall time, stalls and greedy IDs. Stop if the controller cannot beat the better development-selected static baseline on held-out tasks. The full [promotion rule](../RESEARCH.md) applies even when acceptance rises.
