# TITAN · Qwen4 internal integer matrix engine

**Approximate lab build only.** The original Q8 weights survive conversion byte for byte. Quantized activations, integer products and a different FP32 summation order still change the function. Do not use these panels as a substitute for the exact target verifier. No change to SHNF v2, installed models, serving or tuned defaults.

![TITAN first-token time and greedy agreement](../../../assets/titan.svg)

## Two different jobs

Small decode batches are expensive primarily because they read a lot of weights for very few products. A faster multiply does little if the kernel already spends most of its time moving bytes. In prefill there are enough simultaneous rows to make an entirely different mapping useful.

- **Vector** ([HIP](../titan.hpp), [runner](../titan.py)): a wave owns one output. Two 1,088-byte panels per 2,048-wide row; each panel holds two planes of sixteen signed bytes per lane followed by the original 32 half scales. Use signed `sudot4` on byte groups. One to six active tokens, merged QKV and gate only. The standalone probe also tries widths 8 and 16, not dispatched by the generation path.
- **Matrix** ([HIP](../titan_matrix.hpp), [runner](../titan_wide.py)): one wave owns a 16×16 output tile. One 544-byte weight fragment covers 16 output rows × one 32-code Q8 block. Two signed `wmma_i32_16x16x16_iu8_w32` operations accumulate the 32 inputs per activation byte. Apply the original weight scale and per-row activation scale **after each block**, accumulating in FP32. Shared gate and up reuse the packed activation. Merged QKV/gate results go directly into separate convolution and gate buffers. Every output is computed. Unlike [SIEVE](../sieve_results/README.md) there is no candidate elimination and the vocabulary head is unchanged.
- **Dispatch:** a separate Jet-based library and transient copies in unused Qwen4 descriptors. Matrix path only for aligned batches (16, 32, …, 128). Partial tiles not divisible by 16 use Jet. No panel is bound on the predictor layer. The normal path stays available for both controls and fallback.

For a 32-element activation block `x`, use `d = max(abs(x))/127`, `u = x/d` (zero if d is zero), `q = round(u)`, `r = round(254*(u-q))`. The factor 254 maps half a unit to 127. **Byte** uses `d*q`; **Split** uses `d*(q+r/254)`. **Fine** adds a third signed correction `round(254*(254*(u-q)-r))/254²` inside the parentheses. Combine the first two integer products before scaling, but convert to float before adding the third to avoid integer overflow. **Guard** uses Fine except for the recurrent QKV/gate input, which stays on Jet. Guard is a static choice, not a detector of numerical drift.

**Wide plan:** 30 merged recurrent inputs, 30 recurrent outputs, 10 query and 10 attention output matrices, 120 shared-expert gate/up/down matrices. This does **not** convert routed experts, HC mixers, beta/alpha, attention K/V, NextN, embeddings or output weights. The 200 native copies occupy **1,470,627,840 additional bytes**, verified against every original byte during GPU conversion. Guard uses 170 of these copies. The vector experiment uses another layout of 802,160,640 bytes. Initial Wide runs additionally built the unused vector copy for validation; the final runner skips that allocation. Conversion and verification are outside steady-state timings.

## Small-batch result: no meaningful full-call gain

[Forced rows and isolated costs](probe.jsonl) · [generation calls](calls.jsonl). The vector probe feeds the same first-layer activation to all 30 real input matrices. HIP events include activation conversion and projections, not the rest of the model. Milliseconds for **all thirty** in one sweep; warmup and six arm orders. Width 16 shows why a vector kernel should not simply grow more accumulators.

| Scope | Rows | Jet | Byte | Split | Split time saved |
|---|---:|---:|---:|---:|---:|
| probe | 1 | 3.528 | 3.522 | 3.587 | -1.01% |
| probe | 2 | 3.621 | 3.552 | 3.621 | -0.43% |
| probe | 3 | 3.639 | 3.582 | 3.536 | +3.35% |
| probe | 4 | 3.690 | 3.610 | 3.668 | +0.49% |
| probe | 5 | 3.742 | 3.665 | 3.698 | +1.44% |
| probe | 6 | 4.031 | 3.639 | 4.594 | -13.07% |
| probe | 8 | 5.250 | 3.764 | 11.712 | -122.37% |
| probe | 16 | 11.096 | 14.145 | 40.349 | -263.59% |

On six forced positions at the end of each of 60 familiar prompts (unaltered Jet history), Byte matched **348/360** winners, Split **360/360**. Mean full-vocabulary KL(Jet ‖ candidate) was 0.00546 vs 2.70e-10 nats. Every case compares the actual model outputs, not just the matrix under test.

| 96 outputs | Jet IDs/s | Byte IDs/s | Split IDs/s | Split full time saved |
|---|---:|---:|---:|---:|
| cache | 101.45 | 103.05 | 101.55 | +0.04% |
| story | 72.13 | 67.86 | 72.35 | +0.28% |
| orders | 118.39 | 126.90 | 118.61 | +0.21% |
| assignments | 130.64 | 131.32 | 130.78 | +0.04% |

Byte changed story output 33 and orders output 17 (one-based). Do not count rates for changed outputs as wins. Split agreed with all four serial Jet references but the time differences are too small to promote it.

## Matrix result: faster prompt processing

[Input-only measurements](prompt.jsonl). Milliseconds from one target `forward` to the prompt winner, using the same first rows of a synthetic orders fixture. Only the 30 recurrent input projections use WMMA. A separate forced full-logit check across these overlapping windows matched 231/240 winners for Byte and 240/240 for Split. The equivalent mean KL values were 0.01417 and 2.07e-10 nats.

| Scope | Rows | Jet | Byte | Split | Split time saved |
|---|---:|---:|---:|---:|---:|
| prompt | 16 | 68.618 | 62.855 | 63.169 | +7.50% |
| prompt | 32 | 106.296 | 98.873 | 100.121 | +6.71% |
| prompt | 64 | 181.120 | 164.196 | 166.858 | +8.03% |
| prompt | 128 | 326.010 | 288.509 | 294.647 | +9.65% |

[Wide measurements](wide.jsonl). Same raw orders workload, **16 generated IDs**, Split arithmetic. Jet vs just the 30 recurrent input projections vs all 200. One triplet warmup and six timed permutations. Median first-token milliseconds and median paired time saved. All 42 calls matched serial Jet output. The 30- and 200-matrix plans share the same packed copies.

| Prompt IDs | Jet | Input only | Wide | Wide first saved | Wide full saved |
|---|---:|---:|---:|---:|---:|
| 128 | 324.7 | 294.9 | 267.3 | 18.06% | 13.43% |
| 512 | 1303.2 | 1171.5 | 1065.0 | 18.25% | 16.48% |

[Long run](long.jsonl): 4,096 fresh inputs and 32 outputs, one warmup and two timed pairs in opposite orders. Median time to first token **11.28 → 9.34 s**, full request **11.56 → 9.62 s**. All three pairs matched on IDs. This is one repetitive ledger, not an independent language cohort or competitor comparison.

## Rollout stress test

[Split](quality.jsonl) · [Fine](fine.jsonl) · [Guard](guard.jsonl). For each of the two [familiar cohorts](../../heldout/README.md), concatenate separately encoded entries preceded by two newlines and wrap around. At each entry end, take the last 128 IDs. These windows **overlap**; the fixed size exercises a full tensor tile even for short prompts. Generate 16 IDs, no stops, one alternating pair per window. Check against Jet MTP; confirm Jet hashes remain the same between runs. Time saved to first token includes all pairs; full time saved uses only identical continuations, a selected subset, not an unconditional speed estimate.

| Plan | Windows | Same outputs | First saved | Full saved on matches |
|---|---|---:|---:|---:|
| split | code | 25/30 | 17.31% | 9.07% |
| split | multilingual | 22/30 | 18.49% | 9.74% |
| fine | code | 28/30 | 11.71% | 7.18% |
| fine | multilingual | 30/30 | 11.77% | 6.29% |
| guard | code | 29/30 | 4.98% | 3.11% |
| guard | multilingual | 30/30 | 5.10% | 2.78% |

**No promotion.** Guard changed the fourth output on `code-28`. Fine changed two requests, Split changed thirteen. The changes are not necessarily wrong answers, but they rule out calling any policy exact. These are overlapping development fixtures used to refine the policies, with too few repetitions for the [promotion gate](../../RESEARCH.md). The next question is where FP32 order changes first alter expert routing or recurrent state, not whether the weight packer can preserve more bits.

All screens use Radeon 8060S, ROCm 7.2, Qwen4-35B-A3B UD-Q4_K_M standard SHNF v2 with Q4_K sidecar, one sequence, width four, early text, draft tail, draft recall 8192, minimum gap 1 and tile 128. No prefix reuse. Generation rates after first ID. Full generation timers include prompt and verification, not setup, tokenization, loading, packing or separate reference runs. No cross-engine or universal speed claim.

## Reproduce

From repository root, project environment, local model. Run each GPU command separately. The last script uses the published data, not live timings.

```sh
make -j3 titan
export SIN_STAGED_LOAD=1
python -m experimental.warp.titan "$FOUR_IMAGE"
python -m experimental.warp.titan_probe "$FOUR_IMAGE"
python -m experimental.warp.titan_prompt "$FOUR_IMAGE"
python -m experimental.warp.titan_wide "$FOUR_IMAGE"
python -m experimental.warp.titan_check "$FOUR_IMAGE" --long
python -m experimental.warp.titan_check "$FOUR_IMAGE"
python -m experimental.warp.titan_check "$FOUR_IMAGE" --fine
python -m experimental.warp.titan_check "$FOUR_IMAGE" --fine --guard
python experimental/warp/titan_results/report.py
```

For one raw prompt (`>=128` IDs, or a multiple of 16), `python -m experimental.warp.titan_demo "$FOUR_IMAGE" "$PROMPT" -n 32 --policy guard` runs both serial Quad and the candidate and **always returns the serial text**. This diagnostic is slower than a single call. It reports agreement and the candidate timer separately. It is not an accelerated server.
