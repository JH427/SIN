# SIEVE · Qwen4 native four-bit search with Q8 rescoring

**Research only.** An output layer experiment for VECTOR, CRUCIBLE and TITAN on Radeon 8060S (`gfx1151`, ROCm 7.2). It does not replace SHNF v2 or the original output matrix. There is no `sin chat` or server switch. This is an approximate target, even when every sampled token agrees.

[HIP](../sieve.hpp) · [forced rows](../sieve_probe.py) · [generation](../sieve.py) · [quality](../sieve_quality.py) · [report](report.py)

## Why search twice?

A single full Qwen4 vocabulary projection has 248,320 rows of 2,048 weights. In Q8_0 that is **540,344,320 bytes** of weights. Greedy inference needs the winning ID, not all 248,320 exact scores. Scan a smaller representation, then return to the original weights for a subset:

1. On the GPU, convert each 32-weight Q8 block to symmetric integers −7…7 with an FP16 scale. Round against the stored scale, offset codes by eight, and pack 32 consecutive weights into one 16-byte vector. A 576-byte tile holds 32 of these vectors followed by 32 scales. Two tiles per vocabulary row. Unlike [the earlier offline SH4 layout](../../forge/quant.py), this is lane-major with biased nibbles, not bit planes.
2. Quantize each activation block to signed bytes with a float scale. Group even and odd values so a pair of `sudot4` instructions consumes eight weights. Subtract eight times the sum of activation codes once per block. Accumulate scaled dots in FP32. One wave handles one vocabulary row and shares its weight loads across **one to six input positions**.
3. Keep the existing 256 recall partitions. **Wave** keeps one candidate per wave (2,048 total). **Subgroup** keeps one per eight-lane subgroup (8,192). **Rescue** keeps four per wave (8,192), so nearby high scores can survive together even in the same subgroup. This is not a global top-k. Ties favor smaller IDs.
4. Recompute the selected dots on the original Q8 weights and unquantized activations in the original FP32 strip order. Reduce to one winner per partition for advisory draft recall, then one final ID. The predictor is unchanged; its recall inputs can change. Larger target batches fall back to the original full scan. **The winner outside the shortlist cannot be recovered.** The scratch logit array contains approximate search scores, not a sampling distribution.

The search copy is 286,064,640 bytes. The complete additional allocation including scratch is **286,279,680 bytes**. The full Q8 matrix stays resident. Packing took about 10 ms in the forced run, excluded from steady-state timers. At width one, the Wave shortlist requests another 4,456,448 bytes of original rows and Rescue 17,825,792. These are logical payloads, not measured DRAM traffic or net memory savings.

## Isolated head

![SIEVE GPU head timings](../../../assets/sieve.svg)

[Raw measurements](probe.jsonl). Real hidden rows from the first familiar code fixture. HIP events bracket five consecutive projections and selections, including activation quantization, shortlisting and rescoring for the new arms. One warmup per arm and all six orders per width. Median milliseconds per batch, median paired percentage saved over full Q8. No host transfer, transformer layers, model load or generation in this timer.

| Input rows | Q8 ms | Wave ms | Rescue ms | Wave saved | Rescue saved |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.295 | 1.226 | 1.291 | 46.60% | 43.74% |
| 2 | 2.323 | 1.251 | 1.371 | 46.18% | 40.94% |
| 3 | 2.350 | 1.281 | 1.440 | 45.40% | 38.55% |
| 4 | 2.373 | 1.317 | 1.515 | 44.48% | 36.17% |
| 5 | 2.509 | 1.363 | 1.608 | 45.51% | 35.79% |
| 6 | 2.824 | 1.386 | 1.681 | 50.84% | 40.42% |

## Forced predictions vs actual continuations

Eleven sampled weight rows (22,528 weights) checked against independent Python packing arithmetic. Relative weight L2 error on that sample: 0.11029. The CPU dot with quantized activations agreed with the GPU search score to absolute tolerance 0.0001 on each sampled row. These are implementation checks, not equivalence to Q8.

The [60 familiar prompts](../../heldout/README.md) provide six forced positions each, using the last 128 input IDs at most. The initial four-bit scan and Q8 rescoring are evaluated separately. Hits are winner matches with the full Q8 target. Mean relative logit L2 and KL(Q8 ‖ screen), in nats, apply **only to the unrefined screen**. The rescored shortlist does not define a full distribution.

| Cohort | Screen | Wave | Subgroup | Rescue | Screen L2 | Screen KL |
|---|---:|---:|---:|---:|---:|---:|
| code | 175/180 | 180/180 | 180/180 | 180/180 | 0.10516 | 0.00942 |
| multilingual | 169/180 | 180/180 | 180/180 | 180/180 | 0.09377 | 0.02719 |

[Fresh continuation check on the same fixtures](quality.jsonl): compare ordinary Quad MTP and Rescue MTP on each **complete** prompt for 32 generated IDs, with no early stopping. **30/30 code and 28/30 multilingual continuations matched.** The first differences occurred on output 23 for `multilingual-02` and output 15 for `multilingual-10`. These are two disagreeing requests, not necessarily just two different token IDs. No speed inference from this separate check. The result rules out calling Rescue exact; matching a short forced window is insufficient.

## Full requests

[Raw calls](rescue.jsonl). Same Qwen4-35B-A3B UD-Q4_K_M SHNF v2 image and external Q4_K NextN for all arms, Quad six-bank verifier, draft recall 8,192, early text, draft tail, minimum gap 1, width four. Four familiar inputs capped at 128 IDs; 96 generated IDs ignoring stops. Compare against serial Quad before timing. Warmup triplet, then all six orders. Median decode IDs/s after first ID. Savings are median paired **full** time reductions including prefill, excluding load, packing, tokenization and reference generation. Diverging outputs are not credited as speed improvements. Drift positions here are one-based; raw `first_diff` is zero-based.

| Fixture | Quad | Wave | Rescue | Wave full saving | Rescue full saving |
|---|---:|---:|---:|---:|---:|
| cache | 98.27 | 102.40 | 101.81 | +3.63% | +3.03% |
| story | 69.13 | 73.99 | 71.79 | drift at 9 | +3.64% |
| orders | 115.04 | 119.57 | 118.80 | +2.82% | +2.35% |
| assignments | 127.60 | 132.05 | 131.37 | +2.27% | +1.88% |

**Decision: research only.** Wave changed the story despite 360/360 forced winner matches. Rescue matched all four 96-ID references across warmup and six timed orders. Its full-call savings on these fixtures are below the 5% promotion threshold. This is a small development screen against Quad, not a competitive claim or evidence of a new general speed record. The next larger target is repeated internal projection and expert traffic. Unlike a greedy vocabulary projection, internal layers require all outputs of each active matrix; this shortlist trick does not transfer to them directly.

## Stripe · same budget, different groups

[Replay](../sieve_misses.py) · [miss diagnostics](misses.jsonl) · [bucket oracle](../sieve_buckets.py). Reconstruct each first mismatch on the exact common prefix. With the same hidden row, compare full Q8 against the Rescue shortlist and rank the true winner in the four-bit scan. Both failures reproduced without speculation. The winners were sixth and seventh **in the entire vocabulary**, yet sixth and seventh within their respective local groups. Rescue retained only four per group. The Q8 score differences between the correct and emitted tokens were 0.04666 and 0.05338.

Rather than enlarging the shortlist, distribute neighboring IDs among waves. For block `b`, wave `w`, lane `l`, each thread reads up to four 65,536-ID slabs. Within each slab, change `256b + 32w + l` to `256b + 8l + w`. The CPU test checks each valid ID belongs to exactly one wave and its original recall partition, including the partial final slab. On both reproduced misses the Q8 winner ranked **first** within its striped group. Stripe still rescores 8,192 candidates and has no guarantee of including the Q8 winner.

On the [same 60 prompts](stripe.jsonl), Stripe matched the baseline on **30/30 code and 30/30 multilingual continuations** (1,920 generated IDs). Both original failures informed the design. These are regression fixtures, not a blind quality test. The unchanged Q8 baseline hashes were checked across both runs. Independent prompts, longer outputs and task quality remain open.

[Timing follow-up](ab.jsonl): one warmup pair and two timed pairs in opposite orders. Same four inputs and 96 outputs as above. Compare against the paired control here, not the earlier run. Decode rates in IDs/s; full savings include the prompt.

| Fixture | Quad | Stripe | Full time saved |
|---|---:|---:|---:|
| cache | 98.17 | 101.90 | +3.28% |
| story | 68.97 | 71.65 | +3.56% |
| orders | 114.43 | 118.43 | +2.57% |
| assignments | 126.97 | 130.71 | +1.92% |

Stripe matched all four reference outputs. The paired gains were positive on these fixtures but remained below the [promotion threshold](../../RESEARCH.md). Nothing in this experiment changes the default target.

## Reproduce

From the repository root with the project environment active, a local standard-layout Qwen4 image bundling the matching sidecar, and an idle GPU. Run sequentially. The final command reads the checked-in records and regenerates the chart.

```sh
make sieve
export SIN_STAGED_LOAD=1
python -m experimental.warp.sieve_probe "$FOUR_IMAGE"
python -m experimental.warp.sieve "$FOUR_IMAGE"
python -m experimental.warp.sieve_quality "$FOUR_IMAGE"
python -m experimental.warp.sieve_misses "$FOUR_IMAGE"
python -m experimental.warp.sieve_quality "$FOUR_IMAGE" --stripe
python -m experimental.warp.sieve "$FOUR_IMAGE" --stripe
python experimental/warp/sieve_results/report.py
```
