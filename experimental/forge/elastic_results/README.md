# Elastic verification: when does a longer draft pay?

**Research build only.** `make elastic` adds two libraries with 16 recurrent-state slots. Normal `sin run`, `sin chat`, HTTP and tuned profiles retain six slots and their existing draft width limits. No new model, altered weights or persistent state is required.

### Why sixteen slots?

Speculative generation consumes one known token and proposes up to *w* more. The target scores all *w* + 1 inputs in one pass, then emits the matching prefix plus a correction or bonus. The first input is always consumed, so it can replace the starting recurrent state. Every later input needs a separate rollback point: an incorrect token near the front must not overwrite the state we need when we reject the suffix. A 128-row **prompt** tile does not imply support for a 127-token **draft**.

The expanded verifier has space for a 15-token draft plus the known token. Each extra bank costs 30 layers × 32 heads × 128 × 128 FP32 values = 60 MiB. The additional ten banks cost **600 MiB** on both 35B models. The comparison program keeps two workspaces and one set of weights resident. It never swaps layouts under an existing state pointer.

### Policy

- Start at width four. Count only full, completely accepted windows. After three consecutive successes raise the ceiling by four, then by four after each further success: 4 → 8 → 12 → 15.
- Start over at four after a rejection or an incomplete window, including an early confidence cut. Respect the output budget and stop tokens. Neither the confidence gap nor the acceptance streak bypasses target verification.
- A new request starts at four even after prefix reuse. A close or failed generation does not publish a cache entry.

The reference arm is the original six-bank Quad at fixed width four. This measures **the combined policy and workspace change**; it does not isolate the cost of the extra banks. For that comparison, use `--ramp 0` to run the 16-bank engine with a fixed ceiling of four.

### Development screen

Radeon 8060S, ROCm 7.2, stock Qwen3.6-35B-A3B UD-Q4_K_XL and Qwen4-35B-A3B UD-Q4_K_M with external Q4_K NextN, standard SHNF v2. Four familiar raw completion fixtures: a Python LRU cache, a story opening, a synthetic order list and repeated indexed assignments. Inputs truncated to 128 IDs; **256 output IDs forced**, including through any EOS. Empty stop set, tile 128, early text, draft tail, draft recall with 8,192 fixed IDs, minimum gap 1, no prefix cache. Compare every sequence to serial greedy before recording a row.

| Model | Fixture | Fixed IDs/s | Elastic IDs/s | Target calls | Extended | Full time saved |
|---|---|---:|---:|---:|---:|---:|
| qwen35moe | cache | 111.91 | 112.46 | 75 → 73 | 2 | +0.31% |
| qwen35moe | story | 78.70 | 78.81 | 123 → 123 | 0 | +0.08% |
| qwen35moe | orders | 118.56 | 119.70 | 68 → 68 | 0 | +0.65% |
| qwen35moe | assignments | 123.22 | 121.61 | 59 → 59 | 2 | -1.40% |
| qwen4exp | cache | 109.04 | 109.60 | 69 → 66 | 4 | +0.33% |
| qwen4exp | story | 66.47 | 66.62 | 130 → 130 | 0 | +0.18% |
| qwen4exp | orders | 116.78 | 117.92 | 61 → 59 | 5 | +0.72% |
| qwen4exp | assignments | 130.22 | 147.09 | 52 → 33 | 15 | +9.64% |

[Qwen3.6 samples](qwen36.jsonl) · [Qwen4 samples](qwen4.jsonl) · [offline report](report.py)

One warmup pair (turn 0), then two timed pairs in opposite orders. Rates are medians over the two runs, measured after the first ID; complete time savings are median paired reductions including prompt processing but not initialization, tokenization or HTTP. Negative savings mean slower. Target calls exclude prompt construction. Each target check yields one non-draft ID in addition to accepted proposals, so fixed calls = 255 − hits. Extended counts only checks that actually verify more than four proposals, not every increase in the ceiling.

Only the Qwen4 indexed assignments cleared a 5% full-call improvement in this small screen. On the same fixture Qwen3.6 verified two extended windows but did **not** reduce its number of checks. Spending extra time on rejected proposals can lose even when all final IDs agree. Changes under 1% should not be distinguished from noise here. This is not a reason to change normal serving defaults or to claim a competitive win.

### Longer follow-up

On the [same Qwen4 assignments fixture extended to 1,024 outputs](long.jsonl), median decode went from **130.40 to 151.04 IDs/s** and median paired full-call time fell **13.07%**. The adaptive verifier used 118 target calls rather than 206, including 63 extended checks. It accepted 905 of 912 proposals. All six calls including warmups matched the 1,024-ID serial sequence. This follow-up deliberately selected the most favorable case; it is not a second independent prompt or an estimate for general code generation.

### Correctness

The 48 speculative calls in the short screen generated 12,288 IDs, each sequence equal to its own serial reference. SHA-256 is over the standard Python JSON rendering of the ID list, not text or logits. The comparison is within SIN; it does not imply agreement with another engine.

[Separate rollback results](verify.jsonl) matched the serial target at all six widths per model. Each deliberate rejection test forced the first proposal wrong in 30 consecutive windows, with 345 proposals and zero hits. Eight stop-ID boundaries per model passed. Closing an interrupted stream left no reusable state, then a complete retry made the next call reuse 112 prompt positions. These are targeted checks, not exhaustive state equivalence.

### Reproduce

Use the project's Python environment from the repository root. Run GPU jobs sequentially. The validation script separately exercises widths 6, 7, 8, 11, 14 and 15 without confidence cuts, deliberate rejections, stops and cancellation with a reusable prefix. It uses a 65,536-ID draft prefix without recall, since recall is incompatible with a reusable prefix.

```sh
make elastic
export SIN_STAGED_LOAD=1
python -m experimental.forge.elastic "$HYBRID_IMAGE" --count 256 --pairs 2
python -m experimental.forge.elastic "$FOUR_IMAGE" --count 256 --pairs 2
python -m experimental.forge.elastic "$FOUR_IMAGE" --only assignments --count 1024 --pairs 2
python -m experimental.forge.elastic_verify "$HYBRID_IMAGE"
python -m experimental.forge.elastic_verify "$FOUR_IMAGE"
python experimental/forge/elastic_results/report.py
```
