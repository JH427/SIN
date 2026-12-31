# GHOST II · dynamic vocabulary coverage

The [learned pilot](../learned/README.md) was limited to 255 concrete IDs. Can a short, continually refreshed vocabulary actually contain the successors a better predictor needs? Before fitting anything else, separate **availability** (which IDs can be proposed?) from **selection** (will a predictor choose them?) and **cost** (can it do so faster?). This study measures the first question only.

[Fixed protocol](PLAN.md) · [Synthetic cases](cases.py) · [Per-prompt counts](coverage.jsonl) · [Offline analyzer](report.py)

![NextN preservation heatmap](../../../assets/ghost-pool.svg)

## Decision · no training or promotion

**None of 35 policy/budget pairs passed both predeclared conditions in every domain.** The test required a ceiling ≥1.10× NextN and retention ≥99% in each domain, using point estimates. Structured generation was already at 3,835 / 3,840. Even an unrestricted four-offset oracle can gain at most five prefix IDs there. That part of the screen cannot distinguish useful policies at saturation; keep the failure on record rather than lower the bar after looking. This is not evidence against faster execution at equal coverage.

The table shows the 32,768-ID Blend diagnostic on the Radeon 8060S. Each domain has 960 overlapping roots, hence at most 3,840 prefix IDs. All 120 target replays agreed with ordinary serial generation (4,320 ID comparisons). No candidate policy generated those outputs.

| Domain | NextN prefix | Blend ceiling | Ceiling / NextN [95% interval] | Preserved | Retention [95% interval] |
|---|---:|---:|---:|---:|---:|
| Code | 3,013 | 3,816 | 1.27 [1.19, 1.36] | 3,011 | 99.93% [99.79, 100] |
| Structured | 3,835 | 3,840 | 1.001 [1.000, 1.004] | 3,835 | 100% [100, 100] |
| Prose | 1,193 | 3,761 | 3.15 [2.82, 3.49] | 1,187 | 99.50% [98.83, 100] |
| Multilingual | 1,310 | 3,478 | 2.65 [2.30, 3.11] | 1,299 | 99.16% [98.46, 99.69] |
| **Pooled** | **9,351** | **14,895** | **1.59** | **9,332** | **99.80%** |

- **Smallest interesting budget outside saturation:** both Logits and Blend first pass the point criteria across code, prose and multilingual together at 32,768 IDs. Logits preserves 9,331 pooled versus Blend's 9,332. Neither has established ≥99% retention with statistical confidence across domains. Test the simpler ordering before paying for the ring.
- **Pooled data hide losses:** Blend at 16,384 retains 99.52% pooled but 98.40% multilingual. Blocks at 65,536 retains 99.3% pooled but 95.88% multilingual. Oversizing numeric prefixes does not solve token coverage uniformly.
- **Structured sequences:** History with just 1,024 entries contains all four true successors at every root on these templates. That says nothing about the ability to pick those IDs. A new study should test cost at equal acceptance against strong practical NextN, not demand more matches than exist.

The next discriminating test is actual constrained NextN selection and end-to-end cost on fresh prompts. The filtered counts above do **not** warrant building a new learned head, or claiming that 13.2% of the vocabulary gives 99.8% generation accuracy or any speedup.

## What the numbers mean

These are raw 36-ID completions, not chats. The 120 new synthetic prompts have no exact string overlap with either split of the learned pilot. There are 30 code tasks (Python, JavaScript and Rust), 30 structured sequences, 30 English prose openings and 30 questions across Spanish, French, German, Japanese, Chinese and Arabic. Closely related templates and languages are not independent populations. Do not extrapolate to unrestricted production traffic.

For each prompt the frozen Jet target emits 36 greedy IDs without early stopping. At root `i` (0 through 31), the live winner `y[i]` is already known. The target just scored that token, **not** its successor. Use those scores and the available history to freeze each ordered candidate set. Obtain four full-vocabulary NextN guesses, without a gap stop or restricted draft vocabulary. Replay the true next input on the following step, replacing provisional draft history. Only after four further target steps do we score that snapshot against `y[i+1:i+5]`. Serial generation without any predictor must match the whole target sequence for the record to be emitted.

For a root let `n` be NextN's consecutively correct prefix length (0–4) and `c` the count of consecutive true successors present in a candidate set, up to the first missing one (0–4). The same set is held across all four offsets. A correct ID after a missing one does not count.

- **Ceiling** `sum(c)` is how many prefix IDs a perfect chooser could recover from that set. Ratio = `sum(c) / sum(n)`. This is hindsight, not an algorithm.
- **Preserved** `sum(min(c,n))` counts the already-correct NextN prefix IDs that survive filtering its existing decisions. Retention = `sum(min(c,n)) / sum(n)`. This is not the behavior of rerunning a constrained predictor: it might change a wrong decision and recover, or change the subsequent history.
- **Complete** counts roots with all four truth IDs available. The compact arrays in each JSON line contain `[ceiling, preserved, complete]` at increasing budgets from 1,024 to 65,536. `nextn` is the matched prefix count for that prompt. No IDs, logits, activations, private inputs or fitted parameters in the records.
- Roots overlap, so the 3,840 roots are not independent requests. The analyzer draws 5,000 paired resamples of 30 **whole prompts** with replacement within each domain (seed 427) and reports percentile 95% intervals on ratios of sums. Descriptive, not multiplicity-adjusted or promotion evidence. Pooled ratios aggregate counts, not per-domain percentages.

## Candidate order

Use the first `K` **unique** IDs in each ordering, keeping the first appearance, then backfill with unused token IDs in ascending numeric order. Seven budgets, powers of two from 1,024 to 65,536. The fixed target head has 248,320 rows. No policy changes the target or rewrites its logits.

| Policy | Priority before numeric fill |
|---|---|
| Prefix | None. Numeric tokenizer order is not a frequency ranking. |
| History | Prompt and committed output, including the live winner, newest first. |
| Blocks | History, then 256 winners per scored target row, newest row first, at most 16 rows. |
| Logits | History, then the current target row's best 8,192 IDs. |
| Blend | History, IDs 0–255, current top 256, block winners, then remainder of current top 8,192. |

Block `b` competes over IDs with `(id / 256) % 256 == b` using integer division, mirroring the target's first reduction. Sort winning IDs within a row by decreasing target score, using the lower ID on ties. Apply the same rule to current top logits. Only the last prompt winner and subsequent committed rows supply scores. Blocks is related to Draft Recall but **not** its runtime slot layout: here the CPU reconstructs, sorts and deduplicates block winners, excluding rejected speculative rows. The diagnostic transfers a whole FP32 vocabulary row to the host at every root. Its candidate construction is explicitly not a proposed hot path.

## Reproduction

Offline, from the root, Python 3.11+ with no model or ROCm required:

```sh
python3 -B -m experimental.warp.pool.report --svg pool.svg > summary.json
```

For a fresh collection, activate the SIN environment on a compatible Strix Halo machine with ROCm and G++. Set `FOUR_IMAGE` to the standard local Qwen4-35B-A3B UD-Q4_K_M SHNF v2 image with Q4_K sidecar. Run on an idle GPU:

```sh
make ghost-pool
SIN_STAGED_LOAD=1 python -m experimental.warp.pool "$FOUR_IMAGE" > local-pool.jsonl
python -m experimental.warp.pool.report local-pool.jsonl > summary.json
```

The runner accepts only the image path. No training, checkpoint writes or network requests. `make check` compares the C++ partial selection against a full-sort oracle, checks ordered deduplication and rank backfill, validates the archived counts and reproduces the chart.
