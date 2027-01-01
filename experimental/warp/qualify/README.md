# WARP qualification · CASCADE Wide

**Lab only.** [Frozen candidate and decision rules](PLAN.md). The standard `sin` commands, libraries and profiles do not select this kernel. The WARP runner has a separate opt-in `wide` arm using the same 16 banks and draft settings as IGNITION. It changes Q8 non-gated prefill reductions on groups of sixteen positions when the tile has at least 32 positions. It is not a new predictor and does not change the reduction tree.

```sh
make warp-wide
export SIN_STAGED_LOAD=1
.venv/bin/python -m experimental.warp "$FOUR_IMAGE" 'Explain how to check that merging two sorted streams preserves the relative order of equal keys, using an example with three repeated keys in each input and one empty stream.' --arm wide -n 48 --check
```

Use an already verified Qwen4 35B SHNF v2 with bundled Q4_K predictor, gfx1151 and a configured checkout. This is raw completion, not chat. `--check` compares against serial Quad with the tokenizer's real stop IDs and **does not** include the serial pass in `wall_ms`. The runner shares weights across libraries but allocates two workspaces. No weights, tuning profiles or service settings are written.

## New inputs

Each request had a discarded pair and five measured pairs, with first arm alternating within and across requests. Paired percent savings use the median within request and then across requests. Intervals resample requests 10,000 times, not the five repetitions as five independent samples. `first` is through the first generated ID; `wall` includes the remaining generation and draft overhead. No prompt caching, model loading or tokenization in either timer. Positive is faster. All timing cohorts use fixed counts and no EOS. The two prior Wide benchmarks are **not** included in these statistics.

| Cohort | Input IDs + output | First ID saved | Full time saved (95% interval) | Full wins |
|---|---:|---:|---:|---:|
| [Multilingual prose](language.jsonl) | 22–74 + 32 | 0.32% | 0.07% [−0.04, 0.78] | 18/30 |
| [Programming tasks](code.jsonl) | 36–62 + 24 | 4.54% | 1.80% [1.70, 2.03] | 30/30 |
| [Structured records](structured.jsonl) | 180–402 + 12 | 6.09% | 5.22% [5.11, 5.26] | 30/30 |
| [Library modules](tail.jsonl) | 64 + 4 | 6.20% | 5.03% [4.95, 5.14] | 200/200 |

![Wide first-ID and full-call savings](../../../assets/warp-qualification.svg)

All 1,080 calls across the first three cohorts matched all **24,480** serial output IDs. The per-request speculation counters also agreed. Only 12 of 30 language prompts reached the wide dispatch. The structured result is a fresh-prefill win on synthetic sequences, not a gain in steady-state decode or a task-quality measurement.

### Tail latency and release decision

One further cohort: 200 distinct modules sampled from the local CPython 3.14.9 standard library, [file digests](modules.json). For each, tokenize the first 8,192 characters, then use the central 64 IDs. Reject duplicate token windows. Text is data only; no module source or generated replies in the receipts. Reproduction requires the pinned library contents. The diagnostic measures 200 different inputs from one project, **not** 200 independent repositories. Repetitions are not independent requests.

All 2,400 generations here matched (9,600 IDs), bringing the total to **3,480 calls and 34,080 IDs** across the four cohorts. Nearest-rank p95 of per-request medians: first ID **191.02 → 178.79 ms**, full **251.21 → 240.81 ms**. This cohort passes the median and p95 guards; it barely clears the 5% point threshold, with the lower interval endpoint below 5% but above zero. Do not transfer its p95 result to other cohorts.

**Hold the general WARP release.** Code and language miss the full speed threshold. Only the module cohort has enough inputs for its within-corpus tail diagnostic. Neither the other p95 checks nor cross-project generalization is established. These results qualify Wide for explicit experimental use, not automatic dispatch, a new stable release, or a comparison against other engines.

## Failure and boundary checks

[Edge records](edge.jsonl) cover 56 completed calls (2,062 IDs), eight cancellations after seven IDs and the immediate next call. Inputs around 32 and 128, generations up to 192 IDs, three first-occurrence stop sets, restart with 17 generated IDs appended, and perturbed draft proposals. The perturbation is not guaranteed to be wrong; the separate forced audit below constructs known rejected suffixes.

For that audit, advance IGNITION and Wide separately over a 16,384-ID forced history. At positions 2,049, 4,098, 8,195 and 16,255, IGNITION consumes just one real token while Wide consumes it followed by 15 deliberately incorrect tokens. Commit only the real token and overwrite the discarded branch with 3 then 125 real IDs. Compare full logits, ordered expert indices and the final recurrent bank after each replacement window. All eight digest comparisons passed: **127,139,840 FP32 logits**, 20,480 ordered routing rows and 503,316,480 bytes of live recurrent state. The last comparison ends at 16,384. This tests the target's overwrite behavior, not unobserved positions or the contents of every byte of the KV cache.

## Reproduce

```sh
# Serial; only on an idle machine. make cascade adds the instrumented builds.
make cascade
export SIN_STAGED_LOAD=1
for case in language code structured tail; do
  .venv/bin/python -m experimental.warp.qualify "$FOUR_IMAGE" "$case" || exit 1
done
.venv/bin/python -m experimental.warp.qualify.edge "$FOUR_IMAGE"
# CPU only, using the checked-in records
make warp-report
```

`make warp-gate` checks the same evidence and deliberately returns nonzero if the general performance screen is not established. A trusted release review, independent quality checks, external controls and startup measurements remain separate. No check publishes a build.

## SURGE · partial prompt tiles

A separate prefill experiment. While Wide groups sixteen rows at a time on calls of at least 32 inputs, SURGE uses the same four-output by eight-position reduction for every complete group of eight on eligible non-gated Q8 projections with at least 16 inputs. No rows are padded. The remaining zero to seven positions use the original short dispatch. Selection is by shape, **not** prompt semantics: a full 16-row verification can also take this path. Compare against **Wide**, not IGNITION. Do not add percentages from the two experiments.

```sh
make surge
SIN_STAGED_LOAD=1 .venv/bin/python -m experimental.warp.qualify.surge "$FOUR_IMAGE"
python3 -B -m experimental.warp.qualify.surge_report
```

[Data](surge.jsonl). Separate instrumented builds: 19 successive tiles from 3 to 128 rows, 957 rows total. Logits, ordered routes and final live banks agreed at each tile. The uninstrumented test uses 12 synthetic record slices, one per size, with 16 output IDs. One excluded pair plus four alternating measured pairs per size. All 120 calls agreed with serial Quad (1,920 IDs) and each other on speculation counters. Positive is faster.

| Input IDs | First ID saved | Full time saved |
|---:|---:|---:|
| 16 | 4.66% | 1.44% |
| 19 | 4.61% | 1.55% |
| 23 | 3.54% | 1.35% |
| 24 | 11.89% | 3.77% |
| 29 | 10.72% | 4.77% |
| 31 | 9.07% | 4.32% |
| 32 | −0.25% | 0.05% |
| 40 | 6.18% | 2.97% |
| 47 | 5.38% | 2.51% |
| 56 | 5.26% | 3.22% |
| 127 | 0.82% | 0.59% |
| 128 | −0.18% | −0.12% |

The effect is concentrated where extra groups of eight avoid the old fallback. No measured size cleared 5% on the full request. Leave outside the Wide candidate. This is a shape screen, not a set of independent cohorts.

## EVOLVE KERNEL · integrated panel 12

The [isolated search](../kernel/README.md) picked two output rows × eight prompt positions, 256 threads. It lost on some narrow shapes. As an exploratory follow-up, test this geometry only on bulk Q8 non-gated projections with 2,048–8,192 output rows and 2,048–4,096 input channels. Keep Wide for the other projections. These cutoffs are **post hoc**. They are not the original search or a claim of blind selection. Both geometries cover 16 output rows per block. The integrated code uses the existing templated `shared_outputs` body with the new geometry; the isolated search used a specialization with flat accumulators. Do not assume identical compiler output.

```sh
make panel12
SIN_STAGED_LOAD=1 .venv/bin/python -m experimental.warp.qualify.surge "$FOUR_IMAGE" panel12
python3 -B -m experimental.warp.qualify.surge_report
```

[Records](panel12.jsonl). The same 957-row instrumented gate as SURGE passed, covering 237,642,240 FP32 logits, 38,280 ordered expert rows and 1,195,376,640 bytes of final recurrent banks. Then take the final 256 IDs of each of 12 familiar [TITAN II fixtures](../titan2/cases.py) in order. Generate 16 outputs without prefix reuse. Each case has one warmup and four opposite-order measured pairs. All 120 calls agreed with the serial reference (1,920 IDs), with equal speculation counters. **Reject**: median saving vs Wide was −0.88% through first ID and −0.66% full, losing on all 12 prompt medians for both metrics. Isolated projection timing did not predict integrated latency.
