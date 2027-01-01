# SPEC III · when should a verifier pay for more drafts?

This screen tests two per-request policies on the existing [CASCADE Wide](../qualify/README.md) runner. The [EVOLVE 0](../evolve/README.md) search chose an initial width and ramp for the whole run. Here the width and ramp stay at 4; decisions depend on the immediately preceding speculative checks. No model training, GPU kernel changes, saved history, cross-request adaptation or automatic promotion.

## Causal controls

The native `Pipeline.stream` still generates every token. Both challengers call the same `Four.forward`, then update proposal settings after a **target** check, not during prefill and not from the independent reference. `h` is the number of matching proposed IDs up to but excluding the first mismatch, `w` is proposals minus `h`. The only target ID a policy reads after that prefix is the correction that the verifier commits. Later speculative target winners are not feedback. The next predictor catch-up and subsequent chained drafts inherit the decision. The target vocabulary, state transitions, rejection, emitted correction/bonus and rollback are unchanged.

- **Wide** is the unwrapped baseline. Initial gap threshold 1.0 and 8,192 fixed proposal rows plus the existing device ring of 4,096 recent candidates. Extend the draft if its winner leads the next distinct token by at least the threshold. The first proposal is always tried when the budget permits it.
- **Brake** starts at debt zero. After each target check set `debt = clamp(debt + 2*max(0,w-1) - 1 - h, 0, 6)`. The next extension threshold is `1 + debt/4`. Excess rejected rows increase caution, while hits and time pay the debt down. The first wrong proposal alone does not raise the threshold. The fixed vocabulary is unchanged. This can raise the fraction accepted by dropping proposals without raising useful output per target traversal.
- **Burst** keeps the gap at 1.0. When a correction is in `[8192,65536)`, expand the fixed proposal prefix through the smallest of 16,384, 32,768 or 65,536 rows covering it, never shrinking an unexpired burst. The change lasts two subsequent target checks; another eligible correction renews the window. Otherwise return to 8,192 rows on expiry. A correction outside the base prefix **may already be in the Recall ring**. This is a demand heuristic, not a proof of a missing row. It adds real head and memory costs even when no new draft is accepted.

## Protocol

Ryzen AI Max+ 395 / Radeon 8060S, gfx1151, one resident Qwen4-35B-A3B Q4_K_M standard SHNF v2 with bundled Q4_K predictor. Sixteen verifier banks, tile 128, early first ID, tail and Recall enabled, 16K capacity. Twelve original [fixed requests](policy.py): four English prose and four multilingual cases are the irregular subset; two code and two regular sequences are controls. No generation is executed as code. Exactly 42 IDs per request, no EOS, no prefix reuse. Separate fresh serial Quad reference per request. Every measured and warmup generation must agree ID by ID. For each challenger check that observed hits, checks and proposals agree with native counters. Require deterministic counters per prompt and arm across all repetitions. A mismatch stops the experiment.

One discarded warm round per prompt, then all six permutations of the three arms, offset by request index. Each arm occupies each position twice. Pair within a round, compute `100*(1 - challenger_ms / Wide_ms)`, collapse six paired percentages to one median per request, then report the median across requests. The 95% intervals use 10,000 whole-request bootstrap resamples (seed 427). Time includes prefill, drafting, Python feedback on the challengers, target checks and corrections, excluding loading, tokenization, serial reference and receipt validation. `first_ms` is through the first ID and `wall_ms` is the complete engine generation. No isolated kernel or cold-start claim.

[Receipts](run.jsonl) contain no generated text or token IDs. `counts` = hits, proposals, target checks, checks wider than the initial width, checks with non-default settings in force (including a possible final check with no draft). Counter totals in the report count each prompt **once**, not seven times. `IDs/check` is `(hits + checks)/checks`, excluding the first prefill ID. The controller is intentionally restricted to fixed-work generation: stop handling and arbitrary continuation histories are not evaluated here. This sample is too small to qualify any policy or gate p95. These cases are now development data.

```sh
# From SIN root, idle exclusive GPU; use an existing compatible local image.
make warp-wide
SIN_STAGED_LOAD=1 .venv/bin/python -B -m experimental.warp.spec3 "$FOUR_IMAGE"
# CPU only, using the included receipts
python3 -B -m experimental.warp.spec3.report
python3 -B -m unittest experimental.warp.spec3.test_spec3
```

## Results · keep Wide

All **252/252** speculative generations (including warmups) matched the corresponding fresh serial references, **10,584/10,584 IDs**. The policies were active, but neither demonstrated a full-request win. Positive savings mean faster. Intervals are exploratory because the number of prompts is small.

| Requests | Arm | Accepted / proposed | Checks | IDs/check | Paired full saving [95% interval] | Wins |
|---|---|---:|---:|---:|---:|---:|
| 8 irregular | Wide | 144 / 373 (38.61%) | 184 | 1.783 | reference | — |
| | Brake | 142 / 347 (40.92%) | 186 | 1.763 | +0.17% [−0.05, +0.80] | 6/8 |
| | Burst | 148 / 369 (40.11%) | 180 | 1.822 | −0.54% [−0.97, +2.57] | 3/8 |
| All 12 | Wide | 271 / 514 (52.72%) | 221 | 2.226 | reference | — |
| | Brake | 269 / 488 (55.12%) | 223 | 2.206 | +0.10% [−0.01, +0.37] | 7/12 |
| | Burst | 276 / 510 (54.12%) | 216 | 2.278 | −0.29% [−0.72, +2.25] | 5/12 |

| Subset | Requests | Brake full saving | Burst full saving |
|---|---:|---:|---:|
| English prose | 4 | +0.01% | −0.80% |
| Multilingual | 4 | +0.66% | +1.07% |
| Code | 2 | −0.01% | −0.37% |
| Regular sequences | 2 | +0.11% | +1.51% |

**Acceptance alone is misleading.** On the eight irregular cases Brake reduced the number of proposals by 26 but lost two accepted IDs. Burst reduced target checks by four while its expanded prefix was in force on 79 of 180 checks. Even though Burst produced more verified IDs per traversal, the median paired latency did not improve. The four multilingual prompts alone saw three fewer checks with Burst, but only two individual latency wins. Future work would need to identify cheap, reliable coverage misses rather than simply paying for a larger prefix after corrections. No default change.
