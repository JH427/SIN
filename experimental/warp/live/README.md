# GHOST III · live candidate selection

Does the [GHOST II](../pool/README.md) Logits 32K policy improve full calls when it actually drives NextN? This is a separate, opt-in Qwen4 experiment. It does not change `sin`, normal model loading, target precision, persistent SHNF, installed tuning or the default predictor. No training. The target still scores all 248,320 IDs. As with any proposal restriction, draft decisions and gap stops can change.

[Pre-measurement plan](PLAN.md) · [Cases](cases.py) · [Calls](screen.jsonl) · [Memory experiment](access.jsonl)

## Reproduce

Use the repo root and an activated SIN environment on idle gfx1151 with ROCm and a standard local Qwen4-35B-A3B UD-Q4_K_M SHNF v2 image with the Q4_K sidecar. Set `FOUR_IMAGE` to that file. Run sequentially. The summary of the archived screen needs neither a model nor ROCm.

```sh
make ghost-access  # includes ghost-live, Jet, Quad, Elastic and IGNITION
SIN_STAGED_LOAD=1 python -m experimental.warp.live "$FOUR_IMAGE" > local-live.jsonl
python -m experimental.warp.live.report local-live.jsonl
SIN_STAGED_LOAD=1 python -m experimental.warp.live.access "$FOUR_IMAGE" > local-access.jsonl
# Offline:
python3 -B -m experimental.warp.live.report
```

## Implementation and controls

1. The `SIN_LIVE` specialization is a Jet verifier with a separate `live_step` entry point. Each experiment starts from reset, with **one** early prompt tile of at most 128 IDs. The initial target winner is scored in row zero. Later, the predictor catch-up length `n` names the committed prefix of the last verification tile. Use logits row `n−1`, not the last speculative row. The committed target input and its true successors overwrite provisional history. Read only through the live winner. No snapshot or cross-request reuse.
2. At the first proposal of each check, keep all history IDs plus the 8,192 best IDs from that target row. Four GPU histogram passes select the FP32 cutoff by radix, with signed zero normalized. Ties go to lower IDs by prefix count. A bit set deduplicates the union. Fill to exactly 32,768 unique IDs with the lowest unused IDs, then emit in ascending token order. The union fits before fill by construction. The selection and history stay on device during live generation. Separate **untimed** verification deliberately reads buffers to the CPU.
3. Reuse this fixed pool for the chain, including any draft-only successors. Read Q8 rows directly from the existing sidecar projection in ID order. Keep its FP32 reduction order, compute the gap over the unique shortlist, then remap the winner to tokenizer space. Only the full target commits output. Additional device pool state: 232,564 bytes. This reference favors auditability over launch count; in particular its small histogram-bin and tile-offset scans are serial on the GPU.
4. [Verification](verify.py) compares the actual GPU set to a full host sort on four synthetic distributions (ties, signed zero, negatives and a full-length history allocation) and six target positions: the prompt, then committed lengths 1–5 with replacement of provisional suffixes. All four proposal steps per position are replayed into the full predictor with identical inputs, **not** independently generated chains. Each 32K output vector must match the selected full-vocabulary logits byte for byte. Additional checks cover short budgets, perturbations, stop handling and cancellation followed by another request. Perturbation is not a guaranteed rejection.

## Timing protocol

12 synthetic prompts distinct from both earlier GHOST splits; three per domain. Generate 48 greedy IDs without EOS stops or prefix caching. Warm each arm once per prompt, rotate starting positions across prompts, then use two opposite-order timed rounds. Same resident model, single GPU, no overlapping requests. Measure prompt processing through completed output, including draft selection, verification and rejected work; exclude loading, tokenization, reference generation, output checks and the standalone diagnostics. Each arm must reproduce all serial Quad IDs, and repeated calls must have stable acceptance. Quad/Jet and Elastic/IGNITION must agree on the Recall acceptance counters within the same bank count.

Width starts at four. All arms use gap one, historical predictor tail and early prompt emission. `full`, `prefix32`, `prefix64`, `recall` and `live` use Jet (six banks). The prefixes are 32,768 or 65,536 IDs. `recall` uses 8,192 plus 4,096 ring slots, not necessarily unique. `quad`, `elastic` and `ignition` use this same Recall policy on their respective builds; the last two have 16 banks and can grow the draft width. They are distinct end-to-end controls, not isolated vocabulary changes.

`wall` and `first` are milliseconds. Report median of per-prompt two-run means. For savings, calculate `100 × (1 − live / control)` within each timed round, average within prompt, then take the median. Wins compare prompt means. Negative savings mean Live took longer. Totals count one round over 12 prompts. Paid proposals include censored suffixes, not necessarily rejections. Checks = 47 minus accepted proposals per request; first output comes from prompt processing. This short screen is not a release gate, sustained benchmark or comparison against external engines.

## Radeon 8060S results

**Do not promote.** The live arm won against unrestricted NextN on all 12 prompt means but lost to Jet Recall and IGNITION on eight each. Relative to Jet Recall it accepted six more proposals over 12 requests, avoiding six target checks. That was insufficient to establish an overall improvement. Isolated pool construction took 216 µs per build on one real row (median of seven warmed batches of 40, host launch through synchronization). The 32K projection also scores more rows than Recall. No attribution of the end-to-end difference to either component alone.

| Arm | Full ms | First ms | Accepted / paid | Checks | Live saving vs arm | Live wins / 12 |
|---|---:|---:|---:|---:|---:|---:|
| Jet full | 650.84 | 60.27 | 353 / 539 | 211 | +12.56% | 12 |
| Jet prefix 32K | 643.68 | 60.09 | 317 / 593 | 247 | +1.86% | 8 |
| Jet prefix 64K | 599.52 | 59.82 | 326 / 585 | 238 | +2.18% | 11 |
| Jet Recall | 571.93 | 60.68 | 345 / 538 | 219 | −1.50% | 4 |
| **Jet Live** | **568.30** | **60.95** | **351 / 544** | **213** | — | — |
| Quad Recall | 591.07 | 60.05 | 345 / 538 | 219 | +2.12% | 10 |
| Elastic Recall | 583.67 | 61.59 | 351 / 550 | 213 | +2.05% | 10 |
| IGNITION Recall | 569.51 | 61.64 | 351 / 550 | 213 | −1.34% | 4 |

The pooled median of prompt times is slightly lower for Live than Jet Recall, **but the paired result is a loss**. The middle prompts need not be the same in the two rankings. Live's median paired savings versus Jet Recall were −2.52% code, −2.01% structured, +1.87% prose and −1.01% multilingual. Three prompts per domain cannot establish a routing policy. All 288 warmup and timed calls matched serial Quad (13,824 output ID comparisons). All 786,432 audited proposal logits matched the corresponding full-head rows exactly. Those comparisons do not guarantee identical draft choices under restriction.

## Should we gather the weights?

The [isolated memory control](access.py) uses the first prompt in each domain. Hold the real first proposal activation and pool fixed. Compare the live indexed kernel against copying those exact rows into a temporary 68 MiB Q8 buffer followed by the dense kernel. Check every final vector against the native reference. Each batch repeats eight times and synchronizes; rotate order, discard warmup, take the median of six batches per input then the median across four inputs. Times per group, not per row. Repeated input is an isolation control, not an actual predictor chain. Selection, transformer layers and verification are excluded.

| Projections per pool | Indexed in place | Gather once + dense | Already gathered (excludes copy) |
|---:|---:|---:|---:|
| 1 | 311.7 µs | 982.7 µs | 309.6 µs |
| 4 | 1,256.7 µs | 1,919.6 µs | 1,237.5 µs |

Even at four projections, a small advantage after copying is outweighed by the copy itself. Keep native rows in place. No new storage format, learned-head run or default change is justified by this screen.
