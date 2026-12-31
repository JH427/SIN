# CASCADE · exact wave32 reduction and JET II

Qwen4-35B-A3B Q4_K_M, bundled Q4_K NextN, standard SHNF v2; Ryzen AI Max+ 395 / Radeon 8060S, gfx1151. **Lab binaries only.** No kernel is selected by ordinary inference. Related [research leads](../LEADS.md). This HIP implementation was written independently from the halving idea, not imported from another experiment.

## Where does verification run?

The [original IGNITION assignment receipts](../results/long.jsonl) gave a lower bound: 57 checks + 457 proposals = 514 target rows. 31 checks exceeded 5 inputs, so at least `514 − 26×5 = 384` rows missed Jet's 2–5-row paired Q8 dispatch. The [synchronized census](census.jsonl) recorded actual widths on the same fixture. `us` sums host time around individual forward calls with a device sync; this perturbs execution. It is **not** a kernel profile or a throughput result. `verify` includes all work in the target call, not just Q8. Prompt calls include corresponding predictor initialization.

| Fixture | Checks ≥6 / total | Rows ≥6 / total | Share of verification time ≥6 |
|---|---:|---:|---:|
| Cache | 0 / 38 | 0 / 157 | 0% |
| Story | 0 / 63 | 0 / 198 | 0% |
| Orders | 2 / 30 | 13 / 143 | 8.0% |
| Assignments | 31 / 57 | 389 / 514 | 70.3% |

The large opportunity is real **only on the predictable fixture** in this set. It is not a general model-wide fraction.

## Experiment

- `ignition`: reference Jet kernels and Elastic 16-bank scheduling. Prompt tile 128, width 4, ramp 4, gap 1, early text, draft tail, Recall 8192. No prefix reuse.
- `jet2`: pair Q8 output channels across 6–16 positions in addition to 2–5 for eligible even rows, ≥1024 columns, no fused GLU.
- `scatter`: instead of reducing every dense Q8 output to lane zero at 6–16, exchange odd/even partials with the XOR partner. Distances are 16, 8, 4, 2, 1. Preserve low + high operand order; bit-reversed ownership lets the surviving lane write directly. No divergent lane exits inside the exchange.
- `pairscatter`: both changes, flattening the paired wave's 2N independent sums.
- `wide`: change only the wide Q8 4×8 prompt projection reduction (32 sums). The narrow dispatch is unchanged.

Dispatch is by shape, not by semantic phase; predictor catch-up and prompt tails may also use those shapes. The [ordered-tree CPU oracle](test_reduce.py) checks all 1–32 output counts. [Static ISA](isa.jsonl) counts `ds_bpermute_b32` instructions in the named compiled kernels, not executed instructions, resident waves, memory transactions or speedup. In the wide record `n=32` labels 32 sums, not 32 positions. All inspected kernels reported zero private segment bytes. The HIP module occupancy query (`max_blocks`) gives a resource ceiling for the compiled 128-thread block, zero dynamic shared memory, **not** achieved occupancy. The wide kernels both permit 14 blocks per multiprocessor by that API; n=16 both permit 16. The n=13 dense case rose from 14 to 16. No measured-residency claim.

| Independent sums | Baseline → scatter permutes | VGPRs |
|---:|---:|---:|
| 6 | 30 → 8 | 71 → 72 |
| 9 | 45 → 12 | 94 → 34 |
| 13 | 65 → 15 | 97 → 38 |
| 16 | 80 → 16 | 95 → 96 |
| 32 (wide) | 160 → 31 | 99 → 98 |

## Full calls

Instrumented comparison against IGNITION first: widths 6 through 16, then 128 and a three-row continuation. Compare digests of all 62,576,640 FP32 logits, 10,080 ordered expert rows and 817,889,280 bytes of final live state across the 13 windows **per candidate**. All four passed. Then use independent uninstrumented binaries, one warm round and five cyclically rotated measured rounds. Every call must match freshly reset serial Quad greedy IDs and preserve the speculation counters. Fixed lengths, no stop IDs. Output lengths 128 except 512 for assignments; inputs first 128 IDs or shorter. 120/120 MTP calls including warmups, 26,880 output IDs. [Receipts](screen.jsonl); `counters` = hits, trials, checks, extended checks.

Median paired full-call time savings against IGNITION; positive is faster. Four familiar fixtures, not a release gate.

| Fixture | JET II | CASCADE | Both | Wide only |
|---|---:|---:|---:|---:|
| Cache | −0.31% | −0.56% | +0.34% | +0.39% |
| Story | −0.57% | +0.17% | −0.49% | −0.15% |
| Orders | −1.02% | +0.01% | +0.23% | +1.73% |
| Assignments | −1.71% | −1.95% | +2.12% | +0.66% |

The two narrow changes together beat either alone on assignments but miss the 5% full-call threshold. Wide reduced time through first ID by 6.74% on orders and 6.88% on assignments. These are not additive. Retain IGNITION as control.

```sh
make cascade
export SIN_STAGED_LOAD=1
.venv/bin/python -m experimental.warp.cascade.census "$FOUR_IMAGE"
.venv/bin/python -m experimental.warp.cascade "$FOUR_IMAGE"
.venv/bin/python -m experimental.warp.cascade.wide "$FOUR_IMAGE"
python3 -B -m experimental.warp.cascade.isa --occupancy
python3 -B -m experimental.warp.cascade.report
python3 -B -m unittest experimental.warp.cascade.test_reduce
```

### Follow-up: fresh 1,024 IDs + 32 outputs

After the short-input screen, test the wide-only candidate against IGNITION on two additional synthetic prompts with longer prefill. Separate fresh serial reference per prompt, one warmup pair, four measured pairs in opposite orders, equal speculative counters and output IDs, no reuse. All 20 calls (640 IDs including warmups) agreed. No timing of load or audit. [Records](wide.jsonl); recompute with `python3 -B -m experimental.warp.cascade.wide_report`.

| Prompt | First ID, baseline → wide | Paired saving | Full, baseline → wide | Paired saving |
|---|---:|---:|---:|---:|
| Ledger | 2,711 → 2,545 ms | 6.14% | 2,994 → 2,827 ms | 5.57% |
| Code | 2,729 → 2,565 ms | 5.97% | 3,028 → 2,865 ms | 5.34% |

The wide candidate won all eight measured pairs. Times are marginal medians; savings are medians of paired ratios. **Advance to a larger independent trial, not to a default.** Only two prompts, four measured pairs each, selected after examining earlier data. No confidence interval, p95 or general throughput claim. The promising effect is on fresh prefill, not on ordinary single-token decode.

### Prospective follow-up: 30 Python files, 256 fresh IDs + 8 outputs

[Protocol](SOURCE.md) · [calls](source.jsonl) · [paired file bootstrap](source_report.py). The last 256 IDs of each published source file are input data, never executed. One discarded warmup and five alternating measured pairs per file. 360 MTP calls including warmups, **2,880/2,880 output IDs** matched their respective serial Quad controls with identical speculative counters between arms. Times exclude load and tokenization. No EOS, cache hits or application tools.

| Metric | IGNITION | Wide | Median paired saving | File bootstrap 95% interval |
|---|---:|---:|---:|---:|
| First ID | 679.9 ms | 637.7 ms | 6.27% | 6.21–6.34% |
| Full call | 808.1 ms | 764.5 ms | 5.30% | 5.12–5.41% |

![Full-call paired savings by file](../../../assets/cascade.svg)

All 30 file medians improved; smallest full-call improvement 4.95%. Median times are medians of within-file medians, not the inputs to the paired saving calculation. This clears the numerical screen on this one workload. **The interval describes variation across these files, not across independent repositories or machines.** Only one codebase, one output length and fixed greedy decoding. No p95 gate or broad promotion. Next: unrelated prompts, longer outputs, stop/continuation tests and protected cohorts.

```sh
# Full SIN clone with the pinned public revision available; no network fetch in the runner.
SIN_STAGED_LOAD=1 .venv/bin/python -m experimental.warp.cascade.source "$FOUR_IMAGE"
python3 -B -m experimental.warp.cascade.source_report
```
