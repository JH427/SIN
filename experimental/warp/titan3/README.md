# TITAN III · more work per loaded tile

Two independent compile-time experiments on Qwen4-35B-A3B, Q4_K_M with the Q4_K external predictor in SHNF v2. Reference: Jet on Strix Halo gfx1151. **Fresh prompts only**, no HTTP, no prefix checkpoint, no Horizon Code, no new format. None of these libraries are selected by the ordinary server.

- **Carry**: a thread keeps one 128-element column of a head's recurrent state through a linear prompt tile of 32 or more rows. Only the final bank is materialized. No change to small verification calls, which require the intermediate banks for rollback. Not a general replacement for arbitrary speculative tiles. This trades repeated state accesses for local storage and live values; the source array does not guarantee register residency.
- **Panel16**: process sixteen prompt positions instead of eight per four-output wave in the Q8 projection kernel. The decoded strip is shared across twice as many positions, with twice the live accumulators. Strip order, wave assignment within a dot product and reduction order remain fixed. This does not imply half the physical DRAM traffic.

## Numerical gate

The first Carry build wrote the state update as `state * decay + k * dx`. Despite identical source-level algebra, the optimized kernel diverged at the first 32-row tile. All eight route checks matched; seven state and logit checks failed. Timing stopped. Explicit `fmaf(state, decay, k * dx)` rounds the innovation term before the decay FMA and matched the control in this build. Recheck on a different compiler or device.

Compare SHA-256 digests of all raw FP32 logits, the final live state bank and ordered eight-expert lists across 40 blocks after each tile. A single 515-ID trajectory uses lengths 31, 32, 33, 64, 95, 127, 128 and 5. The last small continuation consumes the carried state. The state read relies on the six-bank `Memory` array at offset zero in `FourState`, 30 recurrent layers and 32 heads. This is a targeted audit, not a mathematical equivalence proof or a test of all cache states. The harness refuses to time a failed gate.

## Full-call screen

Separate uninstrumented libraries share weights. Reuse the twelve familiar TITAN II synthetic prompts, taking the last 256 IDs. For each compare with a fresh serial Jet 16-ID reference and require every MTP output to match it. Width 4, gap 1, tile 128, early text, draft tail and Recall 8192. Each arm is tested in its own run against Jet. Warm one pair per prompt, then alternate order for two measured pairs. `first` measures time through the first ID, `wall` through complete generation, both in ms. The report takes median paired percentage time savings per prompt, then the median across prompts. Neither startup nor instrumentation is timed. Too few and too familiar for promotion.

```sh
make titan3
export SIN_STAGED_LOAD=1
.venv/bin/python -m experimental.warp.titan3 "$FOUR_IMAGE" --arm carry
.venv/bin/python -m experimental.warp.titan3 "$FOUR_IMAGE" --arm panel16
python3 -B -m experimental.warp.titan3.report
```

## Result · retain Jet

Each candidate matched 127,884,800 FP32 logits, 20,600 ordered route rows and 503,316,480 bytes of live state in its audit. Both runs together checked 144 MTP calls including warmups (2,304 emitted IDs) against their serial references. Negative savings mean slower.

| Candidate versus Jet | Median first-ID savings | Median full-call savings | Full-call wins |
|---|---:|---:|---:|
| [Carry](carry.jsonl) | −2.022% | −1.555% | 0/12 |
| [Panel16](panel16.jsonl) | −2.393% | −1.773% | 0/12 |

Do not combine or promote these variants. Neither larger local state nor doubling projection reuse paid off end to end. These timings alone cannot distinguish register spills, occupancy loss or memory hierarchy effects. Keep the explicit state check for future recurrence work.
