# EVOLVE KERNEL · fresh Q8 projection search

Standalone gfx1151 HIP microbenchmark. No model, preference file, generated code, runtime kernel source, external candidate, or automatic installation. [search.hip](search.hip) fixes the proposals, synthetic data, development split, held-out split, oracle, scoring and budget. The only search space is the following finite table. The original and Wide controls include the actual [shared_outputs](../../../hybrid/twin27.hpp) body with its Q8 strip and reduction dependencies; other panels specialize the same operation to Q8 non-GLU only and reuse the [ordered wave32 reduction](../cascade/reduce.hpp).

- Arm 0: original Quad/IGNITION 4 output rows × 8 prompt positions per wave, 128 threads, independent sum reductions.
- Arm 1: CASCADE Wide, same geometry and ordered scatter. Competes as the incumbent; an exact tie keeps it.
- Grid: 24 scatter configurations **including** arm 1. `(R,N)` = `(4,8)`, `(1,16)`, `(2,8)`, `(2,16)`, `(4,4)`, `(8,4)` crossed with 32, 64, 128 and 256 threads. `R*N <= 32`. The launch geometry has `ceil(rows / (R * block / 32))` X groups and `tokens / N` Y groups. No partial panels.

## Protocol

Dimensions below are output rows × input channels × prompt positions. Use Qwen4 geometry; the large recurrent prompt projection splits the 12,288-row packed weight into 8,192 and 4,096 row slices. No 12,288-row fused small-width decode timing is substituted for prefill. The small and HC cases exercise shape sensitivity; this is not a trace-weighted model.

Development: `8192×2048×128`, `2048×4096×128`, `512×2048×64`. Select the lowest geometric mean over those three shapes of each arm's within-shape median paired elapsed-time ratio to Wide. The original is a control, not a scatter candidate. Run only the incumbent, original and selected challenger on six previously unscored shape triples. The first four use new matrix dimensions; the last two change only prompt length and data. The winner is locked before held-out weights are generated. Do not change it per test shape.

Each shape uses four disjoint deterministic weight/input sets (xorshift32 seeded with 427 + shape index). A Q8_0 block has a binary16 scale and 32 signed bytes, 34 bytes total. Random finite FP32 inputs, no zero-fill benchmark. Verify before timing: initialize output to NaNs, require all reference outputs finite, compare 128 sampled outputs bitwise to a scalar CPU FMA and wave-tree oracle, then compare **every** candidate output byte to the original HIP control. Fail closed on any error. Timing does not include the verification pass. No checks of logits, routes, KV, stops or complete generations in this microbenchmark.

One discarded warm round, then seven development or nine test rounds. Rotate by shape and every pair of rounds, reverse on even measured rounds. HIP events bracket four consecutive launches on separate arrays; report mean microseconds per launch. No cache flush, so these are warmed kernel sequences, not a measurement of physical memory traffic or application latency. The term “fresh” describes the multi-position uncached prompt computation, not cold hardware caches. Results are saved in canonical arm order, not execution order. Statistics treat shapes equally, not as independent user requests.

## Run

From the SIN checkout, on an idle exclusive gfx1151 device with ROCm `hipcc`:

```sh
trial=$(mktemp)
bash experimental/warp/kernel/run.sh > "$trial"
python3 -B -m experimental.warp.kernel.report
python3 -B -m unittest experimental.warp.kernel.test_report
```

The shell wrapper removes its private temporary executable and emits stdout only after the entire run succeeds. `report` reads the [bundled receipt](run.jsonl), not the new trial. To audit a separate trial, pass its parsed JSON lines to `report.audit`. The offline audit checks the exact grid, order, shapes, verification counts, complete timings and development selection; the bitwise comparisons themselves run in the executable.

## Result · Ryzen AI Max+ 395 / Radeon 8060S, gfx1151

The three development shapes selected **arm 12: R=2, N=8, block=256**, 7.86% less kernel time than Wide by the prespecified geometric mean. Its development savings were +0.09%, +15.03%, +7.87%, respectively. All 151,126,016 candidate FP32 comparisons and 1,152 sampled scalar checks passed in the validation launches across both splits.

Held-out kernel times in µs (marginal medians). Savings are medians of paired percentages, so they need not equal ratios of the displayed times. Positive means less time.

| Rows × channels × positions | Original | Wide | Arm 12 | vs original | vs Wide | Wins vs Wide |
|---|---:|---:|---:|---:|---:|---:|
| 4096 × 2048 × 128 | 613.38 | 538.38 | 493.75 | +19.85% | +8.25% | 9/9 |
| 2048 × 512 × 128 | 101.96 | 64.03 | 70.32 | +33.14% | −6.72% | 1/9 |
| 256 × 8192 × 64 | 76.69 | 74.24 | 89.02 | −14.79% | −19.59% | 0/9 |
| 8192 × 256 × 128 | 311.60 | 157.26 | 176.47 | +43.49% | −11.48% | 1/9 |
| 8192 × 2048 × 96 | 902.38 | 789.28 | 765.69 | +14.75% | +4.05% | 9/9 |
| 2048 × 4096 × 64 | 310.36 | 282.27 | 246.52 | +20.57% | +11.61% | 9/9 |

**Reject a blanket switch.** The development winner saved 21.42% relative to the original but took **1.71% more time than Wide** on the six-shape geometric mean. It won three of six shapes against Wide. Narrow input or output dimensions suffered; the smaller per-wave tile does not guarantee a speedup.

**Next integrated experiment, not a selected serving policy:** first isolate the 2048-row, 4096-channel projection. This matrix improved at both 64 and 128 positions. Then test a separate broader arm adding 4096×2048 and 8192×2048 projections. Use arm 12 only for the Q8 non-GLU bulk path, process complete 16-position groups as before (`grid = (ceil(rows/16), 2*groups)`, 256 threads), keep Wide elsewhere and leave the remainder, verification, head and all other kinds alone. This proposed dispatch is informed by the held-out results, **not** independently evaluated. Test on new full model prompts with logits, route order, live state, continuations, first-token and complete-request timing before adoption. No end-to-end or bandwidth claim follows from this screen.

[Integrated follow-up](../qualify/README.md#evolve-kernel--integrated-panel-12): a broader shape guard was tested separately against Wide and lost on 12/12 prompt medians. The single-projection suggestion above remains untested in isolation within the engine.
