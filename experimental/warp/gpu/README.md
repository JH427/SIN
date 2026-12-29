# FRACTAL · parent-indexed Qwen4 target verification

**Decision: keep the kernel for research. Do not turn either branching policy on by default.** Scoring two candidate paths together is cheaper than scoring both independently. The normal engine, however, scores only one. Neither policy saved enough target calls to offset the added work in this screen.

## One tree, one target batch

[Host planner](../tree.py) · [HIP implementation](../tree.hip) · [earlier serial oracle](../fractal.py)

```text
candidate paths     physical rows             parent             logical depth
 A B C D E          0 1 2 3 4                 -1 0 1 2 3        0 1 2 3 4
 A B C X Y          0 1 2     5 6                      2 5            3 4
```

The planner deduplicates `(parent, token)` edges, not token IDs alone. A prefix shared by two branches occupies one row. The target executes all 40 blocks and the full 248,320-way head on a batch of distinct nodes. Projections and expert work are batched. The recurrent kernel still visits nodes in topological order within each head; this is not fully parallel recurrence.

1. **State:** reserve the incoming bank. Each of up to 15 nodes has a separate destination in the 16-bank verifier. Siblings read the same parent, not their neighbor in the flattened batch.
2. **Positions:** rotate queries and keys by logical depth. Physical KV slots differ even at the same depth. Attention reads the committed prefix, then just the current path, including the current node. Convolution taps, lexical history and PLE n-grams also follow ancestors.
3. **Selection:** follow target winners from the root until an edge is missing, a stop is reached or the budget ends. The last emitted ID is the next live input, not yet consumed. Never select a path using draft scores alone.
4. **Commit:** leave the recurrent matrices in the winning bank. Compact selected KV, convolution columns, lexical history and hidden rows in place. Each GPU thread copies one column in increasing path order, so no write destroys a later source. Refresh NextN with actual successor IDs, overwriting provisional predictor history. The old checkpoint/replay oracle remains independent.

**Limit:** logical context through 2,048 only. The tree does not populate long-context QSA index pools. Do not continue a tree session beyond this limit. The lab uses the larger 16K physical workspace for scratch slots but rejects deeper trees. No serving, sampling, prefix-cache publication or long-context support is claimed. The linear kernels retain a compile-time identity mapping.

## Correctness

[Forced checks](verify.jsonl) · [test harness](../tree_verify.py). Sixteen three-path layouts at prior lengths 11, 254, 1,022 and 2,031; branch after one through four shared inputs. Start at bank 14 to cross the ring. Compare every physical row against the corresponding ordinary path, including siblings at equal depth. Then force four different commits per layout (root only, interior node, alternate leaf and third-path leaf). Compare the next predictor row and ten following target rows against independent replay. The last case reaches 2,048 positions.

- 216 distinct candidate rows: **53,637,120 reference FP32 logits**.
- 64 commits × 11 follow-up rows: **174,817,280 reference FP32 logits**.
- SHA-256 matches over FP32 row bytes; recorded digests combine the tree row hashes. Follow-up rows are checked before each record is emitted. Positions overlap. These checks do not prove universal equivalence.

## Cost of two paths

![Tree vs one path and independent paths](../../../assets/fractal.svg)

[Measurements](cost.jsonl) · [harness](../tree_cost.py). Two forced five-input paths, varying the shared prefix. Median milliseconds over all six arm orders after warmup, with the same starting state. One = primary path only. Two = sum of two separately timed target passes with checkpoint restore excluded. Tree includes gathering, verification and synchronized compaction of the second leaf. No proposal generation or tree construction in this isolated timing. Percentages are medians of paired ratios.

| Prior IDs | Nodes | One ms | Two ms | Tree ms | Saved vs two | Extra vs one |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 9 | 32.91 | 66.57 | 50.47 | 24.63% | 53.30% |
| 256 | 8 | 33.31 | 68.01 | 47.41 | 31.17% | 40.43% |
| 256 | 7 | 32.83 | 67.33 | 42.44 | 36.63% | 29.59% |
| 256 | 6 | 33.16 | 67.45 | 38.97 | 42.22% | 17.27% |
| 1792 | 9 | 36.80 | 72.88 | 56.97 | 21.76% | 55.05% |
| 1792 | 8 | 36.82 | 73.15 | 51.38 | 29.80% | 39.60% |
| 1792 | 7 | 36.77 | 73.00 | 46.77 | 35.77% | 27.59% |
| 1792 | 6 | 36.65 | 72.93 | 42.81 | 41.35% | 17.17% |

Even the cheapest extra leaf added roughly 17% to the target step here. A useful scheduler must compare the predicted extra correct emissions to the extra **cycle** cost, including proposal generation, host scheduling and commit, not to the cost of scoring two independent branches.

## Complete fixed-length requests

[Full fork](full.jsonl) · [Low-gap leaf](leaf.jsonl) · [generation harness](../fork_run.py). Radeon 8060S, ROCm 7.2, standard Qwen4-35B-A3B UD-Q4_K_M image with external Q4_K NextN. Four familiar raw inputs capped at 128 IDs. Exactly 96 outputs through EOS, no cache, early first ID, draft tail, maximum width four. Warmup pair plus two opposite-order timed pairs. Each pair uses the same 16-bank library and proposal settings. Median decode rates after first ID. Full time includes prompt, proposals, checks and branch handling but excludes loading, tokenization and the serial correctness run. Negative savings mean slower.

- **Full:** 65,536-ID predictor prefix. Save the hidden row and scores at the weakest margin so far, restore at that split and extend a second path to the same length. No confidence cutoff in either arm.
- **Leaf:** 8,192-ID prefix plus draft recall. Both arms stop extending below gap 1. Only then does the tree add the next distinct proposal at that depth, without another predictor pass. Recall excludes duplicates of the winning ID when finding the runner-up. Only primary rows contribute advisory recall slots. Compare **within** each pair, not across the two proposal configurations.

| Pair | Fixture | Linear IDs/s | Tree IDs/s | Target checks | Target rows | Full time saved |
|---|---|---:|---:|---:|---:|---:|
| full | cache | 87.56 | 74.39 | 29 → 27 | 141 → 188 | -15.58% |
| full | story | 58.77 | 53.11 | 44 → 38 | 217 → 275 | -10.09% |
| full | orders | 105.44 | 84.91 | 23 → 22 | 113 → 162 | -17.57% |
| full | assignments | 124.55 | 90.75 | 19 → 19 | 95 → 147 | -25.85% |
| leaf | cache | 98.18 | 95.14 | 30 → 30 | 121 → 133 | -2.74% |
| leaf | story | 68.87 | 68.62 | 47 → 44 | 152 → 179 | -0.40% |
| leaf | orders | 115.20 | 113.96 | 23 → 23 | 107 → 110 | -1.04% |
| leaf | assignments | 127.19 | 126.67 | 20 → 20 | 96 → 97 | -0.13% |

All 48 speculative calls matched ordinary serial Quad on generated IDs. Recorded hashes cover JSON ID lists. Checks and rows exclude prompt processing. `extra_ids` is local gain over the primary draft at the same roots, not additional output beyond the fixed budget. Near-zero changes are inconclusive. This is an internal development screen, not a competitor benchmark or promotion cohort.

## GHOST · what is a faster draft worth?

[Diagnostic data](budget.jsonl) · [harness](../ghost_budget.py). Before training anything, measure how much time would disappear if the same proposals and confidence gaps cost almost nothing. Capture the real NextN decisions for one synthetic prompt in host memory, then replay those decisions on the **identical** input. Both arms still execute every target pass. Check the position, token IDs, bank and prediction mode at every replay, all greedy outputs against serial Quad, and the proposal counters. Only timings, counts and output digests are published.

This separate run uses six-bank Quad, 128 outputs, a single prompt tile per request, width four, early text, draft tail, minimum gap 1, draft recall 8192, one warmup pair and four alternating timed pairs. Times are full milliseconds. The last column is median paired time removed, not a prediction for a new model.

| Prompt | Predictor calls | Target checks | Capture | Replay | Removed |
|---|---:|---:|---:|---:|---:|
| cache | 119 | 38 | 1380.4 | 1299.8 | 5.90% |
| story | 135 | 63 | 1917.1 | 1826.8 | 4.64% |
| orders | 114 | 31 | 1439.3 | 1357.6 | 5.56% |
| assignments | 102 | 26 | 1296.1 | 1222.9 | 5.74% |

**Replay is not an inference mode or a throughput result.** It already knows the next draft token and margin. It omits predictor maintenance as well as compute, and capture and replay have different host overhead. GPU frequency and cache effects can also change. This is a rough opportunity estimate at fixed decisions, not a mathematical bound on a predictor with different acceptance. A real replacement must pay for feature extraction, scoring and catch-up. To earn a large gain, GHOST needs to improve useful continuation length per target check, not just replace the current calls with cheaper ones.

## Reproduce

From the [WARP checkout](../README.md) with the project Python environment and bundled SHNF image. Run GPU jobs sequentially.

```sh
make fractal
export SIN_STAGED_LOAD=1
python -m experimental.warp.tree_verify "$FOUR_IMAGE"
python -m experimental.warp.tree_cost "$FOUR_IMAGE"
python -m experimental.warp.fork_run "$FOUR_IMAGE"
python -m experimental.warp.fork_run "$FOUR_IMAGE" --leaf
python -m experimental.warp.ghost_budget "$FOUR_IMAGE"
python experimental/warp/gpu/report.py
```
