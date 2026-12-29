# IGNITION · does combining Jet and Elastic help?

This Qwen4 experiment separates two changes: the verification kernels ([Jet](../../forge/jet_results/README.md)) and the draft policy plus its larger state allocation ([Elastic](../../forge/elastic_results/README.md)). A policy is not free just because it is correct.

| | Fixed width 4 · six banks | Acceptance-driven width 4–15 · sixteen banks |
|---|---|---|
| Original kernels | Quad | Elastic |
| Smaller verification batches optimized | Jet | IGNITION |

![Four-way Qwen4 results](../../../assets/ignition.svg)

## Results

Rates are median decode IDs/s after the first ID. The last three columns are median **paired full-call time saved by IGNITION** against each named control, including prompt processing. Negative means IGNITION was slower. These are measured comparisons, not the sum of prior gains.

| Fixture and output length | Quad | Jet | Elastic | IGNITION | vs Quad | vs Jet | vs Elastic |
|---|---:|---:|---:|---:|---:|---:|---:|
| cache 128 | 101.99 | 105.58 | 102.34 | 105.37 | +2.54% | -0.60% | +2.45% |
| story 128 | 69.16 | 72.17 | 69.13 | 72.41 | +4.26% | +0.20% | +4.42% |
| orders 128 | 114.44 | 116.55 | 115.94 | 119.18 | +2.49% | +1.40% | +1.49% |
| assignments 128 | 128.87 | 132.45 | 141.26 | 142.67 | +6.60% | +5.19% | +0.30% |
| assignments 512 | 129.59 | 133.24 | 152.83 | 153.60 | +14.16% | +12.03% | +0.01% |

On 512 assignments, IGNITION reached 153.60 IDs/s, but **the paired full-call saving versus Elastic alone was only 0.01%**. The large gain relative to Quad was already available from widening the draft. On the cache prompt Jet alone was slightly faster. This does not support always enabling both changes. Keep the four arms independently selectable while testing a cost-based policy.

### Controls and limits

- Radeon 8060S, ROCm 7.2, one local Qwen4-35B-A3B UD-Q4_K_M SHNF v2 page image with external Q4_K NextN, one resident set of weights. Workspaces: 1,812,975,108 bytes (six banks) or 2,442,120,708 bytes (sixteen). The harness retains both, resetting before each call. A deployed combined verifier would need 600 MiB more state than Quad, not another copy of the model.
- [Four familiar fixtures](../../forge/elastic.py), truncated to 128 input IDs. Greedy generation through a fixed length, ignoring EOS, no prefix reuse. Tile 128, early text, draft tail, recall with an 8,192-ID prefix, minimum gap 1. The separate 512-output follow-up intentionally repeats the most predictable fixture. Not an independent sample.
- [Screen](screen.jsonl) and [follow-up](long.jsonl). Turn zero warms every arm. Four timed rounds use a balanced order: every arm appears in every position and every ordered pair of distinct arms is adjacent once within rounds. Load, tokenization, serial correctness checking and HTTP are outside the timer. No competitor is included.
- Each sequence must match serial Quad, and kernels under a given policy must match on proposal hits, trials and extended checks. `checks` counts target generation checks after the first ID. Digests cover JSON-encoded output ID lists, not logits. No inference about held-out gains, tail latency, sustained thermal behavior or serving defaults follows from this screen.

## FRACTAL · two-path replay

[Reference](../fractal.py) · [raw counts](tree.jsonl). Use the existing NextN head, full draft vocabulary, no confidence cut or recall. At each fork, compare two policies for placing a single alternate: the first proposal versus the smallest top-two logit gap along the primary draft. Take the runner-up at that position and greedily complete each path to four proposals. The gap is a proposal signal, not a target score. Run both paths separately on real weights. Restore the prefix and recompute the live row for each sibling, check their shared target winner, then replay only committed inputs. Verify the whole continuation against ordinary greedy. The 2,049-ID order prefix crosses the first QSA pruning boundary during generation.

All 256 output IDs across four continuations matched. When branching at the first position, the second branch matched at just **two of 54 forks**, both in the story. Compared with following the primary path alone at those same roots it made only two more IDs available. This is **local coverage**, not a throughput measurement or a comparison of two independent rollouts. It argues against always doubling the candidate count at the first proposal.

| Alternate placement | Roots | Distinct proposed nodes summed across roots | Roots with longer output | Additional IDs vs primary |
|---|---:|---:|---:|---:|
| First proposal | 54 | 432 | 2 | 2 |
| Weakest draft margin | 54 | 343 | 6 | 7 |

The weakest-margin policy added three IDs on the cache example and four on the story, none on orders or assignments. It shares more prefixes, so it would require fewer distinct candidate rows in a tree kernel. **The replay does not implement that kernel.** It separately verifies the alternate continuation and advances with the first-position policy to keep the next comparison at the same root. Any host reads of logits, replays and checkpoint transfers here are for validation only.

Next test: predict which forks to skip entirely, then compare direct parent-indexed execution to linear verification including scheduling and rollback. Seven extra IDs across 54 opportunities leaves little room for extra overhead.

## Reproduction

From the [lab setup](../README.md) run GPU jobs serially. The final report reads published records and regenerates the SVG without using the GPU.

```sh
python -m experimental.warp.ignition "$FOUR_IMAGE"
python -m experimental.warp.ignition "$FOUR_IMAGE" --count 512 --only assignments
python -m experimental.warp.fractal "$FOUR_IMAGE"
python -m experimental.warp.report
python -m unittest experimental.warp.test_warp
```
