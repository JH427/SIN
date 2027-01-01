# RULER II · reuse literal spans after local changes

A rename often leaves the next dozen IDs unchanged. Can the model verify those IDs together instead of drafting them one by one? **Yes on some inputs, but it can also verify the wrong edit faster.** This is a local text completion experiment, not autonomous editing.

[Structure](policy.py) first tries [RULER I](../ruler/README.md). Otherwise it searches the last 4,096 committed IDs for the longest suffix match of 6–64 IDs. Copy at most the length of the match, the available history and the remaining 15-ID proposal budget. Equally long matches vote only through their common continuation. Below four proposed IDs use ordinary NextN. No external index, file access by the policy, cross-request reuse or semantic understanding of the edit. The unchanged target checks every proposed ID, restores NextN history and applies a three-check cooldown after rejection. Only the target's decisions are returned.

## Pinned rewrite test

![Measured per-excerpt wall time changes and literal prefix agreement](../../../assets/structure.svg)

[12 excerpts](rewrite.py), one SIN revision, one function per file selected by fixed argument and length rules. Supply the original excerpt plus the beginning of a whole-word replacement through the first `revised_input`. Ask for the next **64 IDs**. The expected text is constructed separately for scoring, never passed to the draft policy. A serial Quad trajectory is the model reference; neither that reference nor the expected suffix is used to select timings. Generated text is never executed. This is not a semantic refactor or a whole-file test.

[144 calls](rewrite.jsonl), one discarded and five alternating pairs per file. RULER II vs RULER I: **6.69% median paired full-call saving**, 10/12 faster. Exploratory file-resampled 95% interval [1.96%, 9.96%], 10,000 resamples, seed 427. One repository, not independent projects. Checks fell from 165 to 117 across one pass of the 12 cases. The literal path accepted 412 of 502 proposed IDs; the arithmetic path never fired on this set. All **9,216 IDs** including warmups matched serial Quad.

Both arms completed **8/12** exact 64-ID text continuations. The other four agreed with the requested rename for only 49, 4, 9 and 1 IDs respectively. The fastest relative improvement (+16.22%) was on a miss. Counting *all* measured time including failures, the same 40 exact continuations across five repetitions took 68.76 → 64.72 seconds (0.582 → 0.618 exact continuations/s). The correct `hybrid/tool_chat.py` case regressed 7.11%. Do not infer a general coding improvement or promotion.

## Short mixed screen

[16 new synthetic inputs](design.py), four per group, 48 output IDs. [320 calls](screen.jsonl), fresh prompts, one discarded round then four balanced orders. **15,360 IDs** matched independent Quad. Structure also passed 16 forced stop tests and 16 fresh 24-ID continuations after appending 13 reference IDs. Fixed-count timings ignore stops; the lab CLI honors normal end IDs. No commands or tools are run from model text. Full engine time includes prompt processing, suffix search, proposals and rejections, not loading, tokenization, independent checks or display. Median of per-request median paired savings vs Wide:

| Group | SOLO | RULER I | RULER II | II wins |
|---|---:|---:|---:|---:|
| Copy a snippet | +0.46% | +0.07% | +3.29% | 3/4 |
| Changing fields, JSON and tool-like text | +0.33% | −0.16% | +4.58% | 3/4 |
| Requested pattern boundaries | +0.39% | +0.67% | +3.41% | 4/4 |
| Irregular code and prose | +0.71% | −0.08% | −0.12% | 0/4 |
| All | +0.39% | −0.10% | +2.54% | 10/16 |

[SOLO](../vector2/README.md) changes expert execution only. Both RULER arms use Wide, **not** SOLO. On irregular prompts neither rule fired. No claims about instruction-following on these synthetic inputs. The sample sizes and tails do not meet release gates.

## Run

Use the same local Qwen4 SHNF v2 image with predictor, ROCm 7.2 and gfx1151 as Wide. The rewrite screen needs a local Git history containing the pinned revision. The CLI is raw text only and `--check` performs an additional serial run.

```sh
make warp-wide
export SIN_STAGED_LOAD=1
.venv/bin/python -m experimental.warp "$FOUR_IMAGE" 'Original: The paper cranes folded by the teacher were made of blue and yellow tissue paper. Repeat verbatim. Copy: The paper cranes folded by the teacher' --arm structure --check -n 64
.venv/bin/python -m experimental.warp.structure.rewrite "$FOUR_IMAGE"
make vector2
.venv/bin/python -m experimental.warp.structure "$FOUR_IMAGE"
python3 -m experimental.warp.structure.report
python3 -m experimental.warp.structure.score
python3 -m experimental.warp.structure.chart
```
