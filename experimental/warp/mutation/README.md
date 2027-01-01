# RULER III · propose an edit, verify the result

[Structure](../structure/README.md) can copy a literal span. A repeated rename interrupts that span. [Mutation](policy.py) looks for evidence of the **same identifier replacement** between an earlier passage and the committed suffix of this request. For example, after `def transform(x): return x + xx` and `def transform(item): ` it can propose `return item + xx`. It doesn't read the task solution or the repository. The verifier can reject any or all of that text.

The policy decodes up to 1,024 recent IDs, uses at most the last 8 KiB of bytes and aligns up to 192 pieces without overlap. Pieces are ASCII identifiers, numbers, whitespace or individual remaining bytes. Require the final piece to match, at least five aligned pieces and 14 bytes of suffix, a single consistent changed pair with at least three preceding pieces, and no disagreement between equally long eligible alignments. Substitute whole matching pieces in the next span, retokenize and propose four to 15 IDs. If there is no usable proposal, fall back to RULER II. All lookup, token conversion, failed drafts and corrections are timed. Only the target returns IDs. Per-call history only, no external source index or training. This is a heuristic, not identifier resolution or a parser.

![Whole-call savings and separate prefix correctness](../../../assets/mutation.svg)

## Qwen4-35B-A3B · Radeon 8060S

**Comparison is against RULER II on Wide**, not against serial generation or another engine. SHNF v2 with sidecar, ROCm 7.2, 16 banks, tile 128, Recall 8192, no prefix cache. Full engine time includes prefill, selection, verification and scanning, excluding model load, initial prompt tokenization, serial controls and display. Each reported gain is a median of within-input median paired percentage savings. The exploratory 95% intervals resample whole files 10,000 times, seed 427. Single repository, small samples, no tail gate or promotion.

| Inputs | Mutation | Faster | RULER II → III target checks | Exact requested prefixes, both |
|---|---:|---:|---:|---:|
| 12 familiar Python excerpts, 64 IDs | +6.33% [−2.19, +13.11] | 8/12 | 117 → 78 | 8/12 |
| 8 mixed text controls, 64 IDs | −0.17% | 1/8 | 146 → 146 | not scored |
| 12 additional C++ excerpts, 48 IDs | +5.16% [+3.54, +12.86] | 11/12 | 87 → 46 | 12/12 |

**Speed and correctness are separate.** Supply the first replacement and ask for the next fixed number of IDs. The reference for correctness is a literal whole-word substitution in the source, independent of model output. The serial model decides what inference must reproduce. A wrong model edit still costs time. In the Python replay `qwen/ascend.py` agreed with the requested text for just one ID and regressed 12.33%. Measured exact continuations/s including all misses rose 0.619 → 0.653. The interval on this suite includes zero.

[Transfer](transfer.py) uses 12 different header files at the same pinned SIN revision `0b41cb2`, with varied names, a short preceding span, the same frozen policy and **no FUSION**. [144 calls](transfer.jsonl), one warm and five measured alternating pairs. Wall time for 60 measured continuations fell 60.09 → 55.64 s (0.999 → 1.078 exact continuations/s). The 48-ID window contained at least one further complete replacement on ten files; `hybrid/hc4.hpp` and `src/selection.hpp` did not reach another complete new name. Both remain in all headline results. Worst case `hybrid/iq4.hpp` −0.63%. These are partial text continuations, not 12 verified code changes. Generated code was never executed.

[Four-arm replay](screen.jsonl) compares Structure, Mutation, [FUSION](../fusion/README.md) and both combined, one warm and four balanced timed rounds each. 12 Python excerpts from the preceding study and eight fixed inputs from its mixed screen (indices 0 and 2 per group). Mutation proposed substitution blocks 41 times across one pass of Python but just twice across mixed text. FUSION alone saved 0.22% / 0.46% on Python / mixed; combined saved 6.41% / 0.25%. Do not add separate gains.

**544 calls, 32,512 IDs** including warmups matched independent serial Quad (400 × 64 and 144 × 48). Both combined also matched 20 forced stop checks and 20 fresh 24-ID continuations after appending 13 IDs. Timed runs disable end stops. The CLI uses model end IDs and `--check` adds a separate serial comparison. `mutation_blocks` is the number of checks using inferred substitutions; `pattern` includes fallback arithmetic and literal blocks too.

## Reproduce

Use a full-history checkout containing the pinned revision and a configured local image. No download, tuning or serving changes.

```sh
make warp-wide
export SIN_STAGED_LOAD=1
.venv/bin/python -m experimental.warp "$FOUR_IMAGE" 'Original: def transform(x): return x + xx + x2 + x. Rename x to item. Copy: def transform(item):' --arm mutation -n 64 --check
.venv/bin/python -m experimental.warp.mutation.transfer "$FOUR_IMAGE"
make fusion
.venv/bin/python -m experimental.warp.mutation "$FOUR_IMAGE"
python3 -m experimental.warp.mutation.report
python3 -m experimental.warp.mutation.chart
```
