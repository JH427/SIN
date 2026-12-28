# APEX · draft recall

`--draft-recall` is an opt-in NextN proposal strategy. It works with `./sin pipeline` and `./sin four`, not the conventional Qwen3 decoder. Start with a fresh build; the private HIP workspace layout changed in 0.3.0. The public C ABI and SHNF file format did not change.

```sh
# Use your own local GGUFs. Run one command at a time.
make pipeline
./sin pipeline "$HYBRID" 'def parse_time(s):' --mtp --draft-recall --width 4 --min-gap 1 --tile 16 -n 64
make pipeline27-twin
./sin pipeline "$HYBRID27" 'def parse_time(s):' --twin --mtp --draft-recall --width 4 --min-gap 1 --tile 16 -n 64
make four
./sin four "$FIRST" "$SECOND" --sidecar "$MTP" --serve 18747 --mtp --draft-recall --width 4 --min-gap 1 --early-text
```

## What it saves

A predictor normally scores its hidden vector against the output vocabulary. Limiting proposals to the first 65,536 IDs saves work but excludes other IDs entirely. Recall takes the first 8,192 IDs by default, then adds 4,096 slots selected by recent target scores. This projects 12,288 rows instead of 65,536. That ratio describes the draft output projection only, **not** total model traffic, unique IDs, or speedup.

The target still scores all 248,320 vocabulary entries for every verified position. Its existing GPU argmax produces 256 partial winners before finding the overall winner. Each of these 256 groups covers a different strided part of the vocabulary. These are **not** the globally best 256 IDs. The [recall kernels](../hybrid/recall.hpp) save the group winners in a 16-position ring of 32-bit IDs (16 KiB). The predictor reads packed Q8_0 or Q6_K weights directly for the candidate rows. Duplicate IDs are allowed; the gap calculation ignores every copy of the winner. Slots that have not been populated start at ID zero.

The ring contains only suggestions. Even a rejected branch can leave useful candidate IDs; it cannot commit tokens, attention values or recurrent state. The ring resets on a new request. Prefix caching is incompatible with recall in this release. No prompt or shortlist is written to disk by the decoder.

## Choosing a setting

- Omit `--draft-recall` to keep the original behavior. Without a numeric `--draft-vocab`, ordinary MTP uses the full vocabulary.
- With recall enabled, `--draft-vocab N` selects the **fixed prefix**, from 256 to 65,536, in addition to the 4,096 slots. `--min-gap` stops extending uncertain draft chains. Neither option filters the target vocabulary.
- Measure both first text and completion time; `--early-text` shifts predictor work past the first ID. Fewer proposed rows need not mean faster generation. A missed proposal can force another expensive pass through the target. Evaluate on your own languages and tasks.

## Verification

```sh
# Run with an activated project environment and the relevant binary built.
python -m experimental.recall "$HYBRID"
python -m experimental.recall "$HYBRID27" --twin
python -m experimental.recall "$FIRST" --second "$SECOND" --sidecar "$MTP"
# Alternating calls, no prefix cache, 30 synthetic code prompts, five timed pairs.
python -m experimental.recall "$HYBRID" --cohort code
```

The check reconstructs candidate IDs on CPU from full GPU target logits and compares each selected draft score with its full-vocabulary counterpart. It tests a non-aligned prefix, ring wrap, duplicate-aware gap, greedy output and deliberately wrong drafts. This checks internal consistency, not equivalence to an external model implementation. The benchmark compares recall against a 65,536-row fixed draft prefix at the same proposal width; each call includes prompt processing and uses a fixed output budget with stops disabled for timing. The [release measurements](../experimental/apex/README.md) give the scope of the reported results.
