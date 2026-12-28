# Hybrid decode and reuse experiments

Ryzen AI Max+ 395 / Radeon 8060S / ROCm 7.2. Local [FORGE models](../README.md), original `execution-page-v1` images. All new settings are opt-in. The comparisons below are small development screens, not a leaderboard submission or evidence for changing the default decoder.

## Qwen4: prefill dominates long requests

![Three Qwen4 prompt lengths, prefill and decode](../../../assets/contexts4.svg)

[Raw engine timings and IDs](contexts.jsonl) · [driver](../contexts4.py). One raw synthetic retrieval prompt per length (repeated filler, not diverse natural text), 32 greedy outputs, no prefix reuse. SIN in process, early first ID, width 4, 8,192 plus draft recall, gap 1, tail optimization, tile 16. llama.cpp b13097 Vulkan server using its internal timings, ordinary and width 4, mmap, lazy loading, CPU PLE, flash attention. Same stock Qwen4 UD-Q4_K_M and external Q4_K predictor for both MTP arms. No loading or HTTP transport in the reported rates. Timing boundaries differ, including when first-ID preparation ends. Do not extrapolate to sustained output. Some CPU compilation overlapped the long run.

All input IDs were checked. The longest fixture exceeded the single-string tokenizer byte limit, so it was rerun separately using line-by-line encoding checked against the whole Vulkan prompt. SIN matched all 96 ordinary Vulkan outputs; Vulkan MTP differed at 16,321 inputs. All three SIN decode rates were higher than the Vulkan MTP rates, but **Vulkan finished each request sooner**: processing the input took SIN 17.49 / 36.29 / 74.10 s vs 2.86 / 6.07 / 12.89 s. `same` in the records always refers to ordinary Vulkan.

## Reuse an unchanged prefix

```sh
make four-long
./sin chat "$FOUR_IMAGE" --ctx 16384 --staged-load --prefix-cache
./sin run "$FOUR_IMAGE" --ctx 16384 --serve 8080 --mtp --width 4 --draft-vocab 65536 --tile 16 --early-text --draft-tail --prefix-cache --staged-load
```

One trusted user and one resident session. No persistence, branch tree, text matching or cross-model reuse. A new checkpoint records the prefix before the last prompt tile; the first ID of that tile is part of the key because NextN consumes successors. A 66,912,256-byte snapshot saves recurrent state, convolution columns and the wrapping lexical history. Causal KV and QSA keys below the protected cursor remain in place. Only exhausted streams publish a checkpoint. A changed key, cancellation, predictor-mode switch or terminal `/reset` invalidates reuse. Do not combine with draft recall, including tuned schedules that enable recall. Chat also accepts `--prefix-cache` for the Qwen3.6 and Qwen3.8 pipelines.

[Qwen4 replay](cache4.jsonl): a 4,051-token request seeded the cache; an extended 4,070-token request reused 4,048 positions. Same eight output IDs and proposal counters as processing the extended prompt from scratch. Prefill **18,976 → 121 ms**, complete call **19,049 → 194 ms**. One cold/extension comparison, not counting the seed request. Five subsequent identical repeats reused 4,064 positions and had median 41 ms prefill. The test also overwrites the 32-position lexical ring, changes a boundary ID, cancels a stream and switches to serial. This is a warm-history benefit only. It does not speed the first prompt.

## Which kernel experiments helped?

- **NextN tail** (`--mtp --draft-tail`): update K/V on historical rows without evaluating their unused query, attention output and FFN. Qwen4 also refreshes pooled index keys. The final live row still runs the complete predictor. Across tiles 1–16, 23,838,720 FP32 proposal logits (including chained predictions) matched the original, with matching greedy outputs and acceptance counters on short, 257-token and perturbed tests. Two warmed pairs per normal case: short wall savings 0.47 / 0.38 / 0.55%, longer 1.49 / 0.90 / 1.34% for [Qwen3.6](A.jsonl), [Qwen3.8 Twin](C.jsonl), [Qwen4](G.jsonl). `0` baseline, `1` tail, values `[wall_ms, prefill_ms, decode_tps]`. Small differences; no default change.
- **Router fusion and earlier grouping** ([records](routes.jsonl)): one Wave32 projection dispatch for FP32 shared gate and router, grouped expert jobs starting at two rows instead of four. Matched the [forced logit test](../native.py) on both MoEs. On one short code fixture, three alternating warmed pairs, ordinary 35B decode 53.85 → 56.39 tok/s, paired wall saving 2.93%. Qwen4 ordinary wall **regressed** 0.31%. Width-4 wall savings 0.77% and 0.21%. Separate dense 27B experiment (constant GLU width, two-way strip-loop unrolling, Twin27) lost 6.75% at width 4 and 2.41% ordinary; discarded. Rows: `[architecture, width, pairs, paired_wall_saving_pct]`; pairs contain baseline then candidate triples as above.
- **QSA value lookahead** ([records](long.jsonl)): schedule 16 value reads before accumulating in unchanged temporal order. Five alternating pairs on restored real target histories, 1/5/16 input rows. All logits matched in 15 windows. Five-row step savings 0.55–1.15%, but 16-row prefill steps lost 0.18–0.95%. This measures a full forced step, not generation. Baseline `0`, candidate `1`.
- **Packed SH6 proposals** ([35B](sixA.jsonl), [Qwen4](sixG.jsonl)): actual GPU six-bit draft projection, only with draft recall. Six packed head rows per model matched the CPU codec. Separate 413,204,480-byte temporary head, **additional** memory because the full Q8 target remains. Three familiar fixtures, 32 outputs, five warmed pairs, width 4. All 72 MTP calls matched serial; paired wall changes from −0.02% to +0.41%. No practical benefit demonstrated. `0` Q8, `1` SH6, values `[wall_ms, hits, trials]`. Never selected by normal inference.

## Reproduce from a fresh build

```sh
make forge four-long draft6 route-pair qsa-prefetch
export SIN_STAGED_LOAD=1
python -m experimental.forge.contexts4 "$FIRST" "$MTP" "$VULKAN_BIN" "$FOUR_IMAGE"
python -m experimental.forge.prefix4 "$FOUR_IMAGE"
python -m experimental.forge.lookahead "$FOUR_IMAGE" build/hybrid/four-prefetch.so
# Run tail for each hybrid; route_pair and draft6 only for the two MoEs.
python -m experimental.forge.tail "$IMAGE" --rounds 2
python -m experimental.forge.route_pair "$IMAGE"
python -m experimental.forge.draft6 "$IMAGE"
```
