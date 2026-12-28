# Native loading, storage and attention experiments

These switches are independent and **off by default**. Results are from a Ryzen AI Max+ 395, Radeon 8060S, 128 GiB UMA, Linux, ROCm 7.2. Same three hybrid checkpoints as [FORGE](../README.md), including the Qwen4 Q4_K sidecar. No checkpoint download, installed file replacement or change to the target quantization is needed.

## Startup: use existing weights

![Direct vs staged hybrid loading](../../../assets/staging.svg)

`./sin chat MODEL --staged-load` or `./sin run MODEL PROMPT --staged-load`. Lower-level commands can set `SIN_STAGED_LOAD=1`. Eight workers copy disjoint portions of each 16 MiB mapped chunk to pinned memory. Two buffers and two HIP streams overlap the next read with the previous upload. This costs 32 MiB of temporary pinned memory. It is **not** zero-copy; device allocation and the separate Qwen4 PLE file reads remain. It does not change conventional Qwen3 loading. Omit the switch to revert.

`python -m experimental.forge.startup IMAGE` on ordinary execution-page-v1 images. One warmup pair, then five alternating pairs with a fresh private mapping per open, in-process, no page-cache flush. Clock starts after inspection and stops when the model and tokenizer are ready. Excludes command startup, compilation and generation. All 36 calls reproduced their model's 16 IDs. Bars are separate medians; percentages are medians of within-pair reductions, not ratios of bars. [35B](loadA.jsonl) · [27B](loadC.jsonl) · [Qwen4](loadG.jsonl). Not cold storage measurements or decode gains.

## Lossless Wave32 layout

```sh
make forge wave32
./sin compile "$HYBRID" --wave32 -o trial.shnf
./sin verify trial.shnf --against "$HYBRID"
./sin run trial.shnf 'def merge_sorted(a, b):' --staged-load --mtp --tile 16 --width 4 --draft-recall --min-gap 1 -n 32
# Qwen4: use the first shard and add --second "$SECOND" --sidecar "$MTP" to compile.
python -m experimental.forge.native "$PAGE_IMAGE" trial.shnf
```

Use a fresh output path; each image requires approximately the original source size again. `wave32-v1` is a distinct SHNF v2 layout, not readable by the v0.4.0 loader. Gate/up rows alternate within each routed expert or dense 27B FFN. The two logical directory slots reserve one physical extent. Bindings use double row stride and a one-row offset for up. The 2048-column Q8_0 output heads place 64 FP16 scales before 2048 unchanged signed bytes per row. The HIP strip reads one aligned 64-bit pair per lane and preserves FMA and reduction order, including sparse draft recall. Dense 27B retains the original output head. No separate unpacked copy. The CPU codec in `build/format/wave.so` is needed for packing, verification and restoration. Use trusted, immutable files. Qwen3.6 Wave32 is limited to the short pipeline. Ordinary images and ordinary kernels remain available.

All three compiles checked section hashes and whole reconstructed-source digests. For each pair, 45 forced target rows (tiles 1/2/3/4/5/6/8/16) and 8 proposal rows matched bytewise across 248,320 FP32 logits each: **39,482,880 logits** total. All 108 generation calls reproduced their respective model's IDs. One familiar code prefix, 32 outputs, one warmup + five measured turns per setting. Baseline loaded first, then transformed; staged upload for both. No Twin27. Each cell is median decode tok/s, page → Wave32.

| Model | Ordinary | Width 3, 65,536 | Width 4, recall, gap 1 |
|---|---:|---:|---:|
| [Qwen3.6](waveH.json) | 52.57 → 53.32 | 113.47 → 114.23 | 125.08 → 127.77 |
| [Qwen3.8](waveJ.json) | 11.52 → 11.53 | 31.57 → 31.56 | 30.99 → 31.11 |
| [Qwen4](waveF.json) | 50.79 → 50.85 | 104.99 → 105.34 | 127.98 → 128.92 |

Small differences, including a loss. Not interleaved across formats, not independent prompts, not grounds for a default change or an engine ranking. Raw files include wall times.

## Qwen4 indexed attention

```sh
make four-long
./sin chat "$FOUR_IMAGE" --ctx 16384 --staged-load
./sin run "$FOUR_IMAGE" --ctx 16384 --serve 8080 --mtp --width 3 --tile 16 --staged-load
python -m experimental.forge.index build/hybrid/four-long.so
python -m experimental.forge.long4 "$FOUR_IMAGE"
python -m experimental.forge.long4_control "$FIRST" "$MTP" "$VULKAN_BIN" "$FOUR_IMAGE"
```

Above 2,048 positions the separate build validates stock compression ratios and rotary geometry. Each attention layer keeps raw index keys and completed four-token means. Normalize and rotate each mean at its first position, score with four query heads, then select at most 512 full groups plus the incomplete causal tail. Ties favor earlier groups; winners are consumed chronologically. First pruning occurs at length 2,052. Target and predictor have independent caches. Overwriting a speculative prefix rebuilds each group as it closes. No tools. Prefix reuse was disabled in these measurements; [later results](../stride/README.md) cover the optional cache.

The CPU indexer oracle and GPU agreed on all 14 membership/order fixtures through 16,384. [Real replay](long4.jsonl) on both page and Wave32 images processed 16,384 positions, comparing **ten windows**, not every logit in the history. At each window, a serial reference and a 16-row replay following a deliberately wrong branch matched for all 16 target and final predictor rows. Both layouts returned the same digests. Workspace 1,303,786,948 bytes excluding weights; overflow rejected. [2,721-token ledger](ledger.jsonl): 12/12 generated IDs matched ordinary llama.cpp b13097 Vulkan for serial, MTP and forced rejection (0/27 accepted). This is one control, not long-context throughput or general quality evidence.

## Approximate head candidates: rejected for exact use

```sh
make wave32-test shadow-head pipeline
python -m experimental.forge.quant "$HYBRID"
python -m experimental.forge.shadow "$PAGE_IMAGE"
```

[CPU codec](quant.json): 64 sampled Qwen3.6 Q8_0 head rows and 16 synthetic probes. Symmetric SH4 / SH6 with FP16 scales use 4.5 / 6.5 bits per weight vs 8.5. Relative projection L2 error was 10.25% / 2.26%. [GPU shadow test](shadow.jsonl): independently round all head rows, retaining expanded Q8 slots to keep the dot product constant. Check six rows against the Python codec and reproduce the complete unmodified logits before evaluating candidates on each real final-prompt activation. Next-token agreement with Q8_0 was 29/30 and 30/30 on code, 27/30 and 28/30 multilingual. Both candidates changed decisions. These are known prompts, not a perplexity suite, full-model quantization, or measurements of packed GPU throughput. Neither candidate is available to normal inference.
