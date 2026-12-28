# Stock Qwen4 on Strix Halo

Ryzen AI Max+ 395, Radeon 8060S, ROCm 7.2 HIP vs llama.cpp b13097 Vulkan. Single sequence, no prefix reuse. Same local Unsloth UD-Q4_K_M model shards, same raw input IDs. No model loading or tokenization inside the timers. One warmup per arm and case (turn 0); medians below exclude it. These are experiments, not a leaderboard.

## Three development prompts · 64 generated IDs

| Engine | Prose | Code | Counting |
|---|---:|---:|---:|
| SIN plain | 50.31 | 50.13 | 50.32 |
| SIN sidecar 3 | 90.30 | 78.30 | 118.65 |
| SIN sidecar 5 | 78.30 | 72.91 | 139.84 |
| SIN embedded 3 | 86.19 | 81.65 | 117.99 |
| SIN embedded 5 | 82.20 | 72.87 | 138.65 |
| Vulkan plain (first series) | 49.75 | 49.29 | 49.53 |
| Vulkan plain (second series) | 49.90 | 49.42 | 49.68 |
| Vulkan sidecar 1 | 61.34 | 64.04 | 70.21 |
| Vulkan sidecar 2 | 67.56 | 61.41 | 80.21 |
| Vulkan sidecar 3 | 62.74 | 62.10 | 87.73 |
| Vulkan sidecar 4 | 65.69 | 68.21 | 95.91 |
| Vulkan sidecar 5 | 58.43 | 57.86 | 101.00 |

Decode tokens/s, excluding the first token. [Sidecar](final4.jsonl) and [embedded](final4embedded.jsonl) SIN runs rotate widths 0/3/5, five timed turns. The latter also contains a repeated serial baseline. SIN uses 16-row prompt tiles and a 65,536-row draft cap, no gap cutoff and all 248,320 target rows. [Vulkan series 1](q4.jsonl) and [series 2](q4extra.jsonl) use separate servers per width, three timed turns, flash attention, CPU per-layer embedding and a Q4_K sidecar for MTP. A width is a maximum proposal count, not the number of accepted tokens. SIN's limit is 2,048 positions; Vulkan allocated 16,384. Different allocation, draft policies and timing boundaries. Runs were sequential, not interleaved between engines. Small plain differences are not conclusive.

SIN measures from the first yielded ID through exhaustion for decode; `prefill_ms` includes the first ID and initial predictor work, `wall_ms` the whole in-process call. Vulkan uses server `predicted_per_second`, and `client` measures the entire loopback request in seconds, **including HTTP**. Counting width 5: 580.04 ms SIN vs 756.26 ms Vulkan at the respective call boundaries. Do not subtract these as a kernel speedup or interpret Vulkan's prompt time as client time to first token.

All 108 native calls including warmups matched their SIN serial controls. Only counting agreed across all engines and modes. Code matched between ordinary paths, but Vulkan MTP changed the continuation. Prose differed even between ordinary paths. `vulkan_serial` compares to timed turn 1 of series 1; Vulkan `same` compares to the first **warmup** in its series, which itself differs from timed prose. The [full-logit check](verified.jsonl) compares SIN to itself at 128 positions, seven tile sizes, partial rollback and five stop checks. It does not certify model equivalence to Vulkan. [Real HTTP check](httpfinal.jsonl) covers raw completion, chat, streaming and negative requests.

```sh
# In the repository's activated Python environment, after make four
python -m experimental.verify4 "$FIRST" "$SECOND" --sidecar "$MTP"
python -m experimental.hybrid_http --four "$FIRST" "$SECOND"
python -m experimental.qwen4_race "$FIRST" "$MTP" "$VK_BIN" --widths 2 3 5 > /tmp/control.jsonl
python -m experimental.qwen4_race "$FIRST" "$MTP" "$VK_BIN" --widths 1 4
python -m experimental.four_race "$FIRST" "$SECOND" /tmp/control.jsonl --sidecar "$MTP" --rounds 5
python -m experimental.four_race "$FIRST" "$SECOND" /tmp/control.jsonl --rounds 5
python -m experimental.stock.chart  # regenerate README chart from archived records
```

## Other downloaded checkpoints

- **Qwen3.6-35B, SIN vs itself.** [Frozen prompts](../heldout/README.md), [720 calls](heldout.jsonl), [summary](heldout-summary.json). Greedy 16 outputs, fixed length, one warmup plus five timed serial/MTP pairs per prompt. Width 3, 65,536 proposal rows on code and full vocabulary on multilingual. No mismatches. Median paired whole-call saving: code 25.99% (95% bootstrap interval 24.00–32.88%), multilingual 6.50% (1.57–13.55%). Resample whole prompts, not individual turns. Not an external comparison.
- **Qwen3.6-35B context probe.** `make pipeline-long` and `python -m experimental.long_verify "$HYBRID"`. [16,384 forced positions](long35.jsonl); compare all logits in six 16-row windows after checkpoint restore, not every position. Long binaries selected with `--ctx` above 4096 are experimental; no claim about long-context quality or performance. The separate dense `pipeline27-long` build does not inherit this result.
- **Qwen3.8-27B.** Six short greedy prompts × serial and MTP width 3 against independent b13097 controls, up to seven outputs. [Q5_K_M](Q5_K_M.jsonl) and [Q6_K](Q6_K.jsonl) matched 12/12 each; [Q8_0](Q8_0.jsonl) matched 10/12. Both SIN modes agreed on the divergent prompt. For Q4_K_M the [existing code test](../../docs/dense27.md) additionally reached 12.65 ordinary tok/s on [b12931 Vulkan](vk12931.jsonl) and 12.10 on [b10469 ROCm](hip10469.jsonl). Both beat the earlier 11.46 SIN ordinary result.

```sh
python -m experimental.heldout.run "$HYBRID" > /tmp/paired.jsonl
python -m experimental.heldout.report /tmp/paired.jsonl
```

## Qwen4 · 30 code prompts

[Screen](cohort4.jsonl): the [code set](../heldout/code.jsonl) was frozen before the Qwen3.6 run and reused here, not a new test set. Up to 16 outputs; 29/30 full-length per arm. Width 3 SIN vs width 4 Vulkan, chosen from the development code prompt; same sidecar. One warmup and **one** timed call per prompt per arm, not the five-pair promotion protocol. Identical input IDs on all 30. SIN serial vs MTP: 30/30 outputs equal. Vulkan serial vs MTP: 22/30 equal. Cross-engine MTP: 17/30 equal. Median decode 81.10 vs 55.85 tokens/s. SIN's 325.80 ms median in-process call vs Vulkan's 420.19 ms client median use different timing boundaries; use the streaming test for client comparisons.

```sh
python -m experimental.heldout.four "$FIRST" "$SECOND" "$MTP" "$VK_BIN"
python -m experimental.stock.cohort
```

The original development and screen runs shared predictor staging with contiguous mixer scratch. The follow-up build reserves its own 16,384 floats per row to avoid crossing mixer array bounds. Full-logit, rollback, stop, HTTP and 18 serial/MTP rechecks passed after this change. Timings above are the original measurements.

### Streaming client check

Same 30 raw text prompts, one loopback client, identical `/v1/completions` SSE requests and a 2,048-position context on both sides. Greedy, up to 16 outputs, no prefix cache, 1 slot, same Q4_K sidecar. Vulkan b13097 width 4 first, then SIN width 3 with 65,536 draft rows. Each server ran alone. Warmup then one timed request per case. Time starts immediately before opening the HTTP request. `first_ms` ends at the first nonempty text event (not necessarily a single token), `wall_ms` after `[DONE]` and response close. Includes tokenization, unlike the earlier test. Comparisons of visible text are not token-ID checks. These short ordered runs do not establish sustained performance.

```sh
python -m experimental.heldout.stream4 "$FIRST" "$SECOND" "$MTP" "$VK_BIN"
python -m experimental.stock.stream
```

[120 SSE requests including warmups](stream4.jsonl). Input and output token counts agreed in all 30 timed pairs; 17 pairs also returned identical text. Median first text: SIN 147.06 ms, Vulkan 146.49 ms; SIN was first on **12/30**. Median end to end: SIN 331.25 ms, Vulkan 404.02 ms; SIN finished first on **28/30**, median paired saving **17.79%**. Among the 17 text matches, SIN finished first on 16, median paired saving 18.04%. A subset selected on output agreement need not be representative.

### Opt-in first-text experiment

The `--early-text` path scores only the last prompt row, emits the verified first ID before finishing predictor setup and handles prompt tails of 1–16 rows in a single pass. The older server remains the default. A first attempt that moved the yield and skipped unused head rows **without** the expanded tile dispatch won first text on only 14/30 prompts. The follow-up below uses all three changes. These are development results on a reused set, not an independent validation.

```sh
make four
python -m experimental.heldout.check4 "$FIRST" "$SECOND" "$MTP"
python -m experimental.heldout.stream4 "$FIRST" "$SECOND" "$MTP" "$VK_BIN" --early-text
python -m experimental.stock.stream
```

[Repeat with 120 SSE requests](early4.jsonl), same protocol as above, fresh Vulkan controls. SIN delivered first text sooner on **27/30** (128.77 vs 145.36 ms median; median paired saving 10.16%) and finished sooner on **29/30** (315.08 vs 409.12 ms; median paired saving 20.73%). Among 17 timed pairs matching on visible text and both token counts, SIN won 16 on first text and 16 on completion. All 60 SIN texts including warmups matched the prior server. A [separate ID replay](early-check.json) closed each generator after one ID and restarted: 30/30 first IDs and all 30 complete continuations agreed with archived native MTP.

[Expanded all-logit test](alltiles.jsonl): each tile size from 2 through 16 matched the serial FP32 target at all 128 positions, including separate rollback and stop checks.
