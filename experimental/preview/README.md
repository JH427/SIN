# SIN-SH 0.2.0 preview · wider native speculation

Test machine: Ryzen AI Max+ 395, Radeon 8060S, 128 GB unified memory, Linux, gfx1151, ROCm 7.2. Single sequence, raw text, greedy, Unsloth Qwen3.6-35B-A3B-UD-Q4_K_XL GGUF with NextN. Not the Horizon Code server. No benchmark requires a network service or an API key; the optional competitor comparison launches and stops a separate local process for each width.

## Reproduce

From the repository root, after the [GPU setup](../../docs/release.md), set `HYBRID` to the trusted local GGUF path and `LLAMA_BIN` to the directory containing the b13097 Vulkan `llama-server` and its shared libraries. No remote weights are fetched. Use a quiet machine. The control process writes diagnostics to stderr; keep logs private as they can contain local paths.

```sh
make pipeline
mkdir -p build/preview
py=.venv/bin/python
$py -m hybrid.pipeline "$HYBRID" --width 5 --tile 16 --min-gap 3 --draft-vocab 65536
$py -m experimental.hybrid_verify "$HYBRID"
$py -m experimental.preview.run "$HYBRID" >build/preview/sin.jsonl
$py -m experimental.preview.run "$HYBRID" --bin "$LLAMA_BIN" \
  --reference build/preview/sin.jsonl --widths 0 1 2 3 4 5 >build/preview/vk.jsonl
$py -m experimental.preview.run "$HYBRID" --fresh --rounds 2 >build/preview/fresh.jsonl
$py -m experimental.preview.run "$HYBRID" --fresh --rounds 2 --bin "$LLAMA_BIN" \
  --reference build/preview/fresh.jsonl --widths 4 5 >build/preview/freshvk.jsonl
# Rebuild the README graphic from the published records, not your local rerun:
python3 experimental/preview/chart.py
```

## What changed

* The [HIP pipeline](../../hybrid/pipeline.hip) now evaluates up to 16 prompt tokens together. Dense projections reuse unpacked strips; at four or more rows, a [device scheduler](../../src/jobs.hpp) groups repeated expert assignments, with up to four rows per job. Scatter uses the original token/rank slots before the ordered reduction.
* The [controller](../../hybrid/pipeline.py) chains NextN by feeding the previous **predictor** hidden vector and its proposed successor back through the extra block. Speculative KV is provisional. The next real update uses committed **target** hidden vectors, overwriting provisional entries. A width-five target pass consumes the confirmed token followed by up to five guesses. A mismatch emits the target correction; all hits can earn a bonus. The six recurrent banks cost 360 MiB even in serial mode. The first input writes the active bank; later inputs write successive banks. On return only the last committed bank and committed history length are live. Prompt-only passes may wrap the ring because every input is committed.
* `--draft-vocab 65536` computes just the first 65,536 **proposal** rows, about 26% of the full head. This can exclude likely tokens and hurt acceptance. `--min-gap 3` stops extending after the first uncertain proposal (top logit minus runner-up below three). This gap is not a probability. Neither shortcut changes the verifier's 248,320-token search. The defaults remain full vocabulary, no gap cutoff, width one and prompt tile two; MTP is off unless requested.
* The [forced-history differential](exact.jsonl) checked each of 248,320 FP32 scores at 256 positions for tile widths 2, 3, 4, 5, 6, 8 and 16 against single-row SIN. An additional pass varied the number of committed rows, poisoned every unused suffix and checked the committed logits and subsequent state via replay. All byte-exact. Five stop checks. This does not establish agreement with other engines.

## Development fixtures

[Inputs and SIN samples](sin.jsonl) · [Vulkan samples](vk.jsonl) · [chart generator](chart.py). Entries are **median decode tokens/s / median elapsed ms**. The elapsed metric is SIN host wall time inside generation, or the sum of llama-server prompt and predicted times for each request. Neither includes load, tokenization or network transport. Decode excludes prefill and first token. SIN charges initialization of its first draft to prefill. `client` in the Vulkan file is seconds including local HTTP, not used below.

| Engine | Prose | Code | Counting |
|---|---:|---:|---:|
| SIN plain | 53.28 / 1268 | 53.27 / 1331 | 53.24 / 1300 |
| SIN MTP 3 | 103.39 / 695 | 101.81 / 765 | 120.61 / 637 |
| SIN MTP 5, gap 3 | 110.49 / 659 | 99.52 / 784 | 120.43 / 641 |
| Vulkan plain | 61.52 / 1116 | 59.30 / 1187 | 59.07 / 1170 |
| Vulkan MTP 1 | 81.37 / 876 | 69.77 / 1036 | 76.98 / 925 |
| Vulkan MTP 2 | 91.78 / 786 | 83.30 / 895 | 92.70 / 794 |
| Vulkan MTP 3 | 91.36 / 788 | 84.95 / 879 | 101.17 / 736 |
| Vulkan MTP 4 | 108.38 / 680 | 81.92 / 906 | 109.23 / 691 |
| Vulkan MTP 5 | 102.97 / 710 | 83.87 / 884 | 114.22 / 664 |

One warmup and five measured calls per cell, 64 outputs, 18/30/26 input IDs respectively. SIN rotates mode order within each prompt. Vulkan/RADV b13097 ran separately with one slot, 512 context, no prompt reuse, default backend settings and `--spec-type draft-mtp --spec-draft-n-max N` for nonzero widths. SIN has a 256-position limit. The [control script](../vulkan_race.py) verifies tokenization and zero cached inputs. Widths 0–4 were measured earlier during development against the same serial IDs; width 5 was measured after the final SIN round. All SIN trials including warmups matched serial SIN. On timed Vulkan runs only counting matched at every width; prose matched plain, code matched width four. Divergence can change expert routing and speculative acceptance. The timers, runtime stacks and continuations are not identical.

These prompts were used to select the proposal cap, width and cutoff. Plain Vulkan remains faster than plain SIN. The wider configuration's lead over the fastest tested Vulkan prose median is small and not evidence of a general win. This is not the [promotion cohort](../RESEARCH.md), a statistical confidence interval or a comparison against every Strix Halo backend.

## Fresh prompts

We added three prompts **after** choosing the above settings. [SIN](fresh.jsonl) versus [Vulkan](freshvk.jsonl), one warmup and only two measured repeats per mode. Vulkan tested at widths 4 and 5 here, not an exhaustive search. Prompt and generated IDs are included. The first external attempt required exactly 64 tokens and stopped on early EOS. We relaxed that length check and reran the entire external set without changing the prompts or generation parameters. Rates are medians in tokens/s; every SIN result matched serial SIN.

| Task | Outputs | SIN plain | SIN 3 | SIN 5 · gap | Vulkan 4 | Vulkan 5 | Cross-engine ID match |
|---|---:|---:|---:|---:|---:|---:|---|
| Database explanation | 64 | 53.27 | 85.31 | 86.67 | 82.68 | 72.53 | No |
| Rust completion | 64 | 53.19 | 99.73 | 90.55 | 82.87 | 80.62 | Yes |
| English → Spanish | 33 | 53.32 | 67.67 | 72.50 | 91.81 | 83.01 | Yes |

Translation stopped early on both engines. It contains several IDs outside the proposal range. The target still generated them correctly, but a draft restricted to the first 65,536 IDs **cannot** propose them. This is a clear loss for SIN on an ID-matched task, and one reason not to use the development results as a universal speed claim.

After observing this loss we reran the [fresh SIN set with the full proposal vocabulary](fullfresh.jsonl) (`--fresh --rounds 2 --draft-vocab 248320`). Translation improved to 86.86 tok/s at width three and 84.63 at width five with the gap cutoff, still below Vulkan 4. With full proposals, width five fell to 79.27 on the database prompt and 85.06 on Rust. All outputs still matched. This is a follow-up diagnostic, not another held-out test.
