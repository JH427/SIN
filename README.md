<p align="center"><img src="assets/sin-warp-throat.webp" width="100%" alt="SIN — Super INference for Strix Halo. An eyeless biomechanical skull swallows blood-red trails of light."></p>

<p align="center"><strong>One APU. One memory pool. Make every fetch count.</strong></p>
<p align="center"><code>v0.4.0 · FORGE</code> &nbsp; <code>gfx1151</code> &nbsp; <code>RDNA 3.5</code> &nbsp; <code>Zen 5</code> &nbsp; <code>Linux x86-64</code></p>
<p align="center"><a href="#first-light">Build &amp; run</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#architecture">Architecture</a> · <a href="#local-api">Local API</a> · <a href="docs/release.md">Release guide</a> · <a href="CONTRIBUTING.md">Contribute</a> · <a href="docs/strix-halo.md">Strix Halo lab</a></p>

<p align="center"><a href="https://github.com/JH427/SIN/actions/workflows/cpu.yml"><img alt="Model-free CPU checks" src="https://github.com/JH427/SIN/actions/workflows/cpu.yml/badge.svg?branch=main"></a> <a href="https://github.com/JH427/SIN/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/JH427/SIN"></a> <a href="LICENSE"><img alt="Source-available MITNC 1.1" src="https://img.shields.io/badge/source--available-MITNC--1.1-b64045"></a></p>

**SIN-SH** is a local LLM inference engine for AMD Strix Halo. It reads quantized GGUF and SHNF v2 weights and runs its own HIP transformer on the Radeon 8060S. Neither llama.cpp nor PyTorch is required for inference.

How many correct tokens can one pass through the weights produce? A dense model can reuse weights across several proposed positions. A mixture-of-experts model may need different experts at each position. SIN lets you run the target alone, verify proposals from a smaller model, or look for continuations in text you already have.

**[v0.4.0 — FORGE](https://github.com/JH427/SIN/releases/tag/v0.4.0)** compiles local GGUFs into [self-contained SHNF v2 models](docs/forge.md). Chat in the terminal, run a raw continuation or serve a model without choosing the decoder yourself. GGUF still runs directly. Rebuild after upgrading.

### Help test Strix Halo

**No model required.** On `main`, run `make check-halo` to compare HIP recurrence and sparse attention indexing against CPU references. [The builder guide](docs/strix-halo.md) explains how to [share a result](https://github.com/JH427/SIN/issues/new?template=halo.yml). We especially welcome independent reproductions across boards and ROCm versions, and help from GPU engineers measuring real UMA traffic and wave occupancy. SIN is independent and not affiliated with AMD.

**No GPU?** Run `make check` for the model-free CI suite. [Contributing](CONTRIBUTING.md) maps the code and tests. [Report a vulnerability privately](SECURITY.md).

## First light

Use a clean checkout as a regular user on **Linux x86-64 with Strix Halo**. You'll need ROCm with `hipcc`, access to the GPU, GNU Make, G++ with C++17, GCC and Clang with C23 and `znver5` support, and Python 3.11+ with `venv`. Tested with ROCm 7.2, GCC 16 and Clang 23. See the [release guide](docs/release.md) for prerequisites and verification.

```sh
git clone --branch v0.4.0 https://github.com/JH427/SIN.git
cd SIN
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --no-deps -r requirements.txt
./scripts/setup.sh doctor forge
./scripts/setup.sh forge

# Use a supported local GGUF. Conversion is optional.
export SMALL=/path/to/Qwen3-0.6B-Q4_0.gguf
./sin chat "$SMALL" 'What is the capital of France?' -n 32
./sin compile "$SMALL"
./sin models list
./sin chat Qwen3-0.6B
```

The setup script works offline after provisioning. `doctor` checks prerequisites, not HIP execution. The FORGE build includes conventional Qwen3, both short hybrid pipelines, paired 27B and Qwen4. For conventional Qwen3 alone use `./scripts/setup.sh gpu`. Neither build needs Blood or FTLC. Models are not included or downloaded. On first load, Qwen checks for `gfx1151` and wave32, calibrates matrix shapes and saves a local profile. There is no CPU fallback. `./sin-sh` is an alias for `./sin`.

Type `/reset` for a fresh conversation or `/quit` to exit. `./sin models scan` finds candidates in local snapshots. `./sin run MODEL 'prefix'` performs raw generation. Short names must identify a single compiled model. To add the optional `sin` command to `~/.local/bin` without overwriting an existing launcher, run `./scripts/install-user.sh` and keep the checkout in place.

### Choose a decoder

| Command | Tested weights | Scope |
|---|---|---|
| `./sin qwen` | Qwen3 0.6B Q4_0 · 8B Q4_1 · Coder 30B-A3B Instruct Q4_K_M | CLI and local API. Greedy, up to 16,384 positions or the model limit, whichever is smaller. |
| `./sin pipeline` | Unsloth Qwen3.6-35B-A3B UD-Q4_K_XL · [Qwen3.8-27B Q4_K_M](docs/dense27.md) | Experimental GPU CLI and [streaming API](docs/hybrid-serving.md). 4,096 positions by default, native NextN, optional tools. [Experimental long builds](experimental/stock/README.md) are separate. |
| `./sin four` | [Qwen4-35B-A3B stock UD-Q4_K_M](docs/qwen4.md) | Experimental, text only. 2,048 default; opt-in `make four-long` and `--ctx 16384` on main. Optional single-prefix reuse. No tools. |
| `./sin hybrid` | [35B reference decoder](docs/hybrid-decoder.md) | CPU or mixed HIP research path. Separate from GPU pipeline. |
| `./sin generate` | TinyStories 260K F32 | Compiler lab only. Requires the full build. |

```sh
export DENSE=/path/to/Qwen3-8B-Q4_1.gguf
export CODER=/path/to/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf

# Target alone, then a dense target with a compatible GPU draft model.
./sin qwen "$CODER" 'Explain the C memory model.' -n 128
./sin qwen "$DENSE" 'Write a merge sort in C.' --draft "$SMALL" --draft-width 3 -n 128

# Stock Qwen4: two local shards, embedded NextN predictor.
export FIRST=/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export SECOND=/path/to/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
make four
./sin four "$FIRST" "$SECOND" 'def merge_sorted(a, b):' --mtp --draft-recall -n 64

# Separate 35B build. Omit --mtp for serial decoding.
export HYBRID=/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
make pipeline
./sin pipeline "$HYBRID" 'The capital of France is' --mtp --tile 16 \
  --width 5 --draft-vocab 65536 --min-gap 3 -n 64

# Dense hybrid, same CLI, separate geometry.
export HYBRID27=/path/to/Qwen3.8-27B-Q4_K_M.gguf
make pipeline27
./sin pipeline "$HYBRID27" 'def fibonacci(n):' --mtp --width 3 --tile 16 --draft-vocab 65536 -n 64
```

For `--draft FILE`, both models must fit in memory and agree on vocabulary and stop IDs. The Qwen3 hybrid pipelines use a predictor in the same GGUF. Qwen4 can also use a separate predictor.

## Benchmarks

**Ryzen AI Max+ 395 · Radeon 8060S · ROCm 7.2.** Warmed, single-sequence greedy runs. Engine timings exclude loading and tokenization; HTTP client timings include tokenization. [Raw records, timer definitions, comparison commands and follow-up tests](experimental/preview/README.md) · [Earlier results](experimental/phase6/device/README.md).

### WARP · experimental roadmap and first build

[Build and run IGNITION](experimental/warp/README.md) on `main` with `make ignition`. It combines Jet’s Qwen4 kernels with Elastic’s adaptive verification. In the 512-ID assignments follow-up, IGNITION saved 14.16% of full time versus Quad but only 0.01% versus Elastic. [Four-way controls and the first two-branch FRACTAL replay](experimental/warp/results/README.md) explain why this remains an experiment, not a change to normal inference.

[RULER III](experimental/warp/mutation/README.md) · The opt-in `--arm mutation --check` infers repeated identifier substitutions, then verifies every proposal. Across 12 additional C++ excerpts, median full time fell **5.16%** vs RULER II (11/12 faster). Both returned all 12 requested 48-ID continuations; ten windows reached a further complete replacement. **No gain on mixed text.** [FUSION](experimental/warp/fusion/README.md) removed 80 launches per target pass but saved less than 0.5% end to end.

![RULER III paired full-call savings and rename correctness for 24 excerpts](assets/mutation.svg)

[Horizon Code · PROVING GROUND V](https://github.com/JH427/horizon-code/blob/a19e041aaf16c0ceedc619c7ba3925c9a09b5dac/docs/proving.md) · Earlier arithmetic checks raised verified completion from 24/30 to 26/30 on familiar tasks. The extra feedback did not cut elapsed time. Test-only.

[RULER II](experimental/warp/structure/README.md) · On 12 pinned SIN source excerpts, median full-call time fell **6.69%** vs RULER I. Both matched serial inference, but only **8/12** requested 64-ID rename continuations were exact. [Per-file chart including losses](assets/structure.svg) · [VECTOR II singleton expert measurements](experimental/warp/vector2/README.md) · [Horizon Code verification budgets](https://github.com/JH427/horizon-code/blob/0ec1dca72f37225d14f37b245dd622c3bcecc376/docs/proving.md).

[RULER](experimental/warp/ruler/README.md) · On **30 synthetic, repeating formats** with numeric progressions, Qwen4 decode rose from **145.75 to 198.73 IDs/s** versus Wide. Median paired full-call time fell **18.12%** [15.62%, 20.38%]. All 34,560 IDs matched serial Quad. No gain on the ordinary Python or prose pilot. Try `--arm ruler --check` with `make warp-wide`; this does not change serving defaults.

![RULER synthetic format savings alongside separate pilot controls](assets/ruler.svg)

[VELOCITY expert and prefill study](experimental/warp/velocity/README.md) · [SPEC III irregular drafts](experimental/warp/spec3/README.md) · [Horizon Code verifier recovery and transfer](https://github.com/JH427/horizon-code/blob/15efa3c993ec8eba06a8f92f6e3748032108c416/docs/proving.md#proving-ground-iii--state-and-repair)

[CASCADE Wide qualification](experimental/warp/qualify/README.md) · Qwen4 35B, fresh inputs, no prefix reuse. Against IGNITION, median full time fell **5.22%** on synthetic records, **5.03%** on short library continuations, **1.80%** on coding prompts and **0.07%** on multilingual prose. All 34,080 output IDs across these four cohorts matched serial Quad. Wide helps most when the prompt dominates. **Not a general decode win.** Try the lab build with `make warp-wide` and `--arm wide --check` in the [WARP runner](experimental/warp/README.md); no change to serving defaults.

![Paired first-ID and full-call savings with request-resampled intervals](assets/warp-qualification.svg)

Earlier [30-file source screen](experimental/warp/cascade/README.md) · [per-file chart](assets/cascade.svg) · [EVOLVE KERNEL projection search](experimental/warp/kernel/README.md) · [FRACTAL II GPU storage and replay](experimental/warp/stack/README.md). The memory-saving recurrence was slower. See [PROVING GROUND II](https://github.com/JH427/horizon-code/blob/5bd0e09c13a35b3122799cd695bf9ef87e65f6e5/docs/proving.md) for multi-file agent outcomes, including failures.

[FORGELINK III](docs/forgelink.md) adds explicit user-level project snapshots and `make quad-long` for 16K hybrid sessions. The [chat API](docs/forgelink.md) supports opt-in two-level reuse for hybrid tool loops: keep stable instructions and tool definitions as a fallback while retaining the latest matching task checkpoint. In a small [Horizon Code edit-and-test pilot](docs/forgelink.md), median time for three verified edits was 15.342 s with tile 16, 9.927 s with Quad and 8.509 s with layered Quad. No default or release change.

[FORGELINK · stable repository prefix](experimental/warp/forgelink/README.md) saved 40.32% median paired session time versus no cache and 41.34% versus automatic caching on three synthetic five-edit sessions, including priming and a revision miss. In-process Qwen4 pilot only, not an end-to-end Horizon Code measurement. No launcher or default changes.

![FORGELINK five-edit sessions](assets/forgelink.svg)

[TITAN II · prompt routing audit](experimental/warp/titan2/README.md) checks every ordered expert choice. Stripe + VECTOR matched 794,624,000 FP32 logits but saved only 0.59% of paired full call time. Guard-0 saved 3.71% on the short pilot while changing expert sets despite matching output IDs. Neither path is promoted.

[GHOST III · live GPU candidate selection](experimental/warp/live/README.md) tested 32K dynamic NextN on 12 fresh prompts. Median paired full calls took 12.56% less time than full-vocabulary Jet but 1.50% more than Jet Recall. All 288 calls matched serial output. The existing default is unchanged.

[GHOST II · dynamic vocabulary coverage](experimental/warp/pool/README.md) compares 35 candidate pools on 120 new prompts. A 32,768-ID blend preserved 9,332 of 9,351 already-correct NextN prefix IDs in an offline filter. No pool passed the full screen. This is availability, not prediction accuracy or throughput. [View the domain heatmap](assets/ghost-pool.svg).

[GHOST · learned four-offset predictor](experimental/warp/learned/README.md) matched 285 consecutive-prefix IDs versus 143 for a token-only baseline, but full NextN matched 1,422. The learned path lost all 12 prompt-level timing comparisons to practical NextN. The experiment trains only on fixed synthetic examples and exports no learned weights. NextN remains unchanged.

[CRUCIBLE × VECTOR · Qwen4 output and expert kernels](experimental/warp/crucible_results/README.md) compares a reversible Q8 vocabulary layout with smaller expert jobs, separately and together. The paired Q8 head saved **13% at six rows** in isolation, but the four-draft runner only scores up to five rows. The smaller six-bit head changed two of 210 forced winners. `make crucible` builds the experiment, not a new model format or inference default.

![CRUCIBLE isolated head costs and whole-request savings](assets/crucible.svg)

[TITAN · Qwen4 integer matrix engine](experimental/warp/titan_results/README.md) reduced time to first token from **11.28 to 9.34 seconds** on a repeated 4,096-ID ledger versus Jet. That fast configuration changed **13 of 60** short continuations on a separate stress test. Higher precision reduced drift but did not eliminate it. Experimental only; no change to normal inference.

![TITAN prompt speed and greedy agreement](assets/titan.svg)

[SIEVE · approximate Qwen4 vocabulary search](experimental/warp/sieve_results/README.md) scans native four-bit rows, then rescores selected IDs with the original Q8 weights. The Rescue variant saved **35.79–43.74% on the isolated head** and **1.88–3.64% on four complete requests** versus Quad. It changed 2 of 60 additional short continuations. The subsequent Stripe grouping recovered both on those same fixtures; it is still approximate. Lab only, not used by `sin run` or `sin chat`.

[FRACTAL GPU verification](experimental/warp/gpu/README.md) now scores a short Qwen4 candidate tree in one target batch. It reduced target time versus evaluating **two** paths separately, but neither tested branch policy beat the ordinary **single** path on complete requests. Research only; no change to serving defaults.

![Qwen4 four-way generation comparison](assets/ignition.svg)

### Research · Qwen4 verification kernels

[Jet](experimental/forge/jet_results/README.md) tests merged recurrent projections and smaller expert groups at a fixed draft width. On four familiar 192-output prompts, median paired full-call savings ranged from **1.65% to 4.28%** versus Quad. All 40 speculative sequences matched serial greedy. This is a separate research build, not a change to the default or a combined result with Elastic.

### Research · adaptive speculative verification

A separate 16-bank verifier expands a four-token draft only after three fully accepted windows. In a 256-ID screen it reduced Qwen4 target calls from 52 to 33 on repeated assignments, but did not help the same task on Qwen3.6. Extending that same Qwen4 sequence to 1,024 outputs yielded **151.04 vs 130.40 IDs/s**. The ordinary CLI still uses six banks. [Results, costs, failure cases and reproduction](experimental/forge/elastic_results/README.md).

![Fixed versus adaptive verification across four completion tasks](assets/elastic.svg)

### Experimental · Qwen4 sparse attention

`make quad` on `main` now lets four Qwen4 query heads share the same selected key and value reads during large prompt passes. On a repeated 8,121-ID order list, the whole uncached request fell from **24.30 to 22.39 seconds** against the earlier Quad implementation. The chart isolates 128-token target windows, not complete requests.

![Qwen4 sparse attention target windows](assets/fan.svg)

[Control kernels, full-request timing, 16K agreement checks and three Q8 storage experiments](experimental/forge/fan_results/README.md)

### Experimental · shared-output prefill (original Quad)

On `main`, `make quad` adds an opt-in exact path for 32-, 64- and 128-row hybrid prompts. Try `./sin chat MODEL --tile 128 --quad --staged-load`. On a 4,096-ID Qwen4 prompt, time to first ID fell from **15.13 to 11.52 seconds** against SIN's previous 128-row build. Two warmed pairs on one prompt, not a sustained decode or competitive win.

![Qwen4 GPU time by kernel family](assets/projections.svg)

[Profile, paired calls, exactness checks and reproduction](experimental/forge/projections/README.md)

### Experimental · wide prompt processing

![Exact wide prefill](assets/prefill.svg)

After `make bulk`, try `./sin chat MODEL --tile 128 --staged-load`. Existing GGUF and standard SHNF v2 hybrid weights work without conversion. Across three models, 203,374,080 target logits matched the 16-row path byte for byte. This is a five-pair screen on one excerpt. [Full measurements, 16K follow-up and separate WMMA quality checks](experimental/forge/prefill/README.md).

### Experimental · 256/512-row MoE prompts

On `main`, `make span` adds exact `--tile 256` and `--tile 512` for Qwen3.6-35B and Qwen4-35B. On a 512-ID excerpt, Qwen3.6 did best at 512 rows and Qwen4 at 256. Two longer Qwen4 prompts show the limit: SIN decoded faster, but Vulkan processed the prompt and finished the whole request much sooner. The larger tiles are **not** the default.

![Qwen4 uncached prompt and decode comparison](assets/scale.svg)

[Fresh Vulkan controls, full-call results, expert WMMA and 60 dense 27B quality pairs](experimental/forge/scale/README.md)

### Experimental · Qwen4 long context (16-row baseline)

![Qwen4 prefill and decode](assets/contexts4.svg)

Vulkan processed these prompts much faster; SIN decoded faster on the three short continuations. For follow-ups with shared history, try `./sin chat MODEL --ctx 16384 --staged-load --prefix-cache` after `make four-long`. A 4,070-ID continuation reused 4,048 prompt positions and cut prefill from 18,976 to 121 ms in a separate SIN-only check. [Timing boundaries, raw records and negative results](experimental/forge/stride/README.md).

### Experimental · faster hybrid loading

![Time to resident hybrid model](assets/staging.svg)

Use `./sin chat MODEL --staged-load` on the development branch. Existing weights work. Five warmed startup pairs per model; **not a decode speedup**. [Measurements, optional Wave32 storage, Qwen4 16K validation and quantization results](experimental/forge/native/README.md).

### FORGE · one-time model compilation

![Four models totaling 88.74 GiB compiled and verified in 158.6 seconds on one Strix Halo machine.](assets/forge.svg)

Six GGUF files became four independently loadable models. **3,142 tensors, 6.01 MiB total layout overhead.** All four 32-ID continuations and 28,700,672 target logits matched their original GGUF controls. The layout alone produced similar decode rates and slower startup in this screen. [Raw measurements, tuning and limits](experimental/forge/README.md).

### APEX · time to complete 16 tokens

![Draft recall on 30 code prompts: Qwen3.6 improved on 24 prompts and Qwen4 on 26, compared with fixed-prefix MTP.](assets/apex.svg)

With the same width-three predictor, **draft recall** reduced median paired whole-call time by **2.70% on Qwen3.6** and **2.38% on Qwen4** against SIN's fixed 65,536-row draft prefix. Both were below the 5% threshold for promotion. All 720 calls, including warmups, returned matching IDs within each model. These are short continuations, not long-form chat or compiler tests.

On the same prompts, **Qwen3.8-27B** with `--twin --early-text` cut time to the first ID by **22.8%** and whole-call time by **11.2%** versus SIN's regular 27B pipeline. These are paired medians from five warmed pairs per prompt. All 360 calls matched on output IDs. [Raw records, paired confidence intervals and commands](experimental/apex/README.md).

### Public baselines · before APEX

[LocalMaxxing](https://www.localmaxxing.com/) verified these six SIN runs on the same APU. Each used a canonical prompt, one warmup, one timed 256-token response and width-three MTP. These are **decode tokens/s from commit `4eaed65`**, not measurements of draft recall or a claim about leaderboard position.

| Checkpoint | Code | Mixed reasoning |
|---|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_XL | [106.1](https://www.localmaxxing.com/en/runs/cmy6rvfq700p6m601ta2jgefo) | [98.8](https://www.localmaxxing.com/en/runs/cmy6rvkmb00p9m601g0kcy5hj) |
| Qwen4-35B-A3B UD-Q4_K_M | [84.9](https://www.localmaxxing.com/en/runs/cmy6pnfxu0035m601f1tvmfpy) | [98.7](https://www.localmaxxing.com/en/runs/cmy6png5o0038m601g1le7yr9) |
| Qwen3.8-27B Q4_K_M | [27.9](https://www.localmaxxing.com/en/runs/cmy6rwfhd00pem601wt19nrz4) | [27.5](https://www.localmaxxing.com/en/runs/cmy6rwl3200phm601sj7f9g91) |

### Qwen4 35B: a matched counting result

![Qwen4 decode with separate MTP: SIN 90.30, 78.30, 139.84 versus Vulkan 67.56, 68.21, 101.00 tokens per second on prose, code, counting.](assets/qwen4.svg)

On counting, **139.84 vs 101.00 tok/s** with identical 64 output IDs and width 5 on both engines. Prose and code took different paths across engines. All 108 SIN calls, including warmups, matched native serial. The chart selects each engine's best tested sidecar width per prompt, not a single automatic policy. SIN used a 65,536-row proposal head; the target scored all 248,320 IDs. Plain decode was close to Vulkan. [Results, settings, timers and limitations](experimental/stock/README.md).

**What a streaming client saw:** On 30 short code prompts, SIN's default server finished sooner on 28 but delivered first text sooner on only 12. The [opt-in `--early-text` path](docs/qwen4.md#reducing-first-text-latency) avoids extra prompt passes and sends the first verified ID before preparing the last draft. A repeat with fresh Vulkan controls measured:

| Client metric · median | SIN early text | Vulkan b13097 | SIN faster |
|---|---:|---:|---:|
| First visible text | 129 ms | 145 ms | 27/30 |
| Complete response | 315 ms | 409 ms | 29/30 |

Same API, sidecar and 2,048-position limit. SIN width 3 vs Vulkan width 4, up to 16 outputs, one timed pair per prompt. **17/30** returned identical text; SIN won 16 of those on each metric. This reused development set is not a universal ranking. [Protocol and raw data](experimental/stock/README.md#opt-in-first-text-experiment).

### Qwen3.6 35B: how many tokens per pass?

On two [frozen sets](experimental/heldout/README.md) of 30 prompts each, width 3 saved **25.99%** median paired whole-call time on code and **6.50%** on multilingual text against **SIN serial**, with matching IDs. These 16-output tests are separate from the following 64-output comparison.

![Median decode throughput for Qwen3.6 35B: SIN with up to five proposals reaches 110.49, 99.52 and 120.43 tokens per second on prose, code and counting.](assets/decode.svg)

**One SIN setting led the tested Vulkan configurations on these three development prompts.** On counting, where every configuration produced identical IDs, SIN with up to five proposals delivered **120.43 tok/s** versus **114.22** for the fastest tested Vulkan setting. Plain Vulkan beat plain SIN on all three. The two other prompts had cross-engine token differences. The small prose lead is particularly sensitive to run variation.

- [SIN HIP](experimental/preview/sin.jsonl): 16-row prompt tiles; MTP 3 uses up to three drafts, MTP 5 · gap up to five with a logit-gap cutoff of three. Both use a 65,536-row proposal head. All 54 generations including warmups matched SIN serial.
- [llama.cpp b13097 Vulkan/RADV](experimental/preview/vk.jsonl): same GGUF and input IDs. Widths 1–5 are maximum draft counts. Both engines had one warmup and five measured calls per configuration, 64 outputs. SIN rotates modes; Vulkan runs in separate server processes. Decode excludes prompt and first token. Timing boundaries and context allocations differ.
- [Correctness](experimental/preview/exact.jsonl): every target logit matched serial SIN byte-for-byte across seven tile sizes on a 256-position forced history, including a separate partial-rollback replay. This is not proof of cross-engine equivalence.

These fixtures informed tuning. On three new prompts, SIN led on Rust and database explanation but **lost on translation** (72.50 vs 91.81 tok/s with matching IDs). Read the [fresh prompts](experimental/preview/README.md#fresh-prompts) before extrapolating. These preview 1 numbers measure raw generation, not the cost of an agent turn.

### 27B: same output, Vulkan still ahead

![Qwen3.8 27B greedy code continuation. SIN serial 11.46, SIN width 3 28.45 and Vulkan width 5 33.68 tokens per second.](assets/dense27.svg)

All 24 runs matched on 64 output IDs. Native speculation reduced SIN's median generation time from 6.12 to 2.85 seconds, but the fastest tested Vulkan setting still finished sooner. One prompt, three timed turns per setting. [Raw data, different timing boundaries, context and rollback checks](experimental/hybrid_preview/README.md).

### Qwen3: when drafting costs more than it saves

![Median time for 32 outputs. Fixed drafting reduced dense time from 881 to 501 ms but increased Coder time from 472 to 582 ms. Predictive mode took 558 and 472 ms respectively.](assets/policy.svg)

A fixed 0.6B draft helped the dense model but slowed Coder on the same prose prompt. The [predictive gate](docs/predict.md) can skip drafting; here it recovered Coder's ordinary time but missed the best dense result. These are **whole generation calls**, not decode rates. All [72 calls](experimental/phase6/device/predict.jsonl) across three fixtures, including warmups, matched the corresponding ordinary output IDs. Two measured rounds per case cannot establish a general policy winner.

For a different bottleneck, [grouping routed experts during Coder prefill](experimental/phase6/README.md) reduced median paired engine time by **28.7%** on 30 short code continuations from one repository, with identical IDs. `--grouped` requires split weights. The separate `--wmma-fp16` experiment changes arithmetic and can change tokens.

## Architecture

![Qwen3 decode flow: Python chooses optional history, source or GPU proposals. The HIP target verifies them and the controller advances only committed positions.](assets/architecture.svg)

The [Qwen controller](qwen/engine.py) calls `runtime/lib/libsin.so` through Python `ctypes`. [HIP kernels](src/qwen.hip) keep packed weights and attention state on the GPU. **ASCEND** scores the current token and proposals in one causal pass. At the first mismatch it emits the target's correction; if every proposal matches, it can emit a bonus token. Rejected positions never become visible history.

**DOMINION** measures time per emitted token and can switch strategies or stop drafting. `--source FILE` indexes only explicitly named UTF-8 files, up to 64 KiB each and 512 KiB total. They provide candidates, not prompt context. See the [execution guide](docs/engine.md) for tuning and the [SHNF layout](docs/shnf.md) for persistent paired expert weights.

### How FORGE loads a model

The [compiler](forge/format.py) relocates tensors in execution order, aligns them to 4 KiB, records reverse mappings and verifies source digests. [Bounded views](forge/io.py) expose only the requested section without extracting it to another file. Qwen4 can keep its target, file-backed lexical table and optional predictor together. Quantization blocks stay intact; the HIP kernels are shared with the GGUF path. The [SHNF v1 cache](docs/shnf.md) is separate.

### How APEX verifies hybrid models

[Qwen3.6 and Qwen3.8](hybrid/pipeline.hip) alternate recurrent and attention blocks. [Qwen4](hybrid/four.hip) also tracks four residual streams and fetches only the per-token slices of its second shard. A native NextN block proposes successors. The verifier retains recurrent state for each proposed position, commits the accepted prefix and overwrites rejected history. With [draft recall](docs/recall.md), 4,096 candidate slots from recent target reductions supplement a small draft vocabulary. The target still chooses from 248,320 IDs.

### Where Blood and FTLC fit

On repeated text, finding a previous occurrence can avoid running a second neural network. `--draft lookup` and the history lane of `--adaptive` use [two persistent CPU processes](qwen/lookup.py) connected by pipes. They exchange token IDs, not model weights.

1. **Blood sets the search budget.** The [scheduler](scheduler/main.blood) inspects recent repetitions. Sparse text gets a bounded backward search; highly repetitive tails go straight to the linear matcher.
2. **FTLC compiles the C23 lookup worker.** The [worker](scheduler/worker.c) finds the longest earlier match for the current suffix, switching to a linear search when the budget runs out. It returns the tokens that followed the match. Only the GPU target can accept them.

In the separate TinyStories lab, [Blood](runtime/main.blood) drives the native C ABI and FTLC builds a [standalone matrix-vector worker](src/worker.c). Neither replaces HIP for Qwen. Keeping the FTLC code in standalone processes avoids a ROCm dynamic-linking incompatibility found in the compiler trials. The workers stay alive to avoid paying process startup for each proposal.

```sh
# Optional full build, after creating .venv above. Review the download script first.
./scripts/toolchain.sh
./scripts/setup.sh doctor full
./scripts/setup.sh full
./sin qwen "$DENSE" 'def merge_sorted(' --draft lookup -n 64
./sin qwen "$DENSE" 'case 20:' --adaptive --draft "$SMALL" --source experimental/table.inc -n 64
```

The [toolchain bootstrap](scripts/toolchain.sh) downloads and verifies Blood 0.0.25 and FTLC 0.4.28 for a fresh `tools/` directory. If already provisioned, use `./scripts/toolchain.sh --verify` instead. Full setup builds the native front end and scheduler workers. Bare `./sin` runs the native self-test only after this build.

### How the hybrid paths differ

The [GPU pipeline](hybrid/pipeline.hip) runs 30 recurrent and ten attention blocks on 35B. The 27B specialization runs 48 recurrent and 16 attention blocks with dense SwiGLU instead of routed experts. [NextN](hybrid/pipeline.py) can propose up to five tokens beyond a confirmed token. The target scores the entire causal window in one pass. Six state banks preserve every possible accepted prefix. Rejected rows need no host copy. On 35B at four or more rows, grouped expert projections reuse weights across matching routes. This path does not use the Qwen lookup workers.

`--tile 16` batches prompt rows. `--draft-vocab 65536` limits **only** the proposal head, never the target's 248,320 logits. `--min-gap 3` stops extending the chain when the two highest proposal logits are less than three apart. These settings can waste work on less predictable prompts or languages with many high token IDs. Omit `--mtp` to run the target alone.

## Local API

```sh
./sin qwen "$DENSE" --ctx 4096 --serve 18744 --prefix-cache
```

In another shell:

```sh
base=http://127.0.0.1:18744
curl -fsS "$base/health"
curl -fsS "$base/v1/models"
curl -fsS "$base/v1/completions" -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16}'
```

The [server](qwen/api.py) implements an OpenAI-style subset, including `POST /v1/chat/completions`, SSE streaming and a limited tool-call adapter. Fixed chat formatting, greedy only, `n=1`, no custom stop strings. One active request; busy requests receive HTTP 429. The server never executes tools. Clients must validate names, arguments and permissions.

**Trusted local use only.** Loopback, no authentication. Do not forward the port or share a cached session across users. `--prefix-cache` reuses one exact token prefix; `--branch-mib 64` budgets extra GPU KV storage for one alternate prefix. Neither is a security boundary. No disk KV, multimodal serving or NPU backend.

### Horizon Code

With [Horizon Code](https://github.com/JH427/horizon-code/blob/main/docs/sin.md) built from a revision with SIN support, run from a trusted workspace:

```sh
horizon-code -sin-command /absolute/path/to/SIN/sin -sin-model "$CODER" -capability safe
# Or select the new hybrid server (also works with "$HYBRID"):
horizon-code -sin-command /absolute/path/to/SIN/sin -sin-model "$HYBRID27" -sin-pipeline -capability safe
```

Horizon starts a private loopback server, verifies its identity and context, and stops it on exit. Omit the SIN flags to use the original launcher. The hybrid option uses one 4,096-position session with a GPU checkpoint and [single-call tool adapter](docs/hybrid-serving.md), not the conventional two-branch cache. Large histories and file reads can exhaust the budget. The harness owns tool execution and permission checks.

## Reproduce the checks

Run from the repository root with the variables above. Keep GPU trials sequential.

```sh
make check-cpu                                # no GPU or weights
make check-hybrid                             # HIP recurrence differential
make pipeline-test HYBRID="$HYBRID"           # short 35B checks
.venv/bin/python -m experimental.hybrid_verify "$HYBRID"
.venv/bin/python -m experimental.preview.run "$HYBRID" --rounds 5

# After the full build:
make test
make qwen-test QWEN="$SMALL"
.venv/bin/python -m experimental.race "$DENSE" "$CODER" --draft "$SMALL" \
  --rounds 2 --tokens 32 --source experimental/table.inc --predictive
```

[Experimental index](experimental/README.md) · [Research gates](experimental/RESEARCH.md) · [Silicon measurements](experimental/research/silicon.md) · [Earlier research](experimental/research/README.md)

## License

[MIT + No Capture (MITNC-1.1)](LICENSE) · `LicenseRef-MITNC-1.1` · © 2026 JH427. **Source-available, not standard MIT or OSI open source.** Read the [full terms](LICENSE) for the conduct-based exclusions, safe harbors and redistribution requirements. [Upstream license](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE). Copies previously released under MITNC-1.0, including [v0.4.0](https://github.com/JH427/SIN/blob/v0.4.0/LICENSE), retain those terms. External models and tools have their own licenses.
