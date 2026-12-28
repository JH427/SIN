<p align="center"><img src="assets/sin.svg" width="100%" alt="SIN — Super INference · Strix Halo"></p>

<p align="center"><strong>One APU. One memory pool. Make every fetch count.</strong></p>
<p align="center"><code>gfx1151</code> &nbsp; <code>RDNA 3.5</code> &nbsp; <code>Zen 5</code> &nbsp; <code>Linux x86-64</code> &nbsp; <code>Research preview</code></p>
<p align="center"><a href="#first-light">Run it</a> · <a href="docs/engine.md">Inside SIN</a> · <a href="experimental/README.md">SIN Experimental</a> · <a href="experimental/research/README.md">Pre-Phase VI research</a></p>

**SIN-SH** is a local LLM inference engine built for AMD Strix Halo. It reads quantized GGUF weights, runs its own HIP transformer on the Radeon 8060S, and lets Zen 5 propose continuations the GPU must verify. No llama.cpp or PyTorch inference dependency.

The hardware question is simple: **how many correct tokens can we get out of one trip through memory?** A dense target can reuse the same weights across several proposed positions. A mixture-of-experts model can select different weights at every position. SIN measures both, including the cases where drafting loses.

## Phase VI · GPU-resident NextN

[**Measured results, correctness checks and Vulkan comparison →**](experimental/phase6/device/README.md)

On Qwen3.6-35B-A3B UD-Q4_K_XL, the GPU target reached **54 tok/s** and native NextN **75–81 tok/s** on three short raw-text prompts. Two-row verification reproduced every serial target logit on a 256-position forced history. The tested Vulkan MTP configuration was faster. These are experiments, not new defaults.

```sh
make pipeline
./sin pipeline "$HYBRID" 'The capital of France is' --mtp -n 64
```

[**Grouped Coder prefill, dense WMMA and the 35B hybrid decoder →**](experimental/phase6/README.md)

On 30 short code continuations, grouping routed experts cut median paired Coder engine time **28.7%**, with identical output IDs. The separate Qwen3.6-35B-A3B reference decoder now runs all 40 backbone blocks and verifies real NextN proposals. Both are experiments, not default settings.

## First light

On a Linux Strix Halo machine with ROCm 7.2, `hipcc`, GCC and Clang with C23/`znver5` support, GNU Make and Python 3.11+:

```sh
git clone https://github.com/JH427/SIN.git
cd SIN
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make -j4 gpu

# Supply a local, trusted Qwen3 GGUF. No model download or conversion.
export SMALL=/absolute/path/to/Qwen3-0.6B-Q4_0.gguf
./sin qwen "$SMALL" 'The capital of France is' -n 16 --ctx 512
```

First load calibrates real matrix shapes and saves a local profile. Both `./sin` and `./sin-sh` launch the same build. The Qwen path checks for `gfx1151` and wave32; it will not silently substitute another backend.

### Choose how to spend a decode step

```sh
export DENSE=/absolute/path/to/Qwen3-8B-Q4_1.gguf
export CODER=/absolute/path/to/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf

# Verify proposals from a smaller compatible Qwen3 on the same GPU.
./sin qwen "$DENSE" 'Write a merge sort in C.' --draft "$SMALL" --draft-width 3 -n 128

# Optional Blood + FTLC CPU workers. Review the pinned bootstrap before running.
./scripts/toolchain.sh
make -j4 all && make phase4-scheduler
./sin qwen "$DENSE" 'def merge_sorted(' --adaptive --draft "$SMALL" --source example.py -n 128

# Read a resident MoE target directly, without a second network.
./sin qwen "$CODER" 'Explain the C memory model.' -n 128
```

`--source` indexes only files you name. Replace `example.py` with your own local file or omit the option. The adaptive policy can decline to draft. All proposals must pass a greedy target check; there is no probabilistic sampler.

## What works today

| Path | Status | Details |
|---|---|---|
| Qwen3 dense + Qwen3MoE | **Runs** | Tested 0.6B Q4_0, 8B Q4_1 and Coder 30B-A3B Q4_K_M. Packed Q4/Q6 kernels, batched prefill, GPU argmax. |
| ASCEND | **Opt-in** | Greedy verification, neural draft or CPU suffix lookup, one resident prefix. [Execution guide](docs/engine.md) |
| DOMINION | **Opt-in** | Cost-aware controller, explicit source index, [persistent SHNF expert pairs](docs/shnf.md). |
| Grouped MoE / WMMA | **Opt-in** | `--grouped` for Coder split weights. `--wmma-fp16` for 8B Q4_1 changes arithmetic. [Measured scope](experimental/phase6/README.md). |
| Qwen3.6 35B-A3B / NextN | **Research decoder** | `./sin pipeline` for GPU verification; `./sin hybrid` · [Separate CPU or mixed HIP path](docs/hybrid-decoder.md), short raw text, greedy only. Qwen3.8 27B remains [inspection only](docs/hybrid.md). |
| TinyStories 260K | **Compiler lab** | Independent Blood/C23 Llama path; `make test` exercises the ABI, compiler backends and mapped HIP. |

## Local API

```sh
./sin qwen "$DENSE" --ctx 4096 --serve 18744 --prefix-cache
# In another shell:
curl -fsS http://127.0.0.1:18744/v1/models
```

Loopback only, one active request, no authentication. OpenAI-style completions, chat, SSE and a limited tool-call adapter. **Do not expose the port, forward it to a network, or share cached sessions across users.** The server never executes tools. For trusted local inputs only.

## Bring a stopwatch

```sh
make check-cpu                         # no GPU or weights needed
make check-hybrid                      # recurrence differential on gfx1151
make qwen-test QWEN="$SMALL"            # after the full toolchain build
.venv/bin/python -m experimental.race "$DENSE" "$CODER" --draft "$SMALL" --source experimental/table.inc
```

[**SIN Experimental →**](experimental/README.md) Run the paired policy test, trace actual expert selection, or challenge the [research gates](experimental/RESEARCH.md). Keep prefill, decode, complete-call latency and correctness separate. A fast kernel earns an experiment, not a leaderboard entry.

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE) · `LicenseRef-MITNC-1.0` · © 2026 JH427. Source-available, not standard MIT. The [original 1.0 terms](https://github.com/the-shop/mitnc/blob/v1.1/versions/MITNC-1.0/LICENSE) exclude Anthropic and related parties as defined in Section 2. Preserve the notices and exclusion when redistributing. External models and tools have their own terms.
