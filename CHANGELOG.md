# Changelog

## Unreleased · contributor tooling

- Added a [contributor guide](CONTRIBUTING.md), issue forms, private reporting instructions and a [model-free gfx1151 check](docs/strix-halo.md). `make check` runs the offline checks used by the Python 3.11 and 3.14 CI jobs.
- New revisions adopt [MIT + No Capture 1.1](LICENSE). This is a substantive change from the named-party MITNC-1.0 exclusion to conduct-based terms. Previously distributed copies keep their original license.

## 0.4.0 — FORGE

- [SHNF v2 compiler](docs/forge.md), checked reversible tensor relocation, native section loading and one-file Qwen4 including the optional predictor. Original GGUF execution, v1 paired cache and C ABI 1 retained.
- `sin chat`, automatic `sin run` dispatch, named library, local discovery, verified compilation, restoration, benchmarking and optional measured presets. `./scripts/setup.sh forge` builds all short-context decoders.
- [Local measurements](experimental/forge/README.md) include the startup regression. The format does not introduce a new quantizer or a default inference speed claim.

## 0.3.0 — APEX

- [Draft recall](docs/recall.md) reuses recent target candidates for NextN proposals on all three hybrid families. Disabled by default. Rebuild all private HIP libraries; no change to C ABI 1 or SHNF v1.
- Experimental `--early-text` serving for the Qwen3.6 and Qwen3.8 pipelines. Optional `make pipeline27-twin` and `--twin` for paired 27B K-quant projections. [Development timings and checks](experimental/apex/README.md).
- Native stock [Qwen4-35B-A3B](docs/qwen4.md) split GGUF inference, CPU per-layer table gathers, HIP hyper-connections, embedded and sidecar NextN, streamed completions and text chat. `make four`; separate from the Qwen3 pipelines. Text only, up to 2,048 positions.
- [Qwen4 Vulkan comparisons and Qwen3 checks](experimental/stock/README.md), including a 60-prompt serial vs speculative Qwen3.6 test and Qwen3.8 alternate quantization controls. Experimental `pipeline-long` and `pipeline27-long` build targets, not the default.

## 0.2.0-preview.2

- New Qwen3.8-27B Q4_K_M dense GPU path with native NextN. `make pipeline27` builds the new specialization. Rebuild the 35B library with `make pipeline` too; the internal layout changed. No change to public C ABI or SHNF.
- 4,096-position hybrid context, ring-buffer convolution and optional single-session recurrent checkpoint. [Boundary and throughput results](experimental/hybrid_preview/README.md) include the 27B loss to Vulkan.
- Opt-in loopback hybrid chat, verified-token SSE, strict single tool calls and feedback for Horizon Code. Greedy text only. No authentication, automatic model provisioning or claim of general tool reliability. See [usage and limits](docs/hybrid-serving.md).

## 0.2.0-preview.1

Source preview for Linux x86-64 on AMD Strix Halo (gfx1151), not a stable API release. Model weights and external toolchains are not distributed. The public C ABI remains version 1 and SHNF remains version 1. Rebuild native code before using the new Python controller. Do not reuse an older `pipeline.so`.

- **35B research pipeline:** wider prompt tiles, grouped hybrid experts, chained native NextN up to five drafts, optional proposal-only vocabulary cap and confidence cutoff. The verifier still uses the full target. Six recurrent banks add 240 MiB versus the earlier two-bank prototype. See the [data and limitations](experimental/preview/README.md).
- **Local service:** stricter request framing and validation, bounded token budgets, SSE error signaling, single active inference and loopback-only discovery. Unsupported origin-bearing browser requests are rejected. Use only with trusted local clients.
- **Distribution:** [setup and verification](docs/release.md), dependency pin, offline doctor, checksum-verified optional Blood/FTLC bootstrap and CPU contract tests. No automatic model downloads or service changes.
- **Integration:** the conventional Qwen3 API can be launched by [Horizon Code](https://github.com/JH427/horizon-code). Its tool loop is separate from the experimental 35B CLI.

Known limitations: greedy only, no authentication, no multi-tenant isolation. The short-context 35B pipeline is not a replacement for the conventional Qwen3 server. Cross-engine numerical differences and proposal acceptance can affect timings. No NPU execution or universal throughput guarantee.
