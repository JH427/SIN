# Changelog

## 0.2.0-preview.1

Source preview for Linux x86-64 on AMD Strix Halo (gfx1151), not a stable API release. Model weights and external toolchains are not distributed. The public C ABI remains version 1 and SHNF remains version 1. Rebuild native code before using the new Python controller. Do not reuse an older `pipeline.so`.

- **35B research pipeline:** wider prompt tiles, grouped hybrid experts, chained native NextN up to five drafts, optional proposal-only vocabulary cap and confidence cutoff. The verifier still uses the full target. Six recurrent banks add 240 MiB versus the earlier two-bank prototype. See the [data and limitations](experimental/preview/README.md).
- **Local service:** stricter request framing and validation, bounded token budgets, SSE error signaling, single active inference and loopback-only discovery. Unsupported origin-bearing browser requests are rejected. Use only with trusted local clients.
- **Distribution:** [setup and verification](docs/release.md), dependency pin, offline doctor, checksum-verified optional Blood/FTLC bootstrap and CPU contract tests. No automatic model downloads or service changes.
- **Integration:** the conventional Qwen3 API can be launched by [Horizon Code](https://github.com/JH427/horizon-code). Its tool loop is separate from the experimental 35B CLI.

Known limitations: greedy only, no authentication, no multi-tenant isolation. The short-context 35B pipeline is not a replacement for the conventional Qwen3 server. Cross-engine numerical differences and proposal acceptance can affect timings. No NPU execution or universal throughput guarantee.
