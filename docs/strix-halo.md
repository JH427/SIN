# Strix Halo builder lab

**Can another gfx1151 system reproduce SIN's state and attention checks?** A laptop, compact workstation and desktop board may expose different memory limits, firmware and power behavior. A clean pass on another machine is useful even without throughput numbers. This is an independent project, not an AMD product or endorsement.

## First check: no checkpoint required

Use a clean, trusted checkout of `main` on Linux x86-64. Reference device: Ryzen AI Max+ 395 / Radeon 8060S (RDNA 3.5, wave32). You need Python 3.11+, GNU Make, ROCm with `hipcc` targeting `gfx1151`, and access to the intended GPU. No `pip`, model download, root access, driver override or running server is required. On a multi-GPU machine confirm the selected device yourself; the printed target is the **build target**, not device attestation.

```sh
git clone https://github.com/JH427/SIN.git
cd SIN
git rev-parse HEAD
make check-halo
```

Run one GPU job at a time. This builds and runs a CPU/HIP Gated DeltaNet differential (including restoring state after an alternate branch), then compares the GPU sparse indexer to the CPU reference through 16,384 positions. It checks membership, duplicates, order, incomplete groups and replacement inputs. It does **not** run an LLM, validate incremental model caches or measure token speed. Success means the command exits zero, including `PASS: CPU vs qsa_test` and a final JSON environment line. Nothing is uploaded. The line reports the tracked checkout, not untracked files or binary provenance.

[Share a hardware report](https://github.com/JH427/SIN/issues/new?template=halo.yml). Review the JSON first; add the system model, RAM, OS, actual GPU, power mode and outcome. If it fails, include the first relevant error with paths removed. No serial numbers, hostnames, environment dumps or full `rocminfo` logs. If reporting an existing configuration, mention overrides; do not change clocks, firmware, kernel settings or permissions to chase a score.

## With local weights

Follow [setup and verification](release.md) and use a supported model you already have rights to run. For a small format comparison, use the **same model** in GGUF and locally compiled SHNF. Use a fresh output location; compilation requires additional disk space.

```sh
./sin compile "$SMALL" -o ./trial.shnf --verify
./sin benchmark "$SMALL" ./trial.shnf --compare --rounds 5 --tokens 32
```

This is a smoke comparison, not a speed claim. Report whether files were warm, what tuning was performed and whether generation agreed. For a Qwen4 hardware experiment see [CRUCIBLE × VECTOR](../experimental/warp/crucible_results/README.md). Compare the same quantization, sidecar, context, power settings and output budget. Use the same stop rules. Include serial or reference IDs or hashes from synthetic inputs, plus first divergence if any. Separate load, first token, decode, and complete time. A repeated request is not an independent prompt. See [promotion gates](../experimental/RESEARCH.md).

## Questions for GPU and compiler engineers

- **Memory traffic:** can a hardware counter reliably distinguish bytes requested by a shader from bytes actually fetched from UMA? Start with a known-size stream and record counter units, cache effects and tooling version. Don't equate tensor sizes to DRAM traffic.
- **Wave occupancy:** why does the reversible paired vocabulary layout win at six rows but not at five? Compare ISA, VGPR allocation and occupancy against the conventional two-output control in [the kernel lab](../experimental/warp/crucible.hpp). Keep arithmetic and real shapes fixed.
- **Portability:** do the recurrence and sparse-index fixtures agree across ROCm releases, kernels and memory configurations? A reproducible difference with a small test is more actionable than a full model trace.

For a runtime or compiler regression, isolate a minimal synthetic reproducer before approaching an upstream project. Include the first good and first bad versions if known. Link related reports instead of posting duplicates. Private security issues follow [SECURITY.md](../SECURITY.md).
