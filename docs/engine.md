# Inside SIN-SH

```
local GGUF → bounded directory + BPE → resident compressed tensors
                                          ↓
 CPU suffix / source / small GPU → candidate tile → causal HIP target
                                          ↓
                              accept prefix · correct · rewind
```

The Qwen controller is Python + ctypes; the native ABI lives in `runtime/lib/libsin.so`. `src/qwen.hip` owns device allocations, execution and verification. `src/packed.hpp` reads eight weights per lane, `src/batch.hpp` handles token-major attention, routing and selection. No general-purpose inference framework is linked. Tuned on the Ryzen AI Max+ 395 / Radeon 8060S. This is neither a generic ROCm backend nor a CPU fallback for Qwen.

## Modes

`SIN_Q_MODE=fast` is the default. `legacy` selects scalar HIP with host argmax, `packed` swaps in vectorized weights, `serial` disables prefill batching, `graph` enables experimental HIP replay and `unfused` separates expert gate/up. Use `--retune` to recalibrate. Adaptive drafting and persistent SHNF require `fast`.

- `--draft lookup`: Blood decides a comparison budget, a persistent FTLC process searches the token history, the target verifies. Build with `make phase4-scheduler`. `--draft FILE` instead loads a second GPU model with matching vocabulary and stop IDs. Both models must fit.
- `--adaptive`: requires the CPU workers. Calibrates with two ordinary steps. First tries a sufficiently long local source or history match, then the neural draft if supplied, otherwise plain decoding. Full hits and misses adjust the neural width between one and `--draft-width` (maximum seven). A moving estimate of seconds per emitted token pauses costly strategies. Initial thresholds are experimental, not universal. The drafter catches up after gaps. Metrics include per-lane round and width histograms.
- `--source FILE`: implies adaptive mode. Explicit UTF-8 inputs only, ≤64 KiB each, ≤512 KiB total. Index of four-token suffixes, up to 16 postings each, extends matches backwards by up to 64 tokens. No folder crawling or source execution. Files are candidate material, not prompt context.
- `--prefix-cache`: exact longest common token prefix on one model handle. Recompute the last prompt token for fresh next-token scores. Discard the divergent tail by position; this is not memory erasure. No disk KV. A new request is not a new security boundary.
- `--shnf-cache DIR`: on supported Coder models, store verified lossless paired expert rows and upload in place of split weights. Use a trusted private directory with at least 11 GiB free. [Layout and limits](shnf.md). `./sin shnf FILE --layer 0` builds a standalone artifact for inspection, not a whole checkpoint.

## Correctness and limits

One target call scores `[last token, draft…]`. A matching prefix is followed by a target correction, or a bonus if all proposals match. Only committed positions are visible on the next call. The CPU controls rollback, the GPU selects IDs. Test against ordinary SIN after any kernel or launch change; floating-point reductions may diverge even under greedy decoding. The 16,384-position ceiling is further restricted by the model. No prefix reuse across simultaneous slots, NPU backend or multimodal serving. Hybrid decoding and MTP run in a [separate research driver](hybrid-decoder.md), not this API.

`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` are an API subset. Single active request (429 if busy); fixed chat formatting, greedy only. Tool names must be advertised; clients remain responsible for validating names, arguments and permissions. `./horizon` is an optional adapter for a separately installed Horizon Code. Set `HORIZON_CODE`, `SIN_MODEL`, `SIN_PORT`; `SIN_PREFIX_CACHE=1`, `SIN_ADAPTIVE=1`, `SIN_DRAFT` are optional. No production configuration is edited.

## Toolchain

`make gpu` skips Blood and FTLC. Full build: install Blood 0.0.25 and FTLC 0.4.28 on PATH, pass absolute `BLOOD=` and `FTLC=` paths to Make, or review and run `scripts/toolchain.sh` to download the two checksum-verified releases under ignored `tools/`. Tested with GCC 16, Clang 23, ROCm 7.2. Native CPU kernels target Zen 5. Put optional local path overrides in ignored `local.mk`. `make clean` deletes the entire `build/` directory; keep durable caches elsewhere.

The Blood front end and `./sin generate` support the F32 TinyStories 260K GGUF profile only, not Qwen. `make demo MODEL=/path/to/stories260K.gguf` and `make compare MODEL=… REFERENCE=/path/to/llama-completion` exercise it. The C ABI retains `wf_*` symbols for compatibility. The bare `./sin` self-test needs `make all`.
