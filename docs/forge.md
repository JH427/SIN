# FORGE · the SIN model compiler

**Input:** a trusted, locally downloaded GGUF supported by a SIN decoder. **Output:** one self-contained SHNF v2 file. No network access, training, model installation, inference service or external model runtime is required to compile. Keep the source until you have verified the result. A compiled file contains the model weights and tokenizer; apply the original license and access controls to it.

## First run

Follow [the release guide](release.md) to provision the Python environment. For the short-context GPU decoders, run:

```sh
./scripts/setup.sh doctor forge
./scripts/setup.sh forge
./sin models scan
./sin inspect "$HYBRID"
./sin compile "$HYBRID" --dry-run
./sin compile "$HYBRID"
./sin models list
./sin chat Qwen3.6 'Explain what a hash table does in two sentences.'
./sin chat Qwen3.6
```

`HYBRID` is a local Qwen3.6-35B-A3B UD-Q4_K_XL path. Explicit paths always work. When given a bare name instead, `chat`, `run`, `inspect`, `verify`, `restore` and `tune` accept an unambiguous case-insensitive filename prefix in `~/.local/share/sin/models/`. Use a longer prefix or the full path if multiple models match. `models list` shows that directory; `models scan` also discovers GGUFs under local Hugging Face snapshots. `--root DIR` overrides the search (repeatable). No files are fetched. Keep scan results private: they include local paths.

**Chat** formats messages, streams decoded text in the terminal and keeps history in memory. Type `/reset` to clear history or `/quit` to exit. Each line is one message. No HTTP port, tools or transcript file. `-n` sets the reply ceiling (default 256); reset when the context is full. `run MODEL` with no prompt also starts chat. `run MODEL 'prefix'` instead performs a raw continuation with the selected decoder's usual output and options. Use `run MODEL --help` for that decoder. `--serve PORT` uses the existing trusted-loopback server, not the interactive chat loop.

## Compile and verify

```sh
# Explicit output. Verification is mandatory even without --verify.
./sin compile "$HYBRID27" --target gfx1151 -o models/dense.shnf --verify
./sin verify models/dense.shnf --against "$HYBRID27"
./sin run models/dense.shnf 'def gcd(a, b):' --mtp --tile 16 --width 3 -n 64

# Both stock Qwen4 shards and optional matching Q4_K predictor in ONE file.
./sin compile "$FIRST" --second "$SECOND" --sidecar "$MTP" -o models/four.shnf
./sin verify models/four.shnf --against "$FIRST" --second "$SECOND" --sidecar "$MTP"
./sin run models/four.shnf 'def sort_keys(d):' --mtp --draft-recall -n 64
./sin run models/four.shnf --serve 18747 --mtp --early-text

# Conventional Qwen3-Coder; the original split tensor kernels still work.
./sin compile "$CODER" -o models/coder.shnf
./sin run models/coder.shnf 'def gcd(a, b):' --grouped -n 64
```

The second shard is inferred for names ending in `00001-of-00002.gguf`. A separate MTP predictor is never guessed. Without `--sidecar`, Qwen4 uses embedded NextN. With it, `--mtp` selects the bundled predictor. Qwen4 defaults to 2,048 text positions. On the development branch [make four-long](qwen4.md) enables an explicit `--ctx 16384`. The `pipeline` decoders default to 4,096 positions. Separate long builds and [their limitations](../experimental/stock/README.md) are unchanged.

`verify MODEL` scans all sections, checks content digests and reconstructs each original file's SHA-256 in source order. With `--against`, it additionally compares the plan and rereads the specified local originals. To write the reconstructed source (including original metadata, offsets, gaps and trailing bytes):

```sh
./sin restore models/four.shnf -o restored/first.gguf
# Also creates restored/first.ple.gguf and, if present, restored/first.mtp.gguf.
```

The compiler writes to a private temporary file in the output directory and publishes by a same-filesystem hard link, never overwriting an existing path. Use local storage with hard-link support. Budget roughly the original size plus page padding, with at least 1 GiB left free. Interrupted batches can leave previously completed models, and a hard kill can leave `.forge-*` temporary files. A multi-file restore publishes siblings individually. Do not modify a source or executable image while in use. No eviction, source deletion or automatic upgrades.

```sh
# Preview before selecting a directory. One model at a time.
./sin models compile --root "$LOCAL_DIR" --all --dry-run
./sin models compile --root "$LOCAL_DIR" --all --architecture qwen35moe
```

Batch compilation skips unsupported inputs and infers second shards, not separate predictors. Use `--compatible` to explicitly allow a mixture of architectures. Duplicate destinations fail instead of silently picking one revision. For Qwen4 with a sidecar use explicit single-model compilation as above.

## Local tuning and benchmarks

```sh
./sin benchmark "$HYBRID27" models/dense.shnf --compare --rounds 5 --tokens 32
./sin tune models/dense.shnf
./sin chat models/dense.shnf --tuned
./sin run models/dense.shnf 'def gcd(a, b):' --tuned -n 64
```

`compile --optimize maximum` runs the same GPU tuning **after** the verified file has been published. A tuning failure does not delete the model. `tune` screens one synthetic code prefix, one warmup and three measured generations per setting. It ranks eligible options by whole-call median after matching the serial winner sequence. Hybrid candidates include NextN widths 1, 3 and 5, width 4 with recall and gap 1, and paired 27B kernels if built. Early 27B trials are diagnostic, not CLI preset candidates. Conventional Qwen3 keeps the existing engine's shape autotuning. This is a small preset search, not a guarantee of the fastest configuration on your workload. The profile is local under `~/.local/share/sin/tuning/`, separate from the weights. A changed model, kernel build or environment can require retuning. Only allowlisted options are replayed. `--tuned` is opt-in. If the winning setting uses recall, don't combine it with prefix caching.

`benchmark` opens GGUF first, releases it, then opens SHNF. A single startup sample per arm is sensitive to page cache, import order and first-use tuning. Each arm has one warmup followed by the requested measured calls. Decode excludes the first ID. Compare matching models only; first use `verify --against` to confirm identity. For a bundled Qwen4 predictor pass the matching `--sidecar` to the benchmark. Run one GPU workload at a time.

## Format contract

- A 1 MiB header starts with little-endian `<8sQ32s>`: `SHNF` plus u32 version 2, canonical JSON byte count, SHA-256 of that JSON. The remaining header is zero-padded. The manifest specifies `gfx1151`, architecture, decoder, layout `execution-page-v1` and ordered target, optional PLE and optional MTP sections.
- Each section preserves the source GGUF v3 metadata and tensor directory grammar, rewriting the tensor offsets. Packed tensors are placed in kernel-use order at 4 KiB boundaries, not requantized. The relocation table records `[name, offset-field location, source position, byte count, GGML type, section position]`. Positions are section-relative, except for the section base in the file. Padding outside the original directory is preserved as opaque ranges. The execution image is **not** an untouched GGUF with a different suffix.
- A private file mapping exposes only the chosen section. The HIP execution path uploads the resident portion just as for GGUF. Qwen4's PLE table stays file-backed, accessed by positional reads relative to its section. No GGUF extraction, internet access or source path lookup at runtime. The loader checks structure and directory digests, not every weight byte on every startup. Use `verify` for full integrity. Checksums detect damage, not malicious authorship. Only load trusted files.
- The default layout arranges **tensors**, not the quantization blocks within them. It keeps the existing SIN kernels and quantization arithmetic. [SHNF v1](shnf.md) remains a separate, row-interleaved Coder cache. v2 does not imply a change in model quality, reduced memory traffic or a universal speed gain. New quantizers and per-wave layouts require separate evidence.


## Opt-in development builds

Try `./sin chat MODEL --staged-load` or `./sin run MODEL PROMPT --staged-load` with existing hybrid weights first. This overlaps host reads with HIP copies. It does not require another conversion. For experimental gate/up interleaving and the 2048-column Q8 head transform, build `make forge wave32` and use `./sin compile MODEL.gguf --wave32 -o trial.shnf`. Keep the original. The new `wave32-v1` layout is **not supported by v0.4.0**. See [tests, costs and limitations](../experimental/forge/native/README.md).

For Qwen4 follow-ups after `make four-long`, use `./sin chat MODEL --ctx 16384 --staged-load --prefix-cache`. Omit `--tuned` if the profile uses draft recall. The optional single-prefix cache stays in the resident session, not in SHNF. See [long-context comparisons and cache behavior](../experimental/forge/stride/README.md).

### Wide prompt processing (development branch)

`make bulk` adds exact 32-, 64- and 128-row prefill to the hybrid decoders. No weight changes. Try `./sin chat MODEL --staged-load --tile 128`, or for Qwen4 conversations, `./sin chat MODEL --ctx 16384 --tile 128 --staged-load --prefix-cache`. Without the cache, `chat --tuned --tile 128` reuses the existing draft schedule; it does not retune for a new batch size. For `run`, specify the MTP settings explicitly when overriding `--tile`. The original short and long libraries remain separate. [Compatibility, memory tradeoffs and measurements](../experimental/forge/prefill/README.md).

For **Qwen3.6-35B and Qwen4-35B only**, `make span` adds exact `--tile 256` and `--tile 512` on main. Try `./sin chat MODEL --staged-load --tile 256`. Both sizes allocate the larger 512-row workspace. These options do not raise the model context limit. [Measurements, memory costs and reproducible controls](../experimental/forge/scale/README.md).

`make quad` builds a separate exact shared-output path for the three supported hybrid profiles. Use `./sin chat MODEL --tile 128 --quad --staged-load` on main. Tiles 32 and 64 also work. No new weights or tuning are needed. Omit `--quad` to use the existing Bulk path with the same tile size. [GPU profiles and performance limits](../experimental/forge/projections/README.md).
