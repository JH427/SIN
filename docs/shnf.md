# Persistent SHNF v1 gate/up cache

For complete, independently loadable models use [SHNF v2 and FORGE](forge.md). This page covers the older optional partial cache.

For a compatible Qwen3 Coder GGUF on gfx1151, run this twice from the project root:

```sh
SIN_Q_MODE=fast ./sin qwen "$CODER" 'Hello' -n 8 --shnf-cache build/shnf/coder
```

The first run builds missing layers. The second should report all layers
reused on stderr. Omit `--shnf-cache` to use the normal GGUF path; no cache
is discovered implicitly. In Python, pass `shnf_cache=directory` to `Engine`.
The older `--shnf-pairs` is a separate in-memory experiment that keeps both
layouts. Do not combine them.

## What is stored and executed

- All layers must have Q4_K expert gate and up tensors, 2048 input columns,
  768 rows, 128 experts and 8 selected experts per token. Use fast mode.
- Each file is SHNF v1, identical in layout to the single-layer `sin shnf`
  experiment. A 4096-byte header contains `SHNF`, a little-endian u32 JSON
  length, JSON and zero padding. The payload interleaves **unaltered** 1152-byte
  gate and up rows in expert-major order. No requantization. Losslessness
  refers to weight bytes, not bit-identical floating-point reduction order.
- `wf_q_open_shnf` copies one verified payload at a time into a single HIP
  allocation per pair. It never uploads the corresponding split tensors.
  The paired SwiGLU launch in `src/paired.hpp` handles prefill and decode.
  Profiles skip those two slots. All other weights still come from the GGUF.
  There is no split-kernel fallback on this handle.
- A 48-layer cache uses 10.125 GiB on disk plus headers. This replaces
  10.125 GiB of split **device weights**, not the original GGUF on disk.
  The loader maps at most one cache layer at once; the OS may retain file
  pages. Verification reads both sources on every open. Do not assume a
  startup or generation speedup.

## Integrity and cleanup

Use a private local directory, keep model and cache files immutable during
loading, and treat entries as model weights subject to the same license.
Each filename is the SHA-256 of the canonical header including layer index,
plan and both source tensor hashes. Changes select new entries. The loader
checks file length, the complete expected header and every paired row against
the current GGUF before upload. A miss is written to a private temporary file,
verified and atomically renamed. A malformed hit stops loading: remove the
reported entry and retry. A failed run may leave completed layers for reuse.
No automatic eviction; delete obsolete cache directories when not in use.

CPU-only test (one synthetic layer, no model or HIP required):

```sh
PYTHONPATH=. .venv/bin/python -BP tests/shnf_cache.py
```
