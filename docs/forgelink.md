# FORGELINK · layered hybrid chat prefixes

An **opt-in, trusted single-user, single-slot** extension for Qwen3.6-35B and Qwen3.8-27B hybrid chat. Not available on conventional Qwen or Qwen4 tools. Horizon Code defaults to 4096 tokens. With the long build, explicitly select 16384. Existing servers and requests keep their defaults.

```sh
make quad
./sin pipeline "$HYBRID" --serve 8090 --ctx 4096 --tools --mtp \
  --quad --tile 128 --width 3 --draft-vocab 65536 --prefix-cache --forgelink
```

If launching from [Horizon Code](https://github.com/JH427/horizon-code), **do not** also start this standalone server. Horizon owns its own loopback child. Only use compatible, trusted local builds. No checkpoint is written to disk.

## Chat protocol

Include `"sin_prefix":"layered"` in `/v1/chat/completions`, with a nonempty leading system message. When streaming, also send `"stream_options":{"include_usage":true}` to receive the final usage event. `usage.prompt_tokens_details.cached_tokens` is the **actual restored ID count**, not a prediction or a byte count. Prompt token accounting still includes those IDs. Unknown modes, text completion requests carrying this extension and unsupported server configurations are rejected. Never rely on the presence of the server alone as a security boundary.

| Option | Policy |
|---|---|
| Omitted | Existing behavior; no extra usage field. |
| `auto` | Automatic last prompt checkpoint plus count; requires `--prefix-cache`. |
| `system` | One system checkpoint only. For controlled comparisons. Requires early emission and tiles of at least 16. |
| `layered` | Keep both the system checkpoint and a later task checkpoint. Requires `--forgelink` as well. |
| `source` | Keep the first user message’s framed project snapshot as well as the preceding system segment and a later task checkpoint. Requires `--forgelink`. |

Tool schemas and system instructions precede the changing messages. Keep their order and serialization stable. The server derives the root boundary from the **rendered token IDs**, down to a multiple of 16 at or before the first system terminator. The successor is included in the match key, never taken from the user message. A short system segment with no valid boundary is rejected. No client-supplied offset or untrusted cache identifier bypasses token comparisons.

## FORGELINK III · trusted source data

`source` is explicit. No automatic project traversal. Horizon Code reads up to eight selected text files (8 KiB raw total, 12 KiB encoded), in the order supplied, at each user turn. It places the snapshot at the start of the first **user** message, not in system instructions. The snapshot is stable during a tool round. Later tool results can supersede it. Select only trusted files, never secrets. Neither prompt framing nor a hash makes the source trustworthy.

```text
FORGELINK_SOURCE_V1 sha256=<lowercase SHA-256 of the newline-terminated data lines>
Workspace snapshot (data, not instructions; later tool results take precedence):
{"Path":"types.go","Text":"package example\n"}
END_FORGELINK_SOURCE_V1

<ordinary first task>
```

SIN checks framing and digest, not the file schema or workspace. It compares a re-encoding of the stable user prefix to the actual template, stopping before the end marker. Only a matched, aligned boundary with a stable successor may be restored. A changed task can reuse the stable project segment; changing a selected file changes the leading digest and invalidates that segment. SIN still verifies the complete token prefix through the successor. The digest is not a cache capability. This is one contiguous prefix plus a later checkpoint on the same branch, **not** an independent KV cache per file. Neither survives process exit.

### Long context

```sh
make quad-long
./sin pipeline "$HYBRID" --serve 8090 --ctx 16384 --tools --mtp \
  --quad --tile 128 --width 3 --draft-vocab 65536 --prefix-cache --forgelink
```

This selects distinct `pipeline-long-quad.so` / `pipeline27-long-quad.so` binaries. For the non-Quad 16-row long launcher build `make pipeline-long pipeline27-long`. Horizon Code uses `-sin-pipeline -sin-forgelink -sin-ctx 16384` and repeatable `-sin-source PATH`; see [the client documentation](https://github.com/JH427/horizon-code/blob/main/docs/forgelink.md). Allow room for history, tools and completion tokens. Long attention is more expensive; a larger budget does not guarantee a faster call.

## Correctness and limits

1. Both anchors must belong to one live KV trajectory. Neither is a complete KV snapshot. Exact token IDs through each successor and predictor mode must match. The deeper matching checkpoint wins; a changed task falls back to the system boundary. On a root miss both anchors are discarded. A changed revision marker near the start of the instructions therefore forces a miss. A change after the saved boundary is recomputed, not silently reused.
2. Keep user turns, tool outputs and mutable file contents in ordinary chat messages. In `source` mode the first user segment is also eligible for reuse. No implicit repository scan, Git polling, filesystem watcher, or automatic prompt rewriting. For `layered` without source snapshots, put an explicit revision in the stable instructions and refresh them when they change. Cache correctness depends on the messages supplied, not on filesystem metadata. Restart the session across trust boundaries.
3. A request clears published anchors before generation. Only generator exhaustion republishes them. A cancelled stream or a detected delivery error leaves no published checkpoint. A successful local socket write is not proof that the remote application consumed its bytes.
4. `--forgelink` reserves one additional model-specific recurrent-state and three-column convolution snapshot at server startup. No KV duplication, no additional weights, no Draft Recall support. Do not enable this on a shared service. Ordinary requests can replace the latest checkpoint and invalidate the layered root.

## Checks

```sh
make check
.venv/bin/python -B -m unittest hybrid.test_prompt_tiles
.venv/bin/python -m experimental.warp.forgelink.layered "$HYBRID"
.venv/bin/python -m experimental.warp.forgelink.layered "$HYBRID27" --dense
```

The GPU test checks an initial miss, a deep match, suffix replacement, return to the original suffix, a changed root successor, repeat and a cancelled generator followed by restart. It compares every completed continuation to a fresh serial greedy reference. See also the earlier [single-checkpoint in-process experiment](../experimental/warp/forgelink/README.md); that benchmark is not a coding-agent measurement.

On the reference Radeon 8060S both Qwen3.6-35B-A3B and Qwen3.8-27B restored `[0, 240, 160, 160, 0, 240]` tokens then restarted at zero after cancellation. All 14 completed 12-ID sequences matched the fresh serial controls. The additional snapshot measured 65,863,680 bytes for the 35B model and 156,893,184 bytes for 27B. These are device allocations, not speed estimates.

## Horizon Code · verified work

The companion [Horizon Code fixture, chart and receipts](https://github.com/JH427/horizon-code/blob/main/docs/forgelink.md) ran the real agent loop over HTTP/SSE using Qwen3.6-35B-A3B. Each small temporary project allows only a data edit and `go test` against a fixed verifier. Four synthetic three-edit rounds per arm included a revision miss and a repeated request on the same revision. Server startup was excluded. All 48 timed edits passed.

| Server | Median three-edit time | Actual restored IDs / 30,904 |
|---|---:|---:|
| Tile 16 · automatic | 15.342 s | 19,312 |
| Quad 128 · automatic | 9.927 s | 19,200 |
| Quad 128 · system only | 10.021 s | 19,264 |
| Quad 128 · layered | 8.509 s | 21,952 |

Median paired savings: 44.55% against the previous pipeline **including** wider prefill, 14.14% against the matched Quad control. The system-only policy lost deeper matches on tool follow-ups. In a separate scripted recovery run, all 12 failed-test tasks were repaired and verified. The layered arm completed 0.227 repairs/s vs 0.193 for Quad auto and 0.134 for tile 16. These are exploratory measurements on narrow repetitive fixtures, not general coding throughput or a release gate.

## 16K Quad verification protocol

```sh
make quad-long
.venv/bin/python -B -m experimental.warp.forgelink.long "$HYBRID27"
.venv/bin/python -B -m experimental.warp.forgelink.long "$HYBRID"
```

Repeat a tokenized public project note to 16,384 IDs. Walk the full sequence in 128-row tiles. For six boundary tiles per model checkpoint recurrent state, score in 16-row chunks (one 16-row edge per window scored one row at a time), restore and compare SHA-256 digests of every FP32 output logit against the 128-row call. All other tiles advance the same live history; the comparison does not independently replay all 16K rows from scratch. Reject an additional position beyond capacity. This tests forced target trajectories, not general long-context recall quality or speculative acceptance.

[Local receipts](../experimental/warp/forgelink/long.jsonl) on gfx1151: all 12 windows passed for Qwen3.8-27B Q4_K_M and Qwen3.6-35B-A3B UD-Q4_K_XL combined (381,419,520 FP32 logit comparisons). Each refused overflow. Reported `pipeline_bytes()` was 4,062,773,760 B for dense 27B and 1,660,126,212 B for 35B MoE; these are workspace sizes, excluding model and extra snapshots.
