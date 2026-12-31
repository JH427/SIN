# FORGELINK · stable repository prefix

[Protocol](PLAN.md) · [Synthetic session runner](__main__.py) · [Session measurements](sessions.jsonl)

Repeated coding requests often share a repository description but differ well before the final prompt tile. SIN's default last-tile snapshot may then include the changing task. This experiment lets an in-process caller choose a 16-ID-aligned boundary **inside** a known stable prefix. It reuses the existing single snapshot rather than building an additional cache. No change to normal defaults, HTTP requests, installed launchers or Horizon Code itself.

```python
# Loaded hybrid engine with wide prompt tiles, early emission and cache enabled.
# stable_ids is an estimate from tokenizing just the stable description.
boundary = ((len(stable_ids) - 8) // 16) * 16
result = engine.generate(ids, 8, set(), 'mtp', width=4, tile=128,
                         prefix_boundary=boundary)
```

Only request a boundary when it is an integer multiple of 16, at least 16 and strictly shorter than the full prompt. Requires a snapshot, early emission and paired tiles of at least 16; incompatible with Draft Recall. The eight-ID margin is a fixture heuristic, **not** the correctness check. The engine compares actual token IDs through the successor at the boundary and the predictor mode. A changed key or different requested boundary starts cold. Misses rebuild the snapshot at the requested position. Reuse is in the same live slot, not a transferable KV image. Cancellation invalidates publication. Callers remain responsible for slot and trust-domain isolation. Do not pass private repository data to this runner.

## What is timed

Three synthetic project labels, sharing a template. Each has 14 module descriptions and five sequential INI edits in memory. Requests 1 and 4 are cold by design: the fourth changes the revision near the beginning. Each accepted edit is carried into subsequent prompts. The parser takes the first newline-terminated one-to-four digit value, rejects malformed or ambiguous replacements and compares the **entire** modified configuration with the expected exact edit. It never executes model output or accesses a real repository. All requests generate eight IDs; the continuation after the first line is ignored for editing but compared in full with uncached Quad MTP.

Compare disabled, automatic last-boundary and pinned caches on the same resident Qwen4 35B image, with width four, prefix 65,536, gap one, predictor tail, early prompt, tile 128. Each session starts empty. The existing snapshot is allocated before trials. The outer timer includes construction, tokenization (including the additional prefix encoding for pinned), inference, parsing, ID checks on measured calls and edit validation. No loading, networking, tool dispatch or build time. `first` and `wall` are per-request engine ms; `ms` is the outer session duration. One warm session per arm then two measured sessions in reverse orders. Report session means by project and median paired savings across projects, not an independent sample per turn. The sample is too small for a general performance claim.

```sh
# From repo root. Activated SIN environment, ROCm and standard local
# Qwen4 35B SHNF v2 image with Q4_K sidecar on an idle gfx1151.
make jet
SIN_STAGED_LOAD=1 python -m experimental.warp.forgelink "$FOUR_IMAGE" > local-link.jsonl
python -m experimental.warp.forgelink.report local-link.jsonl
# Archived measurements only; no model required:
python3 -B -m experimental.warp.forgelink.report
```

### Replacement and pruning regression

`python -m experimental.warp.forgelink.edge "$FOUR_IMAGE"` exercises a separate 2,115-ID synthetic input. It pins at 2,064, past the first sparse attention pruning boundary, changes a token immediately after the keyed successor, returns to the old suffix, then changes that successor itself. A final cancellation must drop the cache. Compare all six completed 12-ID branches with independently reset uncached MTP references, including the cold restart. No speed measurement on this check.

## Results · Radeon 8060S

![Synthetic session times](../../../assets/forgelink.svg)

| Five edits | Cold | Automatic | Pinned |
|---|---:|---:|---:|
| Storage | 5,197 ms | 5,279 ms | 3,104 ms |
| Renderer | 5,195 ms | 5,286 ms | 3,100 ms |
| Scheduler | 5,433 ms | 5,463 ms | 3,148 ms |
| Actual hits / 30 timed requests | 0 | 0 | 18 |
| Restored IDs / 11,366 timed input IDs | 0 | 0 | 5,280 |
| Median first-ID time, requests 2, 3 and 5 | 979 ms | 1,003 ms | 248 ms |

**40.32% median paired session-time saving vs cold; 41.34% vs automatic.** The unmodified snapshot included task-specific IDs, so it missed even when the module descriptions stayed identical. Explicit anchoring restored 288 or 304 IDs on each hit; the deliberate revision change always missed. This is a benefit from avoiding repeated prompt processing, not from increasing raw decode speed. The entire session includes those misses. All 15 unique requested edits passed exact configuration checks in every arm; 135 calls including warmups, 1,080 generated IDs in total. These are tiny constrained numeric edits, not a Horizon Code benchmark or evidence of general coding ability. No service or default change. Regenerate the chart with `python3 -B -m experimental.warp.forgelink.report --svg assets/forgelink.svg`.

The separate 2,115-ID test restored `[0, 2064, 2064, 0, 2064]` IDs across the five branches, then zero after cancellation. All six completed continuations matched the uncached references.
