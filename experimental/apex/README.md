# Phase VII · prompt processing on Radeon 8060S

The dense Qwen3.8-27B Q4_K_M decoder normally maps a wave to one projected output. [Twin](../../hybrid/twin27.hpp) reuses its activation loads across **two output rows**, retaining independent FP32 chains in the original order. This is not a larger generation batch. The specialization is opt-in. For 16 input positions it handles K-quant gate/up and regular projections. At 4, 5, 6 and 8 positions it handles only regular projections. The fused gate/up kernel retains the old schedule at these widths: sharing another pair of rows raised the cost of the four-position projection in a screening run.

## Development result, not a promotion test

[Six GPU calls](twin27.jsonl) on the same resident 27B Q4_K_M weights, no prefix cache. Prompt: first 125 BPE IDs of [recurrent.md](../research/recurrent.md). Up to 32 outputs, greedy width-three NextN, draft cap 65536, 16-row prompt tiles. Baseline: `4eaed65` regular kernel and scheduling. Candidate: two-output kernels **and** early first ID, so the difference cannot be credited to either change alone. Both paths returned the same 32 IDs in all calls. One warmup pair, two measured pairs in opposite orders. Excluding warmup:

| In-process interval | Original median | Candidate median |
|---|---:|---:|
| Start to first ID | 2,370 ms | 1,849 ms |
| Start to completion | 4,029 ms | 3,458 ms |

About 22% less time to first ID and 14% less time to completion **on this fixture**. No HTTP, tokenization or model loading included. Early emission moves final predictor work past first ID. This is a scheduling experiment, not a competitive decode claim. The same machine was used for other work between tests; unrelated overlapping runs were excluded. No locked clocks or independent multi-prompt confidence intervals.

Before timing, all 248,320 target logits matched the original serial decoder byte-for-byte across 48 positions from the same text with tile sizes 1, 4, 7, 9, 12, 14, 15 and 16. The final twin build also passed the [serial vs all 15 tile sizes test](verify27.json), including partial rollback and five stops, at 32 positions. These checks are not a quality guarantee for all checkpoints or contexts.

## Try it

```sh
make pipeline27 pipeline27-twin
./sin pipeline "$HYBRID27" 'def merge_sorted(a, b):' --twin --mtp --width 3 --tile 16 --draft-vocab 65536 -n 32
./sin pipeline "$HYBRID27" --twin --early-text --mtp --width 3 --tile 16 --draft-vocab 65536 --serve 18747
# After stopping the server:
.venv/bin/python -m experimental.hybrid_verify "$HYBRID27" --twin --all-tiles --positions 64
.venv/bin/python -m experimental.prompt_tiles "$HYBRID27" --compare-twin --fixture --tokens 32 --rounds 2
.venv/bin/python -m experimental.prompt_tiles "$HYBRID27" --twin --smoke --rounds 1
```

`--compare-twin` uses the current regular build as the control, not the archived executable. Both libraries must come from the same checkout. The last command isolates early emission and tail handling with the **same** twin binary on both sides. Drop `--twin` to test ordinary kernels. See the [serving notes](../../docs/hybrid-serving.md) for the longer paired test. `--twin` does not select a long-context binary; it is restricted to dense 27B and at most 4096 positions. The published LocalMaxxing records use older binaries, not these changes.
