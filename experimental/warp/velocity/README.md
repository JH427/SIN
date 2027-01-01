# VELOCITY · where is there still room on gfx1151?

Qwen4-35B-A3B plus sidecar, Q4_K_M image, HIP, 16 banks, tile 128, Recall 8192, width/ramp 4. Control is **Wide**, not IGNITION. No model conversion. Build and replay from the repository root:

```sh
make velocity
SIN_STAGED_LOAD=1 .venv/bin/python -m experimental.warp.velocity "$FOUR_IMAGE"
python3 -m experimental.warp.velocity.report
```

## How much expert reuse is there?

Capture the actual ordered eight-way routes from each of 40 target layers on a continuous structured trajectory. Group by layer and expert in chunks of at most eight slots. Charge each chunk one copy of the gate, up and down rows using the model's actual packed row strides. The counterfactual charges each slot independently. This is a **logical payload model**, not a measurement of DRAM transactions, caches, launches, metadata or activations. No candidate below changes these weights or takes credit for existing reuse.

| Rows in call | Jobs | Singletons | Grouped MB | Reduction vs one copy per slot |
|---:|---:|---:|---:|---:|
| 1 | 320 | 320 | 630 | 0% |
| 2 | 560 | 480 | 1,102 | 12.48% |
| 5 | 918 | 538 | 1,805 | 42.66% |
| 16 | 2,260 | 1,094 | 4,468 | 55.65% |
| 128 | 8,032 | 1,348 | 15,834 | 80.35% |

Each width sees different tokens. The two 3-row calls saved 40.05% and 36.38%: width alone cannot predict duplication. Even here most 5-row jobs serve just one slot. There is limited additional reuse to extract from those jobs in isolation.

## Exact changes, measured separately

- **Octave** replaces each four-way IQ4_XS codebook lookup with two byte permutes and a third high-bit selection. No IQ4_NL embedding change. No extra weight storage.
- **Relay** applies Wide's ordered reduction to packed expert jobs. Gate and up are adjacent logical outputs, so bit reversal puts them 16 lanes apart. One XOR exchange reunites them. This is not the small verification job path. It regressed every fixture.
- **Breeze** uses SURGE's complete eight-position groups for non-GLU Q8 projections and changes only the 4096→2048 projection at ≥64 positions to two outputs/wave and eight waves/block. Short gains are from the grouping path, **not** evidence for the new geometry. The six larger cases provide no persuasive reason to change that geometry.

| Candidate | Short first / full saving | Larger first / full saving | All full | Full wins |
|---|---:|---:|---:|---:|
| Octave | 0.42 / 0.29% | 0.30 / 0.17% | 0.25% | 10/12 |
| Relay | −19.96 / −6.78% | −19.92 / −14.77% | −11.19% | 0/12 |
| Breeze | 9.62 / 2.66% | 0.03 / 0.02% | 0.18% | 10/12 |

[Screen](screen.jsonl): familiar TITAN II suffixes, six 24–48 + 24 outputs and six 96–256 + 12. One discarded round then four balanced orders; median within-case paired percentage then median across cases. First is engine time through the first greedy ID, not network time. **240 calls, 4,320 IDs** equal fresh serial Quad, no prefix reuse, equal speculation counters. Before timing, per candidate vs Wide: **23 windows, 860 rows, 213,555,200 FP32 logits, 275,200 ordered route IDs and 1,447,034,880 live recurrent bytes** matched via digests. This is not a full KV snapshot or a release cohort. Keep Wide as the control; no default change.
