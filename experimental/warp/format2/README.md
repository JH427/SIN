# CRUCIBLE II / EVOLVE — sparse sign repair

**Stop at CPU screening.** In [CRUCIBLE I](../crucible_results/README.md), equal-size Pair Q8 lost all four prompt medians and rounded Q6 changed two continuations. Can we remove high bits without changing *any* code and still feed that pair consumer? Only the deliberately favorable distribution saved substantial space here, and even it more than doubled modeled wave line touches. The follow-up below samples real Q8 codes. No GPU, speed or logit result.

## Reproduce / API

Run `python3 -B study.py` here (stdlib; recorded with CPython 3.14.8). For a local sample, pass **bytes** already extracted from the target Q8_0 head, starting at an even vocabulary row, two adjacent rows per pair, 2,048 columns, no row padding or container headers. No file reader. Keep samples small; the oracle materializes the inverse.

```python
from study import study, encode, decode

stats = study(sample_bytes)  # raises on any mismatch; aggregate counts only
d, payload = encode(sample_bytes, (7,))  # restrict search; still allows raw
assert decode(d, payload, len(sample_bytes) // 4352)[0] == sample_bytes
```

## Format and bounded search

Each row has 64 blocks of two opaque scale bytes and 32 signed bytes. Keep the original Pair Q8 scale prefix (256 B). Wave32 visits eight steps; lane L at step W handles block `8W + L//4`, eight codes starting at `8*(L%4)` in each row. Search 7, 6, 5 bits in that order against raw Pair Q8, replacing only on strictly fewer padded bytes per pair. No training. A separate little-endian u32 per pair stores the payload offset in 64 B units shifted left two, OR `8-b`. Both buffers start aligned; directory and individual records round up to 64 B. Pair count is external. Raw mode is the original interleaved 16 B per lane after scales.

For b < 8, pack eight low residues LSB-first into b bytes per strip. Store by step, then byte column, then strip `2L+row`. Sign-extend each residue. For each missing bit, XOR the original bit with this predicted sign. Store only nonzero eight-code XOR masks: one byte per live strip. After the `512b` base bytes come all u64 live maps, then all u16 byte offsets into a common repair tail, both indexed by plane then step. Tail order is plane, step, strip. A lane finds its repair via popcount of lower live bits, without scanning earlier steps. XOR restores each omitted bit independently; no rounding, floating arithmetic or modified reduction is required. The study checks the full inverse, not a fused implementation.

Before padding the cost is `256 + 512b + 80(8-b) + repair_bytes`. At b=7 at most 368 live strips out of 512 can save even one 64 B line. A single outlier can activate an entire strip. The directory costs extra even on fallback.

## Recorded CPU screen

Seed 27, 16 pairs each (69,632 B input). Normal and Laplace draws normalized per block to max absolute 127 then rounded; peak has 31 small codes in [-16,15] and one endpoint; noise is random bytes. All scales are arbitrary bits. Mixed is a separate seed 89 sanity check, three pairs of each in peak/noise/Laplace/normal order (52,224 B); not a hidden holdout. Savings include directory and padding, relative to unindexed Pair Q8. Single-width columns allow raw fallback.

|Fixture|7 saved %|6 saved %|5 saved %|Search B|Saved %|Pairs 8/7/6/5|Repair B|Wave lines vs Pair|
|---|---:|---:|---:|---:|---:|---|---:|---:|
|Normal|-0.092|-0.092|-0.092|69696|-0.092|16/0/0/0|0|1168 / 1152|
|Laplace|0.551|-0.092|-0.092|69248|0.551|9/7/0/0|2517|1796 / 1152|
|Peak|5.790|16.085|26.379|51264|26.379|0/0/0/16|2048|2448 / 1152|
|Noise|-0.092|-0.092|-0.092|69696|-0.092|16/0/0/0|0|1168 / 1152|
|Mixed|—|—|—|48704|6.740|7/2/0/3|1108|1294 / 864|

All round trips passed, including an additional all-256-code pattern forcing each compressed mode. Peak's endpoint needs only one repair plane because its low residue predicts the other two high bits correctly at b=5.

**Consumer model:** count distinct 64 B lines per wave load, summing repeated touches across instructions, not DRAM transactions. Pair costs eight steps × (one scale line + eight lines for one 16 B/lane load). Add one directory lookup per pair. Compressed steps instead load `2b` byte columns (one instruction per row per column), one map and one start per plane, then separate masked tail loads per row per plane. This schedule pays for repeated lines, rank, dependent reads and unpacking; cache reuse or wider grouped loads could change the balance. Unique packed bytes are the optimistic streaming metric. Neither metric predicts elapsed time. If the original head must remain for other widths, the whole payload plus index is additional residency. Check real sample occupancy before considering another consumer; no deployment recommendation.

## Qwen4 output-head follow-up

`.venv/bin/python -B -m experimental.warp.format2.sample "$FOUR_IMAGE"` reads 256 evenly spaced pairs, including both ends, from the standard SHNF v2 Qwen4-35B-A3B target `output.weight`. No training, no image modifications, no raw codes written. Each pair chooses the smallest padded representation, keeping raw on ties.

On the local Q4_K_M image **all 256 pairs stayed raw**. Round trip: 1,114,112 B input; 1,115,136 B indexed (+0.092%), 18,688 modeled line touches versus 18,432 for raw. This is only a deterministic sample of one tensor. The negative result argues against building a HIP consumer for this particular repair layout; it does not rule out other codecs or model-specific layouts.
