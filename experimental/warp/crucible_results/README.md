# CRUCIBLE × VECTOR · Qwen4 resident execution lab

**Research only.** This is a test of two parts of inference: the sparse feed-forward blocks inside the model and the full-vocabulary projection at the end. No new SHNF version, launcher flags, tuning profiles or model downloads. The approximate arm reports diagnostics, never user-facing text.

![Target head projection and full call comparison](../../../assets/crucible.svg)

## Reproduce

From the project root on gfx1151 with the project Python environment active, set `FOUR_IMAGE` to the standard Qwen4-35B-A3B UD-Q4_K_M SHNF v2 image with the external Q4_K predictor bundled. Tested on Ryzen AI Max+ 395 / Radeon 8060S, ROCm 7.2. Give the GPU exclusive use. The lab holds the base weights, one six-bank workspace and an additional **1,493,893,120 bytes** of projection buffers (the two candidates and a rounded control), plus small diagnostics. It also retains about 209 MB of forced logits on the host. As with any source build, run in a separate checkout to avoid rebuilding installed dependencies.

```sh
make crucible
SIN_STAGED_LOAD=1 python -m experimental.warp.crucible "$FOUR_IMAGE" > screen.jsonl
python -m experimental.warp.crucible_report screen.jsonl --svg screen.svg
```

Without arguments `python -m experimental.warp.crucible_report` reads the [included records](screen.jsonl) on CPU. It checks coverage, order, acceptance and serial-output digest consistency before computing medians. `make check-cpu` includes schedule and record tests. The HIP run additionally requires byte identity and compares the actual full FP32 buffers, not just greedy IDs.

## Two independent changes

| Arm | Target output projection | Routed experts |
|---|---|---|
| `jet` | Original Q8_0 | Jet |
| `pair` | Reversible Q8 pair | Jet |
| `vector` | Original Q8_0 | Small-union kernels |
| `both` | Reversible Q8 pair | Small-union kernels |
| `coarse` | **Lossy** six-bit pair | Jet; not timed for complete calls |

**CRUCIBLE.** [Pair kernels](../crucible.hpp) operate only on the 248,320 × 2,048 target head at one to six scored rows. Each wave computes adjacent vocabulary rows. A 4,352-byte pair starts with 64 pairs of FP16 scales. Its 256 aligned lane records each carry eight signed codes from each output. Each activation strip feeds both accumulators; FP32 FMA order within an output and the wave reduction are unchanged. Packing is temporary; the byte count is identical to Q8_0. The inverse check compares all 540,344,320 source bytes on device. The predictor and wider output calls use the original head. This is not a compression claim.

**VECTOR.** [Small expert jobs](../vector.hpp) specialize target batches of two to six rows. A 64-thread group forms match masks for at most 48 routed slots. The earliest matching slot owns the job. Each token's eight experts are distinct, so no expert can receive more slots than there are tokens. Project one gate/up row or two down rows per wave. The five-input case uses a six-input kernel with a masked last store. Original token/rank offsets determine scatter and reduction, not atomic job order. Wider prompts and single-token calls retain Jet's dispatch. Jet already groups shared experts: VECTOR does not get to count that reuse again.

## Measurement boundaries

- 210 teacher-forced positions from the synthetic orders fixture, cycling through widths 1–6 ten times. Compare the three exact candidates against Jet on 52,147,200 FP32 values **each**. All matched. These are correlated positions, not independent requests.
- Isolated final projection only: reuse real normalized rows after a Jet step. Each sample times 16 launches with a final synchronization, excluding selection and transfers. Discard the warmup and rotate the order twice. At widths 1 and 6, `twin` adds a two-output schedule on the original Q8_0 representation; Jet already uses it at widths 2–5. Check this control's logits against Jet before timing. The isolated numbers are not end-to-end throughput.
- Full calls: four familiar [fixtures](../../forge/elastic.py), first 128 input IDs at most, 64 outputs with stops disabled. Same weights, workspace, tile 128, early first token, draft-tail, recall with 8,192-token prefix, gap 1, width 4, no prefix reuse. A serial Jet generation is the oracle. One warmup and four balanced timed rounds per arm. Each ordered pair of distinct arms occurs once as neighbors across timed rounds. Full time includes prefill and speculative generation but excludes model preparation, tokenization, conversion, oracle and post-call checks. Report the median of paired `100 × (1 − candidate_ms / jet_ms)` per prompt, not a ratio of medians.
- `coarse` rounds signed codes to the nearest multiple of four (half away from zero), saturates to [−128,124], retains FP16 scales and stores a 2,048-byte low plane plus a 1,024-byte high plane per pair. The 413,204,480-byte head is 23.53% smaller. Its full logits matched a separately rounded conventional Q8_0 control. That confirms the packing, **not** agreement with the original target. KL is reference to candidate in nats. `first_difference` is zero-based, `null` means no difference in the 64 outputs.

## Is the representation responsible?

Median projection time in ms. Twin shares activation loads between two output rows using unmodified Q8_0. The Q6 column is for cost diagnosis only; it changes predictions.

| Scored rows | Jet | Twin control | Pair Q8 | Approx. Q6 |
|---:|---:|---:|---:|---:|
|1|2.327|2.357|2.361|1.800|
|2|2.340|same as Jet|2.363|1.805|
|3|2.357|same as Jet|2.382|1.826|
|4|2.382|same as Jet|2.419|1.859|
|5|2.428|same as Jet|2.428|1.890|
|6|2.825|3.522|2.459|1.951|

The six-row gain is not reproduced by sharing two outputs alone. Pair Q8 is a different kernel **and** layout; this is not proof of lower DRAM traffic. Width four means one live row plus at most four draft rows, so the six-row gain cannot explain faster full calls below. The exact layout adds a resident copy for little benefit at the widths actually used here. Packing alone took 11.12 ms (Q8) and 5.22 ms (Q6) on this run, excluding allocation and validation.

## Whole-call results and decision

Positive values mean lower wall time than Jet. Four timed rounds per prompt; not an independent evaluation cohort.

| Input | Jet median ms | Pair Q8 | VECTOR | Both | Q6 first difference |
|---|---:|---:|---:|---:|---:|
| Cache code |808.94|−0.09%|+0.93%|+1.06%|none|
| Story |989.55|−0.06%|+1.17%|+1.09%|27|
| Orders |877.19|−0.03%|+0.48%|+0.79%|16|
| Assignments |808.10|−0.17%|+0.56%|+0.56%|none|

All 80 exact-path generations (including warmups) matched their serial oracle and agreed on draft hits and trials. The Q6 arm matched 208/210 forced winners, with mean relative L2 0.02318, peak absolute logit error 0.54968 and mean KL 0.0007945. Its two changed continuations block any exact-path claim. No aggregate speed credit for Q6.

**Keep these as experiments.** VECTOR showed small full-call savings, but Pair Q8 alone did not win a single prompt median. The combined result does not establish an incremental benefit from repacking. No persistent conversion, default policy change or competitive claim follows from these four familiar cases. See the [promotion requirements](../../RESEARCH.md).
