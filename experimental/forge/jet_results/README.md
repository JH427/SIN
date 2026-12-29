# Jet: small-batch Qwen4 verification

A separate research build, not a new CLI setting. [Elastic](../elastic_results/README.md) changes how much work to propose. Jet keeps the same four-token proposal ceiling, six rollback banks, full target vocabulary and acceptance rule. It changes how the GPU executes the resulting batches. No conversion or additional model copy is needed.

## What changed

- **Recurrent projections.** Qwen4 already stores QKV and gate as a single 12,288-row weight, and beta and alpha as a 64-row weight. Quad processes them together for a single token, but splits them for multiple tokens. For two through six positions Jet keeps the two projections intact instead of issuing four. The input stride of the convolution becomes 12,288; only the first 8,192 values per position enter the original history ring. The remaining 4,096 are used by the output gate. These temporary rows fit in unused space within the existing 128-row build.
- **Expert dispatch.** The FP32 router and shared gate run together. Group expert assignments from two positions onward. Since one position picks eight distinct experts, a batch of five cannot assign any expert more than five slots. Specialize the grouped products for a maximum of four or five inputs instead of always compiling in the eight-input case. Preserve the original token/rank slots and FP32 accumulation order.
- **Dense reads.** For two through five positions, even output counts and at least 1,024 columns, a Q8 wave shares each activation across two output rows. This includes the full target head. It does not change the stored weight layout or the order of a dot product.

## Unprofiled generation

Stock Qwen4-35B-A3B UD-Q4_K_M with external Q4_K NextN in a standard SHNF page image. Radeon 8060S, gfx1151, ROCm 7.2. Alternate separately built Quad and Jet libraries on one resident model and workspace. Both use a 16K context, tile 128, early text, draft tail, recall with an 8,192-ID prefix, minimum gap 1 and maximum width 4. No prefix reuse. Generate exactly 192 IDs per request, ignoring EOS. See [fixtures](../elastic.py) and [all calls](timings.jsonl).

| Prompt | Quad IDs/s | Jet IDs/s | Quad full ms | Jet full ms | Paired time saved |
|---|---:|---:|---:|---:|---:|
| cache | 107.12 | 110.69 | 1925.8 | 1865.7 | +2.82% |
| story | 66.53 | 69.51 | 2958.9 | 2832.0 | +4.28% |
| orders | 115.60 | 118.40 | 1978.3 | 1945.0 | +1.65% |
| assignments | 128.45 | 131.83 | 1811.2 | 1777.2 | +1.88% |

One warmup pair, four timed pairs in alternating order, sequential GPU jobs. Throughput is measured after the first ID. Full time includes prompt processing and excludes load, tokenization and HTTP. Values are medians; savings are median paired reductions. The 192-ID runs are not directly comparable to the 256-ID Elastic study. These four familiar prompts do not meet the project's promotion requirements.

The harness checks every output against serial Quad greedy and requires identical proposal hit/trial counts across all MTP arms. It also compares every FP32 logit over the same 67 forced positions at tile sizes 1, 2, 3, 4, 5, 6, 7, 16 and 64 on both libraries. That is 16,637,440 reference values, not 18 independent prompts. The first SHA-256 in the timing file covers FP32 bytes. Subsequent digests cover JSON-encoded ID lists.

## Separate profiler diagnostic

[Quad](quad.json) and [Jet](jet.json) each complete the same 48-ID cache example once. The trace summary starts at the first recall proposal projection, excluding the target prompt pass and the initial predictor body. It is a **partial generation trace**, not a wall timer. Values sum individual kernel durations. They do not measure bandwidth, host overhead or end-to-end speedup. The expert category covers routed gate/up and down products, not selection or scheduling. Q8 includes non-expert GEMV and shared-output Q8 projections. The recurrence row includes convolution and state updates, not their projections.

| Category | Quad calls | Jet calls | Quad ms | Jet ms |
|---|---:|---:|---:|---:|
| Q8 | 7,734 | 6,714 | 220.39 | 216.83 |
| Routed products | 1,530 | 1,530 | 170.87 | 162.11 |
| Other projection | 2,366 | 1,686 | 66.73 | 63.20 |
| Recurrence | 1,080 | 1,080 | 22.90 | 22.59 |
| Other | 9,485 | 9,725 | 30.01 | 30.41 |
| Total | 22,195 | 20,735 | 510.90 | 495.14 |

The largest drop in summed time was in routed products, even though their launch count stayed constant. Other launches increased in part because the extra grouping needs a scheduling kernel. Both traces matched on output IDs, hits and trials. Do not add these differences to the unprofiled savings above.

## Reproduce

Use the checkout's Python environment. Run each GPU job separately. The profiler commands need ROCprofiler-SDK; use fresh output directories.

```sh
make jet
export SIN_STAGED_LOAD=1
python -m experimental.forge.jet "$FOUR_IMAGE"
rocprofv3 --kernel-trace --output-format csv -d build/control-trace -- python -m experimental.forge.jet_profile "$FOUR_IMAGE"
rocprofv3 --kernel-trace --output-format csv -d build/jet-trace -- python -m experimental.forge.jet_profile "$FOUR_IMAGE" --jet
python -m experimental.forge.jet_profile build/control-trace/*/*kernel_trace.csv --report
python -m experimental.forge.jet_profile build/jet-trace/*/*kernel_trace.csv --report
python experimental/forge/jet_results/report.py
```
