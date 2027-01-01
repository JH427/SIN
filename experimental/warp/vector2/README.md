# VECTOR II · SOLO

The [route census](../velocity/README.md) found many single-slot jobs in short verification passes. This experiment targets **two through five target rows**. For each expert the first selected slot constructs a descriptor: an eight-bit expert ID and multiplicity in one word, and up to five six-bit token/rank slots in another. Only the selected slots scan the shared list, not all 256 experts. The existing plan allocation is unchanged. Five slots are sufficient because one row cannot select the same expert twice. Wide's ordinary single-row path and batches of six or more are left alone.

A one-slot gate/up job uses one output per wave. Down jobs share activation loads between adjacent output rows, including singletons. This is a **combined** schedule and kernel change, not an attribution to descriptor packing alone. The first two words of `Job` have special meaning only for this dispatch; the plan and consumer are compiled together. No host readback, weight repack or altered summation order.

## Results on gfx1151

- [Integrated screen](../structure/README.md): **0.39% median paired full-call saving** vs Wide, 15/16 wins. Equal hits, trials and checks, 23 audit windows (860 rows, 213,555,200 logits, 275,200 ordered route IDs and 1,447,034,880 recurrent bytes) exact. Not a useful general speedup.
- [Isolated probe](micro.jsonl): synthetic 40 distinct singleton Q6_K down jobs, 2,048 outputs × 512 inputs, 34,406,400 packed weight bytes. Same 81,920 FP32 outputs bit for bit. HIP event medians **140.47 → 99.22 µs**, 30.20% median paired saving over 30 alternating pairs after one discarded pair. Same buffers reused; this is not cold DRAM throughput. Excludes plan construction and all other layers.
- [Separate counter run](events.jsonl): 81,920 → 40,960 SQ waves, 64 → 112 VGPRs reported. The GL2C read-request counts were nearly identical (134,731 and 134,728 vs 134,729 twice). These numbers are **not** a measurement of bytes saved. Known 64, 128, 256 and 512 MiB streaming loads all reported nominal bytes near **50%** of expected, despite exact wave counts. Sized request counts summed to total requests in each capture. The conversion failed calibration. Do not multiply by two or infer physical DRAM bandwidth from these counters.

## Reproduce

Run from the repository root in a fresh lab build on an idle device. Capture each profile separately in an empty directory. Pass the two `*_counter_collection.csv` files in stream, probe order. Only allowlisted numeric fields are retained.

```sh
make vector2
SIN_STAGED_LOAD=1 .venv/bin/python -m experimental.warp.structure "$FOUR_IMAGE"
lab=experimental/warp/vector2
hipcc -std=c++20 --offload-arch=gfx1151 -O3 "$lab/calibrate.hip" -o build/solo-stream
hipcc -std=c++20 --offload-arch=gfx1151 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA -DSIN_SCATTER_WIDE -DSIN_SOLO "$lab/probe.hip" -o build/solo-probe
build/solo-probe
for task in stream probe; do
  SIN_COUNTERS=1 rocprofv3 --pmc SQ_WAVES GL2C_MC_RDREQ GL2C_EA_RDREQ_32B GL2C_EA_RDREQ_64B GL2C_EA_RDREQ_128B --output-format csv -d "build/solo-$task-counts" -- "build/solo-$task"
done
python3 -m experimental.warp.vector2.counters build/solo-stream-counts/*/*counter_collection.csv build/solo-probe-counts/*/*counter_collection.csv
python3 -m experimental.warp.vector2.counters  # audit committed data
```
