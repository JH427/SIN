# FUSION · two fewer grids per Qwen4 block

The ordinary `four.hip` path injects attention output into four residual streams and then normalizes each stream. It also materializes the routed feed-forward sum before injecting that result. The optional `SIN_FUSION` build combines each producer with its immediate consumer. No change to the weights, projection math, routing, predictor policy or workspace allocation.

- `inject_norm`: each lane computes eight residual FMAs, writes back the updated state, keeps the values for the original RMS reduction and writes the normalized vector. The intervening global reread is not needed. The low gates belong to the preceding mixer; finish reading them before the next projection.
- `finish_inject`: evaluate the shared and eight ordered routed terms once per output column with `finish_value`. Use that scalar immediately for four residual FMAs instead of writing `m->res` then launching a separate reader.

The same two substitutions also apply to a complete NextN block. No fusion across PLE, recurrence or layer boundaries. No host synchronization removed. Fewer explicit buffer accesses are not measured DRAM bytes.

## Measured launch counts

Separate `rocprofv3` kernel traces, one unscored target call each at widths 1, 5 and 128. Count from each `setup4` inclusive until the next setup or trace end. This convention omits the first embedding and includes the following embedding when present. [Aggregate grids](grids.json) include the first four-stream normalization (40 launches per call in both versions). The affected stages total **200 → 120** grids per 40-block target call.

| Target rows | Wide | FUSION | Difference |
|---:|---:|---:|---:|
| 1 | 987 | 907 | −80 |
| 5 | 1,036 | 956 | −80 |
| 128 | 1,095 | 1,015 | −80 |

[Unprofiled paired screen](../mutation/README.md): RULER II on both engines, medians of within-input paired full savings **0.218%** on 12 Python rewrites and **0.457%** on eight mixed completions. Faster medians on 20/20 inputs but below the 5% floor. Equivalent counters within each policy. Against Wide on a continuous 23-window trajectory, 860 rows, 213,555,200 FP32 logits, 275,200 ordered route IDs and 1,447,034,880 live recurrent bytes matched via digests. Not a full KV or prefix-cache test. No default change.

```sh
make fusion
for arm in wide fusion; do
  SIN_STAGED_LOAD=1 PYTHONPATH=. rocprofv3 --kernel-trace --output-format csv -d "build/trace-$arm" -- .venv/bin/python -BPu -m experimental.warp.fusion.trace "$FOUR_IMAGE" "$arm"
done
python3 -m experimental.warp.fusion.profile build/trace-wide/*/*kernel_trace.csv build/trace-fusion/*/*kernel_trace.csv
python3 -m experimental.warp.fusion.profile  # verify committed counts
```

Use empty trace directories. Keep raw profiler output private. No timings from traced runs enter the speed comparison.
