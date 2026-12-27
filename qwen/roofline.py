"""Model Phase III fast single-sequence decode using rocprofv3 kernel traces.

Bytes and useful FLOPs are modeled, NOT hardware events. Supply a CSV from src/bandwidth.hip.
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from .gguf import BLOCKS, GGUF, require


def schedule(model, context):
    """Yield layer, operation, dispatch prefix, logical read/write bytes, FLOPs."""
    c, tensors = model.cfg, model.tensors
    d, q, kv, u = c.d, 128 * c.h, 128 * c.kv, c.used
    f = c.f * u
    rms = f"void rms_cached<{d}>"

    def size(w):
        block, length = BLOCKS[w.type]
        return w.cols // block * length

    def matrix(op, w, second=None):
        n = u if w.experts > 1 else 1
        read = n * w.rows * (size(w) + (size(second) if second else 0))
        read += 4 * w.cols * (n if op == "down" else 1)
        prefix = f"void packed<{w.type}," if w.type else "router_matrix"
        return (
            layer,
            op,
            prefix,
            read,
            4 * w.rows * n,
            2 * w.cols * w.rows * n * (2 if second else 1),
        )

    yield "embed", "embedding", "embeddings", size(tensors[0]), 4 * d, 0
    for layer in range(c.layers):
        w = tensors[3 + 12 * layer : 3 + 12 * (layer + 1)]
        yield layer, "norm", rms, 8 * d, 4 * d, 0
        for i, op in enumerate(("q", "k", "v"), 1):
            yield matrix(op, w[i])
        yield layer, "rope_kv", "commit", 4 * (q + 2 * kv + 256), 4 * (q + 2 * kv), 0
        yield (
            layer,
            "attention",
            "attention",
            4 * (q + 2 * kv * context),
            4 * q,
            4 * q * context,
        )
        yield matrix("o", w[6])
        yield layer, "add_norm", rms, 12 * d, 8 * d, 0
        if c.experts:
            yield matrix("router", w[11])
            yield layer, "topk", "topk", 4 * c.experts, 8 * u, 0
        if c.experts and w[8].type == w[9].type:
            yield matrix("gate_up", w[8], w[9])
        else:
            yield matrix("gate", w[8])
            yield matrix("up", w[9])
            yield layer, "swiglu", "swiglu", 8 * f, 4 * f, 0
        yield matrix("down", w[10])
        yield (
            layer,
            "residual",
            "residual",
            4 * (d + d * u + (u if c.experts else 0)),
            4 * d,
            0,
        )
    layer = "head"
    yield layer, "final_norm", rms, 8 * d, 4 * d, 0
    yield matrix("logits", tensors[2])
    yield layer, "reduce", "void select_best<false>", 4 * c.vocab, 256 * 8, 0
    yield layer, "winner", "void select_best<true>", 256 * 8, 4, 0


def profile(model, trace, detail=False):
    steps = []
    for row in sorted(csv.DictReader(trace), key=lambda r: int(r["Start_Timestamp"])):
        name = row["Kernel_Name"]
        if name.startswith("embeddings("):
            steps.append([])
        if steps and not name.startswith("__amd_rocclr_"):
            steps[-1].append(row)
    require(len(steps) >= 2, "need prefill then decode")
    prompt = int(steps[0][0]["Grid_Size_Y"])
    require(prompt > 1, "expected a single batched prefill")
    groups = defaultdict(list)
    for i, rows in enumerate(steps[1:], 1):
        require(rows[0]["Grid_Size_Y"] == "1", "not single-token decode")
        for row, spec in zip(rows, schedule(model, prompt + i), strict=True):
            layer, op, prefix, read, write, flops = spec
            require(
                row["Kernel_Name"].startswith(prefix),
                f"dispatch mismatch at {layer}:{op}",
            )
            ns = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            require(ns > 0, "invalid duration")
            keys = [("total", "all"), (layer, "all"), ("all", op)]
            if detail:
                keys.append((layer, op))
            for key in keys:
                groups[key].append((ns, read, write, flops))
    return len(steps) - 1, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=argparse.FileType("rb"))
    p.add_argument("trace", type=argparse.FileType())
    p.add_argument(
        "--bandwidth", type=Path, default=Path("build/bandwidth/bandwidth.csv")
    )
    p.add_argument("--detail", action="store_true", help="also emit each layer/op pair")
    p.add_argument("--gflops", type=float, default=40 * 64 * 2 * 2.9)
    args = p.parse_args()
    with args.bandwidth.open() as file:
        bw = statistics.median(
            float(r["gpu_GBs"]) for r in csv.DictReader(file) if r["mode"] == "gpu"
        )
    count, groups = profile(GGUF(args.model, 4096), args.trace, args.detail)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        ["layer", "op", "steps", "kernels_per_step", "traced_us", "est_read_B", "est_write_B", "est_FLOP", "est_FLOP_per_B", "est_GBs", "est_GFLOPs", "est_roof_GFLOPs", "est_read_pct", "est_roof_pct"]
    )
    for key, samples in groups.items():
        ns, read, write, ops = [sum(x) / count for x in zip(*samples)]
        intensity = ops / (read + write)
        roof = min(args.gflops, intensity * bw)
        numbers = [
            ns / 1000,
            read,
            write,
            ops,
            intensity,
            (read + write) / ns,
            ops / ns,
            roof,
            100 * read / ns / bw,
        ]
        out.writerow(
            [
                *key,
                count,
                len(samples) // count,
                *(round(v, 4) for v in numbers),
                round(100 * ops / ns / roof, 4) if roof else "",
            ]
        )


if __name__ == "__main__":
    main()
