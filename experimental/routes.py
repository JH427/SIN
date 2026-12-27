"""Measure expert union sizes at fixed token histories. Never time this path."""

import argparse
import ctypes as C
import json
from statistics import mean

from qwen.engine import Engine, I, P, lib
from qwen.gguf import BLOCKS, GGUF

from .race import PROMPTS

read = lib.wf_q_routes
read.argtypes = [P, C.POINTER(I), I, I, C.POINTER(I), I]
read.restype = I


def collect(e, seq, width):
    c = e.cfg
    layers = [[] for _ in range(c.layers)]
    for pos in range(0, len(seq), width):
        tokens = seq[pos : pos + width]
        n = len(tokens)
        out = (I * (c.layers * n * c.used))()
        if read(e.handle, (I * n)(*tokens), n, pos, out, len(out)):
            raise RuntimeError("route capture failed")
        for layer, rows in enumerate(layers):
            for i in range(n):
                offset = (layer * n + i) * c.used
                row = tuple(out[offset : offset + c.used])
                assert len(set(row)) == c.used and all(0 <= x < c.experts for x in row)
                rows.append(row)
    return layers


def run(path):
    e = Engine(path, 4096)
    try:
        c = e.cfg
        if not c.experts:
            raise ValueError("requires MoE")
        with open(path, "rb") as f:
            g = GGUF(f, 4096)
            sizes = []
            for j in range(c.layers):
                sizes.append(
                    sum(
                        t.rows * t.cols // BLOCKS[t.type][0] * BLOCKS[t.type][1]
                        for t in g.tensors[11 + j * 12 : 14 + j * 12]
                    )
                )
            g.data.close()
        for name, prompt in PROMPTS.items():
            seq = (e.bpe.encode(prompt + "\n") * 32)[:128]
            if len(seq) != 128:
                raise ValueError("short workload")
            oracle = collect(e, seq, 1)
            for width in (2, 4, 8, 16, 32):
                routes = collect(e, seq, width)
                if routes != oracle:
                    raise ValueError("batched routing mismatch")
                union = []
                for rows in routes:
                    union.append(
                        mean(
                            len(set().union(*rows[i : i + width]))
                            for i in range(0, len(rows), width)
                        )
                    )
                fraction = sum(size * k for size, k in zip(sizes, union)) / (
                    sum(sizes) * width * c.used
                )
                print(
                    json.dumps(
                        {
                            "workload": name,
                            "width": width,
                            "selections": width * c.used,
                            "distinct": mean(union),
                            "ideal_bytes_saved_fraction": 1 - fraction,
                            "by_layer": union,
                        }
                    ),
                    flush=True,
                )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    run(p.parse_args().model)
