"""Isolated full-call screen for fused router and earlier expert grouping."""

import ctypes as C
import json
import sys
from statistics import median

from forge.bench import PROMPT, _open
from forge.format import inspect
from forge.io import check

from .native import logits


def run(path):
    info = inspect(path)
    four = info["architecture"] == "qwen4exp"
    check(
        (four or info["architecture"] == "qwen35moe")
        and info["layout"] == "execution-page-v1",
        "use stock hybrid MoE page layout",
    )
    with _open(path, info) as (e, bpe):
        g = e.ops
        name = "four" if four else "pipeline"
        h = C.CDLL("build/hybrid/" + name + "-route.so")
        fn = "four_step" if four else "pipeline_run_v2"
        for field in ("_bytes", "_model_bytes"):
            f = getattr(h, name + field)
            f.restype = C.c_size_t
            check(f() == getattr(g, name + field)(), "ABI mismatch")
        getattr(h, fn).argtypes = getattr(g, fn).argtypes
        h.pipeline_reset.argtypes = g.pipeline_reset.argtypes
        ids = bpe.encode(PROMPT)
        ref = logits(e, ids * 6)
        e.ops = h
        check(logits(e, ids * 6) == ref, "logit mismatch")
        e.early_text = True
        e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        for count, width in [(16, 4), (8, 0)]:
            outputs = None
            rows = []
            for step in range(4):
                row = []
                for lib in [h, g] if step % 2 else [g, h]:
                    e.ops = lib
                    r = e.generate(
                        ids,
                        count,
                        bpe.end,
                        "mtp" if width else "serial",
                        tile=16,
                        width=width or 1,
                    )
                    outputs = outputs or r["ids"]
                    check(outputs == r["ids"], "token mismatch")
                    row.append([r[k] for k in ("wall_ms", "prefill_ms", "decode_tps")])
                if step:
                    rows.append(row[::-1] if step % 2 else row)
            print(
                json.dumps(
                    [
                        info["architecture"],
                        width,
                        rows,
                        median(100 * (1 - b[0] / a[0]) for a, b in rows),
                    ]
                ),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
