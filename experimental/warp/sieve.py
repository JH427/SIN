"""Approximate Qwen4 head, fixed output experiment. No serving or logit API."""

import argparse
import ctypes as C
import hashlib
import json
import time
from functools import partial
from itertools import permutations

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require


def emit(**record):
    print(json.dumps(record), flush=True)


def bind(e):
    p = C.c_void_p
    g = C.CDLL("build/hybrid/four-sieve.so")
    g.sieve_step.argtypes = [p, C.c_int, *e.ops.four_step.argtypes]
    g.sieve_bytes.restype = g.four_bytes.restype = g.four_model_bytes.restype = (
        C.c_size_t
    )
    g.sieve_pack.argtypes = [p, p]
    g.pipeline_reset.argtypes = [p]
    w = e.plan[1]
    require(
        g.four_bytes() == e.ops.four_bytes()
        and g.four_model_bytes() == C.sizeof(e.plan)
        and (w.kind, w.rows, w.cols, w.stride) == (8, 248320, 2048, 2176),
        "expected Quad ABI and unmodified Q8 head",
    )
    workspace = e.alloc(g.sieve_bytes())
    require(e.gpu.hipDeviceSynchronize() == 0, "sync")
    t = time.perf_counter()
    require(
        g.sieve_pack(workspace, w.ptr) == 0 and e.gpu.hipDeviceSynchronize() == 0,
        "pack",
    )
    emit(workspace=g.sieve_bytes(), pack_ms=(time.perf_counter() - t) * 1000)
    base = e.ops

    def select(k):
        require(k in (0, 8, 32, 4, 1), "unknown arm")
        g.four_step = partial(g.sieve_step, workspace, k)
        e.ops = g if k else base

    return select, g, workspace


def run(image, stripe=False):
    with Four(*paths(image), context=16384, quad=True) as e:
        select, _, _ = bind(e)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for name, text in fixtures().items():
            ids = e.bpe.encode(text)[:128]
            select(0)
            ref = e.generate(ids, 96, set(), "serial", tile=128)["ids"]
            arms = (0, 1) if stripe else (0, 8, 4)
            for turn, order in enumerate([arms, *permutations(arms)]):
                for k in order:
                    select(k)
                    r = e.generate(ids, 96, set(), "mtp", width=4, tile=128)
                    output = r["ids"]
                    require(
                        len(output) == 96 and (k or output == ref), "control failure"
                    )
                    diff = next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(output, ref, strict=True))
                            if a != b
                        ),
                        None,
                    )
                    emit(
                        fixture=name,
                        turn=turn,
                        candidates=(32 if k in (1, 4) else k) * 256,
                        arm={
                            0: "control",
                            1: "stripe",
                            4: "rescue",
                            8: "wave",
                            32: "subgroup",
                        }[k],
                        first_diff=diff,
                        sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest(),
                        **{
                            f: r[f] for f in ("hits", "trials", "wall_ms", "decode_tps")
                        },
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--stripe", action="store_true")
    a = parser.parse_args()
    run(a.image, a.stripe)
