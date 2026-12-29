"""TITAN: native Q8 matrix panels, prompt batches divisible by 16 only."""

import argparse
import ctypes as C
import hashlib
import json
import time
from itertools import permutations

from experimental.forge.span_race import prompts
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import Weight, require

from .titan import I, P, attach, emit

MODES = ("jet", "input", "wide")


def prepare(e):
    base = e.plan
    plans = {"jet": base, **{k: type(base).from_buffer_copy(base) for k in MODES[1:]}}
    jobs = []
    # Qwen4 has no per-block conventional attention/post norms, no
    # separate gate in recurrent blocks, and no NextN fusion for 0..39.
    for i in range(40):
        offset = 11 + 35 * i
        pairs = [(5, 25), (6, 26), (7, 27)]
        pairs += [(15, 0), (10, 1)] if i % 4 == 3 else [(24, 0), (16, 17)]
        shapes = {
            5: (2048, 512),
            6: (2048, 512),
            7: (512, 2048),
            15: (4096, 2048),
            10: (2048, 8192),
            24: (4096, 2048),
            16: (2048, 12288),
        }
        for src, dst in pairs:
            w = base[offset + src]
            require(
                w.kind == 8
                and (w.cols, w.rows) == shapes[src]
                and not base[offset + dst].ptr,
                f"bad layer slot {i} {src} {w.kind}",
            )
            jobs.append((w, offset + dst, dst == 17))
    size = sum(w.stride * w.rows for w, _, _ in jobs)
    ptr = e.alloc(size)
    bad = e.alloc(4)
    errors = I()
    require(e.gpu.hipMemcpy(bad, C.byref(errors), 4, 1) == 0, "init")
    g = e.ops
    g.titan_convert_q8.argtypes = [C.POINTER(Weight), P, P]
    t = time.perf_counter()
    for w, j, merged in jobs:
        require(g.titan_convert_q8(C.byref(w), ptr, bad) == 0, "pack")
        plans["wide"][j] = Weight(ptr, 416, w.cols, w.rows, w.stride)
        if merged:
            plans["input"][j] = plans["wide"][j]
        ptr += w.rows * w.stride
    require(
        e.gpu.hipMemcpy(C.byref(errors), bad, 4, 2) == 0 and not errors.value, "inverse"
    )
    emit(
        matrices=len(jobs),
        bytes_verified=size,
        pack_and_check_ms=(time.perf_counter() - t) * 1000,
    )
    return plans


def run(image, fine):
    with Four(*paths(image), context=16384, quad=True) as e:
        attach(e, fine)
        plans = prepare(e)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        ids = e.bpe.encode(prompts()["orders"])
        for length in (128, 512):
            e.plan = plans["jet"]
            ref = e.generate(ids[:length], 16, set(), "serial", tile=128)["ids"]
            for turn, order in enumerate([MODES, *permutations(MODES)]):
                for arm in order:
                    e.plan = plans[arm]
                    r = e.generate(ids[:length], 16, set(), "mtp", tile=128, width=4)
                    out = r["ids"]
                    require(
                        len(out) == 16 and (arm != "jet" or out == ref),
                        "control failure",
                    )
                    emit(
                        length=length,
                        turn=turn,
                        arm=arm,
                        match=ref == out,
                        sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),
                        **{
                            k: r[k]
                            for k in (
                                "prefill_ms",
                                "wall_ms",
                                "decode_tps",
                                "trials",
                                "hits",
                            )
                        },
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--fine", action="store_true")
    a = p.parse_args()
    run(a.image, a.fine)
