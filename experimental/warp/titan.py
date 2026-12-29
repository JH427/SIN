"""TITAN Qwen4 recurrent input projection. Lossless weights, approximate arithmetic."""

import argparse
import ctypes as C
import hashlib
import json
import time
from itertools import permutations

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import Weight, require

P, I = C.c_void_p, C.c_int
ARMS = ("jet", "byte", "split")


def emit(**data):
    print(json.dumps(data), flush=True)


def attach(e, fine=False):
    old = e.ops
    g = C.CDLL(
        "build/hybrid/four-titan-fine.so" if fine else "build/hybrid/four-titan.so"
    )
    g.four_step.argtypes = old.four_step.argtypes
    g.pipeline_reset.argtypes = [P]
    g.pipeline_logits.argtypes = [P, I, P]
    g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
    require(
        g.four_bytes() == old.four_bytes()
        and g.four_model_bytes() == C.sizeof(e.plan)
        and g.pipeline_jet() == 1,
        "wrong build",
    )
    e.ops = g
    return g


def bind(e):
    g = attach(e)
    g.titan_pack.argtypes = [C.POINTER(Weight), P, P]
    original = e.plan
    plans = {
        "jet": original,
        "byte": type(original).from_buffer_copy(original),
        "split": type(original).from_buffer_copy(original),
    }
    layers = [11 + 35 * i + 16 for i in range(40) if i % 4 != 3]
    size = 12288 * 2176
    ptr = e.alloc(len(layers) * size)
    bad = e.alloc(4)
    errors = I()
    require(e.gpu.hipMemcpy(bad, C.byref(errors), 4, 1) == 0, "init")
    start = time.perf_counter()
    for i in layers:
        w = original[i]
        require(
            not original[i + 1].ptr and g.titan_pack(C.byref(w), ptr, bad) == 0,
            "expected merged Q8",
        )
        for name, tag in (("byte", 308), ("split", 316)):
            plans[name][i + 1] = Weight(ptr, tag, 2048, 12288, 2176)
        ptr += size
    require(
        e.gpu.hipMemcpy(C.byref(errors), bad, 4, 2) == 0 and not errors.value,
        "layout mismatch",
    )
    emit(
        layers=len(layers),
        bytes_verified=len(layers) * size,
        pack_and_check_ms=(time.perf_counter() - start) * 1000,
    )
    return plans


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        plans = bind(e)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for label, text in fixtures().items():
            ids = e.bpe.encode(text)[:128]
            e.plan = plans["jet"]
            ref = e.generate(ids, 96, set(), "serial", tile=128)["ids"]
            for turn, order in enumerate([ARMS, *permutations(ARMS)]):
                for arm in order:
                    e.plan = plans[arm]
                    r = e.generate(ids, 96, set(), "mtp", width=4, tile=128)
                    out = r["ids"]
                    require(
                        len(out) == 96 and (arm != "jet" or out == ref),
                        "control mismatch",
                    )
                    emit(
                        fixture=label,
                        turn=turn,
                        arm=arm,
                        first_diff=next(
                            (
                                i
                                for i, (a, b) in enumerate(zip(ref, out, strict=True))
                                if a != b
                            ),
                            None,
                        ),
                        sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),
                        **{
                            k: r[k] for k in ("wall_ms", "decode_tps", "hits", "trials")
                        },
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
