"""WMMA Q8 prompt-only path: compare forced logits and time through first ID."""

import argparse
import ctypes as C
import time
from itertools import permutations

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import LAST_PROMPT_WINNER, require

from .titan import ARMS, I, P, bind, emit


def retile(e, plans):
    g = e.ops
    g.titan_retile.argtypes = [P, P]
    size = 12288 * 2176
    ptr = e.alloc(size * 30)
    start = time.perf_counter()
    for i in range(40):
        if i % 4 == 3:
            continue
        j = 11 + i * 35 + 17
        require(g.titan_retile(plans["byte"][j].ptr, ptr) == 0, "retile")
        for arm in ARMS[1:]:
            w = plans[arm][j]
            w.ptr = ptr
            w.kind += 100
        ptr += size
    require(e.gpu.hipDeviceSynchronize() == 0, "sync")
    emit(retile_ms=(time.perf_counter() - start) * 1000)


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        plans = bind(e)
        retile(e, plans)
        ids = e.bpe.encode(fixtures()["orders"])[:128]
        cmp = C.CDLL("build/format/distribution.so").compare_rows
        cmp.argtypes = [P, P, I, P]
        for n in (16, 32, 64, 128):
            require(len(ids) >= n, "input")
            for arm in ARMS:
                e.plan = plans[arm]
                require(e.ops.pipeline_reset(e.mem) == 0, "reset")
                e.forward(0, ids[:n], 0)
                buf = (C.c_float * (n * 248320))()
                require(e.ops.pipeline_logits(e.mem, n, buf) == 0, "logits")
                if arm == "jet":
                    ref = buf
                    continue
                out = (C.c_double * (4 * n))()
                require(cmp(ref, buf, n, out) == 0, "distribution")
                emit(
                    width=n,
                    arm=arm,
                    hits=int(sum(out[::4])),
                    l2=sum(out[1::4]) / n,
                    kl=sum(out[3::4]) / n,
                )
            for turn, order in enumerate([ARMS, *permutations(ARMS)]):
                row = {}
                for arm in order:
                    e.plan = plans[arm]
                    require(e.ops.pipeline_reset(e.mem) == 0, "reset")
                    before = time.perf_counter()
                    e.forward(0, ids[:n], 0, score=LAST_PROMPT_WINNER)
                    row[arm] = (time.perf_counter() - before) * 1000
                if turn:
                    emit(width=n, ms=row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
