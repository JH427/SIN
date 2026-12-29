"""Forced-row and projection-only checks for TITAN."""

import argparse
import ctypes as C
import json
import math
from itertools import permutations
from pathlib import Path

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .titan import ARMS, I, P, bind, emit


def isolated(e, plans):
    g = e.ops
    g.titan_probe.argtypes = [P, P, P, I, P, P]
    ids = e.bpe.encode(fixtures()["orders"])[:16]
    tokens = (I * 16)(*ids)
    for n in (1, 2, 3, 4, 5, 6, 8, 16):
        buf = (C.c_float * (12288 * n))()
        ms = C.c_float()
        outputs = {}
        for turn, order in enumerate([ARMS, *permutations(ARMS)]):
            row = {}
            for arm in order:
                require(
                    g.titan_probe(e.mem, plans[arm], tokens, n, C.byref(ms), buf) == 0,
                    "probe",
                )
                row[arm] = ms.value
                if not turn:
                    outputs[arm] = buf[:]
            if turn:
                emit(width=n, ms=row)
        ref = outputs["jet"]
        power = sum(v * v for v in ref)
        error = {}
        for arm in ARMS[1:]:
            value = math.sqrt(
                sum((v - w) ** 2 for v, w in zip(ref, outputs[arm], strict=True))
                / power
            )
            require(math.isfinite(value) and value < 0.05, "projection error")
            error[arm] = value
        emit(width=n, l2=error)


def forced(e, plans):
    cmp = C.CDLL("build/format/distribution.so").compare_rows
    cmp.argtypes = [P, P, I, P]
    for group in ("code", "multilingual"):
        for line in (
            Path(f"experimental/heldout/{group}.jsonl").read_text().splitlines()
        ):
            case = json.loads(line)
            ids = e.bpe.encode(case["prompt"])[-128:]
            n = 6
            pos = len(ids) - n
            stats = {}
            for arm in ARMS:
                e.plan = plans["jet"]
                require(pos > 0 and e.ops.pipeline_reset(e.mem) == 0, "prefix")
                e.forward(0, ids[:pos], 0, score=False)
                e.plan = plans[arm]
                e.forward(pos, ids[pos:], (pos - 1) % 6)
                buf = (C.c_float * (n * 248320))()
                require(e.ops.pipeline_logits(e.mem, n, buf) == 0, "logits")
                if arm == "jet":
                    ref = buf
                    continue
                out = (C.c_double * (4 * n))()
                require(cmp(ref, buf, n, out) == 0, "distribution")
                stats[arm] = {
                    "hits": int(sum(out[::4])),
                    "l2": sum(out[1::4]) / n,
                    "kl": sum(out[3::4]) / n,
                }
            emit(case=case["id"], n=n, **stats)


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        plans = bind(e)
        isolated(e, plans)
        forced(e, plans)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
