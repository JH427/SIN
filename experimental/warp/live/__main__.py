"""GHOST III: exact target with on-device, history-sensitive NextN row selection."""

import argparse
import ctypes as C
import json
from functools import partial

from hybrid.inspect_model import require

from ..ignition import activate, bind
from .cases import CASES

P = C.c_void_p
K, V = 32768, 248320
ARMS = ("full", "prefix32", "prefix64", "recall", "live", "quad", "elastic", "ignition")


def order(index, turn):
    offset = index % len(ARMS)
    names = ARMS[offset:] + ARMS[:offset]
    return names[::-1] if turn == 2 else names


def setup(e):
    arms = bind(e)
    g = C.CDLL("build/hybrid/four-live.so")
    g.four_bytes.restype = g.four_model_bytes.restype = g.live_bytes.restype = (
        C.c_size_t
    )
    require(
        g.four_bytes() == e.ops.four_bytes()
        and g.four_model_bytes() == C.sizeof(e.plan)
        and g.pipeline_jet() == 1
        and g.pipeline_prompt_rows() == 128,
        "live ABI",
    )
    g.live_step.argtypes = [P, *e.ops.four_step.argtypes]
    g.pipeline_reset.argtypes = [P]
    g.live_build.argtypes = [P, P, P, C.c_int]
    g.live_read.argtypes = [P, P]
    g.pool = e.alloc(g.live_bytes())
    g.four_step = partial(g.live_step, g.pool)
    arms["live"] = (g, e.mem, 6, 0)
    e.early_text = e.draft_tail = True
    e.min_gap = 1
    return arms


def select(e, arms, name):
    require(name in ARMS, "unknown arm")
    activate(e, arms.get(name, arms["jet"]))
    e.draft_recall = name in ("quad", "elastic", "ignition", "recall")
    e.draft_vocab = (
        8192 if e.draft_recall else {"full": V, "prefix64": 65536}.get(name, K)
    )


def emit(**kw):
    print(json.dumps(kw, allow_nan=False, separators=(",", ":")), flush=True)


def run(image):
    from forge.runtime import paths
    from hybrid.four import Four

    from .verify import verify

    with Four(*paths(image), context=16384, quad=True) as e:
        arms = setup(e)
        emit(phase="audit", **verify(e, arms, select))
        for j in range(3):
            for idx, (domain, cases) in enumerate(CASES.items()):
                ids = e.bpe.encode(cases[j])
                require(0 < len(ids) <= 128, "one tile only")
                select(e, arms, "quad")
                target = e.generate(ids, 48, set(), "serial", tile=128)["ids"]
                require(len(target) == 48, "short target")
                counters = {}
                for turn in range(3):
                    for name in order(4 * j + idx, turn):
                        select(e, arms, name)
                        r = e.generate(ids, 48, set(), "mtp", width=4, tile=128)
                        require(r["ids"] == target and not r["reused"], "greedy drift")
                        counts = (r["hits"], r["trials"])
                        key = {"quad": "recall", "elastic": "ignition"}.get(name, name)
                        require(
                            counters.setdefault(key, counts) == counts,
                            "unstable speculation",
                        )
                        emit(
                            domain=domain,
                            index=j,
                            arm=name,
                            turn=turn,
                            wall=r["wall_ms"],
                            first=r["prefill_ms"],
                            hits=r["hits"],
                            paid=r["trials"],
                            checks=47 - r["hits"],
                        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("image")
    run(a.parse_args().image)
