"""CASCADE Wide vs independent trajectories through long QSA and rollback."""

import ctypes as C
import hashlib
import json
import sys
from functools import partial

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate
from ..titan2.__main__ import SLOTS, I, P, V
from ..titan3.__main__ import STATE
from .__main__ import setup
from .cases import cases


def emit(**row):
    print(json.dumps(row), flush=True)


def stops(e, libs, ids):
    for n, count in [(31, 48), (32, 64), (129, 128), (257, 192)]:
        prompt = ids[:n]
        activate(e, libs["quad"])
        ref = e.generate(prompt, count, set(), "serial", tile=128)["ids"]
        require(len(ref) == count, "short serial")
        for arm in ("ignition", "wide"):
            activate(e, libs[arm])
            calls = total = 0

            def check(tokens, want, limit, stop, mode="mtp"):
                nonlocal calls, total
                r = e.generate(tokens, limit, stop, mode, tile=128, width=4)
                require(
                    not r["reused"] and r["ids"] == want,
                    "stop or continuation mismatch",
                )
                calls += 1
                total += len(want)

            check(prompt, ref, count, set())
            for k in (0, 4, 15):
                stop = ref[k]
                want = ref[: ref.index(stop) + 1]
                check(prompt, want, count, {stop})
            check(prompt + ref[:17], ref[17:], count - 17, set())
            check(prompt, ref[:24], 24, set(), "perturb")
            gen = e.stream(prompt, count, set(), "mtp", tile=128, width=4)
            try:
                require([next(gen) for _ in range(7)] == ref[:7], "cancel prefix")
            finally:
                gen.close()
            check(prompt, ref[:16], 16, set())
            emit(
                arm=arm,
                n=n,
                length=count,
                completed=calls,
                verified=total,
                cancelled_after=7,
            )


def audit(e, libs, ids):
    e.draft_recall = False
    dev = e.alloc(4 * SLOTS)
    routes = (I * SLOTS)()
    state = C.create_string_buffer(STATE)
    scores = (C.c_float * (V * 128))()

    def trajectory(name):
        activate(e, libs[name])
        stock = e.ops
        g = C.CDLL(f"build/hybrid/four-cs-{name}-audit.so")
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        require(
            g.four_bytes() == stock.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_banks() == 16
            and g.pipeline_context() == 16384,
            "audit ABI",
        )
        g.pipeline_reset.argtypes = [P]
        g.pipeline_logits.argtypes = [P, I, P]
        g.census_step.argtypes = [P, *stock.four_step.argtypes]
        g.four_step = partial(g.census_step, dev)
        e.ops = g
        require(not g.pipeline_reset(e.mem), "reset")
        pos = bank = 0

        def step(n, score):
            nonlocal pos, bank
            e.forward(pos, ids[pos : pos + n], bank, score=score)
            pos += n
            bank = (bank + n - 1) % 16

        for end in (2049, 4098, 8195, 16255):
            while pos < end:
                step(min(128, end - pos), False)
            # The first input is committed in-place. Poison every later bank
            # and QSA group with a rejected path; resume from the first bank.
            if name == "wide":
                wrong = [ids[pos]] + [(t + 1) % V for t in ids[pos + 1 : pos + 16]]
                e.forward(pos, wrong, bank, score=False)
                pos += 1
            else:
                step(1, False)
            for n in (3, 125):
                step(n, True)
                require(
                    not g.pipeline_logits(e.mem, n, scores)
                    and not e.gpu.hipMemcpy(routes, dev, n * 40 * 8 * 4, 2)
                    and not e.gpu.hipMemcpy(state, e.mem + bank * STATE, STATE, 2),
                    "capture",
                )
                yield (
                    pos,
                    n,
                    tuple(
                        hashlib.sha256(v).digest()
                        for v in (
                            C.string_at(scores, n * V * 4),
                            C.string_at(routes, n * 40 * 8 * 4),
                            state,
                        )
                    ),
                )
        require(pos == 16384, "limit")

    control = list(trajectory("ignition"))
    for a, b in zip(control, trajectory("wide"), strict=True):
        require(a == b, "rollback divergence")
        emit(end=a[0], rows=a[1], logits=True, state=True, routes=True)


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        text = "\n".join(cases("structured")[0])
        tokens = bpe.encode(text)
        ids = (tokens * (16384 // len(tokens) + 1))[:16384]
        stops(e, libs, ids)
        audit(e, libs, ids)


if __name__ == "__main__":
    run(sys.argv[1])
