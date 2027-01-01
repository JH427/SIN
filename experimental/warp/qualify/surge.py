"""Measure eight-row alignment separately from the unchanged Wide candidate."""

import ctypes as C
import hashlib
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
from .edge import emit

LENGTHS = (15, 16, 17, 23, 24, 25, 31, 32, 39, 40, 47, 48, 63, 64, 95, 120, 127, 128, 3)
SCREEN = (16, 19, 23, 24, 29, 31, 32, 40, 47, 56, 127, 128)


def harness(e, libs, bpe, lengths=LENGTHS, observe=None):
    """Shared validation only. Reset the arm and disable Recall before audit."""
    stock, mem, _, _ = libs["wide"]
    dev = e.alloc(4 * SLOTS)
    routes = (I * SLOTS)()
    scores = (C.c_float * (V * 128))()
    state = C.create_string_buffer(STATE)

    def load(name, audit):
        g = C.CDLL("build/hybrid/four-" + name + ("-audit" if audit else "") + ".so")
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        require(
            g.four_bytes() == stock.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_banks() == 16
            and g.pipeline_context() == 16384,
            "build",
        )
        g.pipeline_reset.argtypes = [P]
        g.pipeline_logits.argtypes = [P, I, P]
        if audit:
            g.census_step.argtypes = [P, *stock.four_step.argtypes]
            g.four_step = partial(g.census_step, dev)
        else:
            g.four_step.argtypes = stock.four_step.argtypes
        return g, mem, 16, 4

    tokens = bpe.encode("\n".join(cases("structured")[0]))

    def audit(name):
        activate(e, load(name, True))
        g = e.ops
        require(not g.pipeline_reset(mem), "reset")
        pos = bank = 0
        for n in lengths:
            e.forward(pos, tokens[pos : pos + n], bank)
            pos += n
            bank = (bank + n - 1) % 16
            require(
                not g.pipeline_logits(mem, n, scores)
                and not e.gpu.hipMemcpy(routes, dev, n * 40 * 8 * 4, 2)
                and not e.gpu.hipMemcpy(state, mem + bank * STATE, STATE, 2),
                "capture",
            )
            if observe is not None:
                observe(name, n, routes)
            yield tuple(
                hashlib.sha256(x).digest()
                for x in (
                    C.string_at(scores, n * V * 4),
                    C.string_at(routes, n * 40 * 8 * 4),
                    state,
                )
            )

    return load, audit, tokens


def run(image, arm_name="surge"):
    require(arm_name in ("surge", "panel12"), "arm")
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        load, audit, tokens = harness(e, libs, bpe)
        e.draft_recall = False
        ref = list(audit("cs-wide"))
        require(ref == list(audit(arm_name)), "divergence")
        emit(lengths=LENGTHS, rows=sum(LENGTHS), equal=True)
        e.draft_recall = True
        libs[arm_name] = load(arm_name, False)
        if arm_name == "surge":
            tasks = [(n, tokens[i * 160 : i * 160 + n]) for i, n in enumerate(SCREEN)]
        else:
            from ..titan2.cases import prompts

            tasks = [(256, bpe.encode(text)[-256:]) for _, text in prompts()]
        for i, (n, prompt) in enumerate(tasks):
            require(len(prompt) == n, "prompt")
            activate(e, libs["quad"])
            target = e.generate(prompt, 16, set(), "serial", tile=128)["ids"]
            key = None
            for turn in range(5):
                for arm in ("wide", arm_name)[:: 1 - 2 * ((i + turn) % 2)]:
                    activate(e, libs[arm])
                    r = e.generate(prompt, 16, set(), "mtp", tile=128, width=4)
                    counters = [r[k] for k in ("hits", "trials", "checks", "extended")]
                    key = key or counters
                    require(
                        not r["reused"]
                        and r["ids"] == target
                        and len(target) == 16
                        and counters == key,
                        "ID mismatch",
                    )
                    emit(
                        n=n,
                        **({"task": i} if arm_name == "panel12" else {}),
                        turn=turn,
                        arm=arm,
                        first=r["prefill_ms"],
                        wall=r["wall_ms"],
                        counters=key,
                    )


if __name__ == "__main__":
    run(*sys.argv[1:])
