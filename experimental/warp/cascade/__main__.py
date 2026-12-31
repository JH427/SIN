"""Run an instrumented numerical gate before independent uninstrumented timing."""

import ctypes as C
import hashlib
import json
import sys
from functools import partial

from experimental.forge.elastic import fixtures
from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate, bind
from ..titan2.__main__ import SLOTS, I, P, V
from ..titan3.__main__ import STATE

ARMS = ("ignition", "jet2", "scatter", "pairscatter", "wide")
LENGTHS = (*range(6, 17), 128, 3)


def emit(**fields):
    print(json.dumps(fields, separators=(",", ":")), flush=True)


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        baseline = bind(e)
        activate(e, baseline["ignition"])
        stock = e.ops
        dev = e.alloc(SLOTS * 4)
        scores = (C.c_float * (128 * V))()
        routes = (I * SLOTS)()
        state = C.create_string_buffer(STATE)

        def lib(name, audit):
            g = C.CDLL(
                "build/hybrid/four-cs-" + name + ("-audit" if audit else "") + ".so"
            )
            g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
            require(
                g.four_bytes() == stock.four_bytes()
                and g.four_model_bytes() == C.sizeof(e.plan)
                and g.pipeline_prompt_rows() == 128
                and g.pipeline_banks() == 16
                and g.pipeline_jet() == 1,
                "ABI",
            )
            g.pipeline_reset.argtypes = [P]
            g.pipeline_logits.argtypes = [P, I, P]
            if audit:
                g.census_step.argtypes = [P, *stock.four_step.argtypes]
                g.four_step = partial(g.census_step, dev)
            else:
                g.four_step.argtypes = stock.four_step.argtypes
            return g

        tokens = bpe.encode(fixtures()["orders"])

        def check(name):
            e.ops = g = lib(name, True)
            require(not g.pipeline_reset(e.mem), "reset")
            pos = bank = 0
            result = []
            for n in LENGTHS:
                require(pos + n <= len(tokens), "short prompt")
                e.forward(pos, tokens[pos : pos + n], bank)
                pos += n
                bank = (bank + n - 1) % 16
                require(
                    not g.pipeline_logits(e.mem, n, scores)
                    and not e.gpu.hipMemcpy(routes, dev, n * 40 * 8 * 4, 2)
                    and not e.gpu.hipMemcpy(state, e.mem + bank * STATE, STATE, 2),
                    "capture",
                )
                result.append(
                    tuple(
                        hashlib.sha256(v).digest()
                        for v in (
                            C.string_at(scores, n * V * 4),
                            C.string_at(routes, n * 40 * 8 * 4),
                            state,
                        )
                    )
                )
            return result

        ref = check("ignition")
        passed = {}
        for name in ARMS:
            trial = check(name) if name != "ignition" else ref
            mismatches = [
                n for n, a, b in zip(LENGTHS, ref, trial, strict=True) if a != b
            ]
            emit(arm=name, mismatches=mismatches, rows=sum(LENGTHS))
            if not mismatches:
                passed[name] = lib(name, False)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for label, text in fixtures().items():
            ids = bpe.encode(text)[:128]
            count = 512 if label == "assignments" else 128
            activate(e, baseline["quad"])
            ref = e.generate(ids, count, set(), "serial", tile=128)["ids"]
            activate(e, baseline["ignition"])
            key = None
            for turn in range(6):
                names = list(passed)
                shift = max(0, turn - 1)
                names = names[shift:] + names[:shift]
                for name in names:
                    e.ops = passed[name]
                    r = e.generate(ids, count, set(), "mtp", width=4, tile=128)
                    require(r["ids"] == ref and not r["reused"], "divergence")
                    counters = [r[k] for k in ("hits", "trials", "checks", "extended")]
                    key = key or counters
                    require(key == counters, "speculation drift")
                    emit(
                        arm=name,
                        case=label,
                        turn=turn,
                        wall=r["wall_ms"],
                        first=r["prefill_ms"],
                        counters=counters,
                    )


if __name__ == "__main__":
    run(sys.argv[1])
