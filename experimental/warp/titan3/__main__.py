"""TITAN III: test local state carry or doubled Q8 prompt reuse."""

import argparse
import ctypes as C
import json
from functools import partial

from hybrid.inspect_model import require

from ..titan2.__main__ import SLOTS, I, P, V
from ..titan2.cases import prompts

STATE = 30 * 32 * 128 * 128 * 4


def emit(**fields):
    print(json.dumps(fields, separators=(",", ":")), flush=True)


def run(image, arm):
    names = ("jet", arm)
    from forge.runtime import paths
    from hybrid.four import Four

    with Four(*paths(image), context=16384, quad=True) as e:
        stock = e.ops
        dev = e.alloc(4 * SLOTS)
        routes = (I * SLOTS)()
        state = C.create_string_buffer(STATE)
        scores = (C.c_float * (V * 128))()

        def bind(name, trace):
            path = ("census" if name == "jet" else arm + "-census") if trace else name
            g = C.CDLL("build/hybrid/four-" + path + ".so")
            g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
            require(
                g.four_bytes() == stock.four_bytes()
                and g.four_model_bytes() == C.sizeof(e.plan)
                and g.pipeline_prompt_rows() == 128
                and g.pipeline_jet() == 1,
                "ABI",
            )
            g.pipeline_reset.argtypes = [P]
            g.pipeline_logits.argtypes = [P, I, P]
            if trace:
                g.census_step.argtypes = [P, *stock.four_step.argtypes]
                g.four_step = partial(g.census_step, dev)
            else:
                g.four_step.argtypes = stock.four_step.argtypes
            return g

        libs = {a: (bind(a, True), bind(a, False)) for a in names}
        e.early_text = e.draft_tail = True
        e.draft_vocab = V
        e.min_gap = 1
        ids = e.bpe.encode(next(prompts())[1])

        def audit(name):
            g = e.ops = libs[name][0]
            require(not g.pipeline_reset(e.mem), "reset")
            bank = pos = 0
            for n in (31, 32, 33, 64, 95, 127, 128, 5):
                require(pos + n <= len(ids), "short audit input")
                e.forward(pos, ids[pos : pos + n], bank)
                bank = (bank + n - 1) % 6
                pos += n
                require(
                    not e.gpu.hipMemcpy(state, e.mem + bank * STATE, STATE, 2)
                    and not g.pipeline_logits(e.mem, n, scores)
                    and not e.gpu.hipMemcpy(routes, dev, SLOTS * 4, 2),
                    "capture",
                )
                yield (
                    n,
                    bytes(state),
                    C.string_at(scores, n * V * 4),
                    C.string_at(routes, n * 40 * 8 * 4),
                )

        # Independent banks: finish the first trajectory before reusing memory.
        import hashlib

        def signatures(name):
            return [
                (n, *(hashlib.sha256(a).digest() for a in arrays))
                for n, *arrays in audit(name)
            ]

        ref = signatures("jet")
        trial = signatures(arm)
        ok = True
        for (n, a, b, c), (m, d, f, h) in zip(ref, trial, strict=True):
            require(n == m, "length")
            emit(rows=n, state=a == d, logits=b == f, routes=c == h)
            ok &= a == d and b == f and c == h
        require(ok, "numerical drift; timing disabled")
        e.draft_recall = True
        e.draft_vocab = 8192
        for j, (key, text) in enumerate(prompts()):
            tokens = e.bpe.encode(text)[-256:]
            e.ops = libs["jet"][1]
            target = e.generate(tokens, 16, set(), "serial", tile=128)["ids"]
            for turn in range(3):
                for name in names[:: 1 - 2 * ((turn + j) % 2)]:
                    e.ops = libs[name][1]
                    r = e.generate(tokens, 16, set(), "mtp", width=4, tile=128)
                    require(r["ids"] == target, "serial divergence")
                    emit(
                        case=key,
                        turn=turn,
                        arm=name,
                        wall=r["wall_ms"],
                        first=r["prefill_ms"],
                        hits=r["hits"],
                        paid=r["trials"],
                    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image")
    cli.add_argument("--arm", choices=("carry", "panel16"), default="carry")
    args = cli.parse_args()
    run(args.image, args.arm)
