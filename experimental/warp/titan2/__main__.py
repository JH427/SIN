"""Route census and uninstrumented Qwen4 full calls, separate binaries."""

import argparse
import ctypes as C
from functools import partial

from hybrid.inspect_model import require

from .cases import prompts

I, P = C.c_int, C.c_void_p
ARMS = ("jet", "stripe", "guard0")
ROWS = 128
SLOTS = 40 * ROWS * 8
V = 248320


def compare(a, b):
    require(len(a) == len(b) and len(a) % 8 == 0, "route size")
    changed = sets = 0
    first = None
    for i in range(0, len(a), 8):
        x, y = a[i : i + 8], b[i : i + 8]
        if x != y:
            changed += 1
            if set(x) != set(y):
                sets += 1
                if first is None:
                    first = list(divmod(i // 8, ROWS))
    return {"ordered": changed, "sets": sets, "first": first}


def libraries(e):
    from ..titan import attach
    from ..titan_check import keep_inputs
    from ..titan_wide import prepare

    stock = e.ops
    device = e.alloc(4 * SLOTS)

    def lib(name, census=False):
        g = C.CDLL(f"build/hybrid/four-{name}.so")
        g.pipeline_reset.argtypes = [P]
        g.pipeline_logits.argtypes = [P, I, P]
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        require(
            g.four_bytes() == stock.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_jet() == 1
            and g.pipeline_prompt_rows() == ROWS,
            "incompatible build",
        )
        if census:
            g.census_step.argtypes = [P, *stock.four_step.argtypes]
            g.four_step = partial(g.census_step, device)
        else:
            g.four_step.argtypes = stock.four_step.argtypes
        return g

    jet = lib("jet")
    stripe = lib("stripe")
    base = lib("census", True)
    striped = lib("census-stripe", True)
    fine = attach(e, True)
    plans = prepare(e)
    keep_inputs(plans)
    guard = plans["wide"]
    guard0 = type(guard).from_buffer_copy(guard)
    require(
        guard0[11].kind == 416 and not plans["jet"][11].ptr, "first layer descriptor"
    )
    guard0[11] = plans["jet"][11]
    return device, {
        "jet": (base, jet, plans["jet"]),
        "stripe": (striped, stripe, plans["jet"]),
        "guard": (base, fine, guard),
        "guard0": (base, fine, guard0),
    }


def audit(e, device, libs, ids):
    routes = (I * SLOTS)()
    logits = (C.c_float * (ROWS * V))()

    def trace(arm):
        e.ops, _, e.plan = libs[arm]
        require(not e.ops.pipeline_reset(e.mem), "reset")
        bank = 0
        for pos in range(0, len(ids), ROWS):
            winners = e.forward(pos, ids[pos : pos + ROWS], bank)
            require(not e.gpu.hipMemcpy(routes, device, C.sizeof(routes), 2), "routes")
            if arm in ("jet", "stripe"):
                require(not e.ops.pipeline_logits(e.mem, ROWS, logits), "logits")
            bank = (bank + ROWS - 1) % 6
            yield (
                list(routes),
                winners,
                bytes(logits) if arm in ("jet", "stripe") else None,
            )

    reference = list(trace("jet"))
    result = {}
    for arm in ("stripe", "guard", "guard0"):
        tiles = []
        for (a, x, original), (b, y, candidate) in zip(
            reference, trace(arm), strict=True
        ):
            diff = compare(a, b)
            if arm == "stripe":
                require(
                    not diff["ordered"] and original == candidate and x == y,
                    "exact path mismatch",
                )
            tiles.append(
                {**diff, "winners": sum(i != j for i, j in zip(x, y, strict=True))}
            )
        result[arm] = tiles
    return result


def run(image):
    from forge.runtime import paths
    from hybrid.four import Four

    from ..titan import emit
    from ..titan_check import cases

    with Four(*paths(image), context=16384, quad=True) as e:
        device, libs = libraries(e)
        fixtures = [
            next((name, ids) for name, ids in cases(e, False) if name == "code-28")
        ]
        fixtures.extend((name, e.bpe.encode(text)[-256:]) for name, text in prompts())
        e.early_text = e.draft_tail = True
        e.min_gap = 1
        for idx, (name, ids) in enumerate(fixtures):
            require(len(ids) == (256 if idx else 128), "window size")
            e.draft_recall = False
            e.draft_vocab = V
            emit(case=name, tiles=audit(e, device, libs, ids))
            _, e.ops, e.plan = libs["jet"]
            ref = e.generate(ids, 16, set(), "serial", tile=128)["ids"]
            require(len(ref) == 16, "short reference")
            e.draft_recall = True
            e.draft_vocab = 8192
            j = idx % 3
            order = ARMS[j:] + ARMS[:j]
            for turn in range(3):
                for arm in order[::-1] if turn == 2 else order:
                    _, e.ops, e.plan = libs[arm]
                    r = e.generate(ids, 16, set(), "mtp", width=4, tile=128)
                    first = next(
                        (
                            i
                            for i, (x, y) in enumerate(zip(ref, r["ids"], strict=True))
                            if x != y
                        ),
                        None,
                    )
                    require(first is None or arm == "guard0", "greedy mismatch")
                    emit(
                        case=name,
                        arm=arm,
                        turn=turn,
                        first_diff=first,
                        wall=r["wall_ms"],
                        first=r["prefill_ms"],
                        hits=r["hits"],
                        paid=r["trials"],
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
