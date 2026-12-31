"""GHOST: can an earlier hidden row supply a useful four-ID continuation?

Training-free causal retrieval, not a speed test. The runner accepts a model
image but no user text. Only aggregate counts leave the process.
"""

import argparse
import ctypes as C
import json
import math
from collections import Counter
from operator import mul

from hybrid.inspect_model import require

DEPTH = 4
WIDTH = 2048


def unit(row):
    norm = math.sqrt(sum(x * x for x in row))
    require(math.isfinite(norm) and norm > 0, "invalid hidden feature")
    return [x / norm for x in row]


def retrieve(history, features):
    """features[i] saw history[:i+1], immediately before history[i+1]."""
    require(len(features) == len(history) - 1 and features, "unaligned history")
    # All proposed tokens must already exist, including the last one.
    sources = [j for j in range(1, len(history) - DEPTH) if history[j] == history[-1]]
    if not sources:
        return {}, []

    def suffix(j):
        length = 1
        while length <= j and history[j - length] == history[-1 - length]:
            length += 1
        return length, j

    def similarity(j):
        return sum(map(mul, features[j - 1], features[-1])), j

    def copy(j):
        return history[j + 1 : j + 1 + DEPTH]

    chosen = {
        "recent": sources[-1],
        "suffix": max(sources, key=suffix),
        "feature": max(sources, key=similarity),
    }
    return {key: copy(j) for key, j in chosen.items()}, [copy(j) for j in sources]


def accepted(prediction, truth):
    require(len(prediction) == len(truth) == DEPTH, "incomplete comparison")
    return next((i for i, (x, y) in enumerate(zip(prediction, truth)) if x != y), DEPTH)


def evaluate(engine, ids, count=96):
    require(0 < len(ids) <= 128 and count > DEPTH, "one prompt tile required")
    expected = engine.generate(ids, count, set(), "serial", tile=128)["ids"]
    g = engine.ops
    require(not g.pipeline_reset(engine.mem), "reset")
    stats = Counter()
    features = []
    history = ids.copy()
    bank = 0
    for step in range(count - DEPTH):
        # No answer from the serial oracle enters the target, candidates or
        # predictor. Score them only after choosing all four successors.
        chunk = ids if not step else history[-1:]
        pos = len(history) - len(chunk)
        winner = engine.forward(pos, chunk, bank)[-1]
        buf = (C.c_float * (WIDTH * len(chunk)))()
        require(not g.ghost_read(engine.mem, len(chunk), buf), "feature transfer")
        for start in range(0, len(buf), WIDTH):
            features.append(unit(buf[start : start + WIDTH]))
        history.append(winner)
        guesses, paths = retrieve(history, features)
        # Catch up the true successor, overwriting provisional draft history.
        # The full NextN vocabulary and a fixed four proposals avoid gap bias.
        draft = engine.forward(pos, chunk[1:] + [winner], bank, True)
        for i in range(1, DEPTH):
            draft.extend(engine.forward(pos + len(chunk) - 1 + i, [draft[-1]], bank, 2))
        bank = (bank + len(chunk) - 1) % 6
        require(winner == expected[step], "target replay changed")
        truth = expected[step + 1 : step + 1 + DEPTH]
        best = max((accepted(a, truth) for a in paths), default=0)
        stats["eligible"] += bool(paths)
        stats["copy_ceiling"] += best
        guesses["nextn"] = draft
        for name, prediction in guesses.items():
            n = accepted(prediction, truth)
            stats[name] += n
            stats[name + "_complete"] += n == DEPTH
        if paths:
            stats["eligible_nextn"] += accepted(draft, truth)
            stats["multiple"] += len(paths) > 1
            stats["feature_extra"] += max(
                0, accepted(guesses["feature"], truth) - accepted(draft, truth)
            )
    return {"roots": count - DEPTH, **stats}


def run(image):
    from experimental.forge.elastic import fixtures
    from forge.runtime import paths
    from hybrid.four import Four

    with Four(*paths(image), context=16384, quad=True) as e:
        g = C.CDLL("build/hybrid/four-ghost.so")
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        require(
            g.four_bytes() == e.ops.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_jet() == 1
            and g.pipeline_prompt_rows() == 128,
            "wrong GHOST build",
        )
        g.four_step.argtypes = e.ops.four_step.argtypes
        g.pipeline_reset.argtypes = [C.c_void_p]
        g.ghost_read.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
        e.ops = g
        e.early_text = e.draft_tail = True
        e.draft_vocab = 248320
        for name, text in fixtures().items():
            result = evaluate(e, e.bpe.encode(text)[:128])
            print(json.dumps({"fixture": name, **result}, sort_keys=True), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
