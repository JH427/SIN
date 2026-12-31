"""EVOLVE 0: a fixed evaluation budget, no dynamic code or persistent policy."""

import json
import sys
from statistics import median

from experimental.forge.elastic import fixtures
from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate, bind
from .search import SEED, candidates, scores


def emit(**row):
    print(json.dumps(row, separators=(",", ":")), flush=True)


def final():
    return {
        "stacks": "".join(f"shift[{i}] = stack[{i}] + delta[{i}]\n" for i in range(12)),
        "code": "// Return the nearest active node in a weighted tree.\nfn closest(tree: &[Vec<(usize, u32)>], start: usize) -> Option<usize> {\n",
        "prose": "The lighthouse keeper opened the ledger. On its last page someone had recorded tomorrow’s tides, and beneath them,",
        "language": "Beschreibe in vier kurzen Absätzen, wie eine Stadt den Lärm an einem Bahnhof senken kann.\n",
    }


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = bind(e)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192

        def evaluate(stage, arms, inputs):
            rows = []
            for j, (label, text) in enumerate(inputs.items()):
                ids = bpe.encode(text)[:128]
                activate(e, libs["quad"])
                ref = e.generate(ids, 96, set(), "serial", tile=128)["ids"]
                activate(e, libs["ignition"])
                require(
                    len(ref) == 96 and e.ops.four_bytes() == 2442120708,
                    "invalid control",
                )
                for turn in range(3):
                    order = list(range(len(arms)))
                    order = order[j % len(arms) :] + order[: j % len(arms)]
                    if turn == 2:
                        order.reverse()
                    ms = [None] * len(order)
                    for i in order:
                        w, e.draft_ramp = arms[i]
                        r = e.generate(ids, 96, set(), "mtp", tile=128, width=w)
                        require(not r["reused"] and r["ids"] == ref, "control mismatch")
                        ms[i] = r["wall_ms"]
                        emit(
                            stage=stage,
                            case=label,
                            turn=turn,
                            policy=arms[i],
                            wall=ms[i],
                            checks=r["checks"],
                            hits=r["hits"],
                            trials=r["trials"],
                        )
                    if turn:
                        rows.append(ms)
            return rows

        train = {k: fixtures()[k] for k in ("cache", "assignments")}
        parent = SEED
        for stage in (0, 1):
            arms = candidates(stage, parent)
            values = scores(arms, evaluate(stage, arms, train))
            parent = arms[values.index(max(values))]
            emit(elite=parent, ratios=values)
        if parent != SEED:
            rows = evaluate(2, [SEED, parent], final())
            emit(final=parent, median_saving=median(100 * (1 - b / a) for a, b in rows))
        else:
            emit(final=parent, median_saving=None)


if __name__ == "__main__":
    run(sys.argv[1])
