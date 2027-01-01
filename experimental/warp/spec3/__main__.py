"""SPEC III · compare reactive gap and vocabulary controls against stock Wide."""

import json
import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate
from ..qualify.__main__ import setup
from .policy import CASES, COUNT, Control, order


def measure(e, ids, name):
    stock = e.forward
    e.min_gap = 1
    e.draft_vocab = 8192
    control = None if name == "wide" else Control(name)

    def forward(pos, tokens, bank, predict=False, score=True):
        answers = stock(pos, tokens, bank, predict, score)
        if not predict and pos >= len(ids):
            control.verified(tokens[1:], answers)
            e.min_gap = control.threshold
            e.draft_vocab = control.prefix
        return answers

    if control:
        e.forward = forward
    try:
        r = e.generate(ids, COUNT, set(), "mtp", tile=128, width=4)
        if control:
            require(
                (control.hits, control.checks, control.proposals)
                == (r["hits"], r["checks"], r["trials"]),
                "controller drift",
            )
        return r, control.active if control else 0
    finally:
        if control:
            del e.forward
        e.min_gap = 1
        e.draft_vocab = 8192


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        index = 0
        for cohort, cases in CASES.items():
            for j, text in enumerate(cases):
                ids = bpe.encode(text)
                activate(e, libs["quad"])
                ref = e.generate(ids, COUNT, set(), "serial", tile=128)
                require(
                    not ref["reused"] and len(ref["ids"]) == COUNT, "serial control"
                )
                activate(e, libs["wide"])
                keys = {}
                for turn in range(7):
                    for arm in order(index, turn):
                        r, active = measure(e, ids, arm)
                        require(
                            not r["reused"] and r["ids"] == ref["ids"],
                            "greedy divergence or reused prompt",
                        )
                        key = [
                            r[k] for k in ("hits", "trials", "checks", "extended")
                        ] + [active]
                        require(
                            keys.setdefault(arm, key) == key,
                            "nondeterministic check counts",
                        )
                        print(
                            json.dumps(
                                {
                                    "domain": cohort,
                                    "case": j,
                                    "turn": turn,
                                    "arm": arm,
                                    "input": len(ids),
                                    "output": COUNT,
                                    "counts": key,
                                    "first_ms": r["prefill_ms"],
                                    "wall_ms": r["wall_ms"],
                                },
                                separators=(",", ":"),
                            ),
                            flush=True,
                        )
                index += 1


if __name__ == "__main__":
    run(sys.argv[1])
