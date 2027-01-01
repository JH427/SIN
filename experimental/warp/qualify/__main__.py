"""One protected cohort per invocation, greedy and prefix-free."""

import hashlib
import json
import sys
from pathlib import Path

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate, add_wide, bind


def setup(e):
    libs = bind(e)
    add_wide(e, libs)
    e.early_text = e.draft_tail = e.draft_recall = True
    e.min_gap = 1
    e.draft_vocab = 8192
    return libs


def run(image, cohort):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        total = 30
        if cohort == "tail":
            from .tail import modules

            inputs = list(modules())
            count = 4
            total = 200
        elif cohort == "language":
            inputs = Path(__file__).with_name("language.txt").read_text().splitlines()
            count = 32
        else:
            from .cases import cases

            inputs, count = cases(cohort)
        require(len(set(inputs)) == len(inputs) == total, "inputs")
        windows = set()
        for i, text in enumerate(inputs):
            ids = bpe.encode(text)
            if cohort == "tail":
                offset = len(ids) // 2 - 32
                ids = ids[offset : offset + 64]
                require(
                    len(ids) == 64 and tuple(ids) not in windows,
                    "duplicate or short window",
                )
                windows.add(tuple(ids))
            activate(e, libs["quad"])
            ref = e.generate(ids, count, set(), "serial", tile=128)["ids"]
            require(len(ref) == count, "reference")
            key = None
            for t in range(6):
                for name in ("ignition", "wide")[:: 1 - 2 * ((i + t) % 2)]:
                    activate(e, libs[name])
                    r = e.generate(ids, count, set(), "mtp", tile=128, width=4)
                    counters = [r[k] for k in ("hits", "trials", "checks", "extended")]
                    key = key or counters
                    require(
                        not r["reused"] and r["ids"] == ref and counters == key,
                        "mismatch",
                    )
                    print(
                        json.dumps(
                            {
                                "case": i,
                                "turn": t,
                                "arm": name,
                                "n": len(ids),
                                "out": count,
                                "wall": r["wall_ms"],
                                "first": r["prefill_ms"],
                                "counters": key,
                                "digest": hashlib.sha256(
                                    json.dumps(ref).encode()
                                ).hexdigest(),
                            },
                            separators=(",", ":"),
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    run(*sys.argv[1:])
