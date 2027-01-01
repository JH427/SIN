"""Preliminary RULER screen, separate from deployed generators."""

import json
import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate
from ..qualify.__main__ import setup
from .engine import generate


def fixtures():
    return {
        "index": (
            "".join(
                f"values[{i}] = normalize(data[{i}], fallback=None)\n"
                for i in range(12)
            ),
            256,
        ),
        "wire": (
            "".join(
                f"assign led_{i:03d} = enable & registers[{i}];\n" for i in range(11)
            ),
            128,
        ),
        "stride": (
            "".join(
                f"    item_{i}: {{offset: {16 * i}, size: 16}},\n" for i in range(9)
            ),
            128,
        ),
        "countdown": (
            "".join(f"T-minus {i}: check complete.\n" for i in range(22, 7, -1)),
            128,
        ),
        "break": (
            "".join(f"Container {i}, region 3: ready.\n" for i in range(12))
            + "Which region contains the most containers? Explain your answer.",
            64,
        ),
        "code": (
            "# Python: yield the runs of equal values and their lengths. Accept an empty iterator.\ndef encode_runs(values):\n",
            64,
        ),
        "prose": (
            "The archivist had framed a page on which someone had crossed out every word except one. That word was",
            64,
        ),
    }


def evaluate(image, items, turns):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        for i, (label, (text, count)) in enumerate(items.items()):
            ids = bpe.encode(text)
            activate(e, libs["quad"])
            ref = e.generate(ids, count, set(), "serial", tile=128)["ids"]
            require(len(ref) == count, "short control")
            activate(e, libs["wide"])
            keys = {}
            for t in range(turns):
                for arm in ("wide", "ruler")[:: 1 - 2 * ((i + t) % 2)]:
                    if arm == "wide":
                        r = e.generate(ids, count, set(), "mtp", width=4, tile=128)
                    else:
                        r = generate(e, bpe, ids, count, set())
                    require(not r.get("reused") and r["ids"] == ref, "target mismatch")
                    counters = [
                        r["hits"],
                        r["checks"],
                        r["trials"],
                        *r.get("pattern", [0, 0, 0]),
                    ]
                    require(keys.setdefault(arm, counters) == counters, "unstable")
                    print(
                        json.dumps(
                            {
                                "case": label,
                                "arm": arm,
                                "turn": t,
                                "n": len(ids),
                                "count": count,
                                "first": r["prefill_ms"],
                                "wall": r["wall_ms"],
                                "counters": counters,
                            }
                        ),
                        flush=True,
                    )
            for j in (0, 9, count // 2):
                stop = ref[j]
                want = ref[: ref.index(stop) + 1]
                require(
                    generate(e, bpe, ids, count, {stop})["ids"] == want, "stop mismatch"
                )
            require(
                generate(e, bpe, ids + ref[:17], 24, set())["ids"] == ref[17:41],
                "continuation mismatch",
            )
            print(json.dumps({"case": label, "stops": 3, "resume": 24}), flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[1], fixtures(), 5)
