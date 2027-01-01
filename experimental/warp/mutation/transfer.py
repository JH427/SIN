"""New pinned C++ text rewrites. Only the first renamed occurrence is supplied."""

import itertools
import re
import sys

from ..structure.rewrite import source

TASKS = (
    ("hybrid/fan.hpp", "lane", "wave_lane"),
    ("hybrid/hc4.hpp", "base", "start_idx"),
    ("hybrid/iq4.hpp", "p", "block_ptr"),
    ("hybrid/qsa.hpp", "r", "row_idx"),
    ("hybrid/recall.hpp", "id", "choice"),
    ("hybrid/routes.hpp", "row", "dest_row"),
    ("src/dequant.hpp", "lane", "worker"),
    ("src/jobs.hpp", "job", "batch_item"),
    ("src/paired.hpp", "i", "linear_id"),
    ("src/selection.hpp", "id", "winner"),
    ("src/online.hpp", "waves", "wave_count"),
    ("src/batch.hpp", "token", "input_id"),
)
COUNT = 48


def excerpt(path, old, new):
    text = source(path)
    pat = re.compile(r"\b" + old + r"\b")
    matches = list(pat.finditer(text))
    start = next(
        a.start()
        for a, b in itertools.pairwise(matches)
        if a.start() >= 80 and b.start() - a.end() < 130 and len(text) - a.end() >= 300
    )
    left = text[start - 80 : start]
    right = text[start + len(old) : start + len(old) + 420]
    instruction = f"Rename every standalone {old} to {new}, copying everything else exactly. Return only the rewritten text.\nInput:\n"
    return instruction + left + old + right + "\nOutput:\n" + left + new, pat.sub(
        new, right
    )


def run(image):
    from forge.chat import chat_engine
    from forge.format import inspect
    from hybrid.inspect_model import require

    from ..ignition import activate
    from ..qualify.__main__ import setup
    from ..qualify.edge import emit
    from .__main__ import measure

    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        for i, task in enumerate(TASKS):
            prompt, suffix = excerpt(*task)
            ids = bpe.encode(prompt)
            expected = bpe.encode(suffix)[:COUNT]
            require(
                len(expected) == COUNT
                and bpe.encode(prompt + suffix)[: len(ids) + COUNT] == ids + expected,
                "boundary",
            )
            activate(e, libs["quad"])
            ref = e.generate(ids, COUNT, set(), "serial", tile=128)["ids"]
            require(len(ref) == COUNT, "serial")
            prefix = next((j for j in range(COUNT) if expected[j] != ref[j]), COUNT)
            activate(e, libs["wide"])
            keys = {}
            for t in range(6):
                for arm in ("structure", "mutation")[:: 1 - 2 * ((i + t) % 2)]:
                    r, used = measure(e, bpe, ids, arm, COUNT, set())
                    counts = [r["hits"], r["checks"], r["trials"], *r["pattern"], used]
                    require(
                        r["ids"] == ref and keys.setdefault(arm, counts) == counts,
                        "divergence",
                    )
                    emit(
                        case=i,
                        arm=arm,
                        turn=t,
                        n=len(ids),
                        prefix=prefix,
                        first=r["prefill_ms"],
                        wall=r["wall_ms"],
                        counts=counts,
                    )


if __name__ == "__main__":
    run(sys.argv[1])
