"""Exact expert and shape experiments against the Wide engine, one GPU."""

import sys
from collections import Counter

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate
from ..qualify.__main__ import setup
from ..qualify.edge import emit
from ..qualify.surge import harness
from ..titan2.cases import prompts
from .design import ARMS, LENGTHS, order, workloads


def route_stats(e, n, routes):
    # Count one logical projection payload per group of <=8 slots. Physical
    # transactions, cache hits, activation reads and metadata are not measured.
    hist = Counter()
    packed = single = 0
    for layer in range(40):
        slots = routes[layer * n * 8 : (layer + 1) * n * 8]
        weights = e.plan[11 + layer * 35 + 2 : 11 + layer * 35 + 5]
        require(
            [w.cols for w in weights] == [2048, 2048, 512]
            and [w.rows for w in weights] == [512, 512, 2048],
            "expert shape",
        )
        require(
            all(len(set(slots[j : j + 8])) == 8 for j in range(0, n * 8, 8))
            and all(0 <= x < 256 for x in slots),
            "route",
        )
        jobs = 0
        for m in Counter(slots).values():
            q, r = divmod(m, 8)
            hist[8] += q
            if r:
                hist[r] += 1
            jobs += q + int(bool(r))
        payload = sum(w.stride * w.rows for w in weights)
        single += payload * n * 8
        packed += payload * jobs
    return {
        "width": n,
        "jobs": [hist[i] for i in range(1, 9)],
        "grouped": packed,
        "ungrouped": single,
    }


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)

        def observe(name, n, routes):
            if name == "cs-wide":
                emit(**route_stats(e, n, routes))

        load, audit, _ = harness(e, libs, bpe, LENGTHS, observe)
        e.draft_recall = False
        control = list(audit("cs-wide"))
        for name in ARMS[1:]:
            key = "v-" + name
            trial = list(audit(key))
            bad = [n for n, a, b in zip(LENGTHS, control, trial, strict=True) if a != b]
            emit(arm=name, mismatches=bad)
            if not bad:
                libs[name] = load(key, False)
        e.draft_recall = True
        for i, ((label, text), (length, count)) in enumerate(
            zip(prompts(), workloads(), strict=True)
        ):
            ids = bpe.encode(text)[-length:]
            require(len(ids) == length, "input")
            activate(e, libs["quad"])
            ref = e.generate(ids, count, set(), "serial", tile=128)["ids"]
            key = None
            for t in range(5):
                for name in order(i, t):
                    if name not in libs:
                        continue
                    activate(e, libs[name])
                    r = e.generate(ids, count, set(), "mtp", tile=128, width=4)
                    counters = [r[k] for k in ("hits", "trials", "checks", "extended")]
                    key = key or counters
                    require(
                        len(ref) == count
                        and r["ids"] == ref
                        and counters == key
                        and not r["reused"],
                        "ID or counter drift",
                    )
                    emit(
                        case=label,
                        arm=name,
                        turn=t,
                        n=length,
                        count=count,
                        first=r["prefill_ms"],
                        wall=r["wall_ms"],
                        counters=counters,
                    )


if __name__ == "__main__":
    run(sys.argv[1])
