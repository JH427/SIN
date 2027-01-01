"""Paired kernel and causal proposal experiment. No file edits or execution."""

import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate
from ..qualify.__main__ import setup
from ..qualify.edge import emit
from ..qualify.surge import harness
from ..ruler.engine import generate
from ..structure.policy import Structure
from ..structure.rewrite import select, source
from ..velocity.design import LENGTHS, order
from .design import ARMS, COUNT, requests
from .policy import Mutation


def measure(e, bpe, ids, name, count, stop):
    tracker = []

    def make(digits):
        rule = Mutation(digits, bpe)
        tracker.append(rule)
        return rule

    r = generate(
        e,
        bpe,
        ids,
        count,
        stop,
        policy=make if name in ("mutation", "both") else Structure,
    )
    return r, tracker[0].used if tracker else 0


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        load, audit, _ = harness(e, libs, bpe, LENGTHS)
        e.draft_recall = False
        require(list(audit("cs-wide")) == list(audit("fusion")), "fusion divergence")
        emit(rows=sum(LENGTHS), windows=len(LENGTHS), exact=True)
        libs["fusion"] = load("fusion", False)
        e.draft_recall = True
        for i, (group, path) in enumerate(requests()):
            if group == "rename":
                intro, text, cut = select(source(path))
                ids = bpe.encode(intro + text[:cut])
                want = bpe.encode(text[cut:])[:COUNT]
                require(
                    len(want) == COUNT
                    and bpe.encode(intro + text)[: len(ids) + COUNT] == ids + want,
                    "token boundary",
                )
            else:
                ids = bpe.encode(path)
                want = None
            activate(e, libs["quad"])
            ref = e.generate(ids, COUNT, set(), "serial", tile=128)["ids"]
            require(len(ref) == COUNT, "serial")
            prefix = (
                None
                if want is None
                else next((k for k in range(COUNT) if want[k] != ref[k]), COUNT)
            )
            keys = {}
            for t in range(5):
                for arm in order(i, t, ARMS):
                    activate(e, libs["fusion" if arm in ("fusion", "both") else "wide"])
                    r, used = measure(e, bpe, ids, arm, COUNT, set())
                    counters = [
                        r["hits"],
                        r["checks"],
                        r["trials"],
                        *r["pattern"],
                        used,
                    ]
                    require(
                        r["ids"] == ref
                        and keys.setdefault(arm in ("mutation", "both"), counters)
                        == counters,
                        "ID or schedule drift",
                    )
                    emit(
                        case=i,
                        arm=arm,
                        turn=t,
                        n=len(ids),
                        prefix=prefix,
                        first=r["prefill_ms"],
                        wall=r["wall_ms"],
                        counts=counters,
                    )
            activate(e, libs["fusion"])
            stop = ref[21]
            want = ref[: ref.index(stop) + 1]
            require(
                measure(e, bpe, ids, "both", COUNT, {stop})[0]["ids"] == want, "stop"
            )
            require(
                measure(e, bpe, ids + ref[:13], "both", 24, set())[0]["ids"]
                == ref[13:37],
                "restart",
            )
            emit(case=i, stop=len(want), restart=24)


if __name__ == "__main__":
    run(sys.argv[1])
