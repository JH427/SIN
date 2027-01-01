"""One exact kernel challenger and two independently timed proposal policies."""

import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate
from ..qualify.__main__ import setup
from ..qualify.edge import emit
from ..qualify.surge import harness
from ..ruler.engine import generate
from ..ruler.pattern import Ruler
from ..velocity.design import LENGTHS, order
from .design import ARMS, COUNT, cases
from .policy import Structure


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        load, audit, _ = harness(e, libs, bpe, LENGTHS)
        e.draft_recall = False
        require(list(audit("cs-wide")) == list(audit("solo")), "solo state mismatch")
        emit(windows=len(LENGTHS), rows=sum(LENGTHS), exact=True)
        libs["solo"] = load("solo", False)
        e.draft_recall = True
        for i, (category, j, text) in enumerate(cases()):
            ids = bpe.encode(text)
            activate(e, libs["quad"])
            ref = e.generate(ids, COUNT, set(), "serial", tile=128)["ids"]
            require(len(ref) == COUNT, "serial")
            keys = {}
            for t in range(5):
                for arm in order(i, t, ARMS):
                    activate(e, libs["solo" if arm == "solo" else "wide"])
                    if arm in ("wide", "solo"):
                        r = e.generate(ids, COUNT, set(), "mtp", tile=128, width=4)
                    else:
                        r = generate(
                            e,
                            bpe,
                            ids,
                            COUNT,
                            set(),
                            policy=Structure if arm == "structure" else Ruler,
                        )
                    require(not r.get("reused") and r["ids"] == ref, "serial mismatch")
                    counters = [
                        r["hits"],
                        r["checks"],
                        r["trials"],
                        *r.get("pattern", [0, 0, 0]),
                    ]
                    require(
                        keys.setdefault("wide" if arm == "solo" else arm, counters)
                        == counters,
                        "counter drift",
                    )
                    emit(
                        group=category,
                        case=j,
                        n=len(ids),
                        arm=arm,
                        turn=t,
                        first=r["prefill_ms"],
                        wall=r["wall_ms"],
                        counters=counters,
                    )
            stop = ref[19]
            want = ref[: ref.index(stop) + 1]
            activate(e, libs["wide"])
            require(
                generate(e, bpe, ids, COUNT, {stop}, policy=Structure)["ids"] == want,
                "stop",
            )
            require(
                generate(e, bpe, ids + ref[:13], 24, set(), policy=Structure)["ids"]
                == ref[13:37],
                "restart",
            )
            emit(group=category, case=j, stop=len(want), restart=24)


if __name__ == "__main__":
    run(sys.argv[1])
