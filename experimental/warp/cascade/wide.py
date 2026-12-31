"""Follow-up only: wide scatter on two fresh 1024+32 synthetic prompts."""

import ctypes as C
import json
import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate, bind


def prompts():
    yield (
        "ledger",
        "".join(
            f"Warehouse {i}: stock {i * 17 % 23}, issued {i * 3 % 11}, returns {i % 5}.\n"
            for i in range(100)
        )
        + "List the four lowest stocks.\n",
    )
    yield (
        "code",
        "".join(
            f"// port {i}: capacity {i * 3 % 11} bytes; region {i % 4}; flag {i % 2}\n"
            for i in range(100)
        )
        + "// Return total capacity by region.\nfn by_region(ports: &[Port]) -> [usize; 4] {\n",
    )


def run(image, cohort=prompts, length=1024, count=32, turns=5):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = bind(e)
        stock, mem, _, _ = libs["ignition"]
        g = C.CDLL("build/hybrid/four-cs-wide.so")
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        require(
            g.four_bytes() == stock.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_banks() == 16
            and g.pipeline_jet() == 1,
            "ABI",
        )
        g.four_step.argtypes = stock.four_step.argtypes
        g.pipeline_reset.argtypes = stock.pipeline_reset.argtypes
        libs["wide"] = (g, mem, 16, 4)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for j, (label, text) in enumerate(cohort()):
            ids = bpe.encode(text)[-length:]
            require(len(ids) == length, "short")
            activate(e, libs["quad"])
            ref = e.generate(ids, count, set(), "serial", tile=128)["ids"]
            key = None
            for turn in range(turns):
                for name in ("ignition", "wide")[:: 1 - 2 * ((turn + j) % 2)]:
                    activate(e, libs[name])
                    r = e.generate(ids, count, set(), "mtp", tile=128, width=4)
                    counters = [r[k] for k in ("hits", "trials", "checks", "extended")]
                    key = key or counters
                    require(
                        not r["reused"] and r["ids"] == ref and key == counters,
                        "divergence",
                    )
                    print(
                        json.dumps(
                            {
                                "case": label,
                                "turn": turn,
                                "arm": name,
                                "wall": r["wall_ms"],
                                "first": r["prefill_ms"],
                                "counters": counters,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    run(sys.argv[1])
