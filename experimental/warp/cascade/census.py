"""Synchronized forward-call attribution; not a throughput measurement."""

import json
import sys
import time
from collections import defaultdict

from experimental.forge.elastic import fixtures
from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate, bind


def run(image):
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        activate(e, bind(e)["ignition"])
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        forward = e.forward
        for label, text in fixtures().items():
            ids = bpe.encode(text)[:128]
            count = 512 if label == "assignments" else 128

            def call(ids=ids, count=count):
                return e.generate(ids, count, set(), "mtp", width=4, tile=128)

            ref = call()
            ledger = defaultdict(list)

            def trace(
                pos, tokens, bank, predict=False, score=True, *, ids=ids, ledger=ledger
            ):
                phase = (
                    "prompt"
                    if pos < len(ids)
                    else "draft"
                    if predict == 2
                    else "catchup"
                    if predict
                    else "verify"
                )
                start = time.perf_counter_ns()
                answer = forward(pos, tokens, bank, predict, score)
                require(not e.gpu.hipDeviceSynchronize(), "sync")
                ledger[phase, len(tokens)].append(time.perf_counter_ns() - start)
                return answer

            e.forward = trace
            r = call()
            e.forward = forward
            require(
                r["ids"] == ref["ids"]
                and sum(len(v) for (p, n), v in ledger.items() if p == "verify")
                == r["checks"],
                "trace",
            )
            for (phase, n), v in sorted(ledger.items()):
                print(
                    json.dumps(
                        {
                            "case": label,
                            "phase": phase,
                            "width": n,
                            "calls": len(v),
                            "us": sum(v) // 1000,
                        }
                    )
                )


if __name__ == "__main__":
    run(sys.argv[1])
