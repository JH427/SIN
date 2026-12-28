"""One live and one bounded alternate prefix. Includes priming in session totals."""

import argparse
import json
import time
from pathlib import Path

from qwen.engine import Engine
from qwen.gguf import require


def run(e, args):
    prompts = [
        e.bpe.encode("Review this code:\n" + Path(file).read_text())[:128]
        for file in ("src/batch.hpp", "qwen/engine.py", "src/gpu.hip")
    ]
    reference = [list(e.generate(x, 8)) for x in prompts]

    def call(i):
        before = time.perf_counter()
        out = list(e.generate(prompts[i], 8))
        elapsed = (time.perf_counter() - before) * 1000
        require(out == reference[i], "greedy divergence")
        return [
            i,
            e.metrics["reused"],
            e.metrics.get("alternate_hit", 0),
            e.metrics["prefill_ms"],
            elapsed,
        ]

    for turn in range(args.rounds + 1):
        for budget in [0, 64] if turn % 2 == 0 else [64, 0]:
            e.accelerate(cache=True, branch_mib=budget)
            rows = [call(i) for i in (0, 1, 0, 1, 0, 1)]
            if budget:
                require(
                    all(row[2] == 127 for row in rows[2:]), "unexpected alternate miss"
                )
            print(
                json.dumps(
                    {
                        "turn": turn,
                        "mib": budget,
                        "capacity": e.ascend.branch_cap,
                        "wall_ms": sum(row[-1] for row in rows),
                        "requests": rows,
                    }
                ),
                flush=True,
            )
    e.accelerate(branch_mib=1)
    call(0)
    call(1)
    row = call(0)
    require(row[2] <= e.ascend.branch_cap, "byte cap exceeded")
    e.accelerate(branch_mib=64)
    call(0)
    call(1)
    call(2)
    require(call(0)[2] == 0, "stale hit")
    gen = e.generate(prompts[1], 8)
    next(gen)
    gen.close()
    require(call(0)[1] == 0, "reused after cancellation")
    e.accelerate(branch_mib=64)
    require(call(0)[1] == 0, "reused after reset")
    print(json.dumps({"checks": "pass"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    e = Engine(args.model, 512)
    try:
        run(e, args)
    finally:
        e.close()
