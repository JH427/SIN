"""Paired FP16 prefill ablation; report numerical and greedy changes, not equivalence."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from qwen.engine import Engine, I, lib
from qwen.gguf import require

from .group_calls import FILES


def run(e, args):
    for index, name in enumerate(FILES[: args.files]):
        n = args.prompt
        ids = e.bpe.encode(Path(name).read_text())[:n]
        require(len(ids) == n, "fixture too short")
        outputs = {}
        logits = {}
        pairs = []
        for turn in range(args.rounds + 1):
            pair = [None, None]
            for mode in ((turn + index) % 2, 1 - (turn + index) % 2):
                e.wmma(bool(mode))
                if not turn:
                    for j in range(0, n, 32):
                        tile = ids[j : j + 32]
                        last = j + 32 >= n
                        best = lib.wf_q_batch(
                            e.handle,
                            (I * len(tile))(*tile),
                            len(tile),
                            j,
                            4 + int(last),
                            e.logits if last else None,
                        )
                        require(best >= 0, "forward failed")
                    require(best == lib.wf_q_best(e.handle, e.logits), "invalid logits")
                    logits[mode] = list(e.logits)
                start = time.perf_counter_ns()
                out = list(e.generate(ids, args.tokens))
                wall = (time.perf_counter_ns() - start) / 1e6
                if not turn:
                    outputs[mode] = out
                require(out == outputs[mode], "nondeterministic IDs")
                pair[mode] = [wall, e.metrics["prefill_ms"]]
            if turn:
                pairs.append(pair)
        rel = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(logits[0], logits[1]))
            / sum(a * a for a in logits[0])
        )
        print(
            json.dumps(
                {
                    "file": name,
                    "prompt": n,
                    "ids": outputs,
                    "same": outputs[0] == outputs[1],
                    "relative_l2": rel,
                    "pairs": pairs,
                    "saving": statistics.median(1 - b[0] / a[0] for a, b in pairs),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--prompt", type=int, default=64)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--files", type=int, default=6)
    args = p.parse_args()
    e = Engine(args.model, 4096)
    try:
        run(e, args)
    finally:
        e.close()
