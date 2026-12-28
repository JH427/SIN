"""Local paired policy gate. Emits no generated text, raw input or local paths."""

import argparse
import json
import statistics
import time
from pathlib import Path

from qwen.ascend import Ascend
from qwen.engine import Engine

PROMPTS = {
    "prose": "Explain the difference between latency and throughput in a GPU inference engine. Give two examples.",
    "code": 'def merge_sorted(left: list[int], right: list[int]) -> list[int]:\n    """Return a sorted list in linear time."""\n    ',
    "repeat": "\n".join(f"case {i}: return table[{i}];" for i in range(20))
    + "\ncase 20:",
}


def trial(path, args):
    target = Engine(path, 4096)
    modes = {"ordinary": None}
    try:
        controller = Ascend(
            target,
            draft=args.draft,
            width=args.width,
            adaptive=True,
            sources=args.source,
        )
        modes.update(fixed=controller, adaptive=controller)
        if args.predictive:
            modes["predictive"] = controller
        for name, text in PROMPTS.items():
            ids = target.bpe.encode(text)
            samples = {k: [] for k in modes}
            for turn in range(args.rounds + 1):
                order = list(modes)
                i = turn % len(order)
                for mode in order[i:] + order[:i]:
                    controller.adaptive = mode in ("adaptive", "predictive")
                    controller.predictive = mode == "predictive"
                    target.ascend = modes[mode]
                    start = time.perf_counter()
                    out = list(target.generate(ids, args.tokens))
                    seconds = time.perf_counter() - start
                    if not turn and mode == "ordinary":
                        oracle = out
                    row = {
                        "model": path.name,
                        "workload": name,
                        "mode": mode,
                        "turn": turn,
                        "seconds": seconds,
                        "same_ids": out == oracle,
                        **target.metrics,
                    }
                    print(json.dumps(row), flush=True)
                    if out != oracle:
                        raise RuntimeError(f"greedy mismatch: {name} {mode}")
                    if turn:
                        samples[mode].append(seconds)
            print(
                json.dumps(
                    {
                        "summary": path.name,
                        "workload": name,
                        "median_seconds": {
                            k: statistics.median(v) for k, v in samples.items()
                        },
                    }
                ),
                flush=True,
            )
    finally:
        target.ascend = None
        if "adaptive" in modes:
            modes["adaptive"].close()
        target.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--width", type=int, choices=range(1, 8), default=3)
    p.add_argument("--source", action="append", default=[])
    p.add_argument(
        "--predictive", action="store_true", help="include predictive width-zero gate"
    )
    args = p.parse_args()
    if args.rounds < 1:
        p.error("at least one measured round required")
    for path in args.models:
        trial(path, args)
