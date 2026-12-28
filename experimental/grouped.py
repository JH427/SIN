"""Paired full-backbone Coder test. Timed requests include the last logit D2H."""

import argparse
import ctypes as C
import json
import statistics
import time
from pathlib import Path

from qwen.engine import Engine, I, lib
from qwen.gguf import require


def switch(engine, enabled):
    require(lib.wf_q_rewind(engine.handle, 0) == 0, "reset failed")
    layers = lib.wf_q_grouped(engine.handle, 2 if enabled else 0)
    require(layers > 0 if enabled else layers == 0, f"grouping unavailable: {layers}")
    return layers


def run(e, args):
    print(json.dumps({"eligible": switch(e, True), "layers": e.cfg.layers}), flush=True)
    text = Path("src/batch.hpp").read_text(encoding="utf8")
    ids = e.bpe.encode(text)
    for n in args.sizes:
        require(2 <= n <= 32, "tile must fit batch")
        samples = []
        for turn in range(args.rounds + 1):
            seq = ids[turn * 32 : turn * 32 + n]
            require(len(seq) == n, "fixture exhausted")
            tokens = (I * n)(*seq)
            results = {}
            wall = {}
            for enabled in (bool(turn % 2), not turn % 2):
                switch(e, enabled)
                start = time.perf_counter_ns()
                best = lib.wf_q_batch(e.handle, tokens, n, 0, 5, e.logits)
                wall[enabled] = (time.perf_counter_ns() - start) / 1e6
                require(
                    best >= 0 and best == lib.wf_q_best(e.handle, e.logits),
                    "invalid logits",
                )
                results[enabled] = C.string_at(e.logits, e.cfg.vocab * 4)
            require(results[True] == results[False], f"logit mismatch at {n}:{turn}")
            if turn:
                samples.append([wall[False], wall[True]])
        plain, grouped = map(statistics.median, zip(*samples))
        print(
            json.dumps(
                {
                    "n": n,
                    "plain_ms": plain,
                    "grouped_ms": grouped,
                    "ratio": plain / grouped,
                    "pairs_ms": samples,
                }
            ),
            flush=True,
        )
    prompt = ids[:65]
    switch(e, False)
    baseline = list(e.generate(prompt, 24))
    switch(e, True)
    require(baseline == list(e.generate(prompt, 24)), "continuation changed")
    print(json.dumps({"same_ids": len(baseline)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument(
        "--sizes", type=int, nargs="+", default=[2, 3, 4, 7, 8, 15, 16, 17, 31, 32]
    )
    args = p.parse_args()
    e = Engine(args.model, 4096)
    try:
        run(e, args)
    finally:
        e.close()
