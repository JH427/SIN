"""Fresh single-slot code continuations: one public source file per prompt."""

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from qwen.engine import Engine
from qwen.gguf import require

FILES = ["src/bandwidth.hip", "src/batch.hpp", "src/clang.c", "src/decode.c", "src/dispatch.c", "src/engine.h", "src/fused.hip", "src/gcc.c", "src/gguf.c", "src/gpu.hip", "src/internal.h", "src/packed.hpp", "src/paired.hpp", "src/plan.c", "src/qwen.hip", "src/resident.hip", "src/shnf.hip", "src/wmma.hip", "src/wmma_rtc.hip", "src/worker.c", "qwen/engine.py", "qwen/ascend.py", "qwen/api.py", "qwen/gguf.py", "qwen/policy.py", "qwen/lookup.py", "hybrid/delta.py", "hybrid/inspect_model.py", "tests/generate.py", "tests/qwen_smoke.py"]


def run(e, args):
    count = e.grouped()
    print(
        json.dumps(
            {
                "eligible": count,
                "ctx": e.cfg.ctx,
                "model": e.name,
                "profile": {
                    k: v["width"]
                    for k, v in json.loads(e.profile_path.read_text())["shapes"].items()
                },
            }
        ),
        flush=True,
    )
    rng = random.Random(613)
    files = FILES.copy()
    rng.shuffle(files)
    reductions = []
    for index, name in enumerate(files):
        ids = e.bpe.encode(Path(name).read_text())[: args.prompt]
        require(len(ids) == args.prompt, f"short source {name}")
        samples = []
        for turn in range(args.rounds + 1):
            pair = [None, None]
            for enabled in ((turn + index) % 2, 1 - (turn + index) % 2):
                e.grouped(4 if enabled else 0)
                start = time.perf_counter_ns()
                out = list(e.generate(ids, args.tokens))
                wall = (time.perf_counter_ns() - start) / 1e6
                if not turn and pair == [None, None]:
                    oracle = out
                require(out == oracle, f"ID mismatch: {name} {turn}")
                pair[enabled] = [wall, e.metrics["prefill_ms"]]
            if turn:
                samples.append(pair)
        reductions.append(statistics.median(1 - b[0] / a[0] for a, b in samples))
        print(
            json.dumps(
                {
                    "file": name,
                    "prompt": len(ids),
                    "generated": len(oracle),
                    "digest": hashlib.sha256(
                        json.dumps([ids, oracle]).encode()
                    ).hexdigest(),
                    "pairs": samples,
                    "saving": reductions[-1],
                }
            ),
            flush=True,
        )
    boot = sorted(
        statistics.median(rng.choices(reductions, k=len(files))) for _ in range(10000)
    )
    print(
        json.dumps(
            {
                "median_saving": statistics.median(reductions),
                "bootstrap95": [boot[249], boot[9749]],
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--prompt", type=int, default=64)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    e = Engine(args.model, 4096)
    try:
        run(e, args)
    finally:
        e.close()
