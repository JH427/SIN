"""Replay one non-cycled public history with conventional and online attention."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import median

from qwen.engine import Engine, I, P, lib
from qwen.gguf import require

lib.wf_q_online.argtypes = [P, I]
lib.wf_q_online.restype = I


def replay(e, ids, enabled, rounds):
    handle = e.handle
    require(lib.wf_q_rewind(handle, 0) == 0, "reset failed")
    require(lib.wf_q_online(handle, enabled) == 0, "attention switch failed")
    pos = 0
    results = {}
    fill_ms = 0.0
    for depth, width in [
        (1, 1),
        (33, 32),
        (1023, 1),
        (1024, 1),
        (1025, 1),
        (1057, 32),
        (2047, 32),
        (2048, 1),
    ]:
        start = depth - width
        while pos < start:
            n = min(32, start - pos)
            tokens = (I * n)(*ids[pos : pos + n])
            begin = time.perf_counter_ns()
            rc = lib.wf_q_batch(handle, tokens, n, pos, 4, None)
            fill_ms += (time.perf_counter_ns() - begin) / 1e6
            require(rc == 0, f"prefill failed at {pos}: {rc}")
            pos += n
        tokens = (I * width)(*ids[start:depth])
        samples = []
        reference = b""
        for turn in range(rounds + 1):
            require(lib.wf_q_rewind(handle, start) == 0, "rewind failed")
            begin = time.perf_counter_ns()
            best = lib.wf_q_batch(handle, tokens, width, start, 5, e.logits)
            ms = (time.perf_counter_ns() - begin) / 1e6
            require(
                best >= 0 and best == lib.wf_q_best(handle, e.logits),
                f"invalid output at {depth}: {best}",
            )
            if turn:
                samples.append(ms)
                require(bytes(e.logits) == reference, f"unstable logits at {depth}")
            else:
                reference = bytes(e.logits)
        results[depth, width] = (best, memoryview(reference).cast("f"), samples)
        pos = depth
    return results, fill_ms


def run(e, rounds):
    text = "\n".join(
        Path(f"experimental/research/{name}.md").read_text(encoding="utf8")
        for name in ("memory", "silicon", "sparse")
    )
    history = e.bpe.encode(text)[:2048]
    require(len(history) == 2048, "fixture exhausted")
    digest = hashlib.sha256(bytes((I * len(history))(*history))).hexdigest()
    base, base_fill = replay(e, history, 0, rounds)
    online, online_fill = replay(e, history, 1, rounds)
    print(
        json.dumps(
            {
                "history_sha256": digest,
                "vocab": e.cfg.vocab,
                "base_fill_ms": base_fill,
                "online_fill_ms": online_fill,
            }
        )
    )
    matches = 0
    for (depth, width), (a, x, plain) in base.items():
        b, y, tiled = online[depth, width]
        matches += a == b
        diff = [abs(u - v) for u, v in zip(x, y, strict=True)]
        print(
            json.dumps(
                {
                    "depth": depth,
                    "width": width,
                    "base_id": a,
                    "online_id": b,
                    "same_id": a == b,
                    "max_abs": max(diff),
                    "rms": math.sqrt(math.fsum(d * d for d in diff) / len(diff)),
                    "changed": sum(d != 0 for d in diff),
                    "base_ms": median(plain),
                    "online_ms": median(tiled),
                    "speedup": median(plain) / median(tiled),
                    "base_samples_ms": plain,
                    "online_samples_ms": tiled,
                }
            )
        )
    print(json.dumps({"greedy_matches": matches, "checkpoints": len(base)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    require(args.rounds > 0, "positive rounds required")
    engine = Engine(args.model, 2048)
    try:
        run(engine, args.rounds)
    finally:
        engine.close()
