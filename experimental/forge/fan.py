"""Qwen4 sparse-head sharing: replay the same resident histories across kernels."""

import argparse
import ctypes as C
import hashlib
import json
import time
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import BANKS, LAST_PROMPT_WINNER, I, P, require

from .span_race import prompts


def libraries(e, root):
    arms = {}
    for name in ("control", "unroll", "quad"):
        g = C.CDLL(str(root / f"four-{name}.so"))
        g.four_step.argtypes = e.ops.four_step.argtypes
        g.pipeline_reset.argtypes = [P]
        g.pipeline_logits.argtypes = [P, I, P]
        g.four_checkpoint.argtypes = [P, P, I, I, I]
        for field in ("four_bytes", "four_model_bytes", "four_snapshot_bytes"):
            f = getattr(g, field)
            f.restype = C.c_size_t
            require(f() == getattr(e.ops, field)(), "layout mismatch")
        heads = g.pipeline_fan_heads() if hasattr(g, "pipeline_fan_heads") else 0
        require(heads == {"control": 0, "unroll": 1, "quad": 4}[name], "build mismatch")
        arms[name] = g
    return arms


def run(image, root, whole):
    with Four(*paths(image), context=16384, quad=True) as e:
        e.early_text = True
        e.ops.four_snapshot_bytes.restype = C.c_size_t
        arms = libraries(e, root)
        seed = e.bpe.encode(prompts()["orders"])
        ids = (seed * 5)[:16385]
        require(len(ids) == 16385, "fixture length")
        if whole:
            e.draft_tail = e.draft_recall = True
            e.draft_vocab = 8192
            e.min_gap = 1
            ref = None
            for turn in range(3):
                for name in (
                    ["control", "quad"] if turn % 2 == 0 else ["quad", "control"]
                ):
                    e.ops = arms[name]
                    r = e.generate(ids[:8121], 32, e.bpe.end, "mtp", width=4, tile=128)
                    key = (r["ids"], r["hits"], r["trials"])
                    ref = ref or key
                    require(key == ref, "generation drift")
                    print(
                        json.dumps({"arm": name, "turn": turn, "input": 8121, **r}),
                        flush=True,
                    )
            return
        e.enable_prefix_cache()
        bank = 0
        require(e.ops.pipeline_reset(e.mem) == 0, "reset")

        def logits(n):
            buf = C.create_string_buffer(n * 248320 * 4)
            require(e.ops.pipeline_logits(e.mem, n, buf) == 0, "logit read")
            return hashlib.sha256(buf).hexdigest()

        for pos in range(0, 16384, 128):
            if pos in (2048, 4096, 8064, 16256):
                e.checkpoint(pos, bank, False)
                for n in [32, 63, 127, 128] if pos == 2048 else [128]:
                    target = draft = None
                    for name, g in arms.items():
                        e.ops = g
                        e.checkpoint(pos, bank, True)
                        e.forward(pos, ids[pos : pos + n], bank)
                        d = logits(n)
                        target = target or d
                        require(target == d, f"target {pos} {name}")
                        e.forward(pos, ids[pos + 1 : pos + n + 1], bank, True)
                        d = logits(1)
                        draft = draft or d
                        require(draft == d, f"predictor {pos} {name}")
                    timed = []
                    if n == 128:
                        for turn in range(6):
                            order = list(arms)
                            order = order[turn % 3 :] + order[: turn % 3]
                            pair = {}
                            for name in order if turn < 3 else reversed(order):
                                e.ops = arms[name]
                                e.checkpoint(pos, bank, True)
                                require(e.gpu.hipDeviceSynchronize() == 0, "sync")
                                start = time.perf_counter()
                                e.forward(
                                    pos,
                                    ids[pos : pos + n],
                                    bank,
                                    score=LAST_PROMPT_WINNER,
                                )
                                pair[name] = (time.perf_counter() - start) * 1000
                            timed.append(pair)
                    print(
                        json.dumps(
                            {
                                "pos": pos,
                                "rows": n,
                                "target": target,
                                "draft": draft,
                                "target_ms": timed,
                            }
                        ),
                        flush=True,
                    )
                e.checkpoint(pos, bank, True)
            e.ops = arms["quad"]
            e.forward(pos, ids[pos : pos + 128], bank, score=False)
            e.forward(pos, ids[pos + 1 : pos + 129], bank, True, False)
            bank = (bank + 127) % BANKS
        require(e.gpu.hipDeviceSynchronize() == 0, "finish")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--lib", type=Path, default=Path("build/hybrid"))
    p.add_argument("--whole", action="store_true")
    o = p.parse_args()
    run(o.image, o.lib, o.whole)
