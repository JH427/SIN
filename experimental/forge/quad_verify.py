"""Regression checks for Quad tails, speculative rollback and cache reuse."""

import ctypes as C
import json
import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.pipeline import require

from .bulk import trace
from .span_race import prompts


def run(path):
    info = inspect(path)
    results = []
    for quad in (False, True):
        with chat_engine(path, info, [], None, 128, quad) as (e, bpe):
            e.ops.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
            e.early_text = True
            e.draft_tail = True
            e.draft_vocab = 65536
            ids = bpe.encode(prompts()["orders"])[:193]
            digest = trace(e, ids, 128)
            if quad:
                for tile in (32, 64):
                    require(trace(e, ids, tile) == digest, "tile drift")
            baseline = e.generate(ids, 10, set(), "serial", tile=128)["ids"]
            results.append((digest, baseline))
            if not quad:
                continue
            for mode in ("mtp", "perturb"):
                r = e.generate(ids, 10, set(), mode, tile=64, width=4)
                require(
                    r["ids"] == baseline and (mode != "perturb" or not r["hits"]),
                    "verification",
                )
            e.enable_prefix_cache()
            r = e.generate(ids, 10, set(), "mtp", tile=128, width=4)
            require(not r["reused"] and r["ids"] == baseline, "cold")
            r = e.generate(ids, 10, set(), "mtp", tile=32, width=4)
            require(r["reused"] == 192 and r["ids"] == baseline, "reuse")
            stream = e.stream(ids, 10, set(), "mtp", tile=64, width=4)
            require(next(stream) == baseline[0], "stream")
            stream.close()
            r = e.generate(ids, 10, set(), "mtp", tile=64, width=4)
            require(not r["reused"] and r["ids"] == baseline, "cancel")
    require(results[0] == results[1], "cross-build mismatch")
    print(
        json.dumps(
            {
                "model": info["architecture"],
                "positions": len(ids),
                "digest": digest,
                "ids": baseline,
                "reused": 192,
            }
        )
    )


if __name__ == "__main__":
    run(sys.argv[1])
