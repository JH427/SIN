"""Lab-only: compare fixed and acceptance-driven widths on identical prompts."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.pipeline import BANKS, require

from .span_race import prompts


def fixtures():
    return {
        "cache": "# Python 3: a thread safe, expiring LRU cache with capacity limit, get, set, delete and clear.\nfrom collections import OrderedDict\nimport threading\nimport time\n\nclass Cache:\n",
        "story": "The winter the ferry stopped running, Emil had to teach himself how to repair a clock. He began by",
        "orders": prompts()["orders"],
        "assignments": "".join(
            f"values[{i}] = normalize(data[{i}], fallback=None)\n" for i in range(12)
        ),
    }


def attach(e, four):
    prefix = "four" if four else "pipeline"
    fn = "four_step" if four else "pipeline_run_v2"
    g = C.CDLL(str(Path("build/hybrid") / f"{prefix}-elastic.so"))
    getattr(g, fn).argtypes = getattr(e.ops, fn).argtypes
    g.pipeline_reset.argtypes = [C.c_void_p]
    g.pipeline_checkpoint.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int]
    g.pipeline_snapshot_bytes.restype = C.c_size_t
    model = getattr(g, prefix + "_model_bytes")
    model.restype = C.c_size_t
    size = getattr(g, prefix + "_bytes")
    size.restype = C.c_size_t
    require(
        model() == C.sizeof(e.plan)
        and g.pipeline_prompt_rows() == 128
        and g.pipeline_context() == e.context
        and g.pipeline_banks() == 16,
        "incompatible verifier",
    )
    return g, e.alloc(size()), 16


def run(path, pairs, count, ramp, only=None):
    info = inspect(path)
    four = info["decoder"] == "four"
    arch = info["architecture"]
    require(
        arch in ("qwen35moe", "qwen4exp") and info["layout"] == "execution-page-v1",
        "use standard 35B SHNF",
    )
    with chat_engine(path, info, [], 16384 if four else None, 128, True) as (e, bpe):
        stock = (e.ops, e.mem, BANKS)
        large = attach(e, four)
        e.early_text = e.draft_recall = e.draft_tail = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for fixture, text in fixtures().items():
            if only and only != fixture:
                continue
            ids = bpe.encode(text)[:128]
            e.ops, e.mem, e.verification_banks = stock
            e.draft_ramp = 0
            target = e.generate(ids, count, set(), "serial", tile=128)["ids"]
            digest = hashlib.sha256(json.dumps(target).encode()).hexdigest()
            for turn in range(pairs + 1):
                for elastic in (turn % 2, 1 - turn % 2):
                    e.ops, e.mem, e.verification_banks = large if elastic else stock
                    e.draft_ramp = ramp if elastic else 0
                    result = e.generate(ids, count, set(), "mtp", width=4, tile=128)
                    output = result.pop("ids")
                    require(output == target, f"{fixture}: greedy mismatch")
                    print(
                        json.dumps(
                            {
                                "arch": arch,
                                "fixture": fixture,
                                "input": len(ids),
                                "count": count,
                                "turn": turn,
                                "banks": e.verification_banks,
                                "sha256": digest,
                                **result,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--ramp", type=int, default=4, choices=range(16))
    p.add_argument("--only", choices=tuple(fixtures()))
    a = p.parse_args()
    require(a.pairs > 0, "need timed pairs")
    run(a.image, a.pairs, a.count, a.ramp, a.only)
