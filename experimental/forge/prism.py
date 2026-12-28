"""Lossless Q8 projection permutations, resident scratch only. No file changes."""

import ctypes as C
import json
import sys
from pathlib import Path

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.pipeline import I, P, Weight, require

from .bulk import trace
from .span_race import prompts


def run(path):
    info = inspect(path)
    four = info["decoder"] == "four"
    name = "four" if four else "pipeline"
    require(
        info["architecture"] in ("qwen35moe", "qwen4exp")
        and info["layout"] == "execution-page-v1",
        "use a 35B hybrid page image",
    )
    with chat_engine(path, info, [], 16384 if four else None, 128, True) as (e, bpe):
        old = e.ops
        g = C.CDLL(str(Path("build/hybrid") / f"{name}-prism.so"))
        fn = "four_step" if four else "pipeline_run_v2"
        getattr(g, fn).argtypes = getattr(old, fn).argtypes
        g.pipeline_reset.argtypes = [P]
        for lib in (g, old):
            lib.pipeline_logits.argtypes = [P, I, P]
            for field in ("_model_bytes", "_bytes"):
                getattr(lib, name + field).restype = C.c_size_t
        for field in ("_model_bytes", "_bytes"):
            require(
                getattr(old, name + field)() == getattr(g, name + field)(),
                "ABI mismatch",
            )
        g.prism_pack.argtypes = [C.POINTER(Weight), P, I, I]
        g.prism_check.argtypes = [C.POINTER(Weight), P, P, P]
        original = e.plan
        # Layer ABI: 29 weights, plus two three-weight mixers on Four. Skip
        # shared gate/up (handled by a separate fused kernel) and vocabulary.
        offset, width = (11, 35) if four else (3, 29)
        eligible = [
            i
            for i, w in enumerate(original)
            if w.kind == 8
            and w.rows < 248320
            and w.rows % 4 == 0
            and w.cols % 256 == 0
            and not (
                offset <= i < offset + 41 * width and (i - offset) % width in (5, 6)
            )
        ]
        sizes = {i: original[i].stride * original[i].rows for i in eligible}
        size = sum(sizes.values())
        require(len(eligible) == (332 if four else 176), "unexpected plan")
        scratch = e.alloc(max(sizes.values()))
        bad = e.alloc(4)
        errors = I()
        require(
            e.gpu.hipMemcpy(bad, C.byref(errors), 4, 1) == 0,
            "initialize mismatch count",
        )
        plans = {8: original}
        for kind in (208, 209, 210):
            packed = type(original).from_buffer_copy(original)
            plans[kind] = packed
            ptr = e.alloc(size)
            for i in eligible:
                w = original[i]
                require(g.prism_pack(C.byref(w), ptr, 0, kind) == 0, "pack")
                packed[i].ptr = ptr
                packed[i].kind = kind
                ptr += sizes[i]
                require(
                    g.prism_check(C.byref(packed[i]), w.ptr, scratch, bad) == 0,
                    "unpack",
                )
            require(
                e.gpu.hipMemcpy(C.byref(errors), bad, 4, 2) == 0 and not errors.value,
                "inverse mismatch",
            )
        ids = bpe.encode(prompts()["orders"])[:256]
        e.early_text = e.draft_tail = True
        ref = None

        def select(arm):
            e.plan = plans[arm]
            e.ops = old if arm == 8 else g

        for arm in plans:
            select(arm)
            digest = trace(e, ids[:159], 128)
            ref = ref or digest
            require(ref == digest, "logits changed")
        print(
            json.dumps(
                {
                    "architecture": info["architecture"],
                    "tensors": len(eligible),
                    "bytes_per_layout": size,
                    "mismatched_words": errors.value,
                    "positions": 159,
                    "sha256": ref,
                }
            ),
            flush=True,
        )
        e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        for turn in range(5):
            order = list(plans)
            idx = turn % 4
            row = {}
            baseline = None
            for arm in order[idx:] + order[:idx]:
                select(arm)
                r = e.generate(ids, 32, bpe.end, "mtp", width=4, tile=128)
                key = (r["ids"], r["hits"], r["trials"])
                baseline = baseline or key
                require(key == baseline, "generation drift")
                row[arm] = [r["prefill_ms"], r["decode_tps"], r["wall_ms"]]
            print(
                json.dumps(
                    {
                        "turn": turn,
                        "arms": row,
                        "ids": baseline[0],
                        "hits": baseline[1],
                        "trials": baseline[2],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
