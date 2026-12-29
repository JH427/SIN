"""Raw completion experiment. Always compare against ordinary serial Quad."""

import argparse
import json
import time

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.pipeline import require

from .titan import attach
from .titan_check import keep_inputs
from .titan_wide import prepare


def run(image, prompt, count, mode):
    info = inspect(image)
    require(
        info["architecture"] == "qwen4exp" and info["layout"] == "execution-page-v1",
        "expected Qwen4 standard image",
    )
    with chat_engine(image, info, [], 16384, 128, True) as (e, bpe):
        ids = bpe.encode(prompt)
        require(
            0 < len(ids) and count > 0 and len(ids) + count <= 16385, "invalid length"
        )
        require(
            len(ids) >= 128 or len(ids) % 16 == 0,
            "need a full 128-ID tile or a multiple of 16",
        )
        e.early_text = True
        start = time.perf_counter()
        expected = e.generate(ids, count, bpe.end, "serial", tile=128)["ids"]
        attach(e, mode != "split")
        plans = prepare(e)
        if mode == "guard":
            keep_inputs(plans)
        e.plan = plans["wide"]
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        result = e.generate(ids, count, bpe.end, "mtp", width=4, tile=128)
        match = result["ids"] == expected
        text = b"".join(bpe.decode(i) for i in expected if i not in bpe.end).decode(
            errors="replace"
        )
        print(
            json.dumps(
                {
                    "policy": mode,
                    "prompt_ids": len(ids),
                    "matched_serial": match,
                    "text": text,
                    "returned": "serial",
                    "candidate_ms": result["wall_ms"],
                    "checked_total_ms": (time.perf_counter() - start) * 1000,
                }
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("prompt")
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--policy", choices=["split", "fine", "guard"], default="guard")
    a = p.parse_args()
    run(a.image, a.prompt, a.n, a.policy)
