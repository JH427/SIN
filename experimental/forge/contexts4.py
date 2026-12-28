"""Single-pass 4K/8K/16K Qwen4 screen. No cache or server startup timing."""

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from experimental.vulkan_race import run
from forge.runtime import paths
from hybrid.four import Four
from hybrid.inspect_model import require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("sidecar")
    p.add_argument("bin", type=Path)
    p.add_argument("image")
    a = p.parse_args()
    texts = {
        str(n): "Ledger entry: the code for Alder is VIOLET.\n"
        + "This ledger entry is unrelated to Alder.\n" * n
        + "The code for Alder is"
        for n in (400, 810, 1630)
    }
    cases = {}
    count = 32
    for width in (0, 4):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            run(
                SimpleNamespace(model=a.model, bin=a.bin, rounds=0),
                width,
                cases,
                texts,
                qwen4_mtp=a.sidecar,
                count=count,
            )
        for r in map(json.loads, buffer.getvalue().splitlines()):
            t = r["timings"]
            print(
                json.dumps(
                    {
                        "engine": "Vulkan",
                        "width": width,
                        "input": len(r["input_ids"]),
                        "prefill_ms": t["prompt_ms"],
                        "decode_tps": t["predicted_per_second"],
                        "ids": r["ids"],
                        "same": r["same"],
                    }
                ),
                flush=True,
            )
    with Four(*paths(a.image), context=16384) as e:
        e.early_text = True
        e.draft_tail = True
        e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        for label, text in texts.items():
            ref = cases[label]
            ids = [
                token
                for line in text.splitlines(keepends=True)
                for token in e.bpe.encode(line)
            ]
            require(ids == ref["input_ids"], "input mismatch")
            r = e.generate(ids, count, e.bpe.end, "mtp", width=4, tile=16)
            print(
                json.dumps(
                    {
                        "engine": "SIN",
                        "width": 4,
                        "input": len(ids),
                        "prefill_ms": r["prefill_ms"],
                        "decode_tps": r["decode_tps"],
                        "ids": r["ids"],
                        "same": r["ids"] == ref["ids"],
                        "hits": r["hits"],
                        "trials": r["trials"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
