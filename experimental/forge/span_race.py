"""Fresh mixed record and source prompts, matching Vulkan input IDs."""

import hashlib
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from experimental.vulkan_race import run as control
from forge.runtime import paths
from hybrid.four import Four, require


def prompts(source="hybrid/pipeline.py"):
    lines = []
    for i in range(164):
        label = ("oak", "pine", "elm", "birch", "ash")[i % 5]
        lines.append(
            f"Order {1000 + i}: warehouse {label}, units {13 * i % 71 + 2}, batch {i * 127 % 3811}, dispatch day {i * 17 % 29 + 1}."
        )
    return {
        "orders": "\n".join(lines)
        + "\nList warehouse, units and batch for orders 1049 and 1117.\nOrder 1049:",
        "source": Path(source).read_text().split("class Pipeline27")[0]
        + "\n# Explain how stream handles speculative rollback and prefix reuse.\n# ",
    }


def run(model, sidecar, folder, image, source="hybrid/pipeline.py"):
    texts = prompts(source)
    cases = {}
    for width in (0, 4):
        output = io.StringIO()
        with redirect_stdout(output):
            control(
                SimpleNamespace(
                    model=model, bin=Path(folder), rounds=2 if width else 0
                ),
                width,
                cases,
                texts,
                qwen4_mtp=sidecar,
                count=24,
            )
        for r in map(json.loads, output.getvalue().splitlines()):
            t = r["timings"]
            print(
                json.dumps(
                    {
                        "case": r["case"],
                        "turn": r["turn"],
                        "engine": "Vulkan",
                        "input": len(r["input_ids"]),
                        "width": width,
                        "prefill_ms": t["prompt_ms"],
                        "decode_tps": t["predicted_per_second"],
                        "client_ms": r["client"] * 1000,
                        "same": r["same"],
                        "ids": r["ids"],
                    }
                ),
                flush=True,
            )
    for tile in (128, 512):
        sample(image, texts, cases, tile)


def sample(image, texts, cases, tile):
    with Four(*paths(image), context=16384, wide=True, span=tile > 128) as e:
        e.early_text = e.draft_tail = e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        for turn in range(3):
            for key in texts if turn % 2 == 0 else reversed(texts):
                text = texts[key]
                ids = e.bpe.encode(text)
                ref = cases[key]
                require(ids == ref["input_ids"], "input mismatch")
                r = e.generate(ids, 24, e.bpe.end, "mtp", width=4, tile=tile)
                print(
                    json.dumps(
                        {
                            "case": key,
                            "sha256": hashlib.sha256(text.encode()).hexdigest(),
                            "turn": turn,
                            "engine": "SIN",
                            "input": len(ids),
                            "same": r["ids"] == ref["ids"],
                            **r,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run(*sys.argv[1:])
