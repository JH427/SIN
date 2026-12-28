"""Paired 27B corrected WMMA vs exact Twin27 at the same 128-row width."""

import json
import sys
from pathlib import Path

from forge.format import inspect
from hybrid.pipeline import require

from .bulk import configure, engine


def run(image, folder):
    info = inspect(image)
    require(
        info["architecture"] == "qwen35" and info["layout"] == "execution-page-v1",
        "expected dense 27B page image",
    )
    with engine(image, info) as (e, bpe):
        arms = {
            v: configure(e, str(Path(folder) / f"pipeline27-{v}.so"), False)[1]
            for v in ("bulk", "correct")
        }
        e.early_text = e.draft_tail = e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        e.prompt_rows = 128
        for label in ("code", "multilingual"):
            cases = list(
                map(
                    json.loads,
                    Path(f"experimental/heldout/{label}.jsonl")
                    .read_text()
                    .splitlines(),
                )
            )
            for i in range(-1, len(cases)):
                # Prepend other examples from the same cohort, ending on this prompt.
                tokens = bpe.encode(
                    "\n\n".join(
                        cases[j % len(cases)]["prompt"] for j in range(i - 10, i + 1)
                    )
                )[-128:]
                require(len(tokens) == 128, "fixture too short")
                row = {"case": cases[i]["id"], "warmup": i < 0}
                for v in arms if i % 2 == 0 else reversed(arms):
                    e.ops, e.mem = arms[v]
                    r = e.generate(tokens, 8, bpe.end, "mtp", width=4, tile=128)
                    row[v] = {
                        k: r[k]
                        for k in (
                            "prefill_ms",
                            "wall_ms",
                            "decode_tps",
                            "ids",
                            "hits",
                            "trials",
                        )
                    }
                row["same"] = row["bulk"]["ids"] == row["correct"]["ids"]
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
