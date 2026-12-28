"""Quality and time screen; FP16 matrix prefill is never used by the CLI."""

import argparse
import json
from pathlib import Path
from statistics import median

from forge.format import inspect
from hybrid.pipeline import BANKS, require

from .bulk import configure, engine


def run(path, library):
    info = inspect(path)
    four = info["decoder"] == "four"
    require(
        info["decoder"] != "qwen" and info["layout"] == "execution-page-v1",
        "use a hybrid page image",
    )
    with engine(path, info) as (e, bpe):
        arms = configure(e, library, four)
        e.early_text = True
        e.draft_tail = True
        e.draft_vocab = 8192
        e.draft_recall = False

        def select(i):
            e.ops, e.mem = arms[i]
            e.prompt_rows = e.ops.pipeline_prompt_rows()

        text = Path("experimental/research/recurrent.md").read_text()
        ids = bpe.encode(text)[:128]
        results = []
        for i in (0, 1):
            select(i)
            require(e.ops.pipeline_reset(e.mem) == 0, "reset")
            bank = 0
            winners = []
            for pos in range(0, 128, e.prompt_rows):
                winners.extend(e.forward(pos, ids[pos : pos + e.prompt_rows], bank))
                bank = (bank + e.prompt_rows - 1) % BANKS
            results.append(winners)
        print(
            json.dumps(
                {
                    "architecture": info["architecture"],
                    "positions": len(ids),
                    "forced_top1_matches": sum(
                        a == b for a, b in zip(*results, strict=True)
                    ),
                }
            ),
            flush=True,
        )
        for cohort in ("code", "multilingual"):
            data = (
                Path("experimental/heldout/" + cohort + ".jsonl")
                .read_text()
                .splitlines()
            )
            for step, index in enumerate((0, 8, 16, 24)):
                case = json.loads(data[index])
                tokens = bpe.encode(case["prompt"])
                seed = bpe.encode(text[step * 800 : step * 800 + 700])
                tokens = (seed + tokens)[-128:]
                require(len(tokens) == 128, "need 128")
                row = {"id": case["id"]}
                for i in [0, 1] if step % 2 == 0 else [1, 0]:
                    select(i)
                    r = e.generate(tokens, 8, bpe.end, "serial", tile=e.prompt_rows)
                    row[["control", "matrix"][i]] = {
                        k: r[k] for k in ("prefill_ms", "ids")
                    }
                row["same"] = row["control"]["ids"] == row["matrix"]["ids"]
                print(json.dumps(row), flush=True)
        rows = []
        for step in range(4):
            pair = {}
            for i in [0, 1] if step % 2 == 0 else [1, 0]:
                select(i)
                r = e.generate(ids, 1, bpe.end, "serial", tile=e.prompt_rows)
                pair[str(i)] = r["prefill_ms"]
            if step:
                rows.append(pair)
        print(
            json.dumps(
                {
                    "samples_ms": rows,
                    "paired_prefill_saving_pct": median(
                        100 * (1 - r["1"] / r["0"]) for r in rows
                    ),
                }
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("library")
    o = p.parse_args()
    run(o.image, o.library)
