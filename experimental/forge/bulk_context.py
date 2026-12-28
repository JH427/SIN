"""Compare 128-row Qwen4 prompts with the recorded 16-row ledger outputs."""

import argparse
import json
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four, require


def run(image, lengths):
    records = Path(__file__).with_name("stride") / "contexts.jsonl"
    ordinary = {
        r["input"]: r["ids"]
        for r in map(json.loads, records.read_text().splitlines())
        if r["engine"] == "Vulkan" and not r["width"]
    }
    with Four(*paths(image), context=16384, wide=True) as e:
        e.early_text = True
        e.draft_tail = True
        e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        for n in lengths:
            ids = (
                e.bpe.encode("Ledger entry: the code for Alder is VIOLET.\n")
                + e.bpe.encode("This ledger entry is unrelated to Alder.\n")
                * ((n - 21) // 10)
                + e.bpe.encode("The code for Alder is")
            )
            require(len(ids) == n, "ledger tokenization")
            result = e.generate(ids, 32, e.bpe.end, "mtp", width=4, tile=128)
            require(result["ids"] == ordinary[n], f"ledger divergence at {n}")
            print(json.dumps({"input": n, **result}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        choices=(4021, 8121, 16321),
        default=[4021, 8121, 16321],
    )
    o = p.parse_args()
    run(o.image, o.sizes)
