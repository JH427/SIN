"""Separate greedy continuations from the familiar prompts. No timing claims."""

import argparse
import hashlib
import json
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .sieve import bind, emit


def run(image, stripe=False):
    with Four(*paths(image), context=16384, quad=True) as e:
        select, _, _ = bind(e)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for group in ("code", "multilingual"):
            for line in (
                Path(f"experimental/heldout/{group}.jsonl").read_text().splitlines()
            ):
                case = json.loads(line)
                ids = e.bpe.encode(case["prompt"])
                outputs = []
                for arm in (0, 1 if stripe else 4):
                    select(arm)
                    out = e.generate(ids, 32, set(), "mtp", tile=128, width=4)["ids"]
                    require(len(out) == 32, "short output")
                    outputs.append(out)
                diff = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(*outputs, strict=True))
                        if a != b
                    ),
                    None,
                )
                emit(
                    case=case["id"],
                    prompt_ids=len(ids),
                    first_diff=diff,
                    sha256=[
                        hashlib.sha256(json.dumps(out).encode()).hexdigest()
                        for out in outputs
                    ],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--stripe", action="store_true")
    a = parser.parse_args()
    run(a.image, a.stripe)
