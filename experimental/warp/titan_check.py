"""TITAN wide prompt screen; fixed prefixes, two fresh runs per input."""

import argparse
import hashlib
import json
from pathlib import Path

from experimental.forge.span_race import prompts
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .titan import attach, emit
from .titan_wide import prepare


def cases(e, long):
    if long:
        yield "orders", e.bpe.encode(prompts()["orders"])[:4096]
        return
    for group in ("code", "multilingual"):
        rows = [
            json.loads(line)
            for line in Path(f"experimental/heldout/{group}.jsonl")
            .read_text()
            .splitlines()
        ]
        stream = []
        for r in rows:
            stream.extend(e.bpe.encode("\n\n" + r["prompt"]))

        for r in rows:
            stream.extend(e.bpe.encode("\n\n" + r["prompt"]))
            yield r["id"], stream[-128:]


def keep_inputs(plans):
    # Preserve the original path into the recurrent update. All other
    # panel copies stay live so only the execution policy changes.
    for layer in range(40):
        if layer % 4 != 3:
            j = 11 + 35 * layer + 17
            plans["wide"][j] = plans["jet"][j]


def run(image, long, fine, guard):
    with Four(*paths(image), context=16384, quad=True) as e:
        attach(e, fine)
        plans = prepare(e)
        if guard:
            keep_inputs(plans)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for index, (case, ids) in enumerate(cases(e, long)):
            require(len(ids) == (4096 if long else 128), "wrong length")
            for turn in range(3 if long else 1):
                outputs = {}
                timing = {}
                for arm in (
                    ("jet", "wide") if (turn + index) % 2 == 0 else ("wide", "jet")
                ):
                    e.plan = plans[arm]
                    r = e.generate(
                        ids, 32 if long else 16, set(), "mtp", width=4, tile=128
                    )
                    outputs[arm] = r["ids"]
                    timing[arm] = {
                        k: r[k]
                        for k in (
                            "prefill_ms",
                            "wall_ms",
                            "decode_tps",
                            "hits",
                            "trials",
                        )
                    }
                a, b = outputs["jet"], outputs["wide"]
                require(len(a) == len(b) == (32 if long else 16), "short generation")
                emit(
                    case=case,
                    turn=turn,
                    length=len(ids),
                    first_diff=next(
                        (
                            i
                            for i, (x, y) in enumerate(zip(a, b, strict=True))
                            if x != y
                        ),
                        None,
                    ),
                    sha256={
                        arm: hashlib.sha256(json.dumps(v).encode()).hexdigest()
                        for arm, v in outputs.items()
                    },
                    timing=timing,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args()
    run(a.image, a.long, a.fine, a.guard)
