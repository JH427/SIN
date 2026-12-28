"""Rotate native Qwen4 serial/MTP calls and check against a Vulkan control."""

import argparse
import json
from pathlib import Path

from experimental.hybrid_race import PROMPTS
from hybrid.four import Four
from hybrid.inspect_model import require


def run(args):
    with args.reference.open() as f:
        rows = [json.loads(line) for line in f]
    with Four(args.first, args.second, args.sidecar) as e:
        e.draft_vocab = 65536
        for case, text in PROMPTS.items():
            base = next(
                r
                for r in rows
                if r["case"] == case and r["turn"] == 1 and not r["width"]
            )
            ids = e.bpe.encode(text)
            require(
                base["input_ids"] == ids and len(base["ids"]) == 64,
                "incompatible control",
            )
            for turn in range(args.rounds + 1):
                order = [0, 3, 5]
                start = turn % len(order)
                for width in order[start:] + order[:start]:
                    r = e.generate(
                        ids,
                        64,
                        e.bpe.end,
                        "mtp" if width else "serial",
                        width=width or 1,
                        tile=16,
                    )
                    if not turn and not width:
                        oracle = r["ids"]
                    r.update(
                        case=case,
                        turn=turn,
                        input_ids=ids,
                        match=r["ids"] == oracle,
                        vulkan_serial=r["ids"] == base["ids"],
                        draft="sidecar" if args.sidecar else "embedded",
                    )
                    print(json.dumps(r), flush=True)
                    require(
                        r["match"] and len(oracle) == 64,
                        "SIN divergence or short continuation",
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("reference", type=Path)
    p.add_argument("--sidecar")
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("positive rounds required")
    run(args)
