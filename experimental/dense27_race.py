"""Matched raw code continuation on Qwen3.8-27B, isolated Vulkan controls."""

import argparse
import json
from pathlib import Path

from experimental.hybrid_race import PROMPTS
from experimental.vulkan_race import run as reference
from hybrid.pipeline import BPE, LIB, Pipeline27, directory, require


def run(args):
    prompts = {"code": PROMPTS["code"]}
    if args.reference:
        with args.reference.open() as f:
            cases = {x["case"]: x for x in map(json.loads, f) if x["mode"] == "serial"}
        for width in args.widths:
            reference(args, width, cases, prompts, runtime_lib=args.runtime_lib)
        return
    with open(args.model, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    ids = bpe.encode(prompts["code"])
    with Pipeline27(args.model, LIB) as e:
        e.draft_vocab = 65536
        for turn in range(args.rounds + 1):
            order = [0, 3, 5]
            offset = turn % 3
            for width in order[offset:] + order[:offset]:
                e.min_gap = 3.0 if width == 5 else 0.0
                r = e.generate(
                    ids,
                    64,
                    bpe.end,
                    "mtp" if width else "serial",
                    width=width or 1,
                    tile=16,
                )
                if not turn and not width:
                    oracle = r["ids"]
                r.update(
                    case="code", turn=turn, match=oracle == r["ids"], input_ids=ids
                )
                print(json.dumps(r), flush=True)
                require(r["match"], "divergent output")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--reference", type=Path)
    p.add_argument("--bin", type=Path)
    p.add_argument(
        "--runtime-lib",
        type=Path,
        help="additional library directory for the external server",
    )
    p.add_argument("--widths", type=int, nargs="+", default=[0, 3, 5])
    args = p.parse_args()
    require(
        bool(args.bin) == bool(args.reference) and args.rounds > 0,
        "supply bin with reference",
    )
    run(args)
