"""Serial, three fixed drafts and five confidence-limited drafts on identical weights."""

import argparse
import json

from experimental.hybrid_race import PROMPTS
from experimental.vulkan_race import run as external
from hybrid.pipeline import BPE, LIB, Pipeline, directory, require

FRESH = {
    "systems": "Explain why a database might choose a B-tree over a hash table when processing range queries.",
    "rust": "/// Return the first index of a byte in a buffer, or None.\npub fn locate(buffer: &[u8], needle: u8) -> Option<usize> {\n    ",
    "translation": "Translate into Spanish: The train leaves the station before sunrise. We will meet at the ticket office and buy a map of the city.",
}


def run(args):
    cases = FRESH if args.fresh else PROMPTS
    if args.reference:
        with open(args.reference) as f:
            records = {
                x["case"]: x for x in map(json.loads, f) if x["mode"] == "serial"
            }
        for width in args.widths:
            external(args, width, records, cases)
        return
    with open(args.model, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    with Pipeline(args.model, LIB) as engine:
        engine.draft_vocab = args.draft_vocab
        for name, prompt in cases.items():
            ids = bpe.encode(prompt)
            for turn in range(args.rounds + 1):
                order = [0, 3, 5]
                offset = turn % len(order)
                for width in order[offset:] + order[:offset]:
                    engine.min_gap = 3.0 if width == 5 else 0.0
                    r = engine.generate(
                        ids,
                        64,
                        bpe.end,
                        "mtp" if width else "serial",
                        width=width or 1,
                        tile=16,
                    )
                    if not turn and not width:
                        ref = r["ids"]
                    r.update(case=name, input_ids=ids, turn=turn, match=r["ids"] == ref)
                    print(json.dumps(r), flush=True)
                    require(r["match"], "serial mismatch")


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--bin", type=Path)
    p.add_argument("--widths", type=int, nargs="+", default=[4, 5])
    p.add_argument("--draft-vocab", type=int, default=65536)
    args = p.parse_args()
    require(
        bool(args.bin) == bool(args.reference) and args.rounds > 0,
        "provide both --bin and --reference for Vulkan",
    )
    run(args)
