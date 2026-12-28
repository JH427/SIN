"""All-logit differential across one to sixteen row targets and discarded branches."""

import argparse
import ctypes as C
import json
from pathlib import Path

from hybrid.pipeline import BANKS, BPE, LIB, I, P, directory, pipeline_type, require


def test(e, ids, tiles=(2, 3, 4, 5, 6, 8, 16)):
    e.ops.pipeline_logits.argtypes = [P, I, P]

    def logits(n):
        data = C.create_string_buffer(n * 248320 * 4)
        require(e.ops.pipeline_logits(e.mem, n, data) == 0, "read failed")
        return data.raw

    def reset():
        require(e.ops.pipeline_reset(e.mem) == 0, "reset failed")

    reset()
    oracle = []
    for i, t in enumerate(ids):
        e.forward(i, [t], 0)
        oracle.append(logits(1))
    for tile in tiles:
        reset()
        bank = 0
        for i in range(0, len(ids), tile):
            chunk = ids[i : i + tile]
            e.forward(i, chunk, bank)
            bank = (bank + len(chunk) - 1) % BANKS
            require(
                logits(len(chunk)) == b"".join(oracle[i : i + tile]),
                f"tile {tile} mismatch at {i}",
            )
    # Commit a varying number of correct inputs. Poison every unused row.
    # Next block must overwrite speculative conv/KV and use the right GDN bank.
    reset()
    bank = i = turn = 0
    while i < len(ids):
        n = min(BANKS, len(ids) - i)
        keep = min(n, turn % BANKS + 1)
        chunk = [
            t if j < keep else (t + 1) % 248320 for j, t in enumerate(ids[i : i + n])
        ]
        e.forward(i, chunk, bank)
        require(
            logits(n)[: keep * 248320 * 4] == b"".join(oracle[i : i + keep]),
            f"rollback mismatch at {i}",
        )
        bank = (bank + keep - 1) % BANKS
        i += keep
        turn += 1
    # Forced stop at correction/accepted successor and at bonus, no overshoot.
    normal = e.generate(ids[:5], 5, set())["ids"]
    e.draft_vocab = 65536
    for limit in range(1, 6):
        r = e.generate(ids[:5], 5, {normal[limit - 1]}, "mtp", width=3, tile=16)
        require(
            r["ids"] == normal[: normal.index(normal[limit - 1]) + 1], "stop mismatch"
        )
    print(
        json.dumps(
            {
                "positions": len(ids),
                "vocab": 248320,
                "exact_tiles": list(tiles),
                "rollback_exact": True,
                "stop_checks": 5,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--twin", action="store_true")
    p.add_argument(
        "--all-tiles",
        action="store_true",
        help="also exercise 7- and 9–15-row prompt tails",
    )
    p.add_argument(
        "--positions", type=int, choices=[32, 64, 128, 256, 512], default=256
    )
    args = p.parse_args()
    with open(args.model, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
        bpe = BPE(meta)
    tokens = bpe.encode(Path("experimental/research/recurrent.md").read_text())[
        : args.positions
    ]
    require(len(tokens) == args.positions, "short text")
    with pipeline_type(meta, twin=args.twin)(args.model, LIB) as e:
        if args.all_tiles:
            require(
                e.prompt_rows == 16, "rebuild the pipeline for arbitrary prompt tails"
            )
            test(e, tokens, range(2, 17))
        else:
            test(e, tokens)
