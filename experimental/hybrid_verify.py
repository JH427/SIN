"""All-logit differential across one/two row targets and discarded branches."""

import argparse
import ctypes as C
import json
from pathlib import Path

from hybrid.pipeline import BPE, LIB, I, P, Pipeline, directory, require


def test(e, ids):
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
    reset()
    bank = 0
    for i in range(0, len(ids), 2):
        e.forward(i, ids[i : i + 2], bank)
        bank ^= 1
        require(logits(2) == oracle[i] + oracle[i + 1], f"paired mismatch at {i}")
    reset()
    for i, t in enumerate(ids):
        if i + 1 == len(ids):
            e.forward(i, [t], 0)
            result = logits(1)
        else:
            e.forward(i, [t, (ids[i + 1] + 1) % 248320], 0)
            result = logits(2)[: 248320 * 4]
        require(result == oracle[i], f"rollback mismatch at {i}")
    # Forced stop at correction/accepted successor and at bonus, no overshoot.
    normal = e.generate(ids[:5], 5, set())["ids"]
    for limit in range(1, 6):
        r = e.generate(ids[:5], 5, {normal[limit - 1]}, "mtp")
        require(
            r["ids"] == normal[: normal.index(normal[limit - 1]) + 1], "stop mismatch"
        )
    print(
        json.dumps(
            {
                "positions": len(ids),
                "vocab": 248320,
                "paired_exact": True,
                "rollback_exact": True,
                "stop_checks": 5,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    args = p.parse_args()
    with open(args.model, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    tokens = bpe.encode(Path("experimental/research/recurrent.md").read_text())[:256]
    require(len(tokens) == 256, "short text")
    with Pipeline(args.model, LIB) as e:
        test(e, tokens)
