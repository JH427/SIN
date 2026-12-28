"""Screen page vs wave32 on the same weights. One resident model at a time."""

import argparse
import ctypes as C
import hashlib
import json
from statistics import median

from forge.bench import PROMPT, _open
from forge.format import inspect
from forge.io import check


def logits(engine, ids):
    g = engine.ops
    g.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
    check(g.pipeline_reset(engine.mem) == 0, "reset failed")
    result = []
    bank = pos = 0
    for n in (1, 2, 3, 4, 5, 6, 8, 16):
        block = ids[pos : pos + n]
        data = C.create_string_buffer(n * 248320 * 4)
        engine.forward(pos, block, bank)
        check(g.pipeline_logits(engine.mem, n, data) == 0, "target read")
        result.append(data.raw)
        engine.forward(pos, ids[pos + 1 : pos + n + 1], bank, True)
        check(g.pipeline_logits(engine.mem, 1, data) == 0, "proposal read")
        result.append(data.raw[: 248320 * 4])
        bank = (bank + n - 1) % 6
        pos += n
    return b"".join(result)


def run(a, b):
    left, right = inspect(a), inspect(b)
    check(
        left["layout"] == "execution-page-v1" and right["layout"] == "wave32-v1",
        "wrong layouts",
    )
    check(
        [p["source_sha256"] for p in left["parts"]]
        == [p["source_sha256"] for p in right["parts"]],
        "different sources",
    )
    reference = None
    refids = None
    rows = []
    for name, path, info in [("page", a, left), ("wave", b, right)]:
        with _open(path, info) as (e, bpe):
            tokens = bpe.encode(PROMPT)
            data = logits(e, tokens * 5)
            reference = reference or data
            check(data == reference, "full head mismatch")
            e.early_text = True
            for width, recall in [(0, False), (3, False), (4, True)]:
                e.draft_recall = recall
                e.draft_vocab = 8192 if recall else 65536
                e.min_gap = int(recall)
                calls = []
                for _ in range(6):
                    r = e.generate(
                        tokens,
                        32,
                        bpe.end,
                        "mtp" if width else "serial",
                        tile=16,
                        width=width or 1,
                    )
                    refids = refids or r["ids"]
                    check(refids == r["ids"], "ID mismatch")
                    calls.append(r)
                rows.append(
                    {
                        "layout": name,
                        "width": width,
                        "recall": recall,
                        "hits": r["hits"],
                        "trials": r["trials"],
                        "wall_ms": [c["wall_ms"] for c in calls[1:]],
                        "decode_tps": median(c["decode_tps"] for c in calls[1:]),
                    }
                )
    print(
        json.dumps(
            {
                "architecture": left["architecture"],
                "logits": len(reference) // 4,
                "sha256": hashlib.sha256(reference).hexdigest(),
                "ids": refids,
                "arms": rows,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("page")
    p.add_argument("wave")
    o = p.parse_args()
    run(o.page, o.wave)
