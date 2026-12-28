"""Compare full NextN rows to cache-only history plus the live tail."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
from statistics import median

from forge.bench import PROMPT, _open
from forge.format import inspect
from forge.io import check
from hybrid.pipeline import BANKS


def replay(e, ids, tail):
    e.draft_tail = tail
    g = e.ops
    g.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
    check(g.pipeline_reset(e.mem) == 0, "reset")
    bank = pos = 0
    digest = hashlib.sha256()
    buf = C.create_string_buffer(248320 * 4)
    for n in range(1, 17):
        for score in (False, True):
            e.forward(pos, ids[pos : pos + n], bank, score=False)
            e.forward(pos, ids[pos + 1 : pos + n + 1], bank, True, score)
            if score:
                check(g.pipeline_logits(e.mem, 1, buf) == 0, "read")
                digest.update(buf.raw)
                e.forward(pos + n, [ids[pos + n + 1]], bank, 2)
                check(g.pipeline_logits(e.mem, 1, buf) == 0, "chain read")
                digest.update(buf.raw)
            pos += n
            bank = (bank + n - 1) % BANKS
    return digest.hexdigest()


def run(path, rounds):
    info = inspect(path)
    arch = info["architecture"]
    check(info["decoder"] != "qwen", "hybrid only")
    with _open(path, info, twin=arch == "qwen35") as (e, bpe):
        check(hasattr(e.ops, "pipeline_tail_bit"), "rebuild hybrid library")
        ids = bpe.encode(Path("experimental/research/recurrent.md").read_text()) * 3
        digest = replay(e, ids, False)
        check(replay(e, ids, True) == digest, "draft logit mismatch")
        print(
            json.dumps({"arch": arch, "draft_logits": 32 * 248320, "sha256": digest}),
            flush=True,
        )
        e.early_text = True
        e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for label, tokens, mode in [
            ("short", bpe.encode(PROMPT), "mtp"),
            ("history", ids[:257], "mtp"),
            ("reject", ids[:39], "perturb"),
        ]:
            count = 32 if mode == "mtp" else 8
            ref = e.generate(tokens, count, bpe.end, "serial", tile=16)["ids"]
            rows = []
            stats = None
            for turn in range(1 + (rounds if mode == "mtp" else 1)):
                pair = {}
                for tail in [0, 1] if turn % 2 == 0 else [1, 0]:
                    e.draft_tail = bool(tail)
                    r = e.generate(tokens, count, bpe.end, mode, width=4, tile=16)
                    check(r["ids"] == ref, "target mismatch")
                    stats = stats or (r["hits"], r["trials"])
                    check(stats == (r["hits"], r["trials"]), "proposal drift")
                    pair[str(tail)] = [r["wall_ms"], r["prefill_ms"], r["decode_tps"]]
                if turn:
                    rows.append(pair)
            print(
                json.dumps(
                    {
                        "case": label,
                        "inputs": len(tokens),
                        "outputs": len(ref),
                        "hits_trials": stats,
                        "samples": rows,
                        "paired_wall_pct": median(
                            100 * (1 - p["1"][0] / p["0"][0]) for p in rows
                        ),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--rounds", type=int, default=5)
    a = p.parse_args()
    run(a.path, a.rounds)
