"""Explain the first Rescue mismatch on the original shared history."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .sieve import bind, emit
from .sieve_buckets import bucket


def run(image):
    cases = {}
    for group in ("code", "multilingual"):
        for case in map(
            json.loads,
            Path(f"experimental/heldout/{group}.jsonl").read_text().splitlines(),
        ):
            cases[case["id"]] = case["prompt"]
    with Four(*paths(image), context=16384, quad=True) as e:
        select, g, w = bind(e)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        p, i = C.c_void_p, C.c_int
        g.pipeline_logits.argtypes = [p, i, p]
        g.sieve_probe.argtypes = [p, p, p, i, i, i, p, p]
        for r in map(
            json.loads,
            Path("experimental/warp/sieve_results/quality.jsonl")
            .read_text()
            .splitlines()[1:],
        ):
            j = r["first_diff"]
            if j is None:
                continue
            ids = e.bpe.encode(cases[r["case"]])
            outputs = []
            for k, digest in zip((0, 4), r["sha256"], strict=True):
                select(k)
                out = e.generate(ids, 32, set(), "mtp", tile=128, width=4)["ids"]
                require(
                    hashlib.sha256(json.dumps(out).encode()).hexdigest() == digest,
                    "different rollout",
                )
                outputs.append(out)
            a, b = outputs
            require(a[:j] == b[:j] and a[j] != b[j], "wrong cursor")
            select(0)
            prefix = ids + a[:j]
            pos = len(prefix) - 1
            require(0 < pos <= 128 and e.ops.pipeline_reset(e.mem) == 0, "reset")
            e.forward(0, prefix[:-1], 0, score=False)
            ref = e.forward(pos, prefix[-1:], (pos - 1) % 6)[0]
            require(ref == a[j], "not reproducible on stock")

            def logits():
                buf = (C.c_float * 248320)()
                require(g.pipeline_logits(e.mem, 1, buf) == 0, "read")
                return buf

            scores = logits()
            best = i()
            ms = C.c_float()
            require(
                g.sieve_probe(w, e.mem, e.plan, 1, 4, 1, C.byref(best), C.byref(ms))
                == 0
                and best.value == b[j],
                "not reproducible on rescue",
            )
            low = logits()

            def rank_of(rows, scores=low, winner=ref):
                return sorted(rows, key=lambda t: (-scores[t], t)).index(winner) + 1

            rank = rank_of(bucket(ref))
            stripe_rank = rank_of(bucket(ref, True))
            require(rank > 4, "Q8 winner survived screening")
            emit(
                case=r["case"],
                first_diff=j,
                wave_rank=rank,
                stripe_rank=stripe_rank,
                full_rank=1 + sum(v > low[ref] for v in low),
                q8_gap=scores[ref] - scores[b[j]],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    run(parser.parse_args().image)
