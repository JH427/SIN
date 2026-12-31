"""Causal candidate coverage, not a throughput or restricted-decode test."""

import argparse
import ctypes as C
import json
from collections import deque
from itertools import chain

from hybrid.inspect_model import require

from ..ghost import accepted
from .cases import CASES

BUDGETS = tuple(2**i for i in range(10, 17))
NAMES = ("prefix", "history", "blocks", "logits", "blend")
V = 248320
ROOTS = 32


def pools(history, ring, top):
    recent = list(reversed(history))
    blocks = list(chain.from_iterable(ring))
    return (
        [],
        recent,
        recent + blocks,
        recent + top,
        recent + list(range(256)) + top[:256] + blocks + top[256:],
    )


def positions(front):
    # Ordered unique candidates followed by every as-yet unused ID, ascending.
    return {t: i for i, t in enumerate(dict.fromkeys(front))}


def ranks(index, truth):
    from bisect import bisect_left

    ordered = sorted(index)
    return [
        index[t] if t in index else len(index) + t - bisect_left(ordered, t)
        for t in truth
    ]


def coverage(order):
    out = []
    for k in BUDGETS:
        out.append(next((i for i, r in enumerate(order) if r >= k), 4))
    return out


def trial(e, rank, ids):
    g = e.ops
    require(
        0 < len(ids) <= 128 and not g.pipeline_reset(e.mem), "reset or prompt length"
    )
    buf = (C.c_float * V)()
    blocks = (C.c_int * 256)()
    top = (C.c_int * 8192)()
    pos = bank = 0
    out = []
    records = deque()
    ring = deque(maxlen=16)
    stats = {name: [[0, 0, 0] for _ in BUDGETS] for name in NAMES}
    total = 0
    for i in range(ROOTS + 4):
        chunk = ids if not i else out[-1:]
        live = e.forward(pos, chunk, bank, score=3)[-1]
        out.append(live)
        if i >= 4:
            draft, snapshot = records.popleft()
            truth = out[-4:]
            n = accepted(draft, truth)
            total += n
            for name, index in zip(NAMES, snapshot, strict=True):
                for counts, size in zip(
                    stats[name], coverage(ranks(index, truth)), strict=True
                ):
                    counts[0] += size
                    counts[1] += min(n, size)
                    counts[2] += int(size == 4)
        if i < ROOTS:
            require(
                not g.pipeline_logits(e.mem, 1, buf) and not rank(buf, blocks, top),
                "rank",
            )
            require(top[0] == blocks[0] == live, "rank mismatch")
            ring.appendleft(list(blocks))
            snapshot = [positions(front) for front in pools(ids + out, ring, list(top))]
            draft = e.forward(pos, chunk[1:] + [live], bank, True)
            for j in range(1, 4):
                draft.extend(e.forward(pos + len(chunk) - 1 + j, [draft[-1]], bank, 2))
            records.append((draft, snapshot))
        bank = (bank + len(chunk) - 1) % 6
        pos += len(chunk)
    require(not records, "pending predictions")
    require(
        out == e.generate(ids, ROOTS + 4, set(), "serial", tile=128)["ids"],
        "target replay drift",
    )
    return {"nextn": total, **stats}


def run(image):
    from forge.runtime import paths
    from hybrid.four import Four

    rank = C.CDLL("build/hybrid/pool.so").pool_rank
    rank.argtypes = [C.c_void_p] * 3
    with Four(*paths(image), context=16384, quad=True) as e:
        g = C.CDLL("build/hybrid/four-ghost.so")
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        require(
            g.four_bytes() == e.ops.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_jet() == 1,
            "wrong verifier",
        )
        g.four_step.argtypes = e.ops.four_step.argtypes
        g.pipeline_reset.argtypes = [C.c_void_p]
        g.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
        e.ops = g
        e.early_text = e.draft_tail = True
        e.draft_vocab = V
        for i in range(30):
            for domain, texts in CASES.items():
                stats = trial(e, rank, e.bpe.encode(texts[i]))
                print(
                    json.dumps(
                        dict(domain=domain, index=i, **stats), separators=(",", ":")
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
