"""Two-path Qwen4 NextN experiment. Fixed length; separate full-fork and low-gap leaf pairs."""

import argparse
import ctypes as C
import hashlib
import json
import time

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import LAST_PROMPT_WINNER, require

from .tree import LIMIT, Plan, attach, commit, score


def generate(e, ids, count, fork, leaf):
    require(
        1 <= len(ids) <= 128 and count >= 2 and len(ids) + count <= LIMIT,
        "short context only",
    )
    require(
        e.draft_recall == leaf and e.min_gap > 0,
        "wrong predictor settings",
    )
    g = e.ops
    before = time.perf_counter()
    require(g.pipeline_reset(e.mem) == 0, "reset")
    pos = len(ids)
    bank = (pos - 1) % 16
    root = e.forward(0, ids, 0, score=LAST_PROMPT_WINNER)[0]
    out = [root]
    first = time.perf_counter()
    hint = e.forward(0, ids[1:] + [root], 0, True)[0]
    checks = nodes = branches = extra = 0
    while len(out) < count:
        width = min(4, count - len(out) - 1)
        draft = []
        low = float("inf")
        split = -1
        for i in range(width):
            if i:
                hint = e.forward(pos + i - 1, [draft[-1]], bank, 2)[0]
            if leaf and e.gap < e.min_gap:
                if fork:
                    split = i
                draft.append(hint)
                width = len(draft)
                break
            if fork and not leaf and e.gap < low:
                split = i
                low = e.gap
                require(
                    g.tree_draft(e.mem, e.draft_vocab, hint, None) == 0, "save fork"
                )
            draft.append(hint)
        checks += 1
        if split >= 0:
            other = C.c_int()
            require(
                (g.tree_leaf if leaf else g.tree_draft)(
                    e.mem, e.draft_vocab, draft[split], C.byref(other)
                )
                == 0,
                "restore fork",
            )
            alt = draft[:split] + [other.value]
            while len(alt) < width:
                alt.extend(e.forward(pos + len(alt) - 1, [alt[-1]], bank, 2))
            plan = Plan([[out[-1], *draft], [out[-1], *alt]])
            winners = score(e, plan, pos, bank)
            if leaf:
                require(g.tree_recall(e.mem, pos, len(draft) + 1) == 0, "recall")
            last, chosen = plan.select(winners, count - len(out), set())
            bank = commit(e, plan, pos, bank, last)
            nodes += plan.n
            branches += 1
            if chosen[split : split + 1] == [other.value]:
                extra += len(chosen) - split - 1
        else:
            inputs = [out[-1], *draft]
            answers = e.forward(pos, inputs, bank)
            nodes += len(inputs)
            keep = 1
            for t, y in zip(draft, answers):
                if t != y:
                    break
                keep += 1
            chosen = answers[:keep]
            bank = (bank + keep - 1) % 16
        out.extend(chosen)
        if len(out) + 1 < count:
            hint = e.forward(pos, chosen, bank, True)[0]
        pos += len(chosen)
    now = time.perf_counter()
    return out, {
        "checks": checks,
        "nodes": nodes,
        "forks": branches,
        "extra_ids": extra,
        "wall_ms": (now - before) * 1000,
        "decode_tps": (count - 1) / (now - first),
    }


def run(image, leaf):
    with Four(*paths(image), context=16384, quad=True) as e:
        e.early_text = e.draft_tail = True
        e.min_gap = 1
        e.draft_recall = leaf
        e.draft_vocab = 8192 if leaf else 65536
        cases = {k: e.bpe.encode(v)[:128] for k, v in fixtures().items()}
        expected = {
            k: e.generate(ids, 96, set(), "serial", tile=128)["ids"]
            for k, ids in cases.items()
        }
        attach(e)
        e.ops.tree_draft.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p]
        e.ops.tree_leaf.argtypes = e.ops.tree_draft.argtypes
        e.ops.tree_recall.argtypes = [C.c_void_p, C.c_int, C.c_int]
        for label, ids in cases.items():
            for turn in range(3):
                for fork in (turn % 2, 1 - turn % 2):
                    output, r = generate(e, ids, 96, fork, leaf)
                    require(output == expected[label], f"greedy drift {label} {fork}")
                    print(
                        json.dumps(
                            {
                                "fixture": label,
                                "turn": turn,
                                "tree": bool(fork),
                                "leaf": leaf,
                                "sha256": hashlib.sha256(
                                    json.dumps(output).encode()
                                ).hexdigest(),
                                **r,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--leaf", action="store_true")
    a = p.parse_args()
    run(a.image, a.leaf)
