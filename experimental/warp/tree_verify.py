"""Score real target branches; compare all logits and the state after compaction."""

import argparse
import ctypes as C
import hashlib
import json

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .tree import Plan, attach, commit, score


def logits(e, n):
    size = 248320 * 4
    buf = C.create_string_buffer(n * size)
    require(e.ops.pipeline_logits(e.mem, n, buf) == 0, "logits")
    return [
        hashlib.sha256(buf[i * size : (i + 1) * size]).hexdigest() for i in range(n)
    ]


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        attach(e)
        e.enable_prefix_cache()
        ids = e.bpe.encode(fixtures()["orders"])
        pos = bank = 0
        require(e.ops.pipeline_reset(e.mem) == 0, "reset")
        for length in (11, 254, 1022, 2031):
            while pos < length:
                n = min(length - pos, 128)
                e.forward(pos, ids[pos : pos + n], bank, score=False)
                e.forward(pos, ids[pos + 1 : pos + n + 1], bank, True, False)
                bank = (bank + n - 1) % 16
                pos += n
            e.checkpoint(pos, bank, False)
            # Move the snapshot near the end of the bank ring to stress wrap.
            for split in (1, 2, 3, 4):
                a = ids[pos : pos + 5]
                b = a[:split] + ids[pos + 13 : pos + 18 - split]
                b[split] = (a[split] + 7) % 2048
                branches = [a, b, ids[pos : pos + 1] + ids[pos + 38 : pos + 44]]
                branches[2][1] = (a[1] + 11) % 2048
                plan = Plan(branches)
                start = 14
                e.checkpoint(pos, start, True)
                w = score(e, plan, pos, start)
                digest = logits(e, plan.n)
                for path, leaf in zip(branches, plan.leaves, strict=True):
                    e.checkpoint(pos, start, True)
                    answers = e.forward(pos, path, start)
                    require(answers == [w[j] for j in plan.paths[leaf]], "winner drift")
                    require(
                        logits(e, len(path)) == [digest[j] for j in plan.paths[leaf]],
                        f"logits drift at {pos}, {split}, {leaf}",
                    )
                for leaf in (0, plan.leaves[1] - 1, plan.leaves[1], plan.leaves[2]):
                    path = [plan.tokens[i] for i in plan.paths[leaf]]
                    n = len(path)
                    follow = ids[pos + 50 : pos + 60]
                    e.checkpoint(pos, start, True)
                    e.forward(pos, path, start)
                    end = (start + n - 1) % 16
                    e.forward(pos, path[1:] + follow[:1], end, True)
                    draft = logits(e, 1)
                    e.forward(pos + n, follow, end)
                    future = logits(e, len(follow))
                    e.checkpoint(pos, start, True)
                    score(e, plan, pos, start)
                    end = commit(e, plan, pos, start, leaf)
                    e.forward(pos, path[1:] + follow[:1], end, True)
                    require(logits(e, 1) == draft, "draft state drift")
                    e.forward(pos + n, follow, end)
                    require(logits(e, len(follow)) == future, "continuation drift")
                print(
                    json.dumps(
                        {
                            "pos": pos,
                            "split": split,
                            "nodes": plan.n,
                            "compactions": 4,
                            "digest": hashlib.sha256(
                                "".join(digest).encode()
                            ).hexdigest(),
                        }
                    ),
                    flush=True,
                )
            e.checkpoint(pos, bank, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    run(parser.parse_args().image)
