"""Two-path NextN correctness oracle. Serial replay, NOT a parallel speed test."""

import ctypes as C
import json
import sys
from collections import Counter

from hybrid.inspect_model import require


def resolve(paths, budget, stop):
    """Return target emissions, not the branch with the largest draft score.

    Each pair contains proposed IDs and the target winners after consuming
    [root, *proposed]. The last emitted ID is NOT a committed input.
    """
    require(budget > 0 and paths, "empty verification")
    edges = {}
    for draft, answers in paths:
        require(len(answers) == len(draft) + 1, "missing target row")
        for i, token in enumerate(answers):
            parent = tuple(draft[:i])
            require(edges.setdefault(parent, token) == token, "shared parent disagrees")
    out = []
    while len(out) < budget and tuple(out) in edges:
        token = edges[tuple(out)]
        out.append(token)
        if token in stop:
            break
    return out


def exercise(e, ids, count):
    from hybrid.pipeline import BANKS

    expected = e.generate(ids, count, set(), "serial", tile=128)["ids"]
    require(e.ops.pipeline_reset(e.mem) == 0, "reset")
    pos = bank = 0
    # Leave the final prompt ID live. Recompute it for both siblings to
    # restore the predictor hidden state (not part of a prefix snapshot).
    while pos < len(ids) - 1:
        end = min(len(ids) - 1, pos + 128)
        e.forward(pos, ids[pos:end], bank, score=False)
        e.forward(pos, ids[pos + 1 : end + 1], bank, True, False)
        bank = (bank + end - pos - 1) % BANKS
        pos = end
    live = ids[-1]
    out = []
    stats = Counter()
    scores = (C.c_float * 248320)()
    while len(out) + 1 < count:
        e.checkpoint(pos, bank, False)
        branches = []
        root = None
        # The reference and both fork placements must see identical roots.
        # Choose the alternate position from draft margins only, never from
        # the verifier's answers. Each candidate path has four proposals.
        gaps = []
        forks = [None, 0]
        for split in forks:
            e.checkpoint(pos, bank, True)
            winner = e.forward(pos, [live], bank)[0]
            require(root is None or root == winner, "root changed")
            root = winner
            draft = []
            for i in range(4):
                token = e.forward(
                    pos + i, [draft[-1] if i else root], bank, 2 if i else True
                )[0]
                if split is None:
                    gaps.append(e.gap)
                elif i <= split:
                    require(token == branches[0][0][i], "draft replay changed")
                    if i == split:
                        require(
                            e.ops.pipeline_logits(e.mem, 1, scores) == 0, "draft scores"
                        )
                        scores[token] = float("-inf")
                        token = max(range(len(scores)), key=scores.__getitem__)
                draft.append(token)
            if split is None:
                weak = min(range(4), key=gaps.__getitem__)
                if weak:
                    forks.append(weak)
            answers = e.forward(pos + 1, [root, *draft], bank)
            branches.append((draft, answers))
        remaining = count - len(out) - 1
        primary = resolve(branches[:1], remaining, set())
        chosen = resolve(branches[:2], remaining, set())
        alternative = resolve([branches[0], branches[-1]], remaining, set())
        require(
            chosen[: len(primary)] == alternative[: len(primary)] == primary,
            "primary output changed",
        )
        stats["forks"] += 1
        stats["extra_ids"] += len(chosen) - len(primary)
        stats["second_matches"] += int(chosen[0] == branches[1][0][0])
        stats["weak_extra_ids"] += len(alternative) - len(primary)
        stats["weak_unique_proposals"] += 8 - weak
        stats["weak_wins"] += int(len(alternative) > len(primary))
        stats["weak_depth_" + str(weak + 1)] += 1
        # Check the alternate emitted prefix too, but always advance with
        # the first-position policy so subsequent roots stay comparable.
        if alternative != chosen:
            e.checkpoint(pos, bank, True)
            require(
                e.forward(pos, [live, root, *alternative[:-1]], bank)
                == [root, *alternative],
                "alternate drift",
            )
        # Neither sibling owns the final state. Restore and replay only the
        # committed inputs. Refresh predictor KV with the *actual* successors.
        emitted = [root, *chosen]
        inputs = [live, *emitted[:-1]]
        e.checkpoint(pos, bank, True)
        require(e.forward(pos, inputs, bank) == emitted, "commit mismatch")
        e.forward(pos, emitted, bank, True, False)
        out.extend(emitted)
        bank = (bank + len(inputs) - 1) % BANKS
        pos += len(inputs)
        live = out[-1]
    if len(out) < count:
        out.extend(e.forward(pos, [live], bank))
    require(out == expected, "serial mismatch")
    return dict(stats)


def run(image):
    from experimental.forge.elastic import fixtures
    from forge.runtime import paths
    from hybrid.four import Four

    with Four(*paths(image), context=16384, quad=True) as e:
        e.early_text = e.draft_tail = True
        e.min_gap = 1  # request margins; this oracle never truncates on them
        e.draft_vocab = 248320
        e.ops.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
        e.enable_prefix_cache()
        for label, text in fixtures().items():
            ids = e.bpe.encode(text)[: 2049 if label == "orders" else 128]
            e.cached = None
            stats = exercise(e, ids, 64)
            print(
                json.dumps(dict(fixture=label, input=len(ids), count=64, **stats)),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
