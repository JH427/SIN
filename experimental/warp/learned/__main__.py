"""Bounded training-freeze-test experiment. No checkpoint or feature export."""

import argparse
import ctypes as C
import json
import time
from array import array
from collections import Counter, defaultdict

from hybrid.inspect_model import require

from ..ghost import DEPTH, WIDTH, accepted
from .prompts import TEST, TRAIN

P, I = C.c_void_p, C.c_int
COUNT = 48
ROOTS = COUNT - DEPTH
OTHER = 255


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def prompts(split):
    return [
        (group, i, text)
        for group, items in split.items()
        for i, text in enumerate(items)
    ]


def matches(draft, truth):
    for i, (a, b) in enumerate(zip(draft, truth)):
        if a != b:
            return i
    return len(draft)


def shortlist(labels):
    counts = Counter(t for _, *future in labels for t in future)
    return sorted(counts, key=lambda t: (-counts[t], t))[:OTHER]


def modes(labels):
    table = defaultdict(lambda: [Counter() for _ in range(DEPTH)])
    for row in labels:
        for i, t in enumerate(row[1:]):
            table[None][i][t] += 1
            table[row[0]][i][t] += 1
    return {
        k: [c.most_common(1)[0][0] for c in counters] for k, counters in table.items()
    }


class Head:
    def __init__(self, x, labels):
        self.vocab = shortlist(labels)
        require(
            len(self.vocab) == OTHER
            and len(x) == WIDTH * len(labels)
            and x.itemsize == 4,
            "training dimensions",
        )
        self.mapping = {t: i for i, t in enumerate(self.vocab)}
        g = self.lib = C.CDLL("build/hybrid/learned.so")
        g.learned_bytes.restype = C.c_size_t
        g.learned_fit.argtypes = [P, P, P, I, P]
        g.learned_predict.argtypes = [P, P, I, P]
        size = g.learned_bytes()
        require(0 < size < 2**21, "model size")
        self.state = (C.c_float * (size // 4))()
        mapped = [self.mapping.get(t, OTHER) for row in labels for t in row]
        require(len(mapped) == 5 * len(labels), "label width")
        y = (I * len(mapped))(*mapped)
        loss = (C.c_double * 12)()
        data = (C.c_float * len(x)).from_buffer(x)
        start = time.perf_counter()
        require(
            not g.learned_fit(self.state, data, y, len(labels), loss), "training failed"
        )
        emit(
            phase="fit",
            rows=len(labels),
            classes=OTHER + 1,
            bytes=size,
            feature_bytes=C.sizeof(data),
            loss=list(loss),
            seconds=time.perf_counter() - start,
        )

    def __call__(self, row, live):
        out = (I * 4)()
        require(
            not self.lib.learned_predict(
                self.state, row, self.mapping.get(live, OTHER), out
            ),
            "prediction failed",
        )
        return [self.vocab[i] for i in out]


def feature(e, n):
    buf = (C.c_float * (WIDTH * n))()
    require(not e.ops.ghost_read(e.mem, n, buf), "read target features")
    return buf


def last(buf, n):
    return C.byref(buf, (n - 1) * WIDTH * 4)


def collect(e, ids, head=None, lookup=None):
    require(0 < len(ids) <= 128 and not e.ops.pipeline_reset(e.mem), "prompt or reset")
    output = []
    data = array("f")
    pred = []
    pos = bank = 0
    for i in range(COUNT):
        chunk = ids if not i else output[-1:]
        live = e.forward(pos, chunk, bank, score=3)[-1]
        output.append(live)
        if i < ROOTS:
            buf = feature(e, len(chunk))
            if head is None:
                data.frombytes(C.string_at(last(buf, len(chunk)), WIDTH * 4))
            else:
                learned = head(last(buf, len(chunk)), live)
                draft = e.forward(pos, chunk[1:] + [live], bank, True)
                for j in range(1, 4):
                    draft.extend(
                        e.forward(pos + len(chunk) - 1 + j, [draft[-1]], bank, 2)
                    )
                pred.append(
                    {
                        "learned": learned,
                        "token": lookup.get(live, lookup[None]),
                        "nextn": draft,
                    }
                )
        pos += len(chunk)
        bank = (bank + len(chunk) - 1) % 6
    if head is None:
        return data, [output[i : i + 5] for i in range(ROOTS)]
    scores = {}
    for arm in ("token", "learned", "nextn"):
        truths = [output[i + 1 : i + 5] for i in range(ROOTS)]
        lengths = [accepted(p[arm], t) for p, t in zip(pred, truths, strict=True)]
        scores[arm] = {
            "prefix": sum(lengths),
            "complete": lengths.count(DEPTH),
            "offset_hits": [
                sum(p[arm][i] == t[i] for p, t in zip(pred, truths)) for i in range(4)
            ],
        }
    scores["ceiling"] = sum(
        next((j for j, t in enumerate(truth) if t not in head.mapping), 4)
        for truth in truths
    )
    return output, scores


def verified(e, ids, head):
    start = time.perf_counter()
    require(not e.ops.pipeline_reset(e.mem), "reset")
    out = e.forward(0, ids, 0, score=3)[-1:]
    first = time.perf_counter()
    pos = row = len(ids)
    bank = (pos - 1) % 6
    checks = paid = hits = 0
    while len(out) < COUNT:
        limit = min(4, COUNT - len(out) - 1)
        # row is one-based and points to the last committed input, not the
        # end of the previous speculative tile. ffn scratch is not a snapshot.
        if limit:
            buf = feature(e, row)
            draft = head(last(buf, row), out[-1])[:limit]
        else:
            draft = []
        answer = e.forward(pos, [out[-1], *draft], bank)
        row = 1 + matches(draft, answer)
        out.extend(answer[:row])
        bank = (bank + row - 1) % 6
        pos += row
        checks += 1
        paid += limit
        hits += row - 1
    end = time.perf_counter()
    require(
        len(out) == COUNT
        and pos == len(ids) + COUNT - 1
        and checks + hits == COUNT - 1,
        "cursor drift",
    )
    return {
        "ids": out,
        "wall_ms": 1000 * (end - start),
        "prefill_ms": 1000 * (first - start),
        "hits": hits,
        "trials": paid,
    }


def run(image):
    from forge.runtime import paths
    from hybrid.four import Four

    start = time.monotonic()

    def guard():
        require(time.monotonic() - start < 600, "pilot budget exceeded")

    with Four(*paths(image), context=16384, quad=True) as e:
        g = C.CDLL("build/hybrid/four-ghost.so")
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        require(
            g.four_bytes() == e.ops.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_jet() == 1,
            "wrong verifier ABI",
        )
        g.ghost_read.argtypes = [P, I, P]
        g.four_step.argtypes = e.ops.four_step.argtypes
        g.pipeline_reset.argtypes = [P]
        e.ops = g
        e.draft_tail = e.early_text = True
        require(
            len({t for _, _, t in prompts(TRAIN) + prompts(TEST)}) == 48,
            "duplicate prompt",
        )
        x = array("f")
        labels = []
        for group, i, text in prompts(TRAIN):
            guard()
            a, b = collect(e, e.bpe.encode(text))
            x.extend(a)
            labels.extend(b)
            if i == 8:
                emit(phase="collected", group=group, roots=len(labels))
        require(len(labels) == 1584, "train split")
        lookup = modes(labels)
        head = Head(x, labels)
        del x, labels, a, b
        for group, i, text in prompts(TEST):
            guard()
            ids = e.bpe.encode(text)
            e.draft_recall = False
            e.draft_vocab = 248320
            e.min_gap = 0
            reference, scores = collect(e, ids, head, lookup)
            emit(phase="quality", group=group, index=i, **scores)
            e.draft_recall = True
            e.draft_vocab = 8192
            e.min_gap = 1
            for turn in range(3):
                for arm in ("serial", "nextn", "learned")[:: 1 - 2 * ((turn + i) % 2)]:
                    if arm == "learned":
                        r = verified(e, ids, head)
                    else:
                        r = e.generate(
                            ids,
                            COUNT,
                            set(),
                            "serial" if arm == "serial" else "mtp",
                            tile=128,
                            width=4,
                        )
                    require(r["ids"] == reference, "greedy output drift")
                    emit(
                        phase="verified",
                        group=group,
                        index=i,
                        turn=turn,
                        arm=arm,
                        wall_ms=r["wall_ms"],
                        first_ms=r["prefill_ms"],
                        hits=r["hits"],
                        paid=r["trials"],
                    )
        emit(phase="complete", seconds=time.monotonic() - start)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image")
    run(cli.parse_args().image)
