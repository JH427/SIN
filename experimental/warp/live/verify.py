"""Untimed correctness controls and isolated GPU pool construction diagnostic."""

import ctypes as C
import random
import time
from statistics import median

from hybrid.inspect_model import require

V, K = 248320, 32768
I = C.c_int


def oracle(scores, history):
    candidates = set(sorted(range(V), key=scores.__getitem__, reverse=True)[:8192])
    candidates.update(history)
    for i in range(K):
        if len(candidates) == K:
            break
        candidates.add(i)
    return sorted(candidates)


def read(g):
    pool = (I * K)()
    require(not g.live_read(g.pool, pool), "pool read")
    return list(pool)


def logits(e, n=1):
    x = (C.c_float * (n * V))()
    fn = e.ops.pipeline_logits
    fn.argtypes = [C.c_void_p, I, C.c_void_p]
    require(not fn(e.mem, n, x), "logit read")
    return x


def verify(e, arms, select):
    g = arms["live"][0]
    rng = random.Random(427)
    x = e.alloc(4 * V)
    h = e.alloc(4 * 16385)

    def upload(ptr, data):
        require(not e.gpu.hipMemcpy(ptr, data, C.sizeof(data), 1), "upload")

    for style in range(4):
        history = [V - 1, 3, 3, 188999] + [
            rng.randrange(V) for _ in range(16381 if style == 3 else 32)
        ]
        choices = [
            [-0.0, 0.0],
            [-1.5] * 5 + [0.125, 0.5, 3.75],
            [-5.0, -3.0, -1.0],
            None,
        ][style]
        scores = (C.c_float * V)(
            *(
                rng.choice(choices) if choices else rng.uniform(-20, 20)
                for _ in range(V)
            )
        )
        upload(x, scores)
        upload(h, (I * len(history))(*history))
        require(
            not g.live_build(g.pool, x, h, len(history))
            and read(g) == oracle(scores, history),
            "synthetic pool",
        )
    ids = e.bpe.encode("def stable_partition(sequence, predicate):\n")
    select(e, arms, "full")
    ref = e.generate(ids, 24, set(), "serial", tile=128)["ids"]
    history = ids + [ref[0]]
    pos = bank = cursor = 0
    drafts = []
    total = 0
    # Replay identical live decisions into the full predictor. Explicitly
    # overwrite an uncommitted suffix and resume from each possible depth.
    for name in ["live", "full"]:
        select(e, arms, name)
        require(not e.ops.pipeline_reset(e.mem), "reset")
        pos = bank = cursor = 0
        history = ids + [ref[0]]
        for i, keep in enumerate([len(ids), 1, 2, 3, 4, 5]):
            tokens = ids if not i else ref[cursor : cursor + keep] + [77] * (5 - keep)
            target = e.forward(pos, tokens, bank, score=3 if not i else 1)
            if i:
                require(
                    target[:keep] == ref[cursor + 1 : cursor + keep + 1],
                    "committed replay",
                )
                history.extend(target[:keep])
                cursor += keep
            else:
                require(target[-1] == ref[0], "prompt replay")
            if name == "live":
                row = logits(e, keep if i else 1)[-V:]
                expected = oracle(row, history)
                if not i:
                    upload(x, (C.c_float * V)(*row))
                    upload(h, (I * len(history))(*history))
                    length = len(history)
            inputs = history[pos + 1 : pos + keep + 1]
            for depth in range(4):
                guess = e.forward(
                    pos if not depth else pos + keep - 1 + depth,
                    inputs,
                    bank,
                    1 if not depth else 2,
                )[0]
                scores = logits(e)
                if name == "live":
                    require(read(g) == expected, "committed row selection")
                    ordered = sorted(range(K), key=scores.__getitem__, reverse=True)
                    require(
                        expected[ordered[0]] == guess
                        and abs(e.gap - (scores[ordered[0]] - scores[ordered[1]]))
                        < 1e-5,
                        "map or gap",
                    )
                    drafts.append((expected, guess, bytes(scores)[: 4 * K]))
                else:
                    pool, guess, values = drafts[4 * i + depth]
                    require(
                        bytes((C.c_float * K)(*(scores[t] for t in pool))) == values,
                        "indexed Q8 mismatch",
                    )
                    total += K
                inputs = [guess]
            bank = (bank + keep - 1) % 6
            pos += keep
    samples = []
    for _ in range(8):
        start = time.perf_counter()
        for _ in range(40):
            require(not g.live_build(g.pool, x, h, length), "pool build")
        require(not e.gpu.hipDeviceSynchronize(), "sync")
        samples.append(1e6 * (time.perf_counter() - start) / 40)
    select(e, arms, "live")
    for size in (1, 2, 5, 9, 24):
        r = e.generate(ids, size, set(), "perturb", width=4, tile=128)
        require(r["ids"] == ref[:size], "budget replay")
    stream = e.stream(ids, 24, set(), "mtp", width=4, tile=128)
    next(stream)
    next(stream)
    stream.close()
    stop = {ref[7]}
    r = e.generate(ids, 24, stop, "mtp", width=4, tile=128)
    require(r["ids"] == ref[: ref.index(ref[7]) + 1], "stop or cancellation")
    return {
        "synthetic": 4,
        "roots": 6,
        "logits": total,
        "workspace": g.live_bytes(),
        "build_us": median(samples[1:]),
    }
