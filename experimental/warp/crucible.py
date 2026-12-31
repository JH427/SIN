"""CRUCIBLE resident pair layouts and VECTOR expert ablation. No serving."""

import argparse
import ctypes as C
import hashlib
import json
import time
from functools import partial
from statistics import mean

from hybrid.inspect_model import require

P, I, SIZE = C.c_void_p, C.c_int, C.c_size_t
ARMS = ("jet", "pair", "vector", "both")
VOCAB = 248320


def order(turn):
    if turn == 0:
        return ARMS
    return tuple(ARMS[(turn - 1 + i) % 4] for i in (0, 1, 3, 2))


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def bind(e):
    stock = e.ops

    def load(name):
        g = C.CDLL(f"build/hybrid/four-{name}.so")
        g.pipeline_reset.argtypes = [P]
        g.pipeline_logits.argtypes = [P, I, P]
        g.four_bytes.restype = g.four_model_bytes.restype = SIZE
        require(
            g.four_bytes() == stock.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_jet() == 1
            and g.pipeline_context() == 16384
            and g.pipeline_prompt_rows() == 128,
            "unexpected verifier ABI",
        )
        if name == "jet":
            g.four_step.argtypes = stock.four_step.argtypes
        else:
            g.crucible_step.argtypes = [P, I, *stock.four_step.argtypes]
        return g

    jet, lab, vector = map(load, ("jet", "crucible", "vector"))
    lab.crucible_bytes.argtypes = [I]
    lab.crucible_bytes.restype = SIZE
    lab.crucible_pack.argtypes = [P, P, SIZE, I]
    lab.crucible_reference.argtypes = [P, P]
    lab.crucible_check.argtypes = [P, P, P]
    lab.crucible_probe.argtypes = [P, P, P, I, I, I]
    lab.crucible_twin.argtypes = [P, P, I, I]
    w = e.plan[1]
    require(
        (w.kind, w.rows, w.cols, w.stride) == (8, VOCAB, 2048, 2176),
        "expected stock Q8_0 head",
    )
    panels = {0: None}
    errors = I()
    bad = e.alloc(4)
    require(not e.gpu.hipMemcpy(bad, C.byref(errors), 4, 1), "clear")
    for bits in (8, 6):
        size = lab.crucible_bytes(bits)
        require(size == VOCAB * (128 + 256 * bits), "pair layout size")
        panels[bits] = e.alloc(size)
        require(not e.gpu.hipDeviceSynchronize(), "sync")
        start = time.perf_counter()
        require(
            not lab.crucible_pack(C.byref(w), panels[bits], size, bits)
            and not e.gpu.hipDeviceSynchronize(),
            "conversion failed",
        )
        emit(bits=bits, bytes=size, pack_ms=1000 * (time.perf_counter() - start))
    require(
        not lab.crucible_check(w.ptr, panels[8], bad)
        and not e.gpu.hipMemcpy(C.byref(errors), bad, 4, 2)
        and not errors.value,
        "inverse byte mismatch",
    )
    rounded = type(e.plan).from_buffer_copy(e.plan)
    rounded[1].ptr = e.alloc(VOCAB * 2176)
    require(
        not lab.crucible_reference(w.ptr, rounded[1].ptr)
        and not e.gpu.hipDeviceSynchronize(),
        "rounded control",
    )

    def select(arm):
        require(arm in ARMS or arm == "coarse", "unknown arm")
        if arm == "jet":
            e.ops = jet
            return
        g = vector if arm in ("vector", "both") else lab
        bits = 6 if arm == "coarse" else 0 if arm == "vector" else 8
        g.four_step = partial(g.crucible_step, panels[bits], bits)
        e.ops = g

    return select, lab, panels, rounded


def verify(e, ids, select, g, panels, rounded):
    compare = C.CDLL("build/format/distribution.so").compare_rows
    compare.argtypes = [P, P, I, P]
    buf = C.create_string_buffer(6 * VOCAB * 4)

    def logits(n):
        require(not e.ops.pipeline_logits(e.mem, n, buf), "logit readback")
        return buf.raw[: n * VOCAB * 4]

    expected = []
    for arm in (*ARMS, "coarse"):
        select(arm)
        require(not e.ops.pipeline_reset(e.mem), "reset")
        pos = bank = 0
        stats = []
        for step in range(60):
            n = 1 + step % 6
            e.forward(pos, ids[pos : pos + n], bank)
            actual = logits(n)
            if arm == "jet":
                expected.append(actual)
            elif arm == "coarse":
                # Replay the normalized hidden rows through conventional Q8 code
                # with rounded weights. This is a packing check, NOT exactness.
                require(
                    not g.crucible_probe(e.mem, rounded, None, 0, n, 1)
                    and logits(n) == actual,
                    "Q6 reconstruction mismatch",
                )
                rows = (C.c_double * (4 * n))()
                require(
                    not compare(expected[step], actual, n, rows), "distribution check"
                )
                stats.extend(zip(*[rows[j::4] for j in range(4)]))
            else:
                require(expected[step] == actual, f"{arm} logit mismatch at {pos}")
            pos += n
            bank = (bank + n - 1) % 6
        if stats:
            emit(
                arm=arm,
                positions=pos,
                winners=int(sum(r[0] for r in stats)),
                mean_l2=mean(r[1] for r in stats),
                max_abs=max(r[2] for r in stats),
                mean_kl=mean(r[3] for r in stats),
            )
        else:
            emit(arm=arm, positions=pos, exact=True)
    select("jet")
    require(not e.ops.pipeline_reset(e.mem), "reset")
    pos = bank = 0
    for n in range(1, 7):
        e.forward(pos, ids[pos : pos + n], bank)
        variants = ["jet", "pair", "coarse"]
        if n in (1, 6):
            original = logits(n)
            require(
                not g.crucible_twin(e.mem, e.plan, n, 1) and logits(n) == original,
                "twin control drift",
            )
            variants.append("twin")
        for turn in range(1 + 2 * len(variants)):
            for j in range(len(variants)):
                arm = variants[(turn + j) % len(variants)]
                if arm == "twin":
                    probe = partial(g.crucible_twin, e.mem, e.plan, n, 16)
                else:
                    bits = {"jet": 0, "pair": 8, "coarse": 6}[arm]
                    probe = partial(
                        g.crucible_probe, e.mem, e.plan, panels[bits], bits, n, 16
                    )
                require(not e.gpu.hipDeviceSynchronize(), "sync")
                start = time.perf_counter()
                require(not probe() and not e.gpu.hipDeviceSynchronize(), "probe")
                emit(
                    n=n,
                    arm=arm,
                    turn=turn,
                    projection_ms=1000 * (time.perf_counter() - start) / 16,
                )
        pos += n
        bank = (bank + n - 1) % 6


def run(image):
    from experimental.forge.elastic import fixtures
    from forge.runtime import paths
    from hybrid.four import Four

    with Four(*paths(image), context=16384, quad=True) as e:
        e.early_text = e.draft_tail = True
        select, g, panels, rounded = bind(e)
        tasks = fixtures()
        verify(e, e.bpe.encode(tasks["orders"])[:210], select, g, panels, rounded)
        e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for name, text in tasks.items():
            ids = e.bpe.encode(text)[:128]
            select("jet")
            reference = e.generate(ids, 64, set(), "serial", tile=128)["ids"]
            signature = None
            for turn in range(5):
                for arm in order(turn):
                    select(arm)
                    r = e.generate(ids, 64, set(), "mtp", tile=128, width=4)
                    key = (r["hits"], r["trials"])
                    signature = signature or key
                    require(
                        r["ids"] == reference and key == signature,
                        "exact continuation or acceptance changed",
                    )
                    emit(
                        case=name,
                        arm=arm,
                        turn=turn,
                        wall_ms=r["wall_ms"],
                        decode_tps=r["decode_tps"],
                        first_ms=r["prefill_ms"],
                        hits=r["hits"],
                        trials=r["trials"],
                        sha256=hashlib.sha256(
                            json.dumps(reference).encode()
                        ).hexdigest(),
                    )
            select("coarse")
            candidate = e.generate(ids, 64, set(), "mtp", tile=128, width=4)["ids"]
            diff = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(reference, candidate, strict=True))
                    if a != b
                ),
                None,
            )
            emit(case=name, arm="coarse", first_difference=diff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    run(parser.parse_args().image)
