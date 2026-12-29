"""Forced Qwen4 head-only screen on real activations. No generated outputs."""

import argparse
import ctypes as C
import json
import struct
from itertools import permutations
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .sieve import bind, emit

P, I = C.c_void_p, C.c_int
V = 248320


def reference(e, workspace, g, logits):
    def read(addr, n):
        data = C.create_string_buffer(n)
        require(e.gpu.hipMemcpy(C.addressof(data), addr, n, 2) == 0, "read")
        return data.raw

    x = (C.c_float * 2048)()
    g.sieve_input.argtypes = [P, P]
    require(g.sieve_input(e.mem, x) == 0, "hidden")
    error = power = 0
    rows = [0, 1, 15, 16, 255, 256, 4095, 8192, 65535, 131071, V - 1]
    for row in rows:
        raw = read(e.plan[1].ptr + row * 2176, 2176)
        packed = read(workspace + row * 1152, 1152)
        s = 0
        for j, (scale, *codes) in enumerate(struct.iter_unpack("<e32b", raw)):
            a = x[j * 32 : j * 32 + 32]
            d = C.c_float(max(map(abs, a)) / 127).value
            lane = j % 32
            tile = j // 32 * 576
            step = struct.unpack_from("<e", packed, tile + 512 + 2 * lane)[0]
            target = struct.unpack(
                "<e", struct.pack("<e", abs(scale) * max(map(abs, codes)) / 7)
            )[0]
            require(step == target, "scale")
            for i, q in enumerate(codes):
                v = scale * q
                z = ((packed[tile + lane * 16 + i // 2] >> (4 * (i % 2))) & 15) - 8
                require(
                    z
                    == (
                        max(-7, min(7, round(C.c_float(v / step).value))) if step else 0
                    ),
                    "weight",
                )
                error += (z * step - v) ** 2
                power += v * v
                s += z * step * d * (round(C.c_float(a[i] / d).value) if d else 0)
        require(abs(s - logits[row]) < 1e-4, f"CPU vs HIP dot {row}: {s} {logits[row]}")
    emit(cpu_rows=len(rows), weight_l2=(error / power) ** 0.5)


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        _, g, workspace = bind(e)
        g.sieve_probe.argtypes = [P, P, P, I, I, I, P, P]
        g.pipeline_logits.argtypes = [P, I, P]

        def probe(n, k, reps=1):
            a = (I * n)()
            ms = C.c_float()
            require(
                g.sieve_probe(workspace, e.mem, e.plan, n, k, reps, a, C.byref(ms))
                == 0,
                "probe",
            )
            return list(a), ms.value / reps

        def logits(n):
            a = (C.c_float * (n * V))()
            require(g.pipeline_logits(e.mem, n, a) == 0, "logits")
            return a

        metrics = C.CDLL("build/format/distribution.so")
        metrics.compare_rows.argtypes = [P, P, I, P]
        for group in ("code", "multilingual"):
            for i, line in enumerate(
                Path(f"experimental/heldout/{group}.jsonl").read_text().splitlines()
            ):
                case = json.loads(line)
                ids = e.bpe.encode(case["prompt"])[-128:]
                n = 6
                pos = len(ids) - n
                require(pos > 0 and g.pipeline_reset(e.mem) == 0, "reset")
                e.forward(0, ids[:pos], 0, score=False)
                ref = e.forward(pos, ids[pos:], (pos - 1) % 6)
                q = logits(n)
                require(probe(n, 0)[0] == ref, "stock head mismatch")
                hits = {}
                for k in (8, 32, 4):
                    winners, _ = probe(n, k)
                    hits[k] = sum(a == b for a, b in zip(winners, ref, strict=True))
                low = logits(n)
                out = (C.c_double * (4 * n))()
                require(metrics.compare_rows(q, low, n, out) == 0, "metrics")
                emit(
                    case=case["id"],
                    hits=hits,
                    n=n,
                    screen_hits=int(sum(out[::4])),
                    screen_l2=sum(out[1::4]) / n,
                    screen_kl=sum(out[3::4]) / n,
                )
                if group == "code" and i == 0:
                    reference(e, workspace, g, low)
                    for width in range(1, 7):
                        for k in (0, 4, 8, 32):
                            probe(width, k)
                        for turn, order in enumerate(permutations((0, 8, 4))):
                            emit(
                                width=width,
                                turn=turn,
                                ms={k: probe(width, k, 5)[1] for k in order},
                            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
