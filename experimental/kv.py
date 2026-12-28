"""Round-trip real Qwen3 K/V on CPU and replay the last query. Not a speed test."""

import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path

F = C.c_float
FP = C.POINTER(F)
MODES = ("fp32", "fp16", "int8", "affine4", "hadamard4")
FIELDS = (
    "layer_bytes",
    "k_rel_l2",
    "v_rel_l2",
    "tv_mean",
    "tv_max",
    "out_rel_l2",
    "out_max_abs",
)


def measure(n, kv, h, k, v, q):
    if len(k) != len(v) or len(k) != n * kv * 128 or len(q) != h * 128:
        raise ValueError("invalid capture length")
    oracle = C.CDLL(
        str(Path(__file__).resolve().parents[1] / "build/vicache/kv.so")
    ).kv_oracle
    oracle.argtypes = [C.c_int] * 4 + [FP] * 3 + [C.POINTER(C.c_double)]
    oracle.restype = C.c_int
    for i, name in enumerate(MODES):
        result = (C.c_double * len(FIELDS))()
        rc = oracle(i, n, kv, h, k, v, q, result)
        if rc:
            raise ValueError(f"{name}: invalid geometry, data or replay ({rc})")
        if not i and any(result[1:]):
            raise ValueError("FP32 control failed")
        row = dict(zip(FIELDS, result))
        row["layer_bytes"] = int(result[0])
        yield dict(codec=name, fp32_over_payload=8 * len(k) / result[0], **row)


def self_test():
    # Two groups with two siblings each. Only group 1 has a rounding error;
    # the sibling queries give opposite preferences for the same value.
    k = (F * 512)()
    v = (F * 512)()
    q = (F * 512)()
    k[128] = 1 + 2**-12
    v[128] = 1
    q[256] = 8
    q[384] = -8
    rows = list(measure(2, 2, 4, k, v, q))
    assert [r["layer_bytes"] for r in rows] == [4096, 2048, 1152, 768, 768]

    def p(x):
        return 1 / (1 + math.exp(-8 * x / math.sqrt(128)))

    delta = p(k[128]) - p(1)
    for key, expected in [
        ("tv_max", delta),
        ("tv_mean", delta / 2),
        ("out_max_abs", delta),
        ("out_rel_l2", math.sqrt(2) * delta / math.hypot(p(k[128]), 1 - p(k[128]))),
    ]:
        assert math.isclose(rows[1][key], expected, abs_tol=1e-14)
    # Impulses rotate to constant magnitudes: inverse transform is near exact.
    assert rows[4]["k_rel_l2"] < 1e-6 and rows[4]["v_rel_l2"] < 1e-6
    # Every nibble, including negative ranges, and constant groups.
    for a in (k, v):
        for i in range(len(a)):
            a[i] = i % 16 - 8 if i % 64 < 32 else -3
    rows = list(measure(2, 2, 4, k, v, q))
    assert rows[3]["k_rel_l2"] == rows[3]["v_rel_l2"] == 0
    assert 0 < rows[2]["k_rel_l2"] < 0.01
    assert rows[4]["v_rel_l2"] < 0.2
    k[0] = math.nan
    try:
        list(measure(2, 2, 4, k, v, q))
    except ValueError:
        print("KV CPU self-test passed")
        return
    raise AssertionError("nonfinite capture accepted")


def run(args):
    from qwen.engine import Engine, I, P, lib

    trace = lib.wf_q_trace_q
    trace.argtypes = [P, I]
    trace.restype = I
    read = lib.wf_q_kv
    read.argtypes = [P, I, I, FP, FP, FP]
    read.restype = I
    n = args.positions
    e = Engine(args.model, n)
    try:
        c = e.cfg
        layers = args.layers or sorted({0, c.layers // 2, c.layers - 1})
        if e.mode != "fast" or not all(0 <= l < c.layers for l in layers):
            raise ValueError("requires fast mode and valid zero-based layers")
        ids = []
        for i in range(n):
            ids.extend(
                e.bpe.encode(f"case {i}: return table[{(37 * i + 11) % 997}];\n")
            )
            if len(ids) >= n:
                break
        ids = ids[:n]
        digest = hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest()
        if trace(e.handle, 1):
            raise RuntimeError("query tracing failed")
        list(e.generate(ids, 1))
        for layer in layers:
            k = (F * (n * c.kv * 128))()
            v = type(k)()
            q = (F * (c.h * 128))()
            if read(e.handle, layer, n, k, v, q):
                raise RuntimeError("KV capture failed")
            if not all(map(any, (k, v, q))):
                raise ValueError("empty capture")
            for r in measure(n, c.kv, c.h, k, v, q):
                print(
                    json.dumps(
                        dict(
                            positions=n,
                            layer=layer,
                            layers=c.layers,
                            kv=c.kv,
                            heads=c.h,
                            experts=c.experts,
                            ids_sha256=digest,
                            full_payload_bytes=r["layer_bytes"] * c.layers,
                            **r,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
    finally:
        e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--positions", type=int, default=512)
    parser.add_argument("--layers", type=int, nargs="+")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.model or not 1 <= args.positions <= 16384:
        parser.error("provide MODEL and 1..16384 positions")
    else:
        run(args)
