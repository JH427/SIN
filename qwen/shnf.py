"""Strix Halo Native Format (SHNF v1): one Coder layer's lossless Q4_K expert SwiGLU weights.

4 KiB header: SHNF magic, u32 little-endian JSON length, UTF-8 JSON,
zero padding. Payload is [expert,row,gate_or_up,block,144 bytes].
The expert directory gives byte offsets relative to the payload.
CPU-only unless --gpu is supplied. Run from project root.
"""

import argparse
import ctypes as C
import hashlib
import json
import math
import mmap
import statistics
import struct
import time
from pathlib import Path

from .gguf import GGUF, require

D, R, E, K = 2048, 768, 128, 8
ROW = D // 256 * 144
SIZE = E * R * ROW
HEADER = 4096
ROOT = Path(__file__).resolve().parents[1] / "build/format"
PLAN = {
    "kernel": "gfx1151.q4k.paired.swiglu",
    "row_pair_bytes": 2 * ROW,
    "grid": [R // 4, K],
    "threads": 128,
    "experts": E,
    "used": K,
    "expert_offsets": [i * 2 * R * ROW for i in range(E)],
}


def layer_header(pair, layer):
    require(len(pair) == 2 and all(len(x) == SIZE for x in pair), "SHNF pair size")
    meta = {
        "version": 1,
        "layer": layer,
        "shape": [E, R, D],
        "quant": "Q4_K",
        "plan": PLAN,
        "sha256": {
            name: hashlib.sha256(data).hexdigest()
            for name, data in zip(("gate", "up"), pair)
        },
    }
    info = json.dumps(meta, separators=(",", ":")).encode()
    require(len(info) + 8 <= HEADER, "header overflow")
    return (struct.pack("<4sI", b"SHNF", len(info)) + info).ljust(HEADER, b"\0")


def write_layer(out, header, pair):
    gate, up = pair
    out.write(header)
    for i in range(0, SIZE, ROW):
        out.write(gate[i : i + ROW])
        out.write(up[i : i + ROW])


def compile_layer(path, pair, layer):
    header = layer_header(pair, layer)
    with path.open("wb") as out:
        write_layer(out, header, pair)


def verify(data, pair, layer):
    require(len(data) == HEADER + 2 * SIZE, "SHNF length")
    magic, n = struct.unpack_from("<4sI", data)
    require(magic in (b"SHNF", b"WFN1") and 0 < n <= HEADER - 8, "SHNF header")
    m = json.loads(data[8 : 8 + n])
    require(
        (magic == b"SHNF" and m.get("version") == 1)
        or (magic == b"WFN1" and "version" not in m),
        "unsupported SHNF version",
    )
    require(
        m["plan"] == PLAN
        and m["layer"] == layer
        and m["shape"] == [E, R, D]
        and m["quant"] == "Q4_K",
        "incompatible plan",
    )
    # Invert the directory and row pairing without writing two more tensors.
    for side, name in enumerate(("gate", "up")):
        digest = hashlib.sha256()
        for expert, off in enumerate(m["plan"]["expert_offsets"]):
            begin = HEADER + off + side * ROW
            for r in range(R):
                i = begin + 2 * r * ROW
                j = (expert * R + r) * ROW
                row = data[i : i + ROW]
                require(row == pair[side][j : j + ROW], f"{name} mismatch {expert}:{r}")
                digest.update(row)
        require(digest.hexdigest() == m["sha256"][name], "incorrect source hash")
    return m


def benchmark(gate, up, data, plan):
    bench = C.CDLL(str(ROOT / "shnf.so")).bench
    bench.argtypes = [C.c_void_p] * 8 + [C.c_int]
    bench.restype = C.c_int
    offsets = (C.c_uint * E)(*plan["expert_offsets"])
    ids = (C.c_int * E)(*((37 * i + 11) % E for i in range(E)))
    count = E // K * D
    x = (C.c_float * count)(*(((37 * i) % 251 - 125) / 128 for i in range(count)))
    out = (C.c_float * (2 * E * R))()
    rounds = 20
    times = (C.c_float * (rounds * 2))()
    payload = C.addressof(C.c_char.from_buffer(data, HEADER))
    rc = bench(gate.p, up.p, payload, offsets, ids, x, out, times, rounds)
    require(rc == 0, f"HIP bench failed ({rc})")
    a, b = out[: E * R], out[E * R :]
    require(all(map(math.isfinite, out)), "nonfinite output")
    err = [abs(u - v) for u, v in zip(a, b)]
    rel = math.sqrt(sum(e * e for e in err) / sum(u * u for u in a))
    require(rel < 1e-5 and max(err) < 1e-4, f"accuracy {rel}, {max(err)}")
    p, w = times[::2], times[1::2]
    require(min(times) > 0, "invalid timing")
    return {
        "method": "HIP events, alternating order, 2 warmup sweeps per kernel",
        "input": "synthetic x[i]=((37*i)%251-125)/128; ids[i]=(37*i+11)%128",
        "launches_per_sweep": E // K,
        "outputs": len(a),
        "max_abs": max(err),
        "relative_l2": rel,
        "phase3_packed32_us": p,
        "shnf_us": w,
        "phase3_median_us": statistics.median(p),
        "shnf_median_us": statistics.median(w),
        "speedup": statistics.median(p) / statistics.median(w),
    }


def main():
    ap = argparse.ArgumentParser(prog="sin shnf", description=__doc__)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument(
        "--gpu", action="store_true", help="benchmark existing SHNF after verification"
    )
    ap.add_argument(
        "--verify",
        type=Path,
        help="check an existing .shnf or legacy .wfn file without rewriting it",
    )
    args = ap.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = args.verify or ROOT / f"shnf-{args.layer}.shnf"
    with args.gguf.open("rb") as f:
        model = GGUF(f, 4096)
    require(
        0 <= args.layer < model.cfg.layers and model.cfg.used == K,
        "invalid layer/model",
    )
    idx = 3 + 12 * args.layer + 8
    gate, up = model.tensors[idx : idx + 2]
    require(gate.key() == up.key() == f"12:{R}x{D}x{E}", "expected Coder Q4_K pair")
    pair = [
        memoryview(model.data)[t.p - model.address : t.p - model.address + SIZE]
        for t in (gate, up)
    ]
    report = {
        "source": args.gguf.name,
        "format": "SHNF v1",
        "layer": args.layer,
        "verified_payload_bytes": 2 * SIZE,
        "header_bytes": HEADER,
        "shape": gate.key(),
    }
    if not args.gpu and not args.verify:
        start = time.perf_counter()
        compile_layer(path, pair, args.layer)
        report["compile_s"] = time.perf_counter() - start
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data,
    ):
        start = time.perf_counter()
        m = verify(data, pair, args.layer)
        if data[:4] == b"WFN1":
            report["format"] = "WFN1 (legacy)"
        report.update(
            roundtrip_s=time.perf_counter() - start,
            sha256=m["sha256"],
            shnf_sha256=hashlib.sha256(data).hexdigest(),
            plan=m["plan"],
        )
        if args.gpu:
            report["benchmark"] = benchmark(gate, up, data, m["plan"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
