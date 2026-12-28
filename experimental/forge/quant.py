"""Offline Wave32 storage/error probe, not inference. No GPU or model writes.

From repo root: python3 -B -m experimental.forge.quant MODEL.gguf
Tests only: python3 -B -m unittest experimental.forge.quant

One wave covers 1024 consecutive columns. Lane L owns Q8 block L,
so the block scale is private and 32 lane partial dots would reduce to
one tile dot. Each little-endian uint32 plane occupies 128 contiguous
bytes: four planes of eight low nibbles per lane, then (SH6 only) two
planes of sixteen high pairs. The last 64 bytes are 32 binary16 scales.
Tile stride is a multiple of 64. This models layout, not GPU performance.
"""

import argparse
import json
import math
import operator
import random
import struct
import unittest

from hybrid.inspect_model import directory

TILE = 32 * 32
Q8 = struct.Struct("<e32b")
SCALE = struct.Struct("<e")
WORD = struct.Struct("<I")


def decode_q8(raw):
    return [d * q for d, *codes in Q8.iter_unpack(raw) for q in codes]


def pack(values, bits):
    if bits not in (4, 6) or len(values) != TILE:
        raise ValueError("expected one SH4 or SH6 tile")
    limit = (1 << (bits - 1)) - 1
    data = bytearray(bits * 128 + 64)
    for lane in range(32):
        block = values[lane * 32 : lane * 32 + 32]
        offset = bits * 128 + lane * 2
        SCALE.pack_into(data, offset, max(map(abs, block)) / limit)
        # Quantize against the actual stored scale, ties to even.
        d = SCALE.unpack_from(data, offset)[0]
        if not d:
            continue
        words = [0] * bits
        for i, x in enumerate(block):
            q = min(limit, max(-limit, round(x / d)))
            words[i // 8] |= (q & 15) << (4 * (i % 8))
            if bits == 6:
                words[4 + i // 16] |= ((q >> 4) & 3) << (2 * (i % 16))
        for plane, word in enumerate(words):
            WORD.pack_into(data, plane * 128 + lane * 4, word)
    return data


def unpack(data, bits):
    if bits not in (4, 6) or len(data) != bits * 128 + 64:
        raise ValueError("invalid tile")
    sign = 1 << (bits - 1)
    result = []
    for lane in range(32):
        d = SCALE.unpack_from(data, bits * 128 + lane * 2)[0]
        for i in range(32):
            low = data[(i // 8) * 128 + lane * 4 + (i % 8) // 2]
            q = (low >> (4 * (i % 2))) & 15
            if bits == 6:
                high = data[512 + (i // 16) * 128 + lane * 4 + (i % 16) // 4]
                q |= ((high >> (2 * (i % 4))) & 3) << 4
            result.append(d * ((q ^ sign) - sign))
    return result


class LayoutTests(unittest.TestCase):
    def test_q8(self):
        self.assertEqual(decode_q8(b"\x00\x38" + b"\x80\x7f" * 16), [-64, 63.5] * 16)

    def test_codes(self):
        for bits, limit in ((4, 7), (6, 31)):
            # All signed codes, distinct power-of-two scales, both half waves.
            values = []
            for lane in range(32):
                codes = [limit] + [
                    ((lane * 31 + i) % (2 * limit + 1)) - limit for i in range(31)
                ]
                values.extend(q * 2 ** (lane % 8 - 7) for q in codes)
            data = pack(values, bits)
            self.assertEqual(len(data), {4: 576, 6: 832}[bits])
            self.assertEqual(unpack(data, bits), values)
            self.assertEqual(data[0], 0x97 if bits == 4 else 0x1F)
            if bits == 6:
                self.assertEqual(data[512] & 15, 9)
            self.assertEqual(pack([0] * TILE, bits), bytes(len(data)))
            with self.assertRaises(ValueError):
                unpack(data[:-1], bits)


def dot(a, b):
    return sum(map(operator.mul, a, b))


class Error:
    def __init__(self):
        self.n = self.power = self.sse = self.peak = 0

    def add(self, ref, candidate):
        delta = [x - y for x, y in zip(ref, candidate, strict=True)]
        self.n += len(delta)
        self.power += dot(ref, ref)
        self.sse += dot(delta, delta)
        self.peak = max(self.peak, max(map(abs, delta)))

    def report(self):
        return {
            "count": self.n,
            "rmse": math.sqrt(self.sse / self.n),
            "max_abs": self.peak,
            "relative_l2": math.sqrt(self.sse / self.power) if self.power else None,
        }


def experiment(f, rows, probes, seed):
    bindings = {}
    meta, shapes, _ = directory(f, bindings)
    name = "output.weight"
    kind, offset = bindings[name]
    width, height = shapes[name]
    if kind != 8 or width % TILE or not 1 <= rows <= height or probes < 1:
        raise ValueError("need Q8_0, whole tiles, valid row and probe counts")
    align = meta.get("general.alignment", 32)
    start = (f.tell() + align - 1) // align * align + offset
    stride = width // 32 * Q8.size
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(height), rows))
    # Shared Rademacher input vectors. No hidden states or token ranking.
    vectors = [
        [1.0 if rng.getrandbits(1) else -1.0 for _ in range(width)]
        for _ in range(probes)
    ]

    def project(x):
        return [dot(x, v) for v in vectors]

    errors = {bits: (Error(), Error()) for bits in (4, 6)}
    for row in indices:
        f.seek(start + row * stride)
        raw = f.read(stride)
        if len(raw) != stride:
            raise ValueError("short Q8 row")
        ref = decode_q8(raw)
        if not all(map(math.isfinite, ref)):
            raise ValueError("nonfinite Q8 row")
        target = project(ref)
        for bits, (weight, projection) in errors.items():
            candidate = []
            for i in range(0, width, TILE):
                candidate.extend(unpack(pack(ref[i : i + TILE], bits), bits))
            weight.add(ref, candidate)
            projection.add(target, project(candidate))

    report = {
        "mode": "offline, not inference",
        "tensor": name,
        "width": width,
        "height": height,
        "seed": seed,
        "sampled_rows": rows,
        "rademacher_probes": probes,
        "reference": "decoded Q8_0",
        "reference_bytes": stride * height,
    }
    for bits, (weight, projection) in errors.items():
        tile_bytes = len(pack([0] * TILE, bits))
        report[f"SH{bits}"] = {
            "bits_per_weight": tile_bytes * 8 / TILE,
            "projected_tensor_bytes": tile_bytes * (width // TILE) * height,
            "weight": weight.report(),
            "projection": projection.report(),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=32)
    args = parser.parse_args()
    with open(args.model, "rb") as model:
        print(
            json.dumps(experiment(model, args.rows, args.probes, args.seed), indent=2)
        )
