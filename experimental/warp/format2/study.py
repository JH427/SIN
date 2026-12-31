"""CPU oracle for a pair-local sparse sign-repair format. No file I/O."""

from random import Random
from struct import pack, unpack_from

PAIR = 4352


def pad(x):
    return x + bytes(-len(x) % 64)


def layout(raw):
    scales, strips = bytearray(), []
    for b in range(64):
        a = 34 * b
        for r in (a, a + 2176):
            scales.extend(raw[r : r + 2])
        for j in range(a + 2, a + 34, 8):
            strips.extend((raw[j : j + 8], raw[j + 2176 : j + 2184]))
    return bytes(scales), strips


def candidate(scales, strips, bits):
    # Low signed residues, two 8-code words per lane, transposed by byte.
    mask = (1 << bits) - 1
    base, maps, starts, tail = (bytearray() for _ in range(4))
    words = [
        sum((v & mask) << (bits * j) for j, v in enumerate(s)).to_bytes(bits, "little")
        for s in strips
    ]
    for w in range(0, 512, 64):
        for col in zip(*words[w : w + 64]):
            base.extend(col)
    for k in range(bits, 8):
        for w in range(0, 512, 64):
            starts.extend(pack("<H", len(tail)))
            live = 0
            for i, s in enumerate(strips[w : w + 64]):
                repair = sum(
                    (((v >> k) ^ (v >> (bits - 1))) & 1) << j for j, v in enumerate(s)
                )
                if repair:
                    live |= 1 << i
                    tail.append(repair)
            maps.extend(pack("<Q", live))
    return pad(scales + base + maps + starts + tail)


def encode(raw, widths=(7, 6, 5)):
    """Return tagged offset directory and payload for whole adjacent Q8_0 pairs."""
    if not raw or len(raw) % PAIR or not set(widths) <= {5, 6, 7}:
        raise ValueError("expected complete pairs and widths from 5,6,7")
    directory, payload = bytearray(), bytearray()
    for off in range(0, len(raw), PAIR):
        scales, strips = layout(raw[off : off + PAIR])
        best, bits = scales + b"".join(strips), 8
        for b in widths:
            x = candidate(scales, strips, b)
            if len(x) < len(best):
                best, bits = x, b
        directory.extend(pack("<I", (len(payload) // 64 << 2) | (8 - bits)))
        payload.extend(best)
    return pad(bytes(directory)), bytes(payload)


def decode(directory, payload, pairs):
    """Lane-addressed inverse for trusted encodings; also count wave load lines."""
    out = bytearray(pairs * PAIR)
    modes = [0] * 4
    lines = repairs = 0
    for p in range(pairs):
        (tag,) = unpack_from("<I", directory, 4 * p)
        origin, n = (tag >> 2) * 64, tag & 3
        modes[n] += 1
        b = 8 - n
        base = origin + 256
        maps = base + 512 * b
        tail = maps + 80 * n
        lines += 1 + 8 * (
            1 + (2 * b if n else 8) + 2 * n
        )  # tag; scales, base, maps and starts
        for w in range(8):
            planes = []
            for k in range(n):
                h = 8 * k + w
                (live,) = unpack_from("<Q", payload, maps + 8 * h)
                (start,) = unpack_from("<H", payload, maps + 64 * n + 2 * h)
                planes.append((live, tail + start))
                count = live.bit_count()
                repairs += count
                for row in (0, 1):  # separate byte loads for the two outputs
                    lines += len(
                        {
                            (tail + start + (live & ((1 << i) - 1)).bit_count()) // 64
                            for i in range(row, 64, 2)
                            if live >> i & 1
                        }
                    )
            for i in range(64):
                lane, row = divmod(i, 2)
                block = 8 * w + lane // 4
                dst = p * PAIR + 2176 * row + 34 * block
                src = origin + 4 * block + 2 * row
                if lane % 4 == 0:
                    out[dst : dst + 2] = payload[src : src + 2]
                dst += 2 + 8 * (lane % 4)
                if not n:
                    pos = base + 512 * w + 8 * i
                    out[dst : dst + 8] = payload[pos : pos + 8]
                    continue
                pos = base + 64 * b * w + i
                word = int.from_bytes(payload[pos : pos + 64 * b : 64], "little")
                for j in range(8):
                    v = (word >> (j * b)) & ((1 << b) - 1)
                    out[dst + j] = (v - (v >> (b - 1) << b)) & 255
                for k, (live, start) in enumerate(planes):
                    if live >> i & 1:
                        patch = payload[start + (live & ((1 << i) - 1)).bit_count()]
                        for j in range(8):
                            out[dst + j] ^= ((patch >> j) & 1) << (b + k)
    return bytes(out), modes, repairs, lines


def study(raw, widths=(7, 6, 5)):
    pairs = len(raw) // PAIR
    d, x = encode(raw, widths)
    restored, modes, repairs, lines = decode(d, x, pairs)
    if restored != raw:
        raise AssertionError("Q8_0 round trip failed")
    return {
        "bytes": len(d) + len(x),
        "modes_8765": modes,
        "repair_bytes": repairs,
        "wave_lines": lines,
        "saved_pct": round(100 * (1 - (len(d) + len(x)) / len(raw)), 3),
    }


def fixture(kind, seed, pairs=16):
    rng = Random(seed)
    raw = bytearray()
    for _ in range(pairs * 128):
        raw.extend(rng.randbytes(2))  # opaque scale bits
        if kind == "noise":
            raw.extend(rng.randbytes(32))
        elif kind == "peak":
            q = [rng.randrange(-16, 16) for _ in range(32)]
            q[rng.randrange(32)] = rng.choice((-128, 127))
            raw.extend(v & 255 for v in q)
        else:
            q = [
                rng.gauss(0, 1)
                if kind == "normal"
                else rng.expovariate(1) * rng.choice((-1, 1))
                for _ in range(32)
            ]
            scale = 127 / max(map(abs, q))
            raw.extend(round(v * scale) & 255 for v in q)
    return bytes(raw)


if __name__ == "__main__":
    for name in ("normal", "laplace", "peak", "noise"):
        raw = fixture(name, 27)
        print(name, [study(raw, (b,))["saved_pct"] for b in (7, 6, 5)], study(raw))
    mixed = b"".join(fixture(k, 89, 3) for k in ("peak", "noise", "laplace", "normal"))
    print("mixed", study(mixed))
    for b in (5, 6, 7):
        # Every byte value across both rows, including the last wave.
        raw = bytearray(PAIR)
        for i in range(256):
            block = (i * 37) % 128
            raw[34 * block + 2 + i // 128] = i
        result = study(bytes(raw), (b,))
        assert result["modes_8765"][8 - b] == 1
    print("edge checks passed")
