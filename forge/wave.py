"""Optional wave32-v1 physical layout. Keep the existing section and row extents."""

import ctypes as C
import math
from functools import lru_cache
from pathlib import Path

from .io import check

HEAD = 2176
K_BYTES = {8: 272, 12: 144, 13: 176, 14: 210, 23: 136}
LAYOUT = "wave32-v1"


@lru_cache(maxsize=1)
def codec():
    so = Path(__file__).resolve().parents[1] / "build/format/wave.so"
    check(so.is_file(), "run make wave32 before compiling or restoring a wave32 image")
    g = C.CDLL(str(so))
    p = C.c_void_p
    i = C.c_int
    g.wave_head.argtypes = [p, p, i, i]
    g.wave_pair.argtypes = [p, p, p, i, i]
    g.wave_split.argtypes = [p, p, i, i, i]
    for f in (g.wave_head, g.wave_pair, g.wave_split):
        f.restype = None
    return g


def transforms(part):
    # Metadata reserves two adjacent tensor slots. The physical data use the
    # same combined extent with twice the row stride and one-row displacement.
    cols = part["wave32"]
    check(type(cols) is int and cols in (2048, 5120), "unsupported packed width")
    ops = {}
    rows = part["rows"]
    for i, row in enumerate(rows):
        name, _, _, length, kind, dst = row
        if name.endswith((".ffn_gate_exps.weight", ".ffn_gate.weight")):
            check(i + 1 < len(rows) and kind in K_BYTES, "missing packed partner")
            up = rows[i + 1]
            step = K_BYTES[kind] * (cols // 256)
            check(
                up[0] == name.replace("ffn_gate", "ffn_up")
                and up[3] == length
                and up[4] == kind
                and up[5] == dst + length
                and length % step == 0,
                "incompatible pair",
            )
            ops[name] = (row, up, step, 0)
            ops[up[0]] = (row, up, step, 1)
        elif name == "output.weight" and kind == 8 and cols == 2048:
            check(length == 248320 * HEAD, "unsupported head extent")
            ops[name] = (row, None, HEAD, 0)
    if "role" in part:
        dense = cols == 5120
        layers = [40] if part["role"] == "mtp" else range(65 if dense else 41)
        suffix = "" if dense else "_exps"
        expected = {
            f"blk.{i}.ffn_{op}{suffix}.weight" for i in layers for op in ("gate", "up")
        }
        if not dense:
            expected.add("output.weight")
        check(
            set(ops) == expected
            and sum(row[0] in ops for row in rows) == len(expected),
            "incomplete or duplicate wave32 bindings",
        )
    return ops


def read(f, pos, size):
    f.seek(pos)
    data = f.read(size)
    check(len(data) == size, "truncated packed tensor")
    return data


def convert(f, base, op, reverse=False):
    gate, up, step, side = op
    g = codec()
    total = gate[3] // step
    rows = (4 << 20) // step
    for start in range(0, total, rows):
        n = min(rows, total - start)
        size = n * step
        if not up:
            src = read(f, base + gate[5 if reverse else 2] + start * step, size)
            dst = C.create_string_buffer(size)
            g.wave_head(dst, src, n, reverse)
        elif reverse:
            src = read(f, base + gate[5] + start * 2 * step, 2 * size)
            dst = C.create_string_buffer(size)
            g.wave_split(dst, src, n, step, side)
        else:
            a = read(f, gate[2] + start * step, size)
            b = read(f, up[2] + start * step, size)
            dst = C.create_string_buffer(2 * size)
            g.wave_pair(dst, a, b, n, step)
        yield dst.raw


def bind_weight(name, kind, offset, shape, stride, table):
    if not table or name not in table:
        return kind, offset, stride
    row, up, step, side = table[name]
    current = up if side else row
    check(
        step == stride
        and current[4] == kind
        and current[5] == offset
        and step * math.prod(shape[1:]) == current[3],
        "native binding extent",
    )
    if up is None:
        return 108, offset, stride
    return kind, row[5] + side * stride, 2 * stride
