"""CPU row fixtures plus optional real-weight projection and causal checks."""

import argparse
import ctypes as C
import math
import struct
from array import array

from .backbone import Backbone, Mixer, convolve, grouped, native


def fixtures():
    project = native()

    def check(kind, packed, expected):
        y = array("f", [0]) * len(expected)
        assert (
            project(C.c_char_p(packed), kind, len(y), 1, None, y.buffer_info()[0]) == 0
        )
        assert list(y) == expected

    check(0, struct.pack("<2f", 1, -2), [1, -2])
    check(30, bytes.fromhex("803f00c0"), [1, -2])
    check(
        8,
        struct.pack("<e", 0.5) + bytes(range(112, 144)),
        [i / 2 for i in (*range(112, 128), *range(-128, -112))],
    )
    # First four subblocks: scale 1, minimum 2. Last four: 35 and 20.
    prefix = struct.pack("<ee", 0.5, 1) + bytes([129] * 4 + [66] * 4 + [67] * 4)
    for k in (12, 13):
        high = bytes([0xAA] * 32) if k == 13 else b""
        expected = []
        for group in range(8):
            q = (27 if high else 11) if group % 2 else 9
            expected.extend([(0.5 * q - 2 if group < 4 else 17.5 * q - 20)] * 32)
        check(k, prefix + high + bytes([0xB9] * 128), expected)
    check(
        14,
        bytes([0xB9] * 128 + [0xE4] * 64 + [255] * 8 + [1] * 8)
        + struct.pack("<e", 0.5),
        [
            sign * q / 2
            for sign in (-1, 1)
            for q in (-23, -7, 11, 27)
            for _ in range(32)
        ],
    )
    assert list(grouped(range(32))) == [i // 2 + 16 * (i % 2) for i in range(32)]
    y = convolve([[1, 2], [2, 3], [3, 4], [4, 5]], [1, 0, 0, 0, 0, 0, 0, 1])
    assert list(y) == list(array("f", [1 / (1 + math.exp(-1)), 5 / (1 + math.exp(-5))]))


class Trace(Mixer):
    def moe(self, residual):
        self.residual = residual
        return super().moe(residual)


def first_write(layer, x, norm, column, z):
    # Closed form from zero state. Stay in GGUF order throughout, selecting
    # Q,K by h % 16 as in the pinned CPU gated_delta_net kernel.
    qkv = array("f")
    for i, a in enumerate(column):
        t = a * layer.taps[4 * i + 3]
        qkv.append(t / (1 + math.exp(-t)))
    beta = layer.weight("ssm_beta", norm)
    w = layer.weight("ssm_norm")
    gated = array("f")
    for h in range(32):
        j = (h % 16) * 128
        q = qkv[j : j + 128]
        k = qkv[2048 + j : 2048 + j + 128]
        v = qkv[4096 + h * 128 : 4096 + (h + 1) * 128]
        dot = sum(a * b for a, b in zip(q, k))
        length = math.sqrt(
            (sum(a * a for a in q) + 1e-6) * (sum(a * a for a in k) + 1e-6)
        )
        scale = dot / length / math.sqrt(128) / (1 + math.exp(-beta[h]))
        y = [a * scale for a in v]
        r = math.sqrt(sum(a * a for a in y) / 128 + layer.model.eps)
        for i, a in enumerate(y):
            gate = z[h * 128 + i]
            gated.append(a / r * w[i] * gate / (1 + math.exp(-gate)))
    check = layer.weight("ssm_out", gated)
    assert max(abs(r - a - b) for r, a, b in zip(layer.residual, x, check)) < 2e-6


def real(path):
    with Backbone(path) as model:
        layer = Trace(model)
        columns = []
        for token in range(1, 6):
            x = model.read("token_embd.weight", index=token)
            column, (q, k, v, g, beta), z = layer.inputs(x)
            columns.append(column)
            # Recompute selected dots from decoded rows without native GEMV,
            # and causal filtering by lag rather than the mixer's state.
            scale = (sum(a * a for a in x) / 2048 + model.eps) ** -0.5
            norm = array(
                "f",
                (
                    scale * a * b
                    for a, b in zip(x, model.read("blk.0.attn_norm.weight"))
                ),
            )
            for j in (0, 2047, 2048, 4095, 4096, 6144, 8191):
                row = model.read("blk.0.attn_qkv.weight", index=j)
                ref = (
                    math.sumprod(row, norm)
                    if hasattr(math, "sumprod")
                    else math.fsum(a * b for a, b in zip(row, norm))
                )
                assert math.isclose(ref, column[j], abs_tol=2e-6, rel_tol=2e-6)
                tap = model.read("blk.0.ssm_conv1d.weight", index=j)
                t = sum(c[j] * a for c, a in zip(reversed(columns), reversed(tap)))
                if j < 4096:
                    actual = (q + k)[j]
                else:
                    h, i = divmod(j - 4096, 128)
                    actual = v[(2 * (h % 16) + h // 16) * 128 + i]
                assert math.isclose(
                    actual, t / (1 + math.exp(-t)), abs_tol=2e-6, rel_tol=2e-6
                )
            assert max(g) <= 0 and 0 <= min(beta) <= max(beta) <= 1
            y, ids = layer.step(x)
            if token == 1:
                first_write(layer, x, norm, column, z)
            assert y != x and len(y) == 2048 and len(set(ids)) == 8
        assert layer.delta.position == 5 and any(layer.delta.state())
        print("block 0, five tokens passed:", model.info["tensors_by_type"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    args = parser.parse_args()
    fixtures()
    print("CPU backbone fixtures passed")
    if args.model:
        real(args.model)
