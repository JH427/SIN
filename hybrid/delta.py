"""Isolated gated delta recurrence, native Q/K group order (repeat-interleave)."""

import ctypes as C
import math
from array import array
from dataclasses import dataclass

D = 128


@dataclass(frozen=True)
class Snapshot:
    key_heads: int
    value_heads: int
    position: int
    payload: bytes


class _Layer:
    def __init__(self, key_heads, value_heads):
        if not (
            type(key_heads) is type(value_heads) is int
            and 1 <= key_heads <= value_heads <= 128
            and value_heads % key_heads == 0
        ):
            raise ValueError("expected integral grouped heads")
        self.groups, self.heads = key_heads, value_heads
        self.size = value_heads * D * D
        self.position = 0

    def step(self, q, k, v, g, beta):
        n, m, h = self.groups * D, self.heads * D, self.heads
        for x, length in zip((q, k, v, g, beta), (n, n, m, h, h)):
            if not isinstance(x, array) or x.typecode != "f" or len(x) != length:
                raise ValueError("expected flat array of FP32 with matching shape")
            if not all(map(math.isfinite, x)):
                raise ValueError("nonfinite input")
        if max(g) > 0 or min(beta) < 0 or max(beta) > 1:
            raise ValueError("expected log decay <= 0 and beta in [0,1]")
        result = self._step(q, k, v, g, beta)
        self.position += 1
        return result

    def checkpoint(self):
        return Snapshot(self.groups, self.heads, self.position, self.state().tobytes())

    def restore(self, snap):
        if (
            not isinstance(snap, Snapshot)
            or (snap.key_heads, snap.value_heads) != (self.groups, self.heads)
            or type(snap.position) is not int
            or snap.position < 0
            or type(snap.payload) is not bytes
            or len(snap.payload) != self.size * 4
        ):
            raise ValueError("incompatible checkpoint")
        self._load(array("f", snap.payload))
        self.position = snap.position


def _unit(x):
    norm = math.sqrt(math.fsum(t * t for t in x) + 1e-6)
    return [t / norm for t in x]


class Reference(_Layer):
    """Scalar, double intermediates with one FP32 state store per token."""

    def __init__(self, key_heads=16, value_heads=32):
        super().__init__(key_heads, value_heads)
        self._matrix = array("f", [0]) * self.size

    def state(self):
        return self._matrix[:]

    def _load(self, matrix):
        self._matrix = matrix

    def _step(self, q, k, v, g, beta):
        output = array("f")
        for h in range(self.heads):
            start = (h * self.groups // self.heads) * D
            query = _unit(q[start : start + D])
            key = _unit(k[start : start + D])
            offset = h * D * D
            decay = math.exp(g[h])
            # Explicit row-major matrix operations, not the device column loop.
            rows = [
                [decay * x for x in self._matrix[i : i + D]]
                for i in range(offset, offset + D * D, D)
            ]
            prediction = [sum(map(float.__mul__, key, col)) for col in zip(*rows)]
            correction = [
                beta[h] * (v[h * D + j] - p) for j, p in enumerate(prediction)
            ]
            for i, row in enumerate(rows):
                for j, dx in enumerate(correction):
                    row[j] += key[i] * dx
                pos = offset + i * D
                self._matrix[pos : pos + D] = array("f", row)
            output.extend(
                sum(map(float.__mul__, query, col)) / math.sqrt(D) for col in zip(*rows)
            )
        return output


def _check(status):
    if status:
        raise RuntimeError(f"HIP error {status}")


class Device(_Layer):
    """Synchronous, single-owner HIP state. Use as a context manager."""

    def __init__(self, library, key_heads=16, value_heads=32):
        super().__init__(key_heads, value_heads)
        lib = self.lib = C.CDLL(str(library))
        ptr = C.c_void_p
        lib.hipMalloc.argtypes = [C.POINTER(ptr), C.c_size_t]
        lib.hipFree.argtypes = [ptr]
        lib.hipMemcpy.argtypes = [ptr, ptr, C.c_size_t, C.c_int]
        lib.delta_step.argtypes = [ptr, ptr, ptr, C.c_int, C.c_int]
        self.base = ptr()
        scratch = 2 * (key_heads + value_heads) * D + 2 * value_heads
        _check(lib.hipMalloc(C.byref(self.base), 4 * (self.size + scratch)))
        try:
            self._load(array("f", [0]) * self.size)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.base:
            _check(self.lib.hipFree(self.base))
            self.base = C.c_void_p()

    def state(self):
        result = array("f", [0]) * self.size
        _check(self.lib.hipMemcpy(result.buffer_info()[0], self.base, self.size * 4, 2))
        return result

    def _load(self, matrix):
        _check(self.lib.hipMemcpy(self.base, matrix.buffer_info()[0], self.size * 4, 1))

    def _step(self, q, k, v, g, beta):
        packed = q + k + v + g + beta
        out = array("f", [0]) * len(v)
        _check(
            self.lib.delta_step(
                self.base,
                packed.buffer_info()[0],
                out.buffer_info()[0],
                self.groups,
                self.heads,
            )
        )
        return out
