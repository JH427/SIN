"""Stock Qwen4 text PLE: last-token packed rows, no model execution.

The table alone does not encode the hash parameters. Use the 10M base
consistent with its size (not the generic 20M config default), seed 1234
and PLE ordinal zero. The stock inspector verifies the resulting multipliers,
head partitions, layer and EOS boundary against the first shard.
"""

import math
import os
import stat
from itertools import accumulate, count, islice

from forge.io import model_open

from .inspect_model import directory, require
from .qwen4 import FORMATS, ROWS, TABLE

EOS = 248044
VOCAB = 248320
ROW_BYTES = 72  # four IQ4_NL blocks


def _head_sizes():
    # Trial-divide odd candidates just above the stock base.
    candidates = count(10_000_001, 2)
    primes = (
        n for n in candidates if all(n % d for d in range(3, math.isqrt(n) + 1, 2))
    )
    return tuple(islice(primes, 16))


def _multipliers():
    # SplitMix64 stream: ordinal zero starts at the config seed and skips
    # the first output. Odd multipliers keep every product in signed int64.
    mask = (1 << 64) - 1
    bound = ((1 << 63) - 1) // (2 * VOCAB)
    for step in (2, 3, 4):
        x = (1234 + step * 0x9E3779B97F4A7C15) & mask
        for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
            x = ((x ^ (x >> shift)) * factor) & mask
        yield 1 + 2 * ((x ^ (x >> 31)) % bound)


SIZES = _head_sizes()
OFFSETS = tuple(accumulate(SIZES, initial=0))[:-1]
MULT = tuple(_multipliers())
require((sum(SIZES) + 511) // 512 * 512 == ROWS, "unexpected PLE padding")


def _rows(tokens):
    require(isinstance(tokens, list) and 1 <= len(tokens) <= 2048, "invalid prefix")
    require(all(type(t) is int and 0 <= t < VOCAB for t in tokens), "invalid token")
    prev = tokens[-2] if len(tokens) >= 2 else EOS
    older = tokens[-3] if len(tokens) >= 3 and prev != EOS else EOS
    # A current EOS still sees earlier tokens; only a previous EOS resets.
    pair = tokens[-1] * MULT[0] ^ prev * MULT[1]
    triple = pair ^ older * MULT[2]
    return tuple(
        start + (pair if i < 8 else triple) % SIZES[i]
        for i, start in enumerate(OFFSETS)
    )


class PLE:
    """Read only the 16 packed rows needed for a text prefix. Close after use."""

    def __init__(self, path):
        require(stat.S_ISREG(os.stat(path).st_mode), "expected regular file")
        with model_open(path) as f:
            raw = {}
            meta, shapes, _ = directory(
                f, raw, allow_split=True, types_by_id=FORMATS, max_extent=ROWS
            )
            split = {"split.no": 1, "split.count": 2, "split.tensors.count": 912}
            require(
                meta == split and all(type(v) is int for v in meta.values()),
                "expected stock second shard",
            )
            require(
                shapes == {TABLE: (128, ROWS)} and raw[TABLE][0] == 20,
                "expected IQ4_NL PLE table",
            )
            # No alignment override in this split-only directory.
            self._base = (
                getattr(f, "base", 0) + (f.tell() + 31) // 32 * 32 + raw[TABLE][1]
            )
            self._file = os.fdopen(os.dup(f.fileno()), "rb", buffering=0)

    def gather(self, tokens):
        fd = self._file.fileno()
        data = b"".join(
            os.pread(fd, ROW_BYTES, self._base + row * ROW_BYTES)
            for row in _rows(tokens)
        )
        require(len(data) == 16 * ROW_BYTES, "short PLE read")
        return data

    def close(self):
        self._file.close()
