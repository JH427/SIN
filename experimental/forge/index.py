"""Qwen4-35B-A3B sparse indexer differential, starting at projected Q/K.

Run standalone for a deterministic CPU check. Pass build/hybrid/four-long.so
for the SIN_QSA qsa_test hook (GPU). No model, tokenizer or prompt required.
The hook takes a whole prefix each time: rollback here tests branch inputs,
not the engine's incremental cache invalidation or attention implementation.
"""

import argparse
import ctypes as ct
import math
import operator
import random
from array import array

# qwen4exp GGUF: attention.indexer.*, attention.compress_ratios (QSA layers),
# rope.dimension_count, rope.freq_base, attention.layer_norm_rms_epsilon.
HEADS, DIM, BUDGET, GROUP = 4, 128, 2048, 4
ROT, BASE, EPS = 64, 10_000_000, 1e-6
LIMIT = BUDGET // GROUP
MAX_TOKENS = 16384


def transform(row, weight, pos):
    """RMSNorm then partial split-half RoPE. GGUF folds in the unit offset."""
    scale = 1 / math.sqrt(math.fsum(x * x for x in row) / DIM + EPS)
    out = [x * scale * w for x, w in zip(row, weight, strict=True)]
    half = ROT // 2
    for i in range(half):
        theta = pos * BASE ** (-i / half)
        c, s = math.cos(theta), math.sin(theta)
        x, y = out[i], out[i + half]
        out[i], out[i + half] = x * c - y * s, y * c + x * s
    return out


def pool(keys, start, weight):
    rows = [keys[p * DIM : (p + 1) * DIM] for p in range(start, start + GROUP)]
    mean = [sum(col) / GROUP for col in zip(*rows, strict=True)]
    return transform(mean, weight, start)


def reference(q, keys, qn, kn, pos):
    # Qwen4ExpTextQSAIndexer, one unpadded causal row. Recompute from scratch,
    # even after a rewind. Full Python precision is intentional for the oracle.
    heads = [transform(q[h * DIM : (h + 1) * DIM], qn, pos) for h in range(HEADS)]
    n = pos + 1
    end = n - n % GROUP
    scores = []
    for start in range(0, end, GROUP):
        key = pool(keys, start, kn)
        dots = (math.fsum(map(operator.mul, head, key)) for head in heads)
        scores.append(sum(max(0, dot) for dot in dots) / math.sqrt(DIM))
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    selected = {b * GROUP + i for b in order[:LIMIT] for i in range(GROUP)}
    selected.update(range(end, n))  # incomplete tail is outside the budget
    gap = None
    if len(order) > LIMIT:
        gap = scores[order[LIMIT - 1]] - scores[order[LIMIT]]
        if gap < 1e-3:
            raise AssertionError(f"ambiguous fixture at {n}: cutoff gap={gap}")
    return selected, scores, gap


def load(path):
    hook = ct.CDLL(path).qsa_test
    hook.argtypes = [ct.POINTER(ct.c_float)] * 4 + [ct.c_int, ct.POINTER(ct.c_int)]
    hook.restype = ct.c_int

    def run(q, keys, qn, kn, pos):
        inputs = [(ct.c_float * len(v)).from_buffer(v) for v in (q, keys, qn, kn)]
        capacity = BUDGET + GROUP - 1
        out = (ct.c_int * capacity)(*([-1] * capacity))
        count = hook(*inputs, pos, out)
        if not 0 <= count <= capacity:
            raise RuntimeError(f"qsa_test pos={pos} returned {count}")
        return out[:count]

    return run


def inputs():
    rng = random.Random(41)
    # Dyadic inputs make group means exactly representable in float32.
    keys = array("f", array("b", rng.randbytes(MAX_TOKENS * DIM)))
    qn, kn = (array("f", (rng.uniform(0.5, 1.5) for _ in range(DIM))) for _ in range(2))
    for n in (1, 3, 4, 2047, 2048, 2049, 2051, 2052, 4097, 8196, 16383, 16384):
        # Fixed per-length seeds with well-separated cutoffs for FP32 RoPE.
        query_rng = random.Random(41 if n == MAX_TOKENS else n)
        q = array("f", array("b", query_rng.randbytes((HEADS - 1) * DIM)))
        # Avoid a zero-score tie at the first genuinely sparse length.
        q.extend(-x for x in q[:DIM])
        if n != 8196:
            yield "prefix", n, q, keys, qn, kn
            continue

        # At this boundary replace two speculative members of a complete block.
        # Make the old pool align with head 0 outside RoPE, the new pool zero.
        cut = (n - 2) * DIM
        saved = keys[cut : n * DIM]
        negate = array("f", (-x for x in keys[cut - 2 * DIM : cut]))
        keys[cut : n * DIM] = negate
        for i in range(ROT, DIM):
            keys[cut + i] += 4 * q[i]
        yield "draft", n, q, keys, qn, kn
        yield "rewind", n - 2, q, keys, qn, kn
        keys[cut : n * DIM] = negate
        yield "replace", n, q, keys, qn, kn
        keys[cut : n * DIM] = saved


def check(hook=None):
    # One non-rotary axis: opposing heads cancel before ReLU but not after.
    # Two nonzero keys give a unit pooled component before RMSNorm.
    axis = [0.0] * (DIM - 1) + [1.0]
    neg = [-x for x in axis]
    raw = [2 * x for x in axis] * 2 + [0.0] * (2 * DIM)
    weights = [1.0] * DIM
    _, scores, _ = reference((axis + neg) * 2, raw, weights, weights, 3)
    expected = 2 / ((1 / DIM + EPS) * math.sqrt(DIM))
    if not math.isclose(scores[0], expected, rel_tol=1e-12):
        raise AssertionError(f"analytic score {scores[0]} != {expected}")

    for label, n, q, keys, qn, kn in inputs():
        args = q, keys, qn, kn, n - 1
        want, scores, gap = reference(*args)
        count = min(n // GROUP, LIMIT) * GROUP + n % GROUP
        if len(want) != count or not want <= set(range(n)):
            raise AssertionError(f"bad reference at {n}")
        if label == "draft" and n - 1 not in want:
            raise AssertionError("draft fixture must select final block")
        if label == "replace" and (scores[-1] != 0 or n - 1 in want):
            raise AssertionError("replacement fixture must reject final block")
        if hook:
            got = hook(*args)
            # ggml_top_k is unordered; compare membership and reject duplicates.
            if len(got) != count or set(got) != want:
                raise AssertionError(
                    f"{label} n={n} count={len(got)}/{count} gap={gap} "
                    f"missing={sorted(want - set(got))[:16]} extra={sorted(set(got) - want)[:16]}"
                )
            if got != sorted(want):
                raise AssertionError(f"{label} n={n}: nonchronological SIN rows")
        margin = "-" if gap is None else f"{gap:.6g}"
        print(f"{label:7} n={n:5} selected={count:4} cutoff_gap={margin}")
    print("PASS: CPU vs qsa_test" if hook else "PASS: CPU fixture only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", nargs="?", help="SIN_QSA shared library (runs GPU)")
    options = parser.parse_args()
    check(load(options.library) if options.library else None)
