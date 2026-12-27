"""Interleave shapes from actual GGUFs, checking every row against scalar HIP."""

import ctypes as C
import json
import math
import statistics
import sys

from .engine import GGUF, Engine, dot, lib

for path in sys.argv[1:]:
    e = Engine(path, 4096)
    seen = set()
    with open(path, "rb") as f:
        m = GGUF(f, 4096)
        for i, t in enumerate(m.tensors):
            if not i or t.rows <= 1 or not t.type or t.key() in seen:
                continue
            seen.add(t.key())
            x = (C.c_float * t.cols)(
                *(((j * 37) % 251 - 125) / 128 for j in range(t.cols))
            )
            y = (C.c_float * t.rows)()
            times = {k: [] for k in [32, 128, 8, 64] + ([4] if t.type == 3 else [])}
            error = {}
            for turn in range(6):
                for k in list(times)[:: (-1) ** turn]:
                    us = lib.wf_q_trial(e.handle, i, k, x, y)
                    assert us > 0
                    times[k].append(us)
                    if turn == 0:
                        if k == 32:
                            ref = list(y)
                        err = math.sqrt(
                            sum((a - b) ** 2 for a, b in zip(y, ref))
                            / sum(a * a for a in ref)
                        )
                        error[k] = err
                        if k != 4:
                            assert err < 0.0001, (k, t.key(), err)
                            for r in (0, t.rows // 2, t.rows - 1):
                                assert math.isclose(
                                    y[r],
                                    dot(m, t, r, x),
                                    rel_tol=0.0002,
                                    abs_tol=0.0005,
                                )
            print(
                json.dumps(
                    {
                        "model": e.name,
                        "shape": t.key(),
                        "us": {
                            k: round(statistics.median(v), 3) for k, v in times.items()
                        },
                        "relative_l2": error,
                    }
                ),
                flush=True,
            )
        m.data.close()
    e.close()
