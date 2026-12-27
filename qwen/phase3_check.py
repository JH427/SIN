"""Compare full logit vectors at fixed positions and test graph reset."""

import json
import math
import os
import sys

from .engine import Engine, I, lib

for path in sys.argv[1:]:
    os.environ["SIN_Q_MODE"] = "legacy"
    e = Engine(path, 4096)
    ids = e.bpe.encode("The capital of France is")

    def reference(ids, e=e):
        for j, t in enumerate(ids):
            assert (
                lib.wf_q_step(e.handle, t, j, e.logits if j + 1 == len(ids) else None)
                == 0
            )
        return list(e.logits)

    inputs = [ids, (ids * 7)[:33]]
    ref = [reference(a) for a in inputs]
    e.close()
    os.environ["SIN_Q_MODE"] = "fast"
    e = Engine(path, 4096)
    for seq, baseline in zip(inputs, ref):
        results = []
        for size, flags in [(1, 4), (32, 4), (32, 0), (1, 6), (32, 6)]:
            for pos in range(0, len(seq), size):
                block = seq[pos : pos + size]
                end = pos + size >= len(seq)
                best = lib.wf_q_batch(
                    e.handle,
                    (I * len(block))(*block),
                    len(block),
                    pos,
                    flags + int(end),
                    e.logits if end else None,
                )
                assert best >= 0, (size, flags, best)
            assert best == lib.wf_q_best(e.handle, e.logits)
            out = list(e.logits)
            results.append(out)
            rel = math.sqrt(
                sum((a - b) ** 2 for a, b in zip(baseline, out))
                / sum(a * a for a in baseline)
            )
            err = max(abs(a - b) for a, b in zip(out, results[0]))
            print(
                json.dumps(
                    {
                        "model": e.name,
                        "length": len(seq),
                        "chunk": size,
                        "flags": flags,
                        "best": best,
                        "reference": baseline.index(max(baseline)),
                        "relative_l2": rel,
                        "vs_serial_max_abs": err,
                    }
                ),
                flush=True,
            )
            assert (
                rel < 0.005 and best == baseline.index(max(baseline)) and err < 0.0005
            )
    e.close()
