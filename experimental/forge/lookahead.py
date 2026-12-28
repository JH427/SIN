"""AB/BA full target step times from the same Qwen4 history. Not generation TPS."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from forge.runtime import paths
from hybrid.four import Four, I, P, require
from hybrid.pipeline import BANKS


def run(path, other, rounds):
    with Four(*paths(path), context=16384) as e:
        seed = e.bpe.encode(Path("experimental/research/recurrent.md").read_text())
        ids = (seed * (16384 // len(seed) + 1))[:16384]
        base = e.ops
        alt = C.CDLL(str(other))
        alt.four_step.argtypes = base.four_step.argtypes
        for g in (base, alt):
            g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
            g.pipeline_logits.argtypes = [P, I, P]
        require(
            alt.four_bytes() == base.four_bytes()
            and alt.four_model_bytes() == base.four_model_bytes(),
            "different builds",
        )
        base.pipeline_checkpoint.argtypes = [P, P, I, I, I]
        base.pipeline_snapshot_bytes.restype = C.c_size_t
        snap = e.alloc(base.pipeline_snapshot_bytes())
        bank = 0
        require(base.pipeline_reset(e.mem) == 0, "reset")
        for i in range(0, len(ids), 16):
            if i in (2032, 2048, 4080, 8176, 16368):
                require(
                    base.pipeline_checkpoint(e.mem, snap, i, bank, 0) == 0, "snapshot"
                )
                for n in (1, 5, 16):
                    digest = None
                    rows = []
                    data = C.create_string_buffer(n * 248320 * 4)
                    for turn in range(rounds + 1):
                        pair = {}
                        for flag in [1, 0] if turn % 2 else [0, 1]:
                            e.ops = (base, alt)[flag]
                            require(
                                base.pipeline_checkpoint(e.mem, snap, i, bank, 1) == 0,
                                "restore",
                            )
                            require(e.gpu.hipDeviceSynchronize() == 0, "sync")
                            start = perf_counter()
                            e.forward(i, ids[i : i + n], bank)
                            pair[str(flag)] = (perf_counter() - start) * 1000
                            require(e.ops.pipeline_logits(e.mem, n, data) == 0, "read")
                            value = hashlib.sha256(data).hexdigest()
                            digest = digest or value
                            require(value == digest, f"logits {i}/{n}")
                        if turn:
                            rows.append(pair)
                    print(
                        json.dumps(
                            {
                                "history": i,
                                "rows": n,
                                "sha256": digest,
                                "step_ms": rows,
                                "saving_pct": median(
                                    100 * (1 - r["1"] / r["0"]) for r in rows
                                ),
                            }
                        ),
                        flush=True,
                    )
            else:
                e.ops = alt
                e.forward(i, ids[i : i + 16], bank, score=False)
            bank = (bank + 15) % BANKS


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("other", type=Path)
    p.add_argument("--rounds", type=int, default=5)
    a = p.parse_args()
    run(a.path, a.other, a.rounds)
