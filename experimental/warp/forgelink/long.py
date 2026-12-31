"""Audit 16K hybrid Quad through boundary windows against serial and tile 16."""

import ctypes as C
import hashlib
import json
import sys
from pathlib import Path

from hybrid.pipeline import BPE, LIB, I, P, directory, pipeline_type, require


def run(path):
    with open(path, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
    seed = BPE(meta).encode(Path("experimental/research/recurrent.md").read_text())
    ids = (seed * (1 + 16384 // len(seed)))[:16384]
    model = pipeline_type(meta, 16384)(path, LIB)
    model.wide = model.quad = True
    with model as e:
        e.early_text = True
        e.enable_prefix_cache()
        e.enable_forgelink()
        e.ops.pipeline_logits.argtypes = [P, I, P]
        data = C.create_string_buffer(128 * 248320 * 4)

        def score(i, n, bank):
            e.forward(i, ids[i : i + n], bank)
            require(e.ops.pipeline_logits(e.mem, n, data) == 0, "capture")
            return C.string_at(data, n * 248320 * 4)

        require(not e.ops.pipeline_reset(e.mem), "reset")
        bank = 0
        for pos in range(0, len(ids), 128):
            if pos in (3968, 4096, 8064, 8192, 12288, 16256):
                e.checkpoint(pos, bank, False)
                # Serial edge on the near side of each threshold, otherwise 16 rows.
                edge = 112 if pos in (3968, 8064, 16256) else 0
                ref = hashlib.sha256()
                cursor = bank
                for offset in range(0, 128, 16):
                    if offset == edge:
                        for j in range(16):
                            ref.update(score(pos + offset + j, 1, cursor))
                    else:
                        ref.update(score(pos + offset, 16, cursor))
                        cursor = (cursor + 15) % 6
                e.checkpoint(pos, bank, True)
                actual = hashlib.sha256(score(pos, 128, bank)).digest()
                require(actual == ref.digest(), f"128-row mismatch at {pos}")
                print(
                    json.dumps(
                        {
                            "arch": meta["general.architecture"],
                            "start": pos,
                            "serial": pos + edge,
                            "rows": 128,
                            "equal": True,
                        }
                    ),
                    flush=True,
                )
            else:
                e.forward(pos, ids[pos : pos + 128], bank, score=False)
            bank = (bank + 127) % 6
        try:
            e.generate(ids, 2, set())
        except ValueError:
            pass
        else:
            raise AssertionError("overflow accepted")
        print(
            json.dumps(
                {
                    "limit": 16384,
                    "overflow_rejected": True,
                    "bytes": e.ops.pipeline_bytes(),
                }
            )
        )


if __name__ == "__main__":
    run(sys.argv[1])
