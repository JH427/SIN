"""Replay 16K real-token histories; compare all target logits in boundary windows."""

import ctypes as C
import hashlib
import json
import sys
import time
from pathlib import Path

from hybrid.pipeline import BANKS, BPE, LIB, I, P, directory, pipeline_type, require


def check(path):
    with open(path, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
    seed = BPE(meta).encode(Path("experimental/research/recurrent.md").read_text())
    length = 16384
    ids = (seed * (length // len(seed) + 1))[:length]
    with pipeline_type(meta, length)(path, LIB) as e:
        e.enable_prefix_cache()
        e.ops.pipeline_logits.argtypes = [P, I, P]

        def score(i, n, bank):
            e.forward(i, ids[i : i + n], bank)
            data = C.create_string_buffer(n * 248320 * 4)
            require(e.ops.pipeline_logits(e.mem, n, data) == 0, "read logits")
            return data.raw

        require(e.ops.pipeline_reset(e.mem) == 0, "reset")
        bank = 0
        start = time.perf_counter()
        for i in range(0, length, 16):
            if i in (4080, 4096, 8176, 8192, 12288, 16368):
                e.checkpoint(i, bank, False)
                reference = b"".join(score(j, 1, bank) for j in range(i, i + 16))
                e.checkpoint(i, bank, True)
                actual = score(i, 16, bank)
                require(reference == actual, f"logit mismatch: {i}")
                print(
                    json.dumps(
                        {
                            "first": i,
                            "rows": 16,
                            "vocab": 248320,
                            "sha256": hashlib.sha256(actual).hexdigest(),
                            "seconds": time.perf_counter() - start,
                        }
                    ),
                    flush=True,
                )
            else:
                e.forward(i, ids[i : i + 16], bank, score=False)
            bank = (bank + 15) % BANKS
        try:
            e.generate(ids, 2, set())
        except ValueError:
            pass
        else:
            raise AssertionError("overflow accepted")
        print(
            json.dumps(
                {
                    "length": length,
                    "overflow_rejected": True,
                    "memory_bytes": e.ops.pipeline_bytes(),
                }
            )
        )


if __name__ == "__main__":
    check(sys.argv[1])
