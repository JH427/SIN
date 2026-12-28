"""Force identical 4096-position histories and compare FP32 target logits near tile boundaries."""

import ctypes as C
import hashlib
import json
import sys
from pathlib import Path

from hybrid.pipeline import BANKS, BPE, LIB, I, P, directory, pipeline_type, require


def check(path):
    with open(path, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
    ids = BPE(meta).encode(Path("experimental/research/recurrent.md").read_text() * 5)[
        :4096
    ]
    require(len(ids) == 4096, "short fixture")
    focus = {255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4094, 4095, 4096}
    with pipeline_type(meta)(path, LIB) as e:
        e.ops.pipeline_logits.argtypes = [P, I, P]

        def replay(single):
            require(e.ops.pipeline_reset(e.mem) == 0, "reset")
            bank = 0
            checks = {}
            for start in range(0, len(ids), 16):
                scored = bool(focus.intersection(range(start + 1, start + 17)))
                n = 1 if scored and single else 16
                for i in range(start, start + 16, n):
                    e.forward(i, ids[i : i + n], bank, score=scored)
                    bank = (bank + n - 1) % BANKS
                    if scored:
                        size = 248320 * 4
                        data = C.create_string_buffer(n * size)
                        require(
                            e.ops.pipeline_logits(e.mem, n, data) == 0, "read logits"
                        )
                        for j in range(n):
                            if i + j + 1 in focus:
                                checks[i + j + 1] = hashlib.sha256(
                                    data[j * size : (j + 1) * size]
                                ).hexdigest()
            return checks

        expected = replay(True)
        require(
            expected.keys() == focus and replay(False) == expected,
            "boundary divergence",
        )
        try:
            e.generate(ids, 2, set())
        except ValueError:
            pass
        else:
            raise AssertionError("overflow not rejected")
        print(
            json.dumps(
                {
                    "positions": 4096,
                    "overflow_rejected": True,
                    "logits_sha256": expected,
                }
            )
        )


if __name__ == "__main__":
    check(sys.argv[1])
