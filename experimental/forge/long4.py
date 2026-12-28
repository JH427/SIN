"""Real Qwen4 serial/tile and speculative overwrite checks across QSA boundaries."""

import ctypes as C
import hashlib
import json
import sys
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import BANKS, I, P, require


def check(path):
    length = 16384
    with Four(*paths(path), context=length) as e:
        seed = e.bpe.encode(Path("experimental/research/recurrent.md").read_text())
        ids = (seed * (length // len(seed) + 2))[: length + 1]
        g = e.ops
        g.pipeline_logits.argtypes = [P, I, P]
        g.pipeline_checkpoint.argtypes = [P, P, I, I, I]
        g.pipeline_snapshot_bytes.restype = C.c_size_t
        snapshot = e.alloc(g.pipeline_snapshot_bytes())
        bank = 0

        def score(pos, n, bank, poison=False):
            tokens = ids[pos : pos + n]
            nextids = ids[pos + 1 : pos + n + 1]
            if poison:
                tokens = [(t + 7) % 2048 for t in tokens]
                nextids = [(t + 3) % 2048 for t in nextids]
            e.forward(pos, tokens, bank)
            data = C.create_string_buffer(n * 248320 * 4)
            require(g.pipeline_logits(e.mem, n, data) == 0, "logit read")
            e.forward(pos, nextids, bank, True)
            draft = C.create_string_buffer(248320 * 4)
            require(g.pipeline_logits(e.mem, 1, draft) == 0, "draft logit read")
            return data.raw, draft.raw

        require(g.pipeline_reset(e.mem) == 0, "reset")
        for i in range(0, length, 16):
            if i in (0, 2032, 2048, 2064, 4080, 4096, 8176, 8192, 12288, 16368):

                def restore(i=i, bank=bank):
                    if not i:
                        require(g.pipeline_reset(e.mem) == 0, "reset")
                    else:
                        require(
                            g.pipeline_checkpoint(e.mem, snapshot, i, bank, 1) == 0,
                            "restore",
                        )

                if i:
                    require(
                        g.pipeline_checkpoint(e.mem, snapshot, i, bank, 0) == 0, "save"
                    )
                ref = [score(j, 1, bank) for j in range(i, i + 16)]
                restore()
                score(i, 16, bank, True)
                restore()
                target, draft = score(i, 16, bank)
                require(target == b"".join(r[0] for r in ref), f"target drift {i}")
                require(draft == ref[-1][1], f"predictor drift {i}")
                print(
                    json.dumps(
                        {
                            "first": i,
                            "target_rows": 16,
                            "draft_rows": 1,
                            "sha256": hashlib.sha256(target + draft).hexdigest(),
                        }
                    ),
                    flush=True,
                )
            else:
                e.forward(i, ids[i : i + 16], bank, score=False)
                e.forward(i, ids[i + 1 : i + 17], bank, True, False)
            bank = (bank + 15) % BANKS
        try:
            e.forward(length, [0], bank)
        except ValueError:
            pass
        else:
            raise AssertionError("overflow")
        print(
            json.dumps(
                {
                    "length": length,
                    "overflow_rejected": True,
                    "workspace_bytes": g.four_bytes(),
                }
            )
        )


if __name__ == "__main__":
    check(sys.argv[1])
