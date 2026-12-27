"""Cross the shared/global attention scratch threshold and decode at context end."""

import math
import sys

from qwen.engine import Engine, I, lib

ctx = 1031
model = Engine(sys.argv[1], ctx)
h = model.handle
seq = (model.bpe.encode("The capital of France is") * ctx)[:ctx]
assert lib.wf_q_batch(h, (I * 1)(0), 33, 0, 0, None) < 0
assert lib.wf_q_batch(h, (I * 1)(-1), 1, 0, 0, None) < 0
assert lib.wf_q_batch(h, (I * 1)(model.cfg.vocab), 1, 0, 0, None) < 0
assert lib.wf_q_batch(h, (I * 1)(0), 1, 1, 0, None) < 0
# Independent scalar-attention path, same packed weights. Only read logits at the end.
for pos, t in enumerate(seq):
    assert lib.wf_q_step(h, t, pos, model.logits if pos == ctx - 1 else None) == 0
ref = list(model.logits)
for block in (32, 23):
    for pos in range(0, ctx, block):
        ids = seq[pos : pos + block]
        final = pos + len(ids) == ctx
        winner = lib.wf_q_batch(
            h,
            (I * len(ids))(*ids),
            len(ids),
            pos,
            4 + int(final),
            model.logits if final else None,
        )
        assert winner >= 0
    err = math.sqrt(
        sum((a - b) ** 2 for a, b in zip(ref, model.logits)) / sum(a * a for a in ref)
    )
    print(
        "context",
        ctx,
        "chunk",
        block,
        "top1",
        winner,
        "scalar",
        ref.index(max(ref)),
        "relative L2",
        err,
        flush=True,
    )
    assert winner == ref.index(max(ref)) and err < 0.005
    assert lib.wf_q_batch(h, (I * 1)(0), 1, ctx, 1, None) < 0
model.close()
print("PASS token bounds, position continuity, batch tails, scratch fallback and reset")
