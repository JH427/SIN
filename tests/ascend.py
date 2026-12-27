"""Exercise verifier correction, rollback, cancellation and branching on real KV."""

import sys

from qwen.engine import Engine, I, lib

model = Engine(sys.argv[1], 512)
ids = model.bpe.encode("The capital of France is")
ref = list(model.generate(ids, 18))
assert len(ref) == 18
model.accelerate(cache=True)
a = model.ascend
assert list(model.generate(ids, 18)) == ref and model.metrics["reused"] == 0
assert list(model.generate(ids, 18)) == ref and model.metrics["reused"] == len(ids) - 1
branch = model.bpe.encode("The capital of Japan is")
result = list(model.generate(branch, 6))
assert 0 < model.metrics["reused"] < len(ids) - 1
model.accelerate()
assert list(model.generate(branch, 6)) == result
model.accelerate(cache=True)
a = model.ascend


class Fake:
    def __init__(self, width, at):
        self.width = width
        self.at = at

    def propose(self, history, limit):
        i = len(history) - len(ids)
        guess = ref[i : i + limit]
        if self.at < len(guess):
            guess[self.at] = (guess[self.at] + 1) % model.cfg.vocab
        return guess

    def close(self):
        pass


for width in range(1, 8):
    for at in (0, width // 2, width):
        a.width = width
        a.draft = Fake(width, at)
        out = list(model.generate(ids, 18))
        assert out == ref, (width, at, out, ref)
        if at == 0:
            assert model.metrics["accepted"] == 0
        if at == width:
            assert model.metrics["accepted"] == model.metrics["proposed"]
    print("PASS width", width, "mismatch, partial, all hit, bonus and tail", flush=True)
g = model.generate(ids, 15)
next(g)
next(g)
g.close()
assert list(model.generate(branch, 6)) == result
assert lib.wf_q_rewind(model.handle, 512) < 0
assert lib.wf_q_rewind(model.handle, -1) < 0
assert lib.wf_q_verify(model.handle, (I * 1)(1), 9, 0, (I * 1)()) < 0
model.close()
print("PASS prefix reuse, branch, interruption, reset and invalid boundaries")
