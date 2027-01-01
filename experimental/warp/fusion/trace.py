"""Profile fixed target widths only. No generation or audit overhead."""

import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.inspect_model import require

from ..ignition import activate
from ..qualify.__main__ import setup
from ..qualify.surge import harness


def trace(image, arm):
    require(arm in ("wide", "fusion"), "arm")
    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        load, _, tokens = harness(e, libs, bpe)
        if arm == "fusion":
            libs[arm] = load(arm, False)
        activate(e, libs[arm])
        e.draft_recall = False
        require(not e.ops.pipeline_reset(e.mem), "reset")
        bank = pos = 0
        for n in (1, 5, 128):
            e.forward(pos, tokens[pos : pos + n], bank, score=False)
            pos += n
            bank = (bank + n - 1) % 16
        require(not e.gpu.hipDeviceSynchronize(), "sync")


if __name__ == "__main__":
    trace(*sys.argv[1:])
