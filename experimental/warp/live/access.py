"""Price copying native Q8 rows versus reading in place, at fixed inputs."""

import argparse
import ctypes as C
import time
from statistics import median

from hybrid.inspect_model import require

from .__main__ import K, P, emit, select, setup
from .cases import CASES
from .verify import logits


def run(image):
    from forge.runtime import paths
    from hybrid.four import Four

    with Four(*paths(image), context=16384, quad=True) as e:
        arms = setup(e)
        select(e, arms, "live")
        g = C.CDLL("build/hybrid/live-access.so")
        g.live_bytes.restype = g.four_bytes.restype = g.four_model_bytes.restype = (
            C.c_size_t
        )
        require(
            g.live_bytes() == e.ops.live_bytes()
            and g.four_bytes() == e.ops.four_bytes()
            and g.four_model_bytes() == C.sizeof(e.plan),
            "incompatible access build",
        )
        g.access_run.argtypes = [P] * 4 + [C.c_int] * 3
        buf = e.alloc(K * 2176)
        for domain, items in CASES.items():
            require(not e.ops.pipeline_reset(e.mem), "reset")
            ids = e.bpe.encode(items[0])
            live = e.forward(0, ids, 0, score=3)[-1]
            e.forward(0, ids[1:] + [live], 0, True)
            reference = bytes(logits(e))[: 4 * K]
            for depth in (1, 4):
                samples = [[], [], []]
                for turn in range(7):
                    for j in range(3):
                        mode = (turn + j) % 3
                        start = time.perf_counter()
                        require(
                            not g.access_run(
                                e.mem, e.plan, e.ops.pool, buf, mode, depth, 8
                            ),
                            "access",
                        )
                        us = (time.perf_counter() - start) * 1e6 / 8
                        require(bytes(logits(e))[: 4 * K] == reference, "Q8 mismatch")
                        if turn:
                            samples[mode].append(us)
                emit(
                    domain=domain,
                    depth=depth,
                    median_us=list(map(median, samples)),
                    samples=samples,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image")
    run(cli.parse_args().image)
