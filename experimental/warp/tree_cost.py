"""Isolate one target tree vs two independent target calls, no proposal generation."""

import argparse
import json
import time
from itertools import permutations

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .tree import Plan, attach, commit, score


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        attach(e)
        e.enable_prefix_cache()
        ids = e.bpe.encode(fixtures()["orders"])
        pos = bank = 0
        require(e.ops.pipeline_reset(e.mem) == 0, "reset")

        def reset():
            e.checkpoint(pos, bank, True)
            require(e.gpu.hipDeviceSynchronize() == 0, "sync")

        for length in (256, 1792):
            while pos < length:
                e.forward(pos, ids[pos : pos + 128], bank, score=False)
                bank = (bank + 127) % 16
                pos += 128
            e.checkpoint(pos, bank, False)
            for split in (1, 2, 3, 4):
                a = ids[pos : pos + 5]
                b = a[:split] + ids[pos + 13 : pos + 18 - split]
                b[split] = (a[split] + 7) % 2048
                plan = Plan([a, b])
                reset()
                wa = e.forward(pos, a, bank)
                reset()
                wb = e.forward(pos, b, bank)
                timings = []
                reset()
                score(e, plan, pos, bank)
                for order in permutations(("one", "two", "tree")):
                    row = {}
                    for arm in order:
                        reset()
                        start = time.perf_counter()
                        if arm == "tree":
                            winners = score(e, plan, pos, bank)
                            commit(e, plan, pos, bank, plan.leaves[-1])
                            require(e.gpu.hipDeviceSynchronize() == 0, "commit sync")
                            elapsed = time.perf_counter() - start
                            require(
                                [
                                    [winners[j] for j in plan.paths[leaf]]
                                    for leaf in plan.leaves
                                ]
                                == [wa, wb],
                                "tree drift",
                            )
                        else:
                            first = e.forward(pos, a, bank)
                            elapsed = time.perf_counter() - start
                            require(first == wa, "primary drift")
                            if arm == "two":
                                reset()
                                start = time.perf_counter()
                                second = e.forward(pos, b, bank)
                                elapsed += time.perf_counter() - start
                                require(second == wb, "secondary drift")
                        row[arm] = elapsed * 1000
                    timings.append(row)
                reset()
                print(
                    json.dumps(
                        {"pos": pos, "split": split, "nodes": plan.n, "ms": timings}
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    run(parser.parse_args().image)
