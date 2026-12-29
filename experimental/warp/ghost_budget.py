"""GHOST opportunity screen: replay the same proposals at nearly zero cost.

Diagnostic only. Captured decisions apply to one fixed prompt, not new input.
The trace stays in memory. No training data or model outputs are saved.
"""

import argparse
import hashlib
import json

from experimental.forge.elastic import fixtures
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        e.draft_tail = e.draft_recall = e.early_text = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for name, text in fixtures().items():
            ids = e.bpe.encode(text)[:128]
            measure(e, name, ids)


def measure(e, name, ids):
    reference = e.generate(ids, 128, set(), "serial", tile=128)["ids"]
    baseline = e.forward
    trace = []
    cursor = 0

    def wrapped(pos, tokens, bank, predict=False, score=True):
        nonlocal cursor
        if not predict:
            return baseline(pos, tokens, bank, predict, score)
        require(score, "requires a single prompt tile")
        key = pos, tuple(tokens), bank, int(predict)
        if replay:
            require(cursor < len(trace), "unexpected proposal")
            expected, token, e.gap = trace[cursor]
            cursor += 1
            require(key == expected, "proposal input changed")
            return [token]
        result = baseline(pos, tokens, bank, predict, score)
        trace.append((key, result[0], e.gap))
        return result

    e.forward = wrapped
    try:
        counts = None
        for turn in range(5):
            for replay in (bool(turn % 2), not bool(turn % 2)):
                if not replay:
                    trace.clear()
                cursor = 0
                r = e.generate(ids, 128, set(), "mtp", width=4, tile=128)
                require(
                    r["ids"] == reference and (not replay or cursor == len(trace)),
                    "replay mismatch",
                )
                key = r["hits"], r["trials"], len(trace)
                counts = counts or key
                require(counts == key, "acceptance changed")
                print(
                    json.dumps(
                        {
                            "fixture": name,
                            "turn": turn,
                            "replay": replay,
                            "calls": len(trace),
                            "hits": r["hits"],
                            "trials": r["trials"],
                            "checks": 127 - r["hits"],
                            "wall_ms": r["wall_ms"],
                            "sha256": hashlib.sha256(
                                json.dumps(reference).encode()
                            ).hexdigest(),
                        }
                    ),
                    flush=True,
                )
    finally:
        del e.forward


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    run(parser.parse_args().image)
