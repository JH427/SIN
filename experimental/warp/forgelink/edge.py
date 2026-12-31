"""Exercise QSA pruning, stale suffixes and explicit-boundary cancellation."""

import argparse
import json

from hybrid.inspect_model import require

from .__main__ import repository


def run(image):
    from forge.runtime import paths
    from hybrid.four import Four

    with Four(*paths(image), context=16384, quad=True) as e:
        e.early_text = e.draft_tail = True
        e.draft_vocab = 65536
        e.min_gap = 1
        ids = e.bpe.encode(repository("edge", 1) * 10)[:2115]
        require(len(ids) == 2115, "short fixture")
        alt = ids.copy()
        alt[2065] += 1
        changed = ids.copy()
        changed[2064] += 1

        def generate(tokens, boundary=None):
            return e.generate(
                tokens, 12, set(), "mtp", tile=128, width=4, prefix_boundary=boundary
            )

        refs = [generate(tokens)["ids"] for tokens in (ids, alt, changed)]
        e.enable_prefix_cache()
        got = []
        for j, expected in [(0, 0), (1, 2064), (0, 2064), (2, 0), (2, 2064)]:
            r = generate((ids, alt, changed)[j], 2064)
            require(r["ids"] == refs[j] and r["reused"] == expected, "branch drift")
            got.append(expected)
        stream = e.stream(
            changed, 12, set(), "mtp", tile=128, width=4, prefix_boundary=2064
        )
        next(stream)
        next(stream)
        stream.close()
        r = generate(changed, 2064)
        require(r["ids"] == refs[2] and not r["reused"], "cancellation")
        print(
            json.dumps(
                {
                    "length": len(ids),
                    "outputs": 12,
                    "restored": got,
                    "after_cancel": r["reused"],
                }
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    run(p.parse_args().image)
