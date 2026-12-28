"""Alternate paired-prompt plain and native NextN on identical raw inputs."""

import argparse
import json
import statistics

from hybrid.pipeline import BPE, LIB, Pipeline, directory, require

PROMPTS = {
    "prose": "Explain the difference between latency and throughput in a GPU inference engine. Give two examples.",
    "code": 'def merge_sorted(left: list[int], right: list[int]) -> list[int]:\n    """Return a sorted list in linear time."""\n    ',
    "sequence": "1, 2, 3, 4, 5, 6, 7, 8, 9,",
}


def run(args):
    with open(args.model, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    with Pipeline(args.model, LIB) as e:
        for name, text in PROMPTS.items():
            ids = bpe.encode(text)
            samples = {"serial": [], "mtp": []}
            for turn in range(args.rounds + 1):
                for mode in list(samples)[:: 1 if turn % 2 == 0 else -1]:
                    r = e.generate(ids, args.tokens, bpe.end, mode)
                    if turn == 0 and mode == "serial":
                        oracle = r["ids"]
                    r.update(
                        turn=turn, case=name, input_ids=ids, match=r["ids"] == oracle
                    )
                    print(json.dumps(r), flush=True)
                    require(r["match"], "mismatch against serial target")
                    if turn:
                        samples[mode].append(r)
            print(
                json.dumps(
                    {
                        "summary": name,
                        "medians": {
                            m: {
                                key: statistics.median(r[key] for r in rows)
                                for key in (
                                    "prefill_ms",
                                    "wall_ms",
                                    "decode_tps",
                                    "hits",
                                    "trials",
                                )
                            }
                            for m, rows in samples.items()
                        },
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--tokens", type=int, default=64)
    args = p.parse_args()
    require(args.rounds > 0, "need timed trials")
    run(args)
