"""Qwen4 30-task code check: warmed single pairs, not a promotion cohort."""

import argparse
import json
from pathlib import Path

from experimental.vulkan_race import run
from hybrid.four import Four
from hybrid.inspect_model import require


def race(args):
    prompts = {}
    for line in Path(__file__).with_name("code.jsonl").read_text().splitlines():
        obj = json.loads(line)
        prompts[obj["id"]] = obj["prompt"]
    require(len(prompts) == 30, "expected 30 tasks")
    with Four(args.model, args.second, args.mtp) as e:
        e.draft_vocab = 65536
        for index, (case, text) in enumerate(prompts.items()):
            ids = e.bpe.encode(text)
            expected = None
            for turn in range(args.rounds + 1):
                for width in [0, 3] if (turn + index) % 2 == 0 else [3, 0]:
                    r = e.generate(
                        ids,
                        16,
                        e.bpe.end,
                        "mtp" if width else "serial",
                        width=width or 1,
                        tile=16,
                    )
                    if expected is None:
                        expected = r["ids"]
                    require(expected == r["ids"], "SIN divergence")
                    print(
                        json.dumps(
                            dict(r, engine="SIN", case=case, turn=turn, input_ids=ids)
                        ),
                        flush=True,
                    )
    cases = {}
    for width in (0, 4):
        run(args, width, cases, prompts, qwen4_mtp=args.mtp, count=16)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("second")
    p.add_argument("mtp", type=Path)
    p.add_argument("bin", type=Path)
    p.add_argument("--rounds", type=int, default=1)
    args = p.parse_args()
    require(args.rounds > 0, "positive rounds required")
    race(args)
