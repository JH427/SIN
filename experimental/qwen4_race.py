"""Qwen4 stock control in external llama.cpp Vulkan, not a SIN decoder."""

import argparse
from pathlib import Path

from experimental.vulkan_race import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="stock UD-Q4_K_M first shard")
    p.add_argument("mtp", type=Path, help="separate Q4_K predictor")
    p.add_argument("bin", type=Path, help="directory containing b13097 llama-server")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--widths", type=int, choices=range(1, 6), nargs="+", default=[2])
    args = p.parse_args()
    if args.rounds < 1 or not args.mtp.is_file():
        p.error("need MTP and positive rounds")
    cases = {}
    for width in [0, *args.widths]:
        run(args, width, cases, qwen4_mtp=args.mtp)
