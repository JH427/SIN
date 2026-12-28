"""Compare tiled Qwen4 targets with serial, including poison-replay and stops."""

import argparse
from pathlib import Path

from experimental.hybrid_verify import test
from hybrid.four import Four

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--sidecar")
    p.add_argument("--positions", type=int, choices=[64, 128, 256], default=128)
    args = p.parse_args()
    with Four(args.first, args.second, args.sidecar) as e:
        ids = e.bpe.encode(Path("experimental/research/recurrent.md").read_text())
        test(e, ids[: args.positions], range(2, 17))
