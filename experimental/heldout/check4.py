"""Replay early emission vs archived normal MTP IDs; also close mid-prefill."""

import argparse
import json
from pathlib import Path

from hybrid.four import Four
from hybrid.inspect_model import require


def check(args):
    records = Path(__file__).resolve().parents[1] / "stock" / "cohort4.jsonl"
    tested = 0
    with Four(args.first, args.second, args.mtp) as e:
        e.draft_vocab = 65536
        e.early_text = True
        for line in records.read_text().splitlines():
            r = json.loads(line)
            if r["engine"] != "SIN" or r["turn"] != 1 or r["width"] != 3:
                continue
            ids = r["input_ids"]
            stream = e.stream(ids, 16, e.bpe.end, "mtp", width=3, tile=16)
            try:
                require(next(stream) == r["ids"][0], "first ID mismatch")
            finally:
                stream.close()
            actual = e.generate(ids, 16, e.bpe.end, "mtp", width=3, tile=16)
            require(actual["ids"] == r["ids"], "continuation mismatch")
            tested += 1
    require(tested == 30, "incomplete cohort")
    print(json.dumps({"matches": tested, "early_closes": tested}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("mtp")
    check(p.parse_args())
