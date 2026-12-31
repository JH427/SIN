"""Read 256 evenly spaced pairs, publishing only aggregate byte counts."""

import json
import sys

from forge.io import check, manifest

from .study import PAIR, study


def sample(path):
    with open(path, "rb") as f:
        m = manifest(f)
        check(
            m
            and m["architecture"] == "qwen4exp"
            and m["layout"] == "execution-page-v1",
            "expected standard Qwen4 SHNF",
        )
        p = m["parts"][0]
        (row,) = (r for r in p["rows"] if r[0] == "output.weight")
        check(row[4] == 8 and row[3] == 124160 * PAIR, "expected Q8 head")
        buf = bytearray()
        for i in range(256):
            f.seek(p["offset"] + row[5] + (124159 * i // 255) * PAIR)
            buf.extend(f.read(PAIR))
        check(len(buf) == 256 * PAIR, "short read")
        print(json.dumps(study(bytes(buf))))


if __name__ == "__main__":
    sample(sys.argv[1])
