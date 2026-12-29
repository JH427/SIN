"""Stress a full 16-row speculation, including deliberate rejections and stops."""

import json
import sys

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.pipeline import require

from .elastic import attach, fixtures


def run(image):
    info = inspect(image)
    four = info["decoder"] == "four"
    require(
        info["architecture"] in ("qwen35moe", "qwen4exp")
        and info["layout"] == "execution-page-v1",
        "use standard 35B SHNF",
    )
    with chat_engine(image, info, [], 16384 if four else None, 128, True) as (e, bpe):
        ids = bpe.encode(fixtures()["assignments"])[:128]
        e.early_text = e.draft_tail = True
        e.draft_vocab = 65536
        e.min_gap = 0
        expected = e.generate(ids, 96, set(), "serial", tile=128)["ids"]
        e.ops, e.mem, e.verification_banks = attach(e, four)
        for width in (6, 7, 8, 11, 14, 15):
            r = e.generate(ids, 96, set(), "mtp", tile=128, width=width)
            require(r["ids"] == expected, "wide verification drift")
        poisoned = e.generate(ids, 32, set(), "perturb", tile=128, width=15)
        require(
            poisoned["ids"] == expected[:32] and poisoned["hits"] == 0,
            "forced rejection drift",
        )
        stops = sorted({expected.index(token) for token in expected[2:]} - {0, 1})[:8]
        require(len(stops) >= 4, "insufficient distinct stops")
        for index in stops:
            result = e.generate(ids, 96, {expected[index]}, "mtp", tile=128, width=15)
            require(result["ids"] == expected[: index + 1], "stop drift")
        e.enable_prefix_cache()
        e.draft_ramp = 4
        stream = e.stream(ids, 96, set(), "mtp", tile=128, width=4)
        try:
            require(
                [next(stream) for _ in range(21)] == expected[:21],
                "partial stream drift",
            )
        finally:
            stream.close()
        cold = e.generate(ids, 96, set(), "mtp", tile=128, width=4)
        warm = e.generate(ids, 96, set(), "mtp", tile=128, width=4)
        require(
            cold["ids"] == warm["ids"] == expected
            and not cold["reused"]
            and warm["reused"] == 112,
            "restart drift",
        )
        print(
            json.dumps(
                {
                    "arch": info["architecture"],
                    "widths": [6, 7, 8, 11, 14, 15],
                    "poison_trials": poisoned["trials"],
                    "stop_indices": stops,
                    "restart_reused": cold["reused"],
                    "warm_reused": warm["reused"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1])
