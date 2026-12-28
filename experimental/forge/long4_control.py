"""QSA answer check on a common 2K+ raw history. No throughput claims."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from experimental.vulkan_race import run
from forge.runtime import paths
from hybrid.four import Four
from hybrid.inspect_model import require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("sidecar")
    p.add_argument("bin", type=Path)
    p.add_argument("image")
    a = p.parse_args()
    text = (
        "Ledger entry: the code for Alder is VIOLET.\n"
        + "This ledger entry is unrelated to Alder.\n" * 270
        + "The code for Alder is"
    )
    cases = {}
    run(
        SimpleNamespace(model=a.model, bin=a.bin, rounds=0),
        0,
        cases,
        {"ledger": text},
        qwen4_mtp=a.sidecar,
        count=12,
    )
    ref = cases["ledger"]
    with Four(*paths(a.image), context=4096) as e:
        ids = e.bpe.encode(text)
        require(ids == ref["input_ids"] and 2052 < len(ids) <= 4084, "prompt IDs")
        for mode in ("serial", "mtp", "perturb"):
            e.early_text = True
            e.draft_vocab = 65536
            out = e.generate(ids, 12, e.bpe.end, mode, width=3, tile=16)
            if mode == "serial":
                baseline = out["ids"]
            require(out["ids"] == baseline, "native divergence")
            print(
                json.dumps(
                    {
                        "prompt_tokens": len(ids),
                        "mode": mode,
                        "ids": out["ids"],
                        "same_vulkan": out["ids"] == ref["ids"],
                        "hits": out["hits"],
                        "trials": out["trials"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
