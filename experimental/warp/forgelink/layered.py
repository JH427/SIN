"""Two-deep hybrid prefix test against independently reset serial greedy output."""

import argparse
import json

from hybrid.pipeline import Pipeline, Pipeline27, require


def run(model, dense):
    engine = (Pipeline27 if dense else Pipeline)(model)
    engine.wide = engine.quad = True
    with engine as e:
        e.draft_vocab = 65536
        e.early_text = True
        ids = list(range(100, 355))
        alt = ids.copy()
        alt[161] += 9
        changed = ids.copy()
        changed[160] += 7
        prompts = [ids, alt, changed, ids + list(range(128))]
        refs = [e.generate(p, 12, set(), "serial", tile=128)["ids"] for p in prompts]
        e.enable_prefix_cache()
        e.enable_forgelink()
        opts = {"layered": True, "prefix_boundary": 160, "width": 3, "tile": 128}
        reused = []
        for j, at in ((0, 0), (3, 240), (1, 160), (0, 160), (2, 0), (2, 240)):
            r = e.generate(prompts[j], 12, set(), "mtp", **opts)
            require(r["ids"] == refs[j] and r["reused"] == at, "layered mismatch")
            reused.append(at)
        stream = e.stream(changed, 12, set(), "mtp", **opts)
        next(stream)
        next(stream)
        stream.close()
        r = e.generate(changed, 12, set(), "mtp", **opts)
        require(not r["reused"] and r["ids"] == refs[2], "cancel mismatch")
        print(
            json.dumps(
                {
                    "dense": dense,
                    "outputs": 12,
                    "restored": reused,
                    "restart": r["reused"],
                    "extra_bytes": e.ops.pipeline_snapshot_bytes(),
                }
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--dense", action="store_true")
    a = p.parse_args()
    run(a.model, a.dense)
