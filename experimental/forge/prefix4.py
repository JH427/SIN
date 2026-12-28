"""Single-session Qwen4 prefix cache: branch, wrap, cancellation and QSA checks."""

import argparse
import json
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four, require


def run(path, ctx, tile=16):
    with Four(*paths(path), context=ctx, wide=tile > 16, span=tile > 128) as e:
        e.early_text = True
        e.draft_vocab = 65536
        e.draft_tail = True
        seed = e.bpe.encode(Path("experimental/research/recurrent.md").read_text())
        ids = seed * 5

        def call(tokens, count=8, mode="mtp"):
            return e.generate(tokens, count, e.bpe.end, mode, tile=tile, width=4)

        e.enable_prefix_cache()

        def emit(label, r):
            print(
                json.dumps(
                    {
                        "case": label,
                        "ctx": ctx,
                        "tile": tile,
                        "snapshot_bytes": e.ops.four_snapshot_bytes(),
                        **{
                            k: r[k]
                            for k in (
                                "ids",
                                "reused",
                                "hits",
                                "trials",
                                "prefill_ms",
                                "wall_ms",
                            )
                        },
                    }
                ),
                flush=True,
            )

        short = ids[:100]
        changed = short.copy()
        changed[96] += 1
        length = 1032 if tile > 128 else 264 if tile > 16 else 40

        def wrap():
            return e.generate(short, length, set(), "mtp", tile=tile, width=4)

        cold = wrap()
        require(not cold["reused"] and len(cold["ids"]) == length, "need ring wrap")
        emit("wrap-cold", cold)
        warm = wrap()
        require(warm["ids"] == cold["ids"] and warm["reused"] == 96, "ring wrap")
        emit("wrap-hit", warm)
        miss = call(changed)
        require(not miss["reused"], "successor mismatch")
        emit("successor-miss", miss)
        stream = e.stream(changed, 8, e.bpe.end, "mtp", tile=tile, width=4)
        next(stream)
        stream.close()
        retry = call(changed)
        require(not retry["reused"] and retry["ids"] == miss["ids"], "cancel")
        emit("cancel-miss", retry)
        serial = call(changed, mode="serial")
        require(not serial["reused"] and serial["ids"] == miss["ids"], "mode")
        emit("mode-miss", serial)
        # Seed a new branch and compare a longer follow-up with cold generation.
        n = 4051 if ctx > 4096 else 1003
        prompt = ids[:n]
        follow = ids[: n + 19]
        require(len(follow) == n + 19, "fixture too short")
        base = call(follow)
        emit("follow-cold", base)
        e.cached = None
        first = call(prompt)
        emit("seed", first)
        hit = call(follow)
        require(
            hit["reused"] == n - n % 16
            and hit["ids"] == base["ids"]
            and (hit["hits"], hit["trials"]) == (base["hits"], base["trials"]),
            "changed suffix",
        )
        emit("follow-hit", hit)
        for _ in range(5):
            r = call(follow)
            require(
                r["reused"] == len(follow) // 16 * 16 and r["ids"] == base["ids"],
                "exact repeat",
            )
            emit("repeat-hit", r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--ctx", type=int, choices=(2048, 16384), default=16384)
    p.add_argument("--tile", type=int, choices=(16, 32, 64, 128, 256, 512), default=16)
    a = p.parse_args()
    run(a.image, a.ctx, a.tile)
