"""Exercise exact prefix hits, successor mismatch and client cancellation."""

import json
import sys

from hybrid.pipeline import BPE, LIB, directory, pipeline_type, require


def run(model):
    with open(model, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
    bpe = BPE(meta)
    tokens = bpe.encode("".join(f"line {i}: a bird on the wire.\n" for i in range(40)))
    prompt = tokens[:100]
    branch = prompt.copy()
    branch[96] += 1
    with pipeline_type(meta)(model, LIB) as e:
        e.draft_vocab = 65536

        def call(ids, mode="mtp"):
            return e.generate(ids, 9, bpe.end, mode, width=3, tile=16)

        ref = call(prompt, "serial")
        other = call(branch, "serial")
        e.enable_prefix_cache()
        for label, ids, expected, reused in [
            ("cold", prompt, ref, 0),
            ("warm", prompt, ref, 96),
            ("changed_boundary", branch, other, 0),
            ("branch_hit", branch, other, 96),
        ]:
            r = call(ids)
            require(r["ids"] == expected["ids"] and r["reused"] == reused, label)
            print(
                json.dumps(
                    {
                        "check": label,
                        "checkpoint_bytes": e.ops.pipeline_snapshot_bytes(),
                        **r,
                    }
                ),
                flush=True,
            )
        stream = e.stream(branch, 9, bpe.end, "mtp", width=3, tile=16)
        next(stream)
        stream.close()
        r = call(branch)
        require(not r["reused"] and r["ids"] == other["ids"], "cancel")
        r = call(branch, "serial")
        require(not r["reused"] and r["ids"] == other["ids"], "predictor mode change")
        print(json.dumps({"cancel": True, "mode_switch": True}), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
