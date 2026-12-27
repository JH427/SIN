"""Local, sequential greedy comparison. External binary is test-only."""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

from .engine import Engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "reference", type=Path, help="llama.cpp Vulkan binary directory"
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = args.model.resolve()
    reference = args.reference.resolve()
    env = dict(os.environ, LD_LIBRARY_PATH=str(reference))

    def invoke(tool, *opts):
        return subprocess.run(
            [reference / tool, "-m", model, *opts],
            capture_output=True,
            check=True,
            env=env,
            timeout=240,
        )

    e = Engine(model, 512)
    prompt = "The capital of France is"
    ids = e.bpe.encode(prompt)
    examples = [
        prompt,
        "Hello world!",
        "def fib(n):\n    return n + 123",
        "héllo 世界\n2+2= 42",
        "A test...  That's it!",
        "你好，世界！🌍",
    ]
    for s in examples:
        ref = json.loads(invoke("llama-tokenize", "-p", s, "--ids", "--no-bos").stdout)
        if e.bpe.encode(s) != ref:
            raise ValueError(("tokenizer", s, e.bpe.encode(s), ref))
    print("Tokenizer matches:", len(examples), flush=True)

    def ours(s, count):
        t = list(e.generate(e.bpe.encode(s), count))
        text = b"".join(e.bpe.decode(i) for i in t if i not in e.bpe.end).decode(
            errors="replace"
        )
        return dict(text=text, **e.metrics)

    def theirs(s, count):
        proc = invoke(
            "llama-completion",
            "--verbose",
            "-ngl",
            "99",
            "-p",
            s,
            "-n",
            str(count),
            "--temp",
            "0",
            "--no-conversation",
            "--no-display-prompt",
            "-c",
            "512",
        )
        log = proc.stderr.decode(errors="replace")
        if (
            "using device Vulkan0" not in log
            or f"offloaded {e.cfg.layers + 1}/{e.cfg.layers + 1} layers" not in log
        ):
            raise ValueError("not fully offloaded")
        pre = re.findall(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", log)
        dec = re.findall(r"print:\s+eval time =\s+([\d.]+) ms /\s+(\d+) runs", log)
        ms, n = dec[-1]
        return {
            "text": proc.stdout.decode(errors="replace").rstrip("\n"),
            "prompt": int(pre[-1][1]),
            "generated": int(n) + 1,
            "prefill_ms": float(pre[-1][0]),
            "decode_tps": 1000 * int(n) / float(ms),
        }

    records = []
    # Warm both paths. llama-completion reopens the same model once per trial;
    # load/setup excluded by its internal performance counters.
    for i in range(args.rounds + 1):
        result = {}
        for name, fn in [("sin", ours), ("llama", theirs)][
            :: 1 if i % 2 == 0 else -1
        ]:
            r = fn(prompt, args.count)
            if (r["prompt"], r["generated"]) != (len(ids), args.count):
                raise ValueError(r)
            result[name] = r
        result["match"] = (
            result["sin"]["text"].rstrip("\n") == result["llama"]["text"]
        )
        records.append(result)
        print(i, result, flush=True)
    extra = []
    for s in ["Once upon a time", "The opposite of hot is", "The capital of Japan is"]:
        a = ours(s, 8)["text"]
        b = theirs(s, 8)["text"]
        extra.append(
            {"prompt": s, "sin": a, "llama": b, "match": a.rstrip("\n") == b}
        )
    summary = {
        name: {
            field: statistics.median(r[name][field] for r in records[1:])
            for field in ("prefill_ms", "decode_tps")
        }
        for name in ["sin", "llama"]
    }
    e.close()
    with model.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    args.out.write_text(
        json.dumps(
            {
                "model": model.name,
                "sha256": sha,
                "profile": json.loads(e.profile_path.read_text()),
                "reference": str(reference),
                "prompt": prompt,
                "context": 512,
                "temperature": 0,
                "tokenizer": examples,
                "warmup": records[0],
                "rounds": records[1:],
                "extra": extra,
                "median": summary,
            },
            indent=2,
        )
    )
    print(summary, extra, flush=True)


if __name__ == "__main__":
    main()
