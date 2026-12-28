"""Run isolated llama.cpp controls against the exact inputs from hybrid_race."""

import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from experimental.hybrid_race import PROMPTS
from hybrid.inspect_model import require


def run(args, width, cases, prompts=PROMPTS):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))

    def post(path, **kw):
        data = json.dumps(kw).encode()
        req = Request(
            base + "/" + path, data=data, headers={"Content-Type": "application/json"}
        )
        with client.open(req, timeout=60) as response:
            return json.load(response)

    extra = (
        ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(width)] if width else []
    )
    proc = subprocess.Popen(
        [
            str(args.bin / "llama-server"),
            "-m",
            args.model,
            "-ngl",
            "99",
            "-c",
            "512",
            "--no-warmup",
            "-np",
            "1",
            "--no-cache-prompt",
            "--cache-ram",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-lv",
            "4",
            *extra,
        ],
        env=dict(os.environ, LD_LIBRARY_PATH=str(args.bin)),
        stdout=subprocess.DEVNULL,
    )
    try:
        for _ in range(180):
            require(proc.poll() is None, "server exited")
            try:
                with client.open(base + "/health", timeout=2) as response:
                    response.read()
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("server failed to start")
        for case, text in prompts.items():
            ids = post("tokenize", content=text, add_special=False)["tokens"]
            reference = cases[case]["ids"]
            require(
                ids == cases[case]["input_ids"] and 1 <= len(reference) <= 64,
                "requires matching input and up to 64 outputs",
            )
            for turn in range(args.rounds + 1):
                start = time.perf_counter()
                o = post(
                    "completion",
                    prompt=ids,
                    n_predict=64,
                    temperature=0,
                    cache_prompt=False,
                    return_tokens=True,
                )
                wall = time.perf_counter() - start
                t = o["timings"]
                require(
                    t["cache_n"] == 0
                    and t["prompt_n"] == len(ids)
                    and 1 <= len(o["tokens"]) <= 64,
                    "unexpected lengths or cache",
                )
                print(
                    json.dumps(
                        {
                            "case": case,
                            "width": width,
                            "turn": turn,
                            "timings": t,
                            "same": reference == o["tokens"],
                            "ids": o["tokens"],
                            "client": wall,
                        }
                    ),
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("bin", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--widths", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = p.parse_args()
    with args.records.open() as f:
        cases = {x["case"]: x for x in map(json.loads, f) if x.get("mode") == "serial"}
    for width in args.widths:
        run(args, width, cases)
