"""One client, identical plain-text SSE requests, isolated single-slot servers."""

import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from hybrid.inspect_model import require


def request(client, base, text):
    payload = {
        "prompt": text,
        "temperature": 0,
        "max_tokens": 16,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = Request(
        base + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    parts = []
    first = None
    usage = None
    done = False
    start = time.perf_counter()
    with client.open(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                if value := choice.get("text"):
                    if first is None:
                        first = time.perf_counter()
                    parts.append(value)
    elapsed = time.perf_counter() - start
    require(done and usage and first, "missing SSE data")
    return {
        "text": "".join(parts),
        "first_ms": (first - start) * 1000,
        "wall_ms": elapsed * 1000,
        "prompt": usage["prompt_tokens"],
        "outputs": usage["completion_tokens"],
    }


def run(args, native):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = build_opener(ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_ARG_", "GGML_", "VK_", "MESA_"))
    }
    if native:
        cmd = [
            "./sin",
            "four",
            args.first,
            args.second,
            "--serve",
            str(port),
            "--mtp",
            "--sidecar",
            args.mtp,
            "--width",
            "3",
            "--draft-vocab",
            "65536",
        ]
    else:
        env["LD_LIBRARY_PATH"] = str(args.bin)
        cmd = [
            str(args.bin / "llama-server"),
            "-m",
            args.first,
            "-md",
            args.mtp,
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "4",
            "-ngl",
            "99",
            "-c",
            "2048",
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
            "--device",
            "Vulkan0",
            "-fa",
            "on",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            "on",
            "-ot",
            "per_layer_token_embd=CPU",
        ]
    if native and args.early_text:
        cmd.append("--early-text")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL)
    try:
        for _ in range(240):
            require(proc.poll() is None, "server exited")
            try:
                with client.open(base + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("server did not start")
        for line in Path(__file__).with_name("code.jsonl").read_text().splitlines():
            obj = json.loads(line)
            for turn in range(args.rounds + 1):
                result = request(client, base, obj["prompt"])
                print(
                    json.dumps(
                        dict(
                            case=obj["id"],
                            engine="SIN" if native else "Vulkan",
                            turn=turn,
                            **result,
                        )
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
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("mtp")
    p.add_argument("bin", type=Path)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--early-text", action="store_true")
    args = p.parse_args()
    require(args.rounds > 0, "positive rounds required")
    run(args, False)
    run(args, True)
