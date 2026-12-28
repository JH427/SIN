"""One disposable, loopback-only hybrid server per checkpoint; no model paths in output."""

import json
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


def smoke(path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = build_opener(ProxyHandler({}))

    def fetch(endpoint, obj=None):
        data = json.dumps(obj).encode() if obj is not None else None
        req = Request(
            "http://127.0.0.1:" + str(port) + endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with client.open(req, timeout=120) as response:
            return response.read().decode()

    p = subprocess.Popen(
        [
            "./sin",
            "pipeline",
            path,
            "--serve",
            str(port),
            "--mtp",
            "--width",
            "3",
            "--tile",
            "16",
            "--draft-vocab",
            "65536",
        ]
    )
    try:
        for _ in range(300):
            if p.poll() is not None:
                raise RuntimeError("startup failed")
            try:
                if json.loads(fetch("/health"))["status"] == "ok":
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError("startup timed out")
        model = json.loads(fetch("/v1/models"))["data"][0]
        assert model["meta"]["n_ctx"] == 4096
        text = json.loads(
            fetch(
                "/v1/completions",
                {"prompt": "The capital of France is", "max_tokens": 7},
            )
        )["choices"][0]["text"]
        assert text.strip().startswith("Paris")
        request = {
            "messages": [
                {
                    "role": "user",
                    "content": "Name the capital city of France. Answer with one word.",
                }
            ],
            "max_tokens": 16,
        }
        endpoint = "/v1/chat/completions"
        plain = json.loads(fetch(endpoint, request))["choices"][0]["message"]["content"]
        stream = fetch(endpoint, dict(request, stream=True))
        assert stream.endswith("data: [DONE]\n\n")
        content = "".join(
            json.loads(line[6:])["choices"][0]["delta"].get("content", "")
            for line in stream.splitlines()
            if line.startswith("data: {")
        )
        assert plain == content and "Paris" in plain, (plain, content)
        for bad in [dict(request, tools=[]), dict(request, max_tokens=4097)]:
            try:
                fetch(endpoint, bad)
            except HTTPError as exc:
                assert exc.code == 400
            else:
                raise AssertionError("expected HTTP 400")
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    print(
        json.dumps(
            {
                "context": 4096,
                "completion": text,
                "chat": plain,
                "stream_match": True,
                "negative_checks": 2,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    for model in sys.argv[1:]:
        smoke(model)
