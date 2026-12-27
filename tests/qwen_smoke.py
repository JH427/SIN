"""Requires the local Qwen3-0.6B Q4_0 snapshot and gfx1151."""

import http.client
import json
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from qwen.api import Handler, parse_call
from qwen.engine import Engine
from qwen.gguf import GGUF

path = Path(sys.argv[1])
with path.open("rb") as src, tempfile.TemporaryFile() as truncated:
    truncated.write(src.read(128))
    truncated.flush()
    try:
        GGUF(truncated, 512)
    except ValueError:
        pass
    else:
        raise AssertionError("GGUF truncation accepted")
print("PASS truncated metadata rejected")

prompt = "The capital of France is"
for fresh in (True, False):
    model = Engine(path, 512, retune=fresh)
    assert model.bpe.encode("héllo 世界\n2+2= 42") == [
        71,
        18503,
        385,
        220,
        99489,
        198,
        17,
        10,
        17,
        28,
        220,
        19,
        17,
    ]
    ids = model.bpe.encode(prompt)
    assert ids == [785, 6722, 315, 9625, 374]
    assert list(model.generate(ids, 5)) == [12095, 13, 576, 6722, 315]
    assert list(model.generate(model.bpe.encode("The capital of Japan is"), 1)) != [
        12095
    ]
    assert list(model.generate(ids, 5)) == [12095, 13, 576, 6722, 315]
    if fresh:
        stamp = model.profile_path.stat().st_mtime_ns
        model.close()
    else:
        assert model.profile_path.stat().st_mtime_ns == stamp
print("PASS multilingual BPE, forced tuning, cached profile and KV reset")

with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
    server.engine = model
    server.slot = threading.Lock()
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:

        def request(path, body=None, status=200):
            c = http.client.HTTPConnection(*server.server_address, timeout=20)
            try:
                c.request(
                    "GET" if body is None else "POST",
                    path,
                    None if body is None else json.dumps(body),
                    {"Content-Type": "application/json"},
                )
                r = c.getresponse()
                data = r.read()
                assert r.status == status, (r.status, data)
                if data.startswith(b"data:"):
                    assert data.endswith(b"data: [DONE]\n\n")
                    return [
                        json.loads(x[6:])
                        for x in data.splitlines()
                        if x.startswith(b"data: {")
                    ]
                return json.loads(data)
            finally:
                c.close()

        assert request("/health")["status"] == "ok"
        assert request("/v1/models")["data"][0]["id"] == model.name
        assert (
            request("/v1/completions", dict(prompt=prompt, max_tokens=2))["choices"][0][
                "text"
            ]
            == " Paris."
        )
        url = "/v1/chat/completions"
        chat = dict(
            messages=[
                dict(
                    role="user",
                    content="What is the capital of France? Answer with one word.",
                )
            ],
            max_tokens=16,
        )
        first = request(url, chat)
        assert first["choices"][0]["message"]["content"] == "Paris"
        chunks = request(
            url, dict(chat, stream=True, stream_options={"include_usage": True})
        )
        assert chunks[-1]["usage"] == first["usage"]
        assert (
            "".join(
                c["delta"].get("content", "") for ch in chunks for c in ch["choices"]
            )
            == "Paris"
        )
        request(url, dict(chat, model="wrong"), 400)
        request(url, dict(chat, max_tokens=9999), 400)
        with server.slot:
            request(url, chat, 429)
        assert parse_call('{"name":"wrong","arguments":{}}', {"read_file"}) is None
        assert parse_call('{"name":"read_file","arguments":{}}', {"read_file"})
        print(
            "PASS loopback discovery, completion, chat, SSE, usage, validation, busy and tool allowlist"
        )
    finally:
        server.shutdown()
        thread.join()
        model.close()
