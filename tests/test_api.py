"""CPU-only HTTP contract tests: no weights, engine library or external server."""

import http.client
import json
import socket
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

from qwen.api import Handler, parse_call

TEXT = "/v1/completions"
CHAT = "/v1/chat/completions"
USER = {"role": "user", "content": "hello"}
TOOL = {"type": "function", "function": {"name": "read", "parameters": {}}}
CALL = '<tool_call>\n{"name":"read","arguments":{"key":"雪"}}\n</tool_call>'


class Bytes:
    end = frozenset({256})
    ids = dict.fromkeys(
        [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ],
        257,
    )

    def encode(self, text):
        return list(text.encode())

    def decode(self, token):
        return bytes([token])


class Engine:
    name = "cpu-test"
    cfg = SimpleNamespace(ctx=4096, experts=0)
    bpe = Bytes()
    output = b"ok"
    failure = None

    def __init__(self):
        self.requests = []

    def generate(self, ids, count):
        self.requests.append((ids, count))
        yield from self.output[:count]
        if self.failure:
            raise self.failure
        if len(self.output) < count:
            yield 256


class QuietHandler(Handler):
    def log_message(self, *args):
        pass


class Tests(unittest.TestCase):
    def setUp(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        self.addCleanup(server.server_close)
        self.engine = server.engine = Engine()
        self.slot = server.slot = threading.Lock()
        self.address = server.server_address
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def request(self, path, body=None, status=200, **headers):
        conn = http.client.HTTPConnection(*self.address, timeout=5)
        try:
            if body is not None and not isinstance(body, bytes):
                body = json.dumps(body).encode()
            headers.setdefault("Content-Type", "application/json; charset=utf-8")
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            data = response.read()
            # The last response byte can arrive before do_POST's finally
            # releases the model. Synchronize sequential requests without
            # retrying a busy response or waiting on intentional contention.
            if body is not None and response.status != 429:
                self.assertTrue(self.slot.acquire(timeout=2))
                self.slot.release()
            self.assertEqual(response.status, status, data[:300])
            if response.getheader("Content-Type") == "text/event-stream":
                self.assertEqual(status, 200)
                frames = data.split(b"\n\n")
                self.assertEqual(frames[-2:], [b"data: [DONE]", b""])
                for frame in frames[:-2]:
                    self.assertTrue(frame.startswith(b"data: "))
                return [json.loads(frame[6:]) for frame in frames[:-2]]
            self.assertEqual(response.getheader("Content-Type"), "application/json")
            obj = json.loads(data)
            if status != 200:
                self.assertTrue(obj["error"]["message"])
            return obj
        finally:
            conn.close()

    def test_discovery_and_access(self):
        self.assertEqual(self.request("/health", Host="localhost"), {"status": "ok"})
        model = self.request("/v1/models")["data"][0]
        self.assertEqual(model["id"], self.engine.name)
        self.assertEqual(model["meta"]["n_ctx"], self.engine.cfg.ctx)
        for headers in (
            {"Host": "localhost:1@other"},
            {"Origin": ""},
            {"Origin": "null"},
        ):
            self.request("/health", status=403, **headers)
            self.request(TEXT, {}, 403, **headers)
        self.request("/unknown", status=404)
        self.request("/unknown", {}, 404)

    def test_framing(self):
        for header in (
            "Content-Length: 0",
            "Content-Length: 1048577",
            "Content-Length: +2",
            "Content-Length: 2\r\nContent-Length: 2",
            "Content-Length: 2\r\nTransfer-Encoding: chunked",
            "Content-Length: 2\r\nContent-Type: text/plain",
            "Content-Length: 40",  # short read, even though body is valid JSON
            "Content-Length: 14\r\nHost: localhost",
        ):
            with (
                self.subTest(header=header),
                socket.create_connection(self.address, 5) as sock,
            ):
                sock.sendall(
                    (
                        f"POST {TEXT} HTTP/1.1\r\nHost: localhost\r\n"
                        f"Content-Type: application/json\r\n{header}\r\n\r\n"
                        '{"prompt":"x"}'
                    ).encode()
                )
                sock.shutdown(socket.SHUT_WR)
                response = http.client.HTTPResponse(sock)
                response.begin()
                self.assertEqual(response.status, 403 if "Host:" in header else 400)
                self.assertIn("error", json.loads(response.read()))
        valid = b'{"prompt":"x"}'
        self.request(TEXT, valid.ljust(1 << 20))
        self.assertEqual(len(self.engine.requests), 1)

    def test_invalid_requests_never_start_stream(self):
        for body in (
            b"{",
            b"\xff",
            b"[]",
            b'{"prompt":"a","prompt":"b"}',
            b'{"prompt":"a","temperature":1e999}',
            b'{"prompt":"\\ud800"}',
            b"[" * 2000 + b"]" * 2000,
        ):
            self.request(TEXT, body, 400)
        for fields in (
            {"model": "other"},
            {"n": True},
            {"n": 1.0},
            {"n": 2},
            {"stop": ["x"]},
            {"prompt": []},
            {"prompt": ""},
            {"prompt": "x" * 4097, "max_tokens": 1},
            {"max_tokens": False},
            {"max_tokens": 0},
            {"max_tokens": 4097},
            {"max_completion_tokens": 1.5},
            {"stream": "false"},
            {"stream_options": []},
            {"stream_options": {"include_usage": 1}},
        ):
            self.request(TEXT, {"prompt": "x", "stream": True, **fields}, 400)
        for messages in (
            [],
            [None],
            [USER] * 513,
            [dict(USER, content=[])],
            [dict(USER, role="bad")],
            [{"role": "system"}],
            [{"role": "assistant", "tool_calls": [None]}],
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "read", "arguments": "[]"}}],
                }
            ],
        ):
            self.request(CHAT, {"messages": messages, "stream": True}, 400)
        for tools in (
            {},
            [TOOL] * 129,
            [TOOL, TOOL],
            [None],
            [dict(TOOL, function={"name": ""})],
        ):
            self.request(CHAT, {"messages": [USER], "tools": tools}, 400)
        self.assertFalse(self.engine.requests)

    def test_budget_defaults_and_last_position(self):
        result = self.request(TEXT, {"prompt": "x"})
        self.assertEqual(self.engine.requests[-1][1], 128)
        self.assertEqual(result["choices"][0]["text"], "ok")
        self.assertEqual(
            result["usage"],
            {"prompt_tokens": 1, "completion_tokens": 3, "total_tokens": 4},
        )
        body = {
            "prompt": "x" * 4096,
            "max_tokens": 2,
            "max_completion_tokens": 1,
            "stream": True,
        }
        chunks = self.request(TEXT, body)
        self.assertEqual(chunks[0]["choices"][0]["text"], "o")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        self.assertNotIn("usage", chunks[-1])

    def test_horizon_stream_and_history(self):
        self.engine.output = (" \n" + CALL + "\n").encode()
        body = {
            "model": self.engine.name,
            "messages": [{"role": "system", "content": "test"}, USER],
            "tools": [TOOL],
            "stream": True,
            "stream_options": {"include_usage": True},
            "timings_per_token": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.1,
            "seed": 1,
            "top_p": 0.9,
            "top_k": 20,
        }
        chunks = self.request(CHAT, body)
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(
            chunks[-1]["usage"]["completion_tokens"], len(self.engine.output) + 1
        )
        role, delta, end = [c["choices"][0] for c in chunks[:-1]]
        self.assertEqual(role["delta"], {"role": "assistant"})
        self.assertEqual(end["finish_reason"], "tool_calls")
        (call,) = delta["delta"]["tool_calls"]
        self.assertEqual(call.pop("index"), 0)
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(
            call["function"], {"name": "read", "arguments": '{"key":"雪"}'}
        )
        result = self.request(CHAT, dict(body, stream=False))
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "")
        self.assertEqual(
            choice["message"]["tool_calls"][0]["function"], call["function"]
        )
        body["messages"].extend(
            [
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "done"},
            ]
        )
        self.engine.output = "done ✓".encode() + b"\xe2"
        chunks = self.request(CHAT, body)
        text = "".join(
            c["delta"].get("content", "") for ch in chunks for c in ch["choices"]
        )
        self.assertEqual(text, "done ✓�")
        result = self.request(CHAT, dict(body, stream=False))
        self.assertEqual(result["usage"], chunks[-1]["usage"])
        self.assertEqual(result["choices"][0]["message"]["content"], text)
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")

    def test_only_complete_advertised_calls(self):
        for raw in (
            '{"name":"read","arguments":{"a":NaN}}',
            '{"name":"read","arguments":{"a":"\\ud800"}}',
            '{"name":"other","name":"read","arguments":{}}',
            '{"name":"read","arguments":[]}',
            "[" * 2000 + "]" * 2000,
        ):
            self.assertIsNone(parse_call(raw, {"read"}))
        for text in (
            "example " + CALL,
            CALL + "!",
            CALL[:-2],
            CALL.replace("read", "other"),
            CALL[12:-13],
        ):
            self.engine.output = text.encode()
            result = self.request(CHAT, {"messages": [USER], "tools": [TOOL]})
            self.assertEqual(
                result["choices"][0]["message"], {"role": "assistant", "content": text}
            )

    def test_generation_errors_release_slot(self):
        self.engine.failure = ValueError("internal failure details")
        result = self.request(TEXT, {"prompt": "x"}, 500)
        self.assertNotIn("internal", str(result))
        self.engine.failure = RuntimeError("internal failure details")
        chunks = self.request(CHAT, {"messages": [USER], "stream": True})
        self.assertIn("error", chunks[-1])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "error")
        self.assertNotIn("internal", str(chunks))
        self.engine.failure = None
        self.request(TEXT, {"prompt": "x"})

    def test_disconnected_stream_releases_slot(self):
        with patch.object(QuietHandler, "event", side_effect=BrokenPipeError):
            conn = http.client.HTTPConnection(*self.address, timeout=5)
            try:
                conn.request(
                    "POST",
                    TEXT,
                    b'{"prompt":"x","stream":true}',
                    {"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), b"")
            finally:
                conn.close()
        self.request(TEXT, {"prompt": "x"})
        self.assertEqual(len(self.engine.requests), 2)

    def test_concurrent_inference_rejected_discovery_available(self):
        started, resume = threading.Event(), threading.Event()
        generate = self.engine.generate

        def blocking(ids, count):
            started.set()
            if not resume.wait(5):
                raise RuntimeError("test timeout")
            yield from generate(ids, count)

        self.engine.generate = blocking
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(
                self.request, CHAT, {"messages": [USER], "stream": True}
            )
            try:
                self.assertTrue(started.wait(5))
                self.request(TEXT, {"prompt": "x"}, 429)
                self.request("/health")
                self.request("/v1/models")
            finally:
                resume.set()
            first.result()
        self.request(TEXT, {"prompt": "x"})
        self.assertEqual(len(self.engine.requests), 2)
