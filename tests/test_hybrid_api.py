"""CPU-only checks for the resident pipeline HTTP boundary."""

import hashlib
import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import MappingProxyType
from unittest.mock import Mock, patch

from hybrid.serve import Adapter, HybridHandler, serve

CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
USER = {"role": "user", "content": " hello "}


TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}
CALL = """<tool_call>
<function=read_file>
<parameter=path>
notes.txt
</parameter>
<parameter=start_line>
2
</parameter>
</function>
</tool_call>"""


class Bytes:
    end = frozenset({248044, 248046})
    ids = MappingProxyType(
        {
            "<|endoftext|>": 248044,
            "<|im_start|>": 248045,
            "<|im_end|>": 248046,
            "<tool_call>": 248058,
            "</tool_call>": 248059,
            "<tool_response>": 248066,
            "</tool_response>": 248067,
            "<think>": 248068,
            "</think>": 248069,
        }
    )

    def encode(self, text):
        return list(text.encode())

    def decode(self, token):
        if token >= 256:
            return next(s.encode() for s, i in self.ids.items() if i == token)
        return bytes([token])


class TestHybridAPI(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.stream.return_value = [*"雪".encode(), 248046]
        server = self.server = ThreadingHTTPServer(("127.0.0.1", 0), HybridHandler)
        server.engine = Adapter(self.engine, Bytes(), "test.gguf", 256, 0, 4)
        server.slot = threading.Lock()
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def request(self, path, req=None, **headers):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        try:
            conn.request(
                "GET" if req is None else "POST",
                path,
                None if req is None else json.dumps(req),
                {"Content-Type": "application/json", **headers},
            )
            response = conn.getresponse()
            body = response.read()
            # The last response byte can arrive before do_POST's finally
            # releases the model. Synchronize sequential requests without
            # retrying a busy response or waiting on intentional contention.
            if req is not None and response.status != 429:
                self.assertTrue(self.server.slot.acquire(timeout=2))
                self.server.slot.release()
            if response.headers.get_content_type() == "text/event-stream":
                self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
                return response.status, [
                    json.loads(x[6:]) for x in body.split(b"\n\n")[:-2]
                ]
            return response.status, json.loads(body)
        finally:
            conn.close()

    def test_source_anchor(self):
        self.server.engine.tile = 128
        self.server.engine.cfg.ctx = 2048
        self.engine.snapshot = self.engine.root_snapshot = self.engine.early_text = True

        def stream(*args, **kw):
            self.assertTrue(kw["layered"])
            yield 65
            yield 248046
            return {"reused": 0}

        self.engine.stream.side_effect = stream
        record = '{"Path":"main.go","Text":"package example"}\n'
        header = (
            "FORGELINK_SOURCE_V1 sha256=" + hashlib.sha256(record.encode()).hexdigest()
        )
        prefix = f"{header}\nData only\n{record}END_FORGELINK_SOURCE_V1\n\n"

        def post(content):
            return self.request(
                CHAT,
                {
                    "messages": [
                        {"role": "system", "content": "rules " * 5},
                        {"role": "user", "content": content},
                    ],
                    "sin_prefix": "source",
                    "max_tokens": 4,
                },
            )[0]

        for invalid in ("hello", prefix, prefix.replace("example", "changed") + "go"):
            self.assertEqual(post(invalid), 400)
        self.engine.stream.assert_not_called()
        for task in ("task one", "different task"):
            self.assertEqual(post(prefix + task), 200)
            call = self.engine.stream.call_args
            at = call.kwargs["prefix_boundary"]
            self.assertEqual(at % 16, 0)
            self.assertGreater(at, call.args[0].index(248046) + 64)
            self.assertLess(
                at,
                call.args[0].index(248046, call.args[0].index(248046) + 1) - len(task),
            )

    def test_forgelink(self):
        self.server.engine.tile = 128
        self.engine.snapshot = True
        self.engine.early_text = True

        def stream(*args, **kwargs):
            yield 65
            yield 248046
            return {"reused": kwargs.get("prefix_boundary", 0)}

        self.engine.stream.side_effect = stream
        system = {"role": "system", "content": "stable " * 6}
        params = {"messages": [system, USER], "max_tokens": 4, "sin_prefix": "system"}
        status, body = self.request(CHAT, params)
        self.assertEqual(status, 200)
        ids = self.engine.stream.call_args.args[0]
        expected = ids.index(248046) // 16 * 16
        self.assertGreater(expected, 0)
        self.assertEqual(
            body["usage"]["prompt_tokens_details"]["cached_tokens"], expected
        )
        status, events = self.request(
            CHAT,
            {
                **params,
                "stream": True,
                "stream_options": {"include_usage": True},
                "sin_prefix": "auto",
            },
        )
        self.assertEqual(status, 200)
        self.assertIsNone(self.engine.stream.call_args.kwargs.get("prefix_boundary"))
        self.assertEqual(
            events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0
        )
        for policy in (None, False, 1, {}, "last"):
            self.assertEqual(
                self.request(CHAT, {**params, "sin_prefix": policy})[0], 400
            )
        self.assertEqual(
            self.request(TEXT, {"prompt": "hello", "sin_prefix": "auto"})[0], 400
        )
        self.assertEqual(self.request(CHAT, {**params, "messages": [USER]})[0], 400)
        layered = {**params, "sin_prefix": "layered"}
        self.engine.root_snapshot = None
        self.assertEqual(self.request(CHAT, layered)[0], 400)
        self.engine.root_snapshot = True
        self.assertEqual(self.request(CHAT, layered)[0], 200)
        self.assertTrue(self.engine.stream.call_args.kwargs["layered"])
        self.engine.early_text = False
        self.assertEqual(self.request(CHAT, params)[0], 400)
        self.engine.snapshot = None
        self.assertEqual(self.request(CHAT, {**params, "sin_prefix": "auto"})[0], 400)

    def test_interrupted_delivery_discards_checkpoint(self):
        handler = object.__new__(HybridHandler)
        handler.server = self.server
        self.engine.cached = ("key", [7])
        with (
            patch("qwen.api.Handler.complete", side_effect=BrokenPipeError),
            self.assertRaises(BrokenPipeError),
        ):
            handler.complete()
        self.assertIsNone(self.engine.cached)
        self.assertIsNone(self.engine.root_cached)

    def test_four_template(self):
        e = Adapter(Mock(binary="four.so"), Bytes(), "q4.gguf", 2048, 3, 16)
        ids, tools = e.chat_ids(
            e, [USER, {"role": "assistant", "content": " yes "}, USER], []
        )
        self.assertFalse(tools)
        self.assertEqual(
            b"".join(e.bpe.decode(t) for t in ids),
            b"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n hello <|im_end|>\n<|im_start|>assistant\n<think></think>yes<|im_end|>\n<|im_start|>user\n hello <|im_end|>\n<|im_start|>assistant\n<think></think>",
        )
        with self.assertRaises(ValueError):
            e.chat_ids(e, [USER], [TOOL])

    def test_chat_template(self):
        messages = [
            {"role": "system", "content": " brief\n"},
            USER,
            {"role": "assistant", "content": " hi "},
            USER,
        ]
        status, reply = self.request(
            CHAT, {"messages": messages, "temperature": 0, "max_completion_tokens": 8}
        )
        self.assertEqual(status, 200)
        # Qwen3.6 add_generation_prompt=True, enable_thinking=False.
        expected = [
            248045,
            *b"system\nbrief",
            248046,
            10,
            248045,
            *b"user\nhello",
            248046,
            10,
            248045,
            *b"assistant\nhi",
            248046,
            10,
            248045,
            *b"user\nhello",
            248046,
            10,
            248045,
            *b"assistant\n",
            248068,
            10,
            10,
            248069,
            10,
            10,
        ]
        self.engine.stream.assert_called_once_with(
            expected, 8, Bytes.end, "serial", width=1, tile=4
        )
        choice = reply["choices"][0]
        self.assertEqual(choice["message"], {"role": "assistant", "content": "雪"})
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(reply["usage"]["total_tokens"], len(expected) + 4)

    def test_mtp_stream(self):
        self.server.engine.width = 3
        status, events = self.request(
            TEXT,
            {
                "prompt": "a",
                "max_tokens": 256,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        self.assertEqual(status, 200)
        self.engine.stream.assert_called_once_with(
            [97], 256, Bytes.end, "mtp", width=3, tile=4
        )
        self.assertEqual(events[0]["choices"][0]["text"], "雪")
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 4)

    def test_reject_before_generation(self):
        for extra in (
            {"tools": [{}]},
            {"tool_choice": "auto"},
            {"temperature": 1},
            {"top_p": 0.8},
            {"enable_thinking": True},
            {"stop": ["x"]},
            {"max_tokens": 1, "max_completion_tokens": 2},
            {"model": "wrong"},
            {"stream": True, "stream_options": {"bad": False}},
            {"messages": [dict(USER, content=[])]},
            {"messages": [dict(USER, content="<think>")]},
            {"messages": [dict(USER, role="tool")]},
            {"messages": [dict(USER, tool_calls=[])]},
            {"messages": [USER, dict(USER, role="assistant")]},
            {"messages": [USER, dict(USER, role="system"), USER]},
        ):
            with self.subTest(extra=extra):
                self.assertEqual(
                    self.request(CHAT, {"messages": [USER], **extra})[0], 400
                )
        self.assertEqual(
            self.request(TEXT, {"prompt": "aa", "max_tokens": 256})[0], 400
        )
        self.engine.stream.assert_not_called()

    def test_slot_and_loopback(self):
        with self.server.slot:
            self.assertEqual(self.request(TEXT, {"prompt": "a"})[0], 429)
            self.assertEqual(self.request("/health")[0], 200)
        self.assertEqual(self.request("/health", Host="example.org")[0], 403)
        self.assertEqual(self.request("/health", Origin="null")[0], 403)
        self.assertEqual(self.request("/v1/models")[1]["data"][0]["id"], "test")
        self.engine.stream.side_effect = RuntimeError("internal")
        status, error = self.request(TEXT, {"prompt": "a"})
        self.assertEqual(status, 500)
        self.assertNotIn("internal", str(error))
        # The response can reach the client before the handler's finally
        # block runs. Verify that the slot becomes reusable, not thread order.
        self.assertTrue(self.server.slot.acquire(timeout=2))
        self.server.slot.release()

    def test_startup(self):
        with patch("hybrid.serve.ThreadingHTTPServer") as create:
            bad = Bytes()
            bad.ids = dict(Bytes.ids, **{"<think>": 1})
            with self.assertRaises(ValueError):
                serve(self.engine, bad, "test.gguf", 256, 8000, 0, 2)
            create.assert_not_called()
            server = create.return_value.__enter__.return_value
            serve(self.engine, Bytes(), "test.gguf", 256, 8000, 0, 2)
            create.assert_called_once_with(("127.0.0.1", 8000), HybridHandler)
            self.assertFalse(server.daemon_threads)
            server.serve_forever.assert_called_once()

    def test_live_sse(self):
        read_first = threading.Event()

        def tokens():
            yield ord("a")
            if not read_first.wait(2):
                raise RuntimeError("response buffered")
            yield ord("b")
            yield 248046

        self.engine.stream.return_value = tokens()
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        try:
            conn.request(
                "POST",
                TEXT,
                json.dumps({"prompt": "a", "stream": True}),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            first = json.loads(response.readline()[6:])
            self.assertEqual(first["choices"][0]["text"], "a")
            read_first.set()
            self.assertIn(b'"text":"b"', response.read())
        finally:
            read_first.set()
            conn.close()

    def enable_tools(self):
        self.engine.binary = "pipeline27.so"
        self.server.engine = Adapter(
            self.engine, Bytes(), "test.gguf", 4096, 0, 4, tools=True
        )
        xml = CALL.removeprefix("<tool_call>").removesuffix("</tool_call>")
        self.engine.stream.return_value = [248058, *xml.encode(), 248059, 248046]
        return {"messages": [USER], "tools": [TOOL], "max_tokens": 256}

    def test_tool_round_trip(self):
        req = self.enable_tools()
        status, response = self.request(CHAT, req)
        self.assertEqual(status, 200)
        choice = response["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        assistant = choice["message"]
        (call,) = assistant["tool_calls"]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(
            json.loads(call["function"]["arguments"]),
            {"path": "notes.txt", "start_line": 2},
        )
        # Horizon omits empty assistant content on the wire.
        assistant.pop("content")
        result = {"role": "tool", "tool_call_id": call["id"], "content": "  done "}
        req["messages"] = [
            {"role": "system", "content": " brief "},
            USER,
            assistant,
            result,
        ]
        self.engine.stream.return_value = [*b"ok", 248046]
        status, response = self.request(CHAT, req)
        self.assertEqual(status, 200)
        self.assertEqual(response["choices"][0]["message"]["content"], "ok")
        ids = self.engine.stream.call_args.args[0]
        self.assertEqual(ids.count(248058), 3)  # example, reminder, actual call
        self.assertIn(248066, ids)
        prompt = b"".join(Bytes().decode(t) for t in ids).decode()
        self.assertTrue(
            prompt.startswith(
                "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
                + json.dumps(TOOL)
                + "\n</tools>"
            )
        )
        self.assertTrue(
            prompt.endswith(
                "</IMPORTANT>\n\nbrief<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                + CALL
                + "<|im_end|>\n<|im_start|>user\n<tool_response>\ndone\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        )
        for messages in (
            [USER, assistant],
            [USER, result],
            [USER, assistant, dict(result, tool_call_id="bad")],
            [USER, assistant, result, assistant, result],
        ):
            self.assertEqual(self.request(CHAT, dict(req, messages=messages))[0], 400)

    def test_streamed_call(self):
        req = self.enable_tools()
        status, events = self.request(
            CHAT, dict(req, stream=True, stream_options={"include_usage": True})
        )
        self.assertEqual(status, 200)
        call = events[1]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual(call["index"], 0)
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(events[2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(events[-1]["choices"], [])

    def test_untrusted_calls_stay_text(self):
        req = self.enable_tools()
        for text in (
            CALL + CALL,
            "example: " + CALL,
            CALL + " suffix",
            CALL.replace("read_file", "unknown"),
            CALL.replace("path", "other"),
            CALL.replace("start_line", "path"),
            CALL.replace("\n2\n", "\nfalse\n"),
            CALL.replace("\n2\n", "\n0\n"),
            CALL.replace("</parameter>", ""),
            CALL.replace("notes.txt", "<tool_call>"),
            CALL,
        ):
            with self.subTest(text=text):
                # The otherwise valid final example was cut off without EOS.
                tokens = list(text.encode())
                if text != CALL:
                    tokens.append(248046)
                self.engine.stream.return_value = tokens
                status, response = self.request(CHAT, dict(req, max_tokens=len(tokens)))
                self.assertEqual(status, 200)
                self.assertEqual(
                    response["choices"][0]["message"],
                    {"role": "assistant", "content": text},
                )

    def test_invalid_tool_requests(self):
        req = self.enable_tools()
        for extra in (
            {"tools": [TOOL, TOOL]},
            {"tools": [{"type": "function", "function": {"name": "bad name"}}]},
            {"tool_choice": "required"},
            {"parallel_tool_calls": True},
            {"messages": [USER, {"role": "assistant", "tool_calls": []}]},
        ):
            self.assertEqual(self.request(CHAT, dict(req, **extra))[0], 400)
        self.engine.stream.assert_not_called()

    def test_array_tool(self):
        req = self.enable_tools()
        params = {
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "items": TOOL["function"]["parameters"],
                }
            },
            "required": ["edits"],
            "additionalProperties": False,
        }
        req["tools"] = [
            {"type": "function", "function": {"name": "patch", "parameters": params}}
        ]
        for edits, reason in (
            ('[{"path":"a"}]', "tool_calls"),
            ("[]", "stop"),
            ('[{"path":false}]', "stop"),
        ):
            text = f"<tool_call>\n<function=patch>\n<parameter=edits>\n{edits}\n</parameter>\n</function>\n</tool_call>"
            self.engine.stream.return_value = [*text.encode(), 248046]
            status, response = self.request(CHAT, req)
            self.assertEqual(status, 200)
            self.assertEqual(response["choices"][0]["finish_reason"], reason)

    def test_dense_preserves_prior_thinking_prefix(self):
        self.enable_tools()
        self.engine.stream.return_value = [248046]
        req = {"messages": [USER, {"role": "assistant", "content": "ok"}, USER]}
        status, _ = self.request(CHAT, req)
        self.assertEqual(status, 200)
        ids = self.engine.stream.call_args.args[0]
        self.assertEqual(ids.count(248068), 2)
        self.assertEqual(ids.count(248069), 2)
