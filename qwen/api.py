"""Single-slot, loopback-only OpenAI-style text/chat adapter. Greedy decoding."""

import codecs
import json
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .gguf import require


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def chat_ids(e, messages, tools):
    b = e.bpe
    ids = []

    def put(s):
        ids.extend(b.encode(s))
        require(len(ids) <= e.cfg.ctx, "context exceeded")

    def tag(s):
        ids.append(b.ids[s])

    def start(role):
        tag("<|im_start|>")
        put(role + "\n")

    def end():
        tag("<|im_end|>")
        put("\n")

    require(
        isinstance(messages, list) and 0 < len(messages) <= 512, "expected messages"
    )
    require(isinstance(tools, list) and len(tools) <= 128, "invalid tools")
    names = set()
    for t in tools:
        name = t["function"]["name"]
        require(
            t["type"] == "function" and isinstance(name, str) and name not in names,
            "invalid tool name",
        )
        names.add(name)
    if tools or messages[0]["role"] == "system":
        start("system")
        if messages[0]["role"] == "system":
            put(messages[0]["content"])
            messages = messages[1:]
        if tools:
            put(
                "\n\n# Tools\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            )
            put("\n".join(compact(t) for t in tools))
            put(
                "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
            )
            tag("<tool_call>")
            tag("</tool_call>")
            put(" XML tags:\n")
            tag("<tool_call>")
            put('\n{"name": <function-name>, "arguments": <args-json-object>}\n')
            tag("</tool_call>")
        end()
    for msg in messages:
        role = msg["role"]
        content = msg.get("content") or ""
        require(
            role in ("system", "user", "assistant", "tool")
            and isinstance(content, str),
            "text roles only",
        )
        start("user" if role == "tool" else role)
        if role == "tool":
            tag("<tool_response>")
            put("\n" + content + "\n")
            tag("</tool_response>")
        else:
            put(content)
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                f = tc["function"]
                args = f["arguments"]
                tag("<tool_call>")
                put(
                    "\n"
                    + compact(
                        {
                            "name": f["name"],
                            "arguments": json.loads(args)
                            if isinstance(args, str)
                            else args,
                        }
                    )
                    + "\n"
                )
                tag("</tool_call>")
        end()
    start("assistant")
    if not e.cfg.experts:
        tag("<think>")
        put("\n\n")
        tag("</think>")
        put("\n\n")
    return ids, names


def parse_call(raw, names):
    try:
        obj = json.loads(raw)
        if obj["name"] not in names or not isinstance(obj["arguments"], dict):
            return None
        return {
            "type": "function",
            "id": "call_" + secrets.token_hex(8),
            "function": {"name": obj["name"], "arguments": compact(obj["arguments"])},
        }
    except (ValueError, KeyError, TypeError):
        return None


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def reply(self, status, payload):
        data = compact(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        if self.headers.get("Origin") or self.headers.get("Host", "").split(":")[
            0
        ] not in ("127.0.0.1", "localhost"):
            self.reply(403, {"error": {"message": "loopback client required"}})
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        e = self.server.engine
        if self.path == "/health":
            return self.reply(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self.reply(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": e.name,
                            "object": "model",
                            "owned_by": "sin",
                            "meta": {"n_ctx": e.cfg.ctx},
                        }
                    ],
                },
            )
        self.reply(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.allowed():
            return
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            return self.reply(404, {"error": {"message": "unknown endpoint"}})
        if not self.server.slot.acquire(False):
            return self.reply(429, {"error": {"message": "busy"}})
        self.streaming = False
        try:
            n = int(self.headers.get("Content-Length", 0))
            require(
                0 < n <= 1048576
                and self.headers.get_content_type() == "application/json",
                "require JSON up to 1 MiB",
            )
            req = json.loads(self.rfile.read(n))
            require(isinstance(req, dict), "invalid request")
            self.complete(req)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RecursionError,
            OverflowError,
        ) as err:
            obj = {"error": {"message": str(err)[:300]}}
            if self.streaming:
                self.event(obj)
                self.done()
            else:
                self.reply(400, obj)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            self.server.slot.release()

    def event(self, obj):
        self.wfile.write(b"data: " + compact(obj).encode() + b"\n\n")
        self.wfile.flush()

    def done(self):
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def complete(self, req):
        e = self.server.engine
        b = e.bpe
        chat = self.path == "/v1/chat/completions"
        require(req.get("model", e.name) == e.name, "wrong model id")
        require(
            req.get("n", 1) == 1 and not req.get("stop"),
            "only n=1, no custom stop strings",
        )
        names = set()
        if chat:
            ids, names = chat_ids(e, req["messages"], req.get("tools") or [])
        else:
            ids = b.encode(req["prompt"])
        count = req.get("max_completion_tokens", req.get("max_tokens", 128))
        require(
            type(count) is int and ids and 0 < count <= e.cfg.ctx - len(ids) + 1,
            "invalid token budget or context exceeded",
        )
        stream = req.get("stream", False)
        info = {
            "model": e.name,
            "id": ("chatcmpl-" if chat else "cmpl-") + secrets.token_hex(10),
            "created": int(time.time()),
            "object": ("chat.completion.chunk" if stream else "chat.completion")
            if chat
            else "text_completion",
        }

        def chunk(delta, reason=None):
            choice = {"index": 0, "finish_reason": reason}
            if chat:
                choice["delta"] = delta
            else:
                choice["text"] = delta.get("content", "")
            self.event(dict(info, choices=[choice]))

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.streaming = True
            if chat:
                chunk({"role": "assistant"})
        calls = []
        parts = []
        pending = None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        def emit(s):
            if not s:
                return
            parts.append(s)
            if stream:
                chunk({"content": s})

        # Control tags may be emitted as several ordinary tokens. Buffer only
        # potential full-message calls. Never promote examples in prose or
        # bare JSON to tool calls. The client, not this server, executes tools.
        pending = "" if names else None
        for i, t in enumerate(e.generate(ids, count), 1):
            if t in b.end:
                continue
            s = decoder.decode(b.decode(t))
            if pending is None:
                emit(s)
            else:
                pending += s
                prefix = pending.lstrip()
                if not (
                    "<tool_call>".startswith(prefix) or prefix.startswith("<tool_call>")
                ):
                    emit(pending)
                    pending = None
        tail = decoder.decode(b"", final=True)
        if pending is None:
            emit(tail)
        else:
            pending += tail
            match = re.fullmatch(
                r"\s*<tool_call>(.*?)</tool_call>\s*", pending, re.DOTALL
            )
            call = parse_call(match[1], names) if match else None
            if call:
                if stream:
                    chunk({"tool_calls": [dict(call, index=0)]})
                calls.append(call)
            else:
                emit(pending)
        reason = "tool_calls" if calls else ("stop" if t in b.end else "length")
        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": i,
            "total_tokens": len(ids) + i,
        }
        if stream:
            chunk({}, reason)
            if (req.get("stream_options") or {}).get("include_usage"):
                self.event(dict(info, choices=[], usage=usage))
            self.done()
        else:
            choice = {"index": 0, "finish_reason": reason}
            if chat:
                msg = {"role": "assistant", "content": "".join(parts)}
                if calls:
                    msg["tool_calls"] = calls
                choice["message"] = msg
            else:
                choice["text"] = "".join(parts)
            self.reply(200, dict(info, choices=[choice], usage=usage))


def serve(e, port):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.daemon_threads = False
        server.slot = threading.Lock()
        server.engine = e
        print(
            f"SIN-SH greedy / {e.name} / http://127.0.0.1:{port}/v1",
            file=sys.stderr,
            flush=True,
        )
        server.serve_forever()
