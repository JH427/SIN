"""Single-slot, loopback-only OpenAI-style text/chat adapter. Greedy decoding."""

import codecs
import json
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import require


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def strict_json(text):
    # Do not let ambiguous keys, non-finite numbers or lone surrogates
    # through to a downstream tool client.
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    obj = json.loads(text, object_pairs_hook=unique)
    compact(obj).encode()
    return obj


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
        require(
            isinstance(t, dict) and isinstance(t.get("function"), dict), "invalid tool"
        )
        name = t["function"].get("name")
        require(
            t.get("type") == "function"
            and isinstance(name, str)
            and name.strip()
            and name not in names,
            "invalid tool name",
        )
        names.add(name)
    require(all(isinstance(m, dict) for m in messages), "invalid message")
    if tools or messages[0]["role"] == "system":
        start("system")
        if messages[0]["role"] == "system":
            require(isinstance(messages[0].get("content"), str), "expected system text")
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
        content = "" if msg.get("content") is None else msg["content"]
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
            calls = msg.get("tool_calls")
            if calls is None:
                calls = []
            require(isinstance(calls, list), "invalid tool calls")
            for tc in calls:
                require(
                    isinstance(tc, dict) and tc.get("type", "function") == "function",
                    "invalid tool call",
                )
                f = tc["function"]
                require(
                    isinstance(f, dict)
                    and isinstance(f.get("name"), str)
                    and f["name"].strip(),
                    "invalid tool name",
                )
                args = f["arguments"]
                if isinstance(args, str):
                    args = strict_json(args)
                require(isinstance(args, dict), "invalid tool arguments")
                tag("<tool_call>")
                put("\n" + compact({"name": f["name"], "arguments": args}) + "\n")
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
        obj = strict_json(raw)
        if obj["name"] not in names or not isinstance(obj["arguments"], dict):
            return None
        return {
            "type": "function",
            "id": "call_" + secrets.token_hex(8),
            "function": {"name": obj["name"], "arguments": compact(obj["arguments"])},
        }
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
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
        hosts = self.headers.get_all("Host", [])
        if (
            "Origin" in self.headers
            or len(hosts) != 1
            or not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", hosts[0])
        ):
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
        try:
            self.post_completion()
        except (ConnectionError, TimeoutError):
            # A client may disconnect during any write, including an error.
            pass

    def post_completion(self):
        busy = {"error": {"message": "busy"}}
        if self.server.slot.locked():
            return self.reply(429, busy)
        lengths = self.headers.get_all("Content-Length", [])
        if (
            "Transfer-Encoding" in self.headers
            or len(lengths) != 1
            or not re.fullmatch(r"[0-9]{1,10}", lengths[0])
            or not 0 < int(lengths[0]) <= 1048576
            or len(self.headers.get_all("Content-Type", [])) != 1
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply(400, {"error": {"message": "require JSON up to 1 MiB"}})
        n = int(lengths[0])
        body = self.rfile.read(n)
        if len(body) != n:
            return self.reply(400, {"error": {"message": "incomplete request"}})

        # Do not let a stalled upload monopolize the model. Only this atomic
        # acquisition authorizes access to the tokenizer and inference state.
        if not self.server.slot.acquire(False):
            return self.reply(429, busy)
        self.streaming = False
        try:
            try:
                req = strict_json(body.decode())
                require(isinstance(req, dict), "invalid request")
                params = self.prepare(req)
            except (KeyError, TypeError, UnicodeError, RecursionError, OverflowError):
                return self.reply(400, {"error": {"message": "invalid request"}})
            except ValueError as err:
                return self.reply(400, {"error": {"message": str(err)[:300]}})
            self.complete(*params)
        except (ConnectionError, TimeoutError):
            raise
        except Exception:  # noqa: BLE001 - isolate engine failures at the HTTP boundary
            obj = {"error": {"message": "generation failed"}}
            if not self.streaming:
                return self.reply(500, obj)
            # Older clients may ignore an error-only event followed by DONE.
            # Signal failure also to readers that only inspect choices.
            choice = {"index": 0, "finish_reason": "error"}
            if self.path == "/v1/chat/completions":
                choice["delta"] = {}
            else:
                choice["text"] = ""
            self.event(dict(obj, choices=[choice]))
            self.done()
        finally:
            self.server.slot.release()

    def event(self, obj):
        self.wfile.write(b"data: " + compact(obj).encode() + b"\n\n")
        self.wfile.flush()

    def done(self):
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def prepare(self, req):
        e = self.server.engine
        b = e.bpe
        chat = self.path == "/v1/chat/completions"
        require(req.get("model", e.name) == e.name, "wrong model id")
        require(
            type(req.get("n", 1)) is int
            and req.get("n", 1) == 1
            and req.get("stop") in (None, [], ""),
            "only n=1, no custom stop strings",
        )
        names = set()
        if chat:
            tools = req.get("tools")
            ids, names = getattr(e, "chat_ids", chat_ids)(
                e, req["messages"], [] if tools is None else tools
            )
        else:
            require(isinstance(req.get("prompt"), str), "expected text prompt")
            ids = b.encode(req["prompt"])
        count = req.get("max_completion_tokens", req.get("max_tokens", 128))
        require(
            type(count) is int and ids and 0 < count <= e.cfg.ctx - len(ids) + 1,
            "invalid token budget or context exceeded",
        )
        stream = req.get("stream", False)
        options = req.get("stream_options")
        if options is None:
            options = {}
        require(
            isinstance(stream, bool) and isinstance(options, dict),
            "invalid stream options",
        )
        usage = options.get("include_usage", False)
        require(isinstance(usage, bool), "invalid include_usage")
        return chat, ids, names, count, stream, usage

    def complete(
        self, chat, ids, names, count, stream, include_usage, cache_request=None
    ):
        e = self.server.engine
        b = e.bpe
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
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        def emit(s):
            if not s:
                return
            if stream:
                chunk({"content": s})
            else:
                parts.append(s)

        # Control tags may be emitted as several ordinary tokens. Buffer only
        # potential full-message calls. Never promote examples in prose or
        # bare JSON to tool calls. The client, not this server, executes tools.
        pending = [] if names else None
        prefix = ""
        opening = "<tool_call>"
        i = 0
        details = {}
        tokens = (
            e.generate(ids, count)
            if cache_request is None
            else e.generate_with_prefix(ids, count, cache_request, details)
        )
        for i, t in enumerate(tokens, 1):
            if t in b.end:
                continue
            s = decoder.decode(b.decode(t))
            if pending is None:
                emit(s)
            else:
                pending.append(s)
                if prefix != opening:
                    prefix = (prefix + s).lstrip()[: len(opening)]
                    if not opening.startswith(prefix):
                        emit("".join(pending))
                        pending = None
        require(i > 0, "no generated tokens")
        tail = decoder.decode(b"", final=True)
        if pending is None:
            emit(tail)
        else:
            pending = "".join(pending) + tail
            match = re.fullmatch(
                r"\s*<tool_call>(.*?)</tool_call>\s*", pending, re.DOTALL
            )
            # Hybrid calls may have a trailing XML suffix. Never upgrade
            # incomplete output to an executable request at a length cutoff.
            complete = t in b.end or not hasattr(e, "parse_call")
            call = (
                getattr(e, "parse_call", parse_call)(match[1], names)
                if match and complete
                else None
            )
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
        if details:
            usage["prompt_tokens_details"] = details
        if stream:
            chunk({}, reason)
            if include_usage:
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
