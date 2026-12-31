"""Loopback-only HTTP adapter for an already resident SIN hybrid pipeline."""

import hashlib
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from qwen import require
from qwen.api import Handler

from .tool_chat import TOOL_IDS, chat_ids, parse_call


def source_boundary(bpe, ids, end, content):
    # Framing is only a placement hint. Never authorize reuse by hash;
    # the engine compares the actual template IDs through the successor.
    text = content.strip()
    header, _, records = text.partition("\n")
    _, _, records = records.partition("\n")
    data, marker, task = records.partition("\nEND_FORGELINK_SOURCE_V1\n\n")
    require(marker and data and task.strip(), "missing FORGELINK source or task")
    digest = hashlib.sha256((data + "\n").encode()).hexdigest()
    require(
        header == "FORGELINK_SOURCE_V1 sha256=" + digest,
        "invalid FORGELINK source digest",
    )
    # Re-encode only the stable part, ending before the marker. Ignore any
    # final BPE merge crossing the split; an offset is never client supplied.
    start = ids.index(bpe.ids["<|im_start|>"], end + 1) + 1
    stable = bpe.encode("user\n" + text[: len(text) - len(marker) - len(task)])
    common = 0
    for a, b in zip(stable, ids[start:], strict=False):
        if a != b:
            break
        common += 1
    boundary = (start + common - 1) // 16 * 16
    require(boundary > start, "source prefix too short")
    return boundary


class Adapter:
    chat_ids = staticmethod(chat_ids)
    parse_call = staticmethod(parse_call)

    def __init__(self, engine, bpe, model, ctx, width, tile, tools=False):
        # Pin the delimiters used by both hybrid chat templates. Do not
        # silently encode a missing delimiter as ordinary prompt text.
        tags = {
            "<|endoftext|>": 248044,
            "<|im_start|>": 248045,
            "<|im_end|>": 248046,
            "<think>": 248068,
            "</think>": 248069,
        }
        if tools:
            tags.update(TOOL_IDS)
        require(
            all(bpe.ids.get(s) == i for s, i in tags.items())
            and bpe.end == {248044, 248046},
            "expected Qwen hybrid chat and stop tokens",
        )
        if getattr(engine, "binary", None) in (
            "four.so",
            "four-long.so",
            "four-wave.so",
        ):
            from .tool_chat import four_chat_ids

            require(not tools, "Qwen4 tools not supported")
            self.chat_ids = four_chat_ids
        self.engine = engine
        self.bpe = bpe
        self.name = Path(model).resolve().stem
        self.cfg = SimpleNamespace(ctx=ctx)
        self.tools = tools
        self.preserve_thinking = getattr(engine, "binary", None) in (
            "pipeline27.so",
            "pipeline27-long.so",
            "pipeline27-twin.so",
        )
        self.width = width
        self.tile = tile

    def generate_with_prefix(self, ids, count, options, details):
        # The pipeline publishes its cache only on generator exhaustion. Keep
        # counters local to this request, not shared on the resident adapter.
        result = yield from self.engine.stream(
            ids,
            count,
            self.bpe.end,
            "mtp" if self.width else "serial",
            width=max(1, self.width),
            tile=self.tile,
            **options,
        )
        details["cached_tokens"] = result["reused"]

    def generate(self, ids, count):
        mode = "mtp" if self.width else "serial"
        return self.engine.stream(
            ids, count, self.bpe.end, mode, width=max(1, self.width), tile=self.tile
        )


class HybridHandler(Handler):
    def prepare(self, req):
        chat = self.path == "/v1/chat/completions"
        allowed = {
            "messages" if chat else "prompt",
            "model",
            "temperature",
            "n",
            "stop",
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "stream_options",
        }
        if chat:
            allowed.add("sin_prefix")
        if chat and self.server.engine.tools:
            allowed.update(("tools", "tool_choice", "parallel_tool_calls"))
            require(
                req.get("tool_choice", "auto") == "auto"
                and req.get("parallel_tool_calls", False) is False,
                "only automatic single calls supported",
            )
            require(isinstance(req.get("tools", []), list), "expected tool list")
        require(
            req.keys() <= allowed,
            "unsupported field; greedy only, tools require --tools",
        )
        temperature = req.get("temperature", 0)
        require(
            type(temperature) in (float, int) and temperature == 0, "only temperature 0"
        )
        require(
            not ("max_tokens" in req and "max_completion_tokens" in req),
            "specify only one token budget",
        )
        options = req.get("stream_options")
        if options is not None:
            require(
                isinstance(options, dict)
                and options.keys() <= {"include_usage"}
                and req.get("stream") is True,
                "invalid stream options",
            )
        params = super().prepare(req)
        if "sin_prefix" not in req:
            return params
        adapter = self.server.engine
        engine = adapter.engine
        policy = req["sin_prefix"]
        require(
            policy in ("auto", "system", "layered", "source") and engine.snapshot,
            "sin_prefix requires auto, system, layered or source and --prefix-cache",
        )
        options = {}
        if policy in ("layered", "source"):
            require(
                getattr(engine, "root_snapshot", None),
                "layered/source requires --forgelink",
            )
            options["layered"] = True
        if policy != "auto":
            require(
                adapter.chat_ids is chat_ids
                and req["messages"][0]["role"] == "system"
                and engine.early_text
                and adapter.tile >= 16,
                "system prefix requires a hybrid system message and early tiles >=16",
            )
            # Source mode extends past tools and system, but not the task.
            ids = params[1]
            end = ids.index(adapter.bpe.ids["<|im_end|>"])
            boundary = end // 16 * 16
            if policy == "source":
                boundary = source_boundary(
                    adapter.bpe, ids, end, req["messages"][1]["content"]
                )
            require(boundary >= 16, "system prefix is too short")
            options["prefix_boundary"] = boundary
        return (*params, options)

    def complete(self, *params):
        try:
            return super().complete(*params)
        except Exception:
            # A disconnect during the final SSE flush may follow exhaustion.
            # Don't leave a partially delivered request published for reuse.
            self.server.engine.engine.cached = None
            self.server.engine.engine.root_cached = None
            raise


def serve(engine, bpe, model, ctx, port, width, tile, tools=False):
    adapter = Adapter(engine, bpe, model, ctx, width, tile, tools)
    with ThreadingHTTPServer(("127.0.0.1", port), HybridHandler) as server:
        # Join the last request before the caller frees resident engine state.
        server.daemon_threads = False
        server.slot = threading.Lock()
        server.engine = adapter
        print(
            f"SIN hybrid greedy / {adapter.name} / http://127.0.0.1:{server.server_port}/v1",
            file=sys.stderr,
            flush=True,
        )
        server.serve_forever()
