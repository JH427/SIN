"""Qwen3.6/3.8 text templates and single-call XML codec. Never runs tools."""

import json
import re
import secrets

from qwen import require
from qwen.api import compact, strict_json

TOOL_IDS = {
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
}

# Upstream Qwen3.8-27B chat_template.jinja, enable_thinking=false. The
# Qwen3.6-35B-A3B tool instructions are identical.
HEADER = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
INSTRUCTIONS = """
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""

NAME = r"[A-Za-z0-9_-]{1,64}"
SPECIAL = re.compile(r"(<\|im_(?:start|end)\|>|</?(?:think|tool_call|tool_response)>)")
THINK = "<think>\n\n</think>\n\n"
TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def plain(text):
    require(
        isinstance(text, str)
        and not re.search(
            r"<\||</?(?:think|tool_call|tool_response|tts_|tools>)", text
        ),
        "expected plain text without control tags",
    )
    return text


def tojson(value):
    # Transformers' Jinja tojson filter uses ordinary JSON spacing.
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def schema(spec, depth=0):
    require(
        depth < 8 and isinstance(spec, dict) and spec.get("type") in TYPES,
        "unsupported parameter schema",
    )
    kind = spec["type"]
    allowed = {"type", "description", "enum"}
    if kind == "object":
        allowed.update(("properties", "required", "additionalProperties"))
        props = spec.get("properties", {})
        required = spec.get("required", [])
        require(
            isinstance(props, dict)
            and isinstance(required, list)
            and len(set(required)) == len(required)
            and set(required) <= props.keys()
            and spec.get("additionalProperties", False) is False,
            "expected closed object schema",
        )
        for key, child in props.items():
            require(re.fullmatch(NAME, key), "invalid parameter name")
            schema(child, depth + 1)
    elif kind == "array":
        allowed.add("items")
        schema(spec.get("items"), depth + 1)
    bounds = {
        "integer": ("minimum", "maximum"),
        "number": ("minimum", "maximum"),
        "string": ("minLength", "maxLength"),
        "array": ("minItems", "maxItems"),
    }
    if kind in bounds:
        low, high = bounds[kind]
        allowed.update((low, high))
        for k in (low, high):
            if k in spec:
                require(
                    type(spec[k]) in (int, float)
                    if low == "minimum"
                    else type(spec[k]) is int and spec[k] >= 0,
                    "invalid schema bound",
                )
        require(
            low not in spec or high not in spec or spec[low] <= spec[high],
            "inverted schema bounds",
        )
    require(
        spec.keys() <= allowed and isinstance(spec.get("description", ""), str),
        "unsupported schema keyword",
    )
    if "enum" in spec:
        require(
            isinstance(spec["enum"], list)
            and spec["enum"]
            and all(type(v) in TYPES[kind] for v in spec["enum"]),
            "invalid enum",
        )


def validate(value, spec):
    require(type(value) in TYPES[spec["type"]], "wrong argument type")
    require("enum" not in spec or value in spec["enum"], "invalid enum value")
    if isinstance(value, dict):
        props = spec.get("properties", {})
        require(
            set(spec.get("required", [])) <= value.keys() <= props.keys(),
            "missing or unknown argument",
        )
        for key, child in value.items():
            validate(child, props[key])
        return
    if isinstance(value, list):
        for child in value:
            validate(child, spec["items"])
    if isinstance(value, (str, list)):
        suffix = "Length" if isinstance(value, str) else "Items"
        require(
            spec.get("min" + suffix, 0)
            <= len(value)
            <= spec.get("max" + suffix, len(value)),
            "invalid argument length",
        )
    else:
        require(
            spec.get("minimum", value) <= value <= spec.get("maximum", value),
            "argument out of bounds",
        )


def definitions(tools):
    require(isinstance(tools, list) and len(tools) <= 128, "invalid tools")
    specs = {}
    for tool in tools:
        require(
            isinstance(tool, dict)
            and tool.keys() == {"type", "function"}
            and tool["type"] == "function",
            "expected function tool",
        )
        fn = tool["function"]
        require(
            isinstance(fn, dict)
            and fn.keys() <= {"name", "parameters", "description"}
            and isinstance(fn.get("description", ""), str),
            "invalid function",
        )
        name = fn["name"]
        require(
            re.fullmatch(NAME, name) and name not in specs,
            "invalid or duplicate function name",
        )
        spec = fn["parameters"]
        schema(spec)
        require(spec["type"] == "object", "expected object parameters")
        specs[name] = spec
    return specs


def argument_text(value):
    text = plain(value if isinstance(value, str) else tojson(value))
    require(
        not re.search(r"</?(?:function|parameter)\b|\ufffd", text), "ambiguous argument"
    )
    return text


def parse_call(raw, specs):
    """Only promote a complete, unambiguous, advertised call; otherwise text."""
    try:
        match = re.fullmatch(
            rf"\n<function=({NAME})>\n(.*?)</function>\n", raw, re.DOTALL
        )
        if not match or match[1] not in specs:
            return None
        name, body = match.groups()
        spec = specs[name]
        args = {}
        pos = 0
        while pos < len(body):
            param = PARAM.match(body, pos)
            if not param or param[1] in args:
                return None
            key, value = param.groups()
            kind = spec["properties"][key]["type"]
            args[key] = value if kind == "string" else strict_json(value)
            # Recheck after JSON unescaping so the result can safely round-trip.
            argument_text(args[key])
            pos = param.end()
        validate(args, spec)
        return {
            "type": "function",
            "id": "call_" + secrets.token_hex(8),
            "function": {"name": name, "arguments": compact(args)},
        }
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
        return None


PARAM = re.compile(rf"<parameter=({NAME})>\n(.*?)\n</parameter>\n", re.DOTALL)


def history_call(calls, specs, seen):
    require(isinstance(calls, list) and len(calls) == 1, "expected a single tool call")
    call = calls[0]
    require(
        isinstance(call, dict)
        and call.keys() == {"type", "id", "function"}
        and call["type"] == "function",
        "invalid tool call",
    )
    ident = call["id"]
    require(
        re.fullmatch(r"[A-Za-z0-9_-]{1,128}", ident) and ident not in seen,
        "invalid or duplicate call id",
    )
    seen.add(ident)
    fn = call["function"]
    require(
        isinstance(fn, dict)
        and fn.keys() == {"name", "arguments"}
        and fn["name"] in specs,
        "unknown tool call",
    )
    name, args = fn["name"], fn["arguments"]
    require(isinstance(args, str), "expected JSON arguments string")
    args = strict_json(args)
    validate(args, specs[name])
    params = "".join(
        f"<parameter={key}>\n{argument_text(value)}\n</parameter>\n"
        for key, value in args.items()
    )
    return ident, f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def chat_ids(e, messages, tools):
    require(
        isinstance(messages, list)
        and 0 < len(messages) <= 512
        and all(isinstance(m, dict) for m in messages),
        "expected messages",
    )
    require(not tools or e.tools, "tools disabled")
    specs = definitions(tools)
    last_user = max(
        (i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1
    )
    require(last_user >= 0, "missing user query")
    parts = []
    if tools:
        system = (
            HEADER + "\n".join(plain(tojson(tool)) for tool in tools) + INSTRUCTIONS
        )
        parts.append("<|im_start|>system\n" + system)
    expected = "user"
    seen = set()
    pending = None
    for i, msg in enumerate(messages):
        role = msg["role"]
        if role == "system" and i == 0:
            require(msg.keys() == {"role", "content"}, "invalid system message")
            text = plain(msg["content"]).strip()
            require(text, "empty system message")
            parts.append(("\n\n" if tools else "<|im_start|>system\n") + text)
            continue
        require(role == expected, "unexpected chat role or unmatched tool result")
        if role == "assistant" and "tool_calls" in msg:
            require(
                msg.keys() <= {"role", "content", "tool_calls"},
                "invalid assistant call",
            )
            text = "" if msg.get("content") is None else plain(msg["content"]).strip()
            pending, call = history_call(msg["tool_calls"], specs, seen)
            text = (text + "\n\n" if text else "") + call
            expected = "tool"
        elif role == "tool":
            require(
                msg.keys() == {"role", "content", "tool_call_id"}
                and msg["tool_call_id"] == pending,
                "wrong tool result id",
            )
            text = (
                "<tool_response>\n"
                + plain(msg["content"]).strip()
                + "\n</tool_response>"
            )
            role = "user"
            expected = "assistant"
        else:
            require(
                msg.keys() == {"role", "content"}, "expected role and text content only"
            )
            text = plain(msg["content"]).strip()
            require(text, "empty message")
            expected = "assistant" if role == "user" else "user"
        if role == "assistant" and (e.preserve_thinking or i > last_user):
            text = THINK + text
        if parts:
            parts.append("<|im_end|>\n")
        parts.append(f"<|im_start|>{role}\n{text}")
    require(expected == "assistant", "expected final user query or tool result")
    parts.append("<|im_end|>\n<|im_start|>assistant\n" + THINK)
    return encode_parts(e, parts), specs


def encode_parts(e, parts):
    ids = []
    for i, piece in enumerate(SPECIAL.split("".join(parts))):
        if i % 2:
            ids.append(e.bpe.ids[piece])
        elif piece:
            ids.extend(e.bpe.encode(piece))
        require(len(ids) <= e.cfg.ctx, "context exceeded")
    return ids


def four_chat_ids(e, messages, tools):
    """Qwen4 text-only subset, reasoning_effort=off. No XML tools."""
    require(
        not tools and isinstance(messages, list) and 0 < len(messages) <= 512,
        "expected plain messages",
    )
    parts = ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"]
    expected = "user"
    for i, msg in enumerate(messages):
        require(
            isinstance(msg, dict) and msg.keys() == {"role", "content"},
            "expected role and text",
        )
        role = msg["role"]
        text = plain(msg["content"])
        require(text.strip(), "empty content")
        if i or role != "system":
            require(role == expected, "unexpected role")
            expected = "assistant" if role == "user" else "user"
        if role == "assistant":
            text = "<think></think>" + text.strip()
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    require(expected == "assistant", "expected final user")
    parts.append("<|im_start|>assistant\n<think></think>")
    return encode_parts(e, parts), {}
