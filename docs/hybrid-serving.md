# SIN hybrid · local OpenAI-compatible text, chat and single tool calls

Serving and tool calls are both opt-in. Build the resident gfx1151 pipeline for the trusted local GGUF you have, then start **one** server without a positional prompt:

```sh
# Qwen3.8-27B-Q4_K_M, serial, tool support enabled
make pipeline27
./sin pipeline "$HYBRID27" --serve 18747 --ctx 4096 --tile 16 --tools

# Alternatively, Qwen3.6-35B-A3B UD-Q4_K_XL MTP, text/chat only
make pipeline
./sin pipeline "$HYBRID" --serve 18747 --ctx 4096 --mtp --width 5 --tile 16 --draft-vocab 65536 --min-gap 3
```

Both models support `--tools`. For serial greedy decoding, omit `--mtp` and its proposal options. `--prefix-cache` optionally keeps a device snapshot for matching prompt prefixes; clients must still send the full history. Stop the foreground server with Ctrl-C.

There is no authentication: use only on a trusted machine, without a reverse proxy or port forwarding. The listener binds to `127.0.0.1`, accepts a loopback Host (`127.0.0.1` or `localhost`) and rejects requests with an Origin header. One completion at a time; competing requests get HTTP 429, not a queue.

```sh
base=http://127.0.0.1:18747
curl -sS "$base/health"
curl -sS "$base/v1/models"
curl -sS "$base/v1/completions" --json '{"prompt":"The capital of France is","max_tokens":8}'
curl -sS "$base/v1/chat/completions" --json '{"messages":[{"role":"user","content":"Name a prime number."}],"temperature":0,"max_tokens":32}'
```

- Use the `id` returned by `/v1/models` (resolved model filename without its last suffix), or omit `model`. Send JSON with Content-Length, up to 1 MiB. Text completions take one raw string `prompt` without chat wrapping.
- Ordinary chat accepts `role` and nonempty string `content`: optional initial `system`, then alternating `user` and `assistant`, ending with `user`. No media, control tags or reasoning fields. The adapter uses the [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja) and [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/chat_template.jinja) text templates with `enable_thinking=false`: trim turns and finish with `<|im_start|>assistant\n<think>\n\n</think>\n\n`. Qwen3.8 also includes empty thinking blocks on prior assistant turns; Qwen3.6 only includes them after the last user query. Startup checks the delimiter and stop IDs; it does not execute an embedded template. This is a prompt convention, **not a guarantee** about thinking or tool accuracy.
- Greedy only (`temperature: 0`, `n: 1`); no custom stops, sampling controls, logprobs or structured output. Unsupported fields return HTTP 400. Set either `max_tokens` or `max_completion_tokens` (default 128). Prompt tokens including tool definitions plus requested tokens minus one must fit `--ctx` because the last prediction is not consumed. Usage counts a generated stop token even though its text is omitted.
- `stream: true` streams SSE content incrementally as verified tokens decode. A potential tool call is buffered until it can be distinguished from ordinary text or validated as a whole. Set `stream_options: {"include_usage":true}` for usage before `[DONE]`. Check for error events even after HTTP 200.

## First-ID experiment

For a separate, optional dense GPU kernel experiment, see [two-output projections](../experimental/apex/README.md). The options below work without that build.

On a fresh `make pipeline` or `make pipeline27` build, add `--early-text --tile 16` to a server command to try one pass for the final 1–16 prompt rows rather than breaking an irregular tail into multiple passes. Only the last prompt position needs the target output projection. All hidden rows are still retained for the predictor, and verification still checks every proposed position against the entire target vocabulary.

The engine can yield the first verified ID before preparing the final draft. It moves some work **after** the first ID; compare whole requests as well as first-ID time. This does not remove tool-call buffering, guarantee a faster request, or bypass the context budget. Omit `--early-text` to use the original schedule.

```sh
# With the server stopped, replace HYBRID by HYBRID27 for dense runs.
.venv/bin/python -m hybrid.test_prompt_tiles
.venv/bin/python -m experimental.hybrid_verify "$HYBRID" --all-tiles --positions 64
.venv/bin/python -m experimental.prompt_tiles "$HYBRID" --smoke --rounds 1
```

The smoke check uses the first three code fixtures. Drop `--smoke --rounds 1` to run all 30 with one warmup and five timed pairs each. The runner compares output IDs, alternates order and reports median paired savings per prompt before taking a median across prompts. These are in-process generation timings, not browser or HTTP measurements.

## Tool feedback for Horizon Code and other clients

Configure the client for SIN greedy chat, using the server's `/v1` base URL, reported model ID and matching `n_ctx`. Advertise only the tools needed for the task. For example, with `--tools`:

```sh
curl -sS "$base/v1/chat/completions" --json '{
  "messages":[{"role":"user","content":"Use read_file to read notes.txt."}],
  "tools":[{"type":"function","function":{"name":"read_file","description":"Read a text file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}],
  "max_tokens":128
}'
```

- Only automatic, single function calls (`tool_choice: "auto"`, `parallel_tool_calls: false`). Names and parameter keys use 1–64 ASCII letters, digits, underscores or hyphens. Supply object `parameters` with declared properties; extra arguments are always rejected. Supported schema subset: strings, integers, numbers, booleans, typed arrays, closed objects, descriptions, required keys, enum and basic inclusive size/range bounds. No arbitrary JSON Schema, dynamic keys or parallel calls.
- Only a complete, stop-terminated Qwen XML call occupying the whole reply can yield `finish_reason: "tool_calls"` with one OpenAI `tool_calls` entry. In SSE it arrives in a single delta at index 0. Unknown, malformed, multiple, prose-wrapped or truncated model calls remain **inert text**. Never execute text. The server does not execute tools or authorize operations. The client must check the name, JSON arguments, permissions and result independently.
- After an approved call, resend the same definitions and history, append the returned assistant message (including the call ID and JSON-string arguments), then append `{"role":"tool","tool_call_id":"<returned ID>","content":"<result text>"}`. One result must immediately follow each call. Invalid request history, missing definitions, mismatched IDs and unsupported schemas return HTTP 400.

CPU-only HTTP contract tests use a mock pipeline and byte tokenizer, not real model outputs:

```sh
.venv/bin/python -B -m unittest discover -s tests -p 'test*api.py'
```
