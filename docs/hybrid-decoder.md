# Qwen3.6-35B-A3B · Serial inference and verified NextN

This experimental text decoder is separate from `./sin qwen` and the HTTP adapter. It runs all 40 backbone blocks from a local GGUF. Start with the single-file **Qwen3.6-35B-A3B-UD-Q4_K_XL** from the Unsloth MTP GGUF distribution. No weights are bundled. Use a trusted immutable file. The non-MTP variant can pass the backbone checks but cannot use block 40.

```sh
# From the project root with the Python environment in README installed:
export HYBRID=/absolute/path/to/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
make hybrid-cpu
./sin hybrid "$HYBRID" 'The capital of France is' -n 7

# Strix Halo: upload compressed weights, keep recurrence matrices on device.
make hybrid-hip
./sin hybrid "$HYBRID" 'The capital of France is' --hip --mtp -n 7
.venv/bin/python -m hybrid.verify "$HYBRID" 'The capital of France is' --hip -n 7

# Numerical checks + six pinned, independent completion fixtures
make hybrid-test
make hybrid-compare HYBRID="$HYBRID"
.venv/bin/python -m hybrid.verify "$HYBRID" --hip --perturb
```

`./sin hybrid` prints one JSON row per input and the generated raw text at the end. It does not add a system prompt, special tokens or a chat template. The tokenizer uses the repository byte BPE with the checkpoint's vocabulary and merges. The test suite checks six raw prompts, not the full Unicode or special-token space. One request at a time, 256 consumed positions maximum. No image, audio, sampling, serving, or support for 27B hybrid generation. The device path needs room for the complete GGUF in a HIP allocation plus working buffers and mapped host pages. This is **not** a throughput-oriented backend.

## What executes

- [Binding and block execution](backbone.md): scalar C++ weight decoding with optional CPU parallelism, three recurrent blocks then one full-attention block, repeated ten times. Every layer combines a sigmoid-gated shared expert with the normalized top eight of 256 routed experts. Recurrent layers implement causal convolution, SiLU, grouped Q/K, FP32 matrix state, per-head gated normalization and output projection.
- [Text attention](../hybrid/decode.py): 16 Q heads, two KV heads, 256 channels. Read Q and gate interleaved by head. Normalize Q/K, rotate the first 64 channels with equal text positions, cache K/V, apply causal softmax and gate the result. Use only the hidden state before final output normalization for NextN handoff.
- [Mixed HIP](../hybrid/resident.py): compressed matrix projections and [delta updates](../hybrid/delta.hip) on GPU. Embedding lookup, small vector operations, expert selection, residuals, attention and orchestration still involve the host. Each projection synchronizes. This backend tests device arithmetic, not the optimized Qwen3 packed path. CPU and HIP are alternate routes, not simultaneous additive bandwidth.
- **Shadow** (`--mtp`): block 40 consumes separately normalized successor embedding and hidden state, concatenated embedding first. It runs its own gated attention, experts, shared-head normalization and vocabulary projection. A prediction never changes the target's answer.
- **Verified** (`hybrid.verify`): each trial consumes the last emitted token and one native proposal. The first target prediction decides whether to accept the proposal and emit a bonus, or emit a correction only. The two target rows still run **serially**. This deliberately exercises rejected work; no speedup is claimed.

## Transaction boundary

The [real two-row verifier](../hybrid/verify.py) takes a base matrix snapshot per recurrent layer and retains the first new convolution column, K, V, log decay and beta. On rejection it restores the base and replays just the retained state update, without rerunning the projections. A zero query is sufficient because Q changes the readout, not the update. It restores the first hidden state and truncates ordinary and predictor attention histories to the retained input cursor. The predictor was fed the **actual** successor. A correction or bonus is not consumed until the next step. No KV cursor alone can undo a recurrent update.

This is different from the [standalone eight-position journal](journal.md). The real device verifier still copies its base snapshot through host memory. Do not attribute the standalone timing or memory figures to it.

## Independent reference and failure tests

[Fixtures](../hybrid/greedy.jsonl) contain `[raw prompt, input IDs, expected IDs, text]` from local llama.cpp b13097 `llama-server` on the same XL file. One slot, `-ngl 99 -c 512 --no-warmup --no-cache-prompt --cache-ram 0`. `/tokenize` with `add_special:false`, then `/completion` with the input ID array, `temperature:0`, `n_predict:7`, `cache_prompt:false`, `return_tokens:true`. The reference is not a runtime dependency and did not supply NextN logits.

| Test | Observed on these six short prompts |
|---|---|
| [CPU](../experimental/phase6/compare.jsonl) and [mixed HIP](../experimental/phase6/hcompare.jsonl) | Each matched all six tokenizations and 42/42 generated IDs; shadow proposals matched 30/36 next-token opportunities. |
| [Native verified trials](../experimental/phase6/mverify.jsonl) | 17/18 proposals accepted; all 42 output IDs matched. This schedule skips opportunities after bonus tokens, so the denominator differs from shadow mode. |
| [Perturbed drafts](../experimental/phase6/mperturb.jsonl) | 30/30 trial proposals rejected, all 42 output IDs still matched. The final one-token tail is ordinary. |

These are short correctness fixtures, not an acceptance-rate forecast or proof of full-logit parity. Next tests: longer forced histories with per-layer error localization, independent predictor logits, device-resident rollback, and a truly batched two-row verifier.
