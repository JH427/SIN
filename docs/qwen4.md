# Native Qwen4 35B-A3B · stock UD-Q4_K_M

This is a text-only research decoder, not a wrapper around llama.cpp. Set `FIRST` and `SECOND` to the two Unsloth stock GGUF shards, in order. `MTP` is the optional separate Q4_K predictor. Do not concatenate the shards. Use only trusted immutable local files. After the standard GPU setup:

```sh
make four
./sin four "$FIRST" "$SECOND" 'The capital of France is' -n 16
# Embedded block 40; the cap applies only to draft logits.
./sin four "$FIRST" "$SECOND" 'def merge_sorted(left, right):' --mtp --width 3 --draft-vocab 65536 -n 64
# Swap the proposal model without replacing target weights.
./sin four "$FIRST" "$SECOND" '1, 2, 3, 4,' --mtp --width 5 --draft-vocab 65536 --sidecar "$MTP" -n 64
# One trusted user, loopback only. Text completions, chat and incremental SSE.
./sin four "$FIRST" "$SECOND" --serve 18747 --mtp --width 3 --draft-vocab 65536
```

The API follows the [hybrid server](hybrid-serving.md) except for the default **2,048-position** limit, no tools and a Qwen4-specific text template with reasoning effort off. The server is unauthenticated: do not forward it. The model ID is the first shard's resolved filename stem. The Qwen3 tool template is not interchangeable. No vision, sampling or IQ1 comparison model. This is not the Qwen3.8 Horizon Code preset.

### Experimental 16K context (development branch)

Build `make four-long` and pass `--ctx 16384` to `sin four`, `sin run` or `sin chat` for this model. Above 2,048 positions this selects a separate binary with [indexed attention](../hybrid/qsa.hpp) for both target and predictor. Context includes the prompt and generated IDs. This does not change the default build. See [validation and limitations](../experimental/forge/native/README.md#qwen4-indexed-attention).

### Reuse a conversation (development branch)

After rebuilding `make four` or `make four-long`, add `--prefix-cache` to a server or `sin chat`. One session retains an exact prompt prefix and a snapshot of recurrent, convolution and lexical state. This is not compatible with draft recall. Use `--mtp --draft-tail` on the server to skip historical predictor outputs while updating its caches. [Measurement details](../experimental/forge/stride/README.md).

### Wide prompts (development branch)

`make bulk` builds a separate long-capable Qwen4 binary for `--tile 32`, `--tile 64` and `--tile 128`. The limit remains 2,048 unless raised with `--ctx`. These modes use 256-column rings for the lexical and convolution histories and always use early first-ID emission. They support the exact single-session cache, not experimental Wave32 weight files. [Measurements and examples](../experimental/forge/prefill/README.md).

For larger batches, `make span` adds `--tile 256` and `--tile 512` with 1,024-position history rings. Neither option changes context limits or uses approximate matrix arithmetic. [Compare the wide paths](../experimental/forge/scale/README.md) before choosing a tile for your workload.

### Reducing first-text latency

`--early-text` is an opt-in server experiment, not a default. Rebuild with `make four`. For example:

```sh
./sin four "$FIRST" "$SECOND" --serve 18747 --mtp --sidecar "$MTP" --width 3 --draft-vocab 65536 --early-text
```

The server processes a final prompt tile of any length from 1 to 16 without padding or splitting it into smaller passes. Only the last prompt row goes through the vocabulary projection. It yields that target's first ID before building the final predictor state, retaining the other hidden rows for the next step. Verification still scores every proposed position against the full target. This moves work across the first-token boundary, so compare **first text and total client time**, not decode rates alone. Server-side tool support is still disabled.

## Inspect without executing

```sh
python -m hybrid.qwen4 FIRST SECOND MTP
python -m unittest hybrid.test_qwen4
```

Pass the two stock UD-Q4_K_M GGUF shards in split order, then the standalone
MTP GGUF. This opt-in CPU check uses the standard library. It does not open a
GPU, map tensors, decode weights, run inference or benchmark anything. It
prints aggregate JSON on success and a generic error on failure. The ordinary
hybrid reader still rejects splits, IQ4 and extents above its original limit.
The tests use anonymous sparse files on Linux.

The inspector checks GGUF v3 directory bounds, block alignment, non-overlap
and file sizes per file, split declarations, selected integer dimensions and
the complete stock tensor name/shape/encoding sets. This is a **specific
layout check**, not a general Qwen4 loader. Requantization or repacking can
fail it. Passing does not authenticate the files, compare tokenizers or prove
that two same-shaped tensors contain the same values.

## Verified stock layout

- Split 0 has 911 tensors. Split 1 has only the per-layer embedding table:
  128 × 160,003,584 in GGML order, IQ4_NL (18 bytes per 32 elements),
  11,520,258,048 encoded bytes. Block 1 has the PLE convolution, key, value
  and three norms. The declared n-gram size is 3 with 8 heads per n-gram.
- The backbone has 40 blocks: 30 recurrent with fused QKV/gate and beta/alpha
  projections, and 10 indexed attention blocks (3, 7, …, 39; zero-based).
  Attention has 16 query and 2 KV heads of width 256, 64 rotary dimensions,
  and a separate 4-head indexer of width 128 with declared top-k 2048.
- Embedding width is 2048 and vocabulary size is 248,320. Four hyper-connection
  streams span 8192 channels with rank 256. Each block has shared and routed
  experts (256 routed, 8 selected, width 512). The first eight blocks use
  IQ4_XS (136 bytes per 256 elements) for routed gate and up projections.
- The main pair **already includes** indexed NextN block 40. The separate
  32-tensor sidecar repeats its 30 tensor shapes plus token embedding and
  output. Its 17 Q4_K matrices replace Q5_K matrices in that block; its
  token embedding is Q8_0 rather than Q5_K. It is not a third shard or an
  additional backbone layer.

## Native path

[Four](../hybrid/four.py) maps the first shard privately and uploads it to the GPU. The large IQ4_NL table stays on disk in the second shard. For each input position the host computes 16 row indices from the latest three text IDs and gathers 1,152 encoded bytes via positional reads. The loader checks the first shard's hash multipliers, vocabulary partitions, layer and EOS. The HIP path decodes these rows and applies the lexical gate and dilated convolution in block 1. This does not imply 1,152 physical bytes of disk traffic: page cache and faults matter.

Four residual streams carry 8,192 features. The [mixers](../hybrid/hc4.hpp) normalize the four groups, compute low-rank mixing weights, fold to 2,048 features and inject the block result back into the streams. Gated DeltaNet uses a **sigmoid**, not the Qwen3.6 SiLU output gate. The first eight blocks use [IQ4_XS](../hybrid/iq4.hpp) expert gates and up projections. At the default context cap the attention selection budget covers the entire causal history, so attention is dense. The long binary ranks completed four-token groups when the budget no longer covers them all.

[Native NextN](../hybrid/four.hip) pairs the normalized successor embedding with each of the four normalized target residual streams. Provisional predictor states are overwritten on commit. The verifier scores the entire target vocabulary, rolls back recurrent banks and overwrites rejected lexical history. The default 32-column PLE ring protects all nine preceding positions during a 16-row tile. Two controls are `--tile 1` and omitting `--mtp`. All modes are greedy; a confidence threshold or vocabulary limit changes proposals, never the target.

[Evidence, timing definitions and known divergences](../experimental/stock/README.md). For architecture semantics see the [Qwen4 reference](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [llama.cpp's GGUF conventions](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/qwen4exp.cpp).

### Sharing selected keys and values (development branch)

After `make quad`, try `./sin chat MODEL --ctx 16384 --tile 128 --quad --prefix-cache --staged-load`. When a prompt tile has at least 32 rows and reaches QSA selection, each block handles four query heads that use the same key/value head. Softmax and the output gate remain per query. Decode and speculative verification retain their original small-batch kernels. This does not change the selected positions, context limit or model format. [Measurement method and results](../experimental/forge/fan_results/README.md).
