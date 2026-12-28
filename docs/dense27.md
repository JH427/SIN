# Qwen3.8-27B · dense text GGUF bindings

`hybrid.dense27` is a CPU-only layout check, not a decoder. It needs no native build or GPU. From the project root, set `MODEL` to a trusted immutable single-file GGUF:

```sh
python -m hybrid.dense27 "$MODEL"            # aggregate JSON, no tensor contents
python -m unittest hybrid.test_dense27      # synthetic checks
python -m hybrid.test_dense27 "$MODEL"       # also validate one or more local GGUFs
```

The loader uses `inspect_model.directory` for GGUF v3 bounds, alignment, overlap and block packing checks, then `inspect_model.plan` for required tensor names and extents. It further requires the exact schedule, 866 tensors, dimensions and per-name GGML types below. It does not select by filename. This identifies a compatible **layout**, not a model identity or a guarantee about weight values. It does not validate tokenizer semantics, multimodal metadata, numerical parity or GPU execution. `executable: false` refers to this planner.

## Observed files

All four Unsloth Qwen3.8-27B text GGUFs passed the directory and binding checks. Each reports `qwen35`, quantization version 2. Tensor bytes exclude the GGUF directory and padding; the last column is a subset, not an additional allocation.

| Profile (file type) | F32 | Q4_K | Q5_K | Q6_K | Q8_0 | Tensor bytes | Block 64 bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M (15) | 456 | 294 | 48 | 67 | 1 | 17,095,778,304 | 289,527,808 |
| Q5_K_M (17) | 456 | 0 | 294 | 115 | 1 | 19,823,058,944 | 324,261,888 |
| Q6_K (18) | 456 | 0 | 0 | 361 | 49 | 22,873,411,584 | 361,166,848 |
| Q8_0 (7) | 360 | 0 | 0 | 0 | 506 | 29,036,089,344 | 451,319,808 |

Base matrix types in table order are Q4_K, Q5_K, Q6_K and Q8_0. Embedding uses the base type. Exceptions:

- All vectors (including all norms) and `ssm_conv1d` are F32. `ssm_alpha` and `ssm_beta` are F32 except in Q8_0, where both use Q8_0.
- `output.weight` is Q6_K except in Q8_0. `nextn.eh_proj` always uses Q8_0. `ssm_out` uses Q5_K, Q6_K, Q8_0 and Q8_0 respectively.
- In both mixed profiles, `ffn_down` and the applicable `attn_qkv` or `attn_v` use Q6_K at zero-based indices `0..7`, `10,13,...,55`, `56..64`; otherwise use the base type. Other mixtures are intentionally outside this contract.

## Porting contract

Use `with Dense27(path) as model:`. `model.data` is a private copy-on-write mapping; treat it as immutable and release all exported buffers before exit. `model.tensors[name]` is a `backbone.Binding` with GGUF-order `shape`, numeric `kind`, **absolute file** `offset` and byte `stride` per encoded row. `model.rows(name, first, count)` returns `(offset, length)` in bytes. When uploading the entire file preserve these offsets; when repacking, rebase each tensor explicitly. Use 64-bit byte offsets. No implicit dequantization or transpose.

The following is the target text layout. Shape checks alone cannot verify head order, gating or arithmetic; compare against an independent forward pass before relying on it.

- `[delta, delta, delta, attention]` × 16, then one **separate** NextN attention block (64). Width 5,120, RMS epsilon ~1e-6, vocabulary 248,320, advertised context 262,144. Dense SwiGLU in every block: gate and up `(5120,17408)`, down `(17408,5120)` in `(columns, rows)` order. No router or shared experts.
- Delta: packed Q/K/V widths `2048 | 2048 | 6144`, causal 4-tap convolution over 10,240 channels. Q/K each 16 heads, V and gate each 48, width 128. For a contiguous-group delta kernel gather V and per-value-head parameters using `GROUPED` (`0,16,32,1,17,33,...`); gather output with `UNGROUPED` before gating in GGUF order. These permutations are **not** interchangeable. Keep the three previous convolution columns in the same order as the incoming packed projection.
- Attention: 24 queries, 4 KV, width 256. Interpret 12,288 Q projection outputs as 24 pairs of 256 query and 256 gate channels. KV group `h // 6`; output projection takes 6,144 channels. Partial RoPE width 64, base 10,000,000. Observed sections `[11,11,10,0]`; text uses equal positions on all axes, so the shared parser skips this array.
- NextN `eh_proj` takes 10,240 columns (normalized embedding then normalized hidden), 5,120 rows. Keep its KV separate; use the shared output matrix with the sidecar head norm.
- Provision input scratch for **17,408** floats and output for **248,320** floats. An 8,192-column projection cap cannot cover FFN down or NextN fusion. Dispatch by binding, not nominal quantization. Q4_K_M minimizes transfer bytes but still requires Q5_K in every delta block.

FP32 backbone recurrent state including convolution history costs `48 × 4 × (48 × 128² + 3 × 10240)` = **156,893,184 bytes** per sequence. FP16 K+V costs **65,536 bytes/token** across backbone attention, plus **4,096 bytes/token** if retaining NextN. These are logical sizes, excluding allocator overhead, snapshots, host copies, activations and scratch. Context metadata is not an allocation recommendation.
