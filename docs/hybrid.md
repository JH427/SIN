# Hybrid Qwen: structural plan and MTP verification (48–49)

**These tools inspect and verify only.** See the [Phase VI decoder](hybrid-decoder.md) for execution on 35B-A3B. Neither the planner nor the branch verifier enables hybrid generation in SIN. They are independent of the inference loader, require no GPU and do not modify the model.

```sh
python3 -B -m hybrid.inspect_model "$MODEL"
python3 -B -m hybrid.test_inspect  # includes a C++17 compiler test
```

The JSON plan uses zero-based block IDs. Merge `recurrent` and `attention` in index order for the backbone; `mtp` lists separate **embedded** NextN prediction blocks, not ordinary final transformer layers. The planner checks actual tensor families and shapes, including gated Q projection, convolution channels, expert routing and shared experts, and NextN projection and norms. It checks the declared NextN suffix against the directory. The interval is only a diagnostic: a mismatch does not overwrite the observed schedule. `outside_qwen_loader` compares storage types with the conventional Qwen3 loader; an empty list does not imply compatibility.

### Read-only checks on local GGUFs

| Model | GGUF architecture | Recurrent | Backbone attention | NextN | FP32 state bytes | FP16 KV bytes/token |
|---|---|---:|---|---:|---:|---:|
| Qwen3.6 35B A3B UD-Q4_K_XL | qwen35moe | 30 | 3, 7, …, 39 | 40 | 65,863,680 | 20,480 |
| Qwen3.6 27B UD-Q4_K_XL | qwen35 | 48 | 3, 7, …, 63 | 64 | 156,893,184 | 65,536 |
| Qwen3.8 27B Q4_K_M, Q5_K_M, Q6_K, Q8_0 | qwen35 | 48 | 3, 7, …, 63 | 64 | 156,893,184 | 65,536 |

The 35B model routes 8 of 256 experts in addition to a shared expert. Two further 3.6 derivatives (40-block MoE and 96-block dense) had no NextN block. Do not infer MTP availability or release version from architecture alone. State estimates count one FP32 delta matrix per value head and the last `kernel−1` convolution inputs per recurrent block. KV counts K and V at two bytes per element. Both exclude NextN, scratch, copies, and allocator overhead. These are layout estimates, not measured allocations.

Only little-endian, single-file GGUF v3 with the listed architecture families and encodings in `hybrid/inspect_model.py` is in scope. The reader caps the directory at 64 MiB, 2,048 keys, two million array elements, 8,192 tensors and 256 blocks. It checks tensor byte ranges and overlap against the regular file size. It does not decode weights, validate tokenizer contents, authenticate files, search for external sidecars or handle multimodal projectors. Unexpected additional tensors may be ignored. The JSON contains neither the model path nor arbitrary metadata strings.

### Native greedy branch selection

`hybrid/mtp.hpp` accepts up to 32 topologically ordered candidate edges, a target argmax at each node (including the committed root), vocabulary size and one optional EOS ID (`-1` disables it). Every target must be scored in isolation from sibling state. Invalid parentage, duplicate siblings and out-of-range IDs reject the tree. Follow only matching children, then emit the target correction or bonus unless EOS ended the path. Restore **all** caches to `checkpoint`, discarding siblings; if the last emitted token did not match an edge, consume it on the next forward. A KV index rewind alone cannot restore [recurrent state](delta.md).

This component tests the decision rule, not the provenance of supplied argmaxes. It does not implement NextN logits, sampling, branch scoring, checkpoint storage or throughput acceleration. Beyond this component, full execution requires hybrid weight binding, gated attention with partial rotary embeddings, convolution and [delta](delta.md) integration, shared expert execution where applicable, and synchronized rollback across the target and predictor.
