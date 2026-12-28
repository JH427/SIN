# Phase VI · Resident target and native verification

Ryzen AI Max+ 395, Radeon 8060S, ROCm 7.2, gfx1151. Single-sequence, greedy, raw text. **Experimental, not a promotion suite.** Load and tokenization excluded. These are short, public fixtures, not independent prompt cohorts. All scripts below run from the repository root. Keep GPU runs sequential.

## 57–58 · Two inputs, one target traversal

`HYBRID` is the Unsloth Qwen3.6-35B-A3B-UD-Q4_K_XL GGUF with the NextN block. This is a separate path from the [mixed reference](../../../docs/hybrid-decoder.md). It requires the exact supported geometry and encodings; no API serving, batching of independent requests or 27B support. At most 256 consumed positions. Use a trusted local model.

```sh
make pipeline
./sin pipeline "$HYBRID" 'The capital of France is' --mtp -n 64
make pipeline-test HYBRID="$HYBRID"
.venv/bin/python -m experimental.hybrid_verify "$HYBRID"
.venv/bin/python -m experimental.hybrid_race "$HYBRID" --rounds 5 --tokens 64
```

The [HIP pipeline](../../../hybrid/pipeline.hip) keeps embeddings, RMS, packed projections, convolution, 30 Gated DeltaNet states, ten gated attention layers, routing, eight selected experts plus the shared expert, head and argmax on device. The host dispatches kernels, controls the cursor and receives winner IDs, not activations. Dense two-row projections reuse decoded weights. Routed projections still run per assignment. Q8_0 and Q5_K use eight-value strips alongside the conventional Q4_K and Q6_K unpackers. No expanded weight bank.

[NextN](../../../hybrid/pipeline.py) takes the normalized successor embedding followed by the normalized target hidden vector. It has separate attention history and predicts **one** token beyond the already confirmed token. Feed both into a single target traversal. Row zero always commits to the active matrix bank. Row one reads that update and writes the other bank. On acceptance flip banks and emit the bonus; otherwise stay on the current bank and emit the correction. Overwrite discarded convolution and KV entries at the next cursor. Advance the predictor only on committed rows. There are two 60 MiB recurrent banks plus full bounded convolution history and KV, not a compact journal. No state copies to the host on rejection.

* [Short checks](fast.jsonl): six prompts × seven expected IDs from the independent reference. All 42 matched in each of serial, paired prompt, NextN and perturbed NextN. Natural hits 17/18; all 30 perturbed proposals rejected. Timings in this check are not benchmark trials.
* [Forced history](verify.jsonl): first 256 IDs of the public recurrent research note. Each of 248,320 FP32 logits at **every position** matched byte-for-byte between a serial pass, a paired pass and a pass discarding the second input at every opportunity. Five synthetic stop-token checks. This compares SIN against itself, not against another implementation's floating point.
* [Warmed calls](race.jsonl): one warmup per mode then five alternating pairs per case. Both use paired prompt evaluation. All 36 outputs including warmups matched the same-case SIN serial IDs. Median time includes reset, prompt, predictor startup, verification, rejection and tail. Decode excludes prompt and the first output; in MTP the prefill timer includes preparing the initial proposal.

| 64 outputs | serial tok/s | NextN tok/s | serial → NextN wall ms | hits / tries |
|---|---:|---:|---:|---:|
| Prose | 53.93 | 75.48 | 1,347 → 1,019 | 29 / 34 |
| Code | 53.86 | 75.87 | 1,464 → 1,134 | 29 / 33 |
| Counting | 54.08 | 80.63 | 1,419 → 1,044 | 31 / 31 |

## 60 · External control, not a championship

[llama.cpp b13097 Vulkan on RADV](ext.jsonl), same file and token IDs, `llama-server -m "$HYBRID" -ngl 99 -c 512 --no-warmup -np 1 --no-cache-prompt --cache-ram 0 --host 127.0.0.1 --port PORT -lv 4`. Restart the isolated server for each width; append `--spec-type draft-mtp --spec-draft-n-max N` for widths 1 and 2. POST `/completion` with `prompt` set to the `input_ids` array from the SIN race, `n_predict:64`, `temperature:0`, `cache_prompt:false`, `return_tokens:true`. All calls reported `cache_n=0`. One warmup, three measured repeats per case, modes run separately. Median server decode tok/s and median sum of prompt + predicted ms, **not** client wall time. Different serving stacks, context allocations and timing boundaries; no tuned-fork or long-context claim.

| Vulkan | prose tok/s · ms | code tok/s · ms | counting tok/s · ms |
|---|---:|---:|---:|
| Plain | 61.69 · 1,113 | 60.77 · 1,152 | 61.38 · 1,121 |
| MTP 1 | 82.65 · 861 | 78.01 · 930 | 84.19 · 846 |
| MTP 2 | 95.25 · 763 | 83.14 · 896 | 92.28 · 797 |

**Vulkan MTP remains faster.** Counting matched across all modes. Plain Vulkan diverged from SIN on code at output 23. Vulkan MTP also diverged on prose at 46; width-one code runs did not all follow the same path. `same` compares each Vulkan output with SIN, not with Vulkan plain. Different continuations can change acceptance and active experts. The cause of the divergences is unresolved. No assertion of cross-engine equivalence.

## 53–56 · Conventional Qwen3

`SMALL` = Qwen3-0.6B Q4_0, `DENSE` = Qwen3-8B Q4_1, `CODER` = Qwen3-Coder-30B-A3B-Instruct Q4_K_M. These tests do **not** run on the 35B decoder.

```sh
make gpu phase4-scheduler build/vicache/kv.so
.venv/bin/python -m experimental.race "$DENSE" "$CODER" --draft "$SMALL" --rounds 2 --tokens 32 --source experimental/table.inc --predictive
.venv/bin/python -m experimental.online "$SMALL" --rounds 5
.venv/bin/python -m experimental.online "$CODER" --rounds 5
.venv/bin/python -m experimental.kv "$DENSE" --positions 512
.venv/bin/python -m experimental.kv "$CODER" --positions 512
.venv/bin/python -m experimental.branches "$SMALL"
.venv/bin/python -m experimental.branches "$CODER" --rounds 2
```

**53 · [Predictive gate](../../../docs/predict.md).** [72 calls](predict.jsonl) including warmups, all ID-equal. On Coder prose the gate avoided the fixed draft loss (472 vs 582 ms; ordinary 472). Dense prose took 558 vs fixed 501 and ordinary 881 ms. On the repeated source fixture existing adaptive was fastest on both models. Two measured rounds on familiar fixtures cannot validate the priors on unseen workloads.

**54 · [Online attention](../../../docs/online.md).** `--online` is opt-in. [Small](online.jsonl) and [Coder](onlineC.jsonl) matched 16/16 checkpoint winners, but logits changed by up to 1.10e-5 absolute. At 2,047 visible keys, width 32, speed ratios were 1.164× and 1.037×; at 2,048 keys, width one, 1.014× and 1.011×. Coder at depth 33 slowed to 0.942×. Separate passes, not paired full calls.

**55 · [KV oracle](../../../docs/kv.md).** [Dense](kvD.jsonl) and [Coder](kvE.jsonl), 512 positions and first/middle/last layers. FP16 halved the logical payload with relative attention-output L2 below 0.0004. INT8 at 3.56× compression reached 0.0684; affine INT4 at 5.33× reached 0.452. Rotated INT4 reduced the worst observed error to 0.148 but did not win every layer. No compressed inference or speed claim.

**56 · Alternate prefix.** `--branch-mib 64` implies caching and budgets extra FP32 K/V for one alternate path, capped at context size. Single trusted session only. No file watcher or cross-user isolation: exact token prefixes determine validity, so changed source must actually be present in the new prompt. Compare live and parked prefixes excluding the final query token, prefer live on ties, exchange K/V on device on an alternate hit, park the current branch on a split, and discard indexes after interruption. No disk cache. Do not combine with WMMA. [Small](branches.jsonl) and [Coder](branchesC.jsonl) alternated two 128-token source excerpts with eight outputs, A/B/A/B/A/B. Median six-request total including priming went from 375 to 230 ms and 4,073 to 1,786 ms respectively. Five and two measured pairs. All revisits restored 127 tokens. Request arrays: document index, reused tokens, alternate tokens, prefill and wall ms. Checks include a tight cap, third-branch eviction, cancellation, reconfiguration and uncached greedy parity.

## 59 · Heterogeneous feasibility

CPU lookup and source proposals remain available. Earlier concurrent streaming measured less combined bandwidth than GPU alone; see the [silicon notes](../../research/silicon.md). Read-only checks (`lspci -k`, `/sys/class/accel`, kernel log) found the Strix Halo NPU PCI function but no bound accelerator. `amdxdna` reported `Running without IOMMU not supported` and probe error -22. No system changes or XDNA timing. NPU execution and concurrent CPU expert offload remain unvalidated.
