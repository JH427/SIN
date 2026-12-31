# GHOST · learned four-offset pilot

Can we turn a frozen Qwen4 feature into four useful proposals in a single feed-forward pass? The [previous retrieval test](../ghost_results/README.md) could only copy entire spans. This network can propose new combinations, but **only from a training-derived vocabulary**. It does not modify Qwen4, replace NextN in normal inference or serve model output.

## Reproduce the experiment

From the repository root with the existing SIN Python environment active, on an idle gfx1151 system with Zen 5, ROCm and G++. Set `FOUR_IMAGE` to a local standard SHNF v2 Qwen4-35B-A3B UD-Q4_K_M image with Q4_K sidecar that you have the right to use for this experiment. Review the [fixed pilot protocol](PLAN.md) and [synthetic prompts](prompts.py) first. **Running `experimental.warp.learned` explicitly trains a temporary head.** For the included results alone use the last command, with no image, compiler, training or GPU required.

```sh
make ghost-learned
ulimit -c 0
SIN_STAGED_LOAD=1 python -m experimental.warp.learned "$FOUR_IMAGE" > local-pilot.jsonl
python -m experimental.warp.learned.report local-pilot.jsonl
# Offline, with the archived run instead:
python3 -B -m experimental.warp.learned.report
```

The runner takes no text, log or dataset path. It emits aggregate scores and per-request timings, not tokens or activations. No checkpoint, training corpus or feature cache is written. Rerunning means refitting. The time guard is checked between requests, not a hard process timeout. Floating-point math, C++ random distributions and shuffle order can differ between toolchains. `make check` trains only on trivial artificial vectors as a CPU implementation test, not on model data.

## Protocol

```text
Frozen target → 2,048 FP32 values immediately before the vocabulary head
                + the live winner already produced by that head
                         ↓
          shared linear projection + learned token embedding + bias
                         ↓
                    96 tanh values
                         ↓
            four 256-class linear classifiers
                         ↓
    [live, proposal 1, proposal 2, proposal 3, proposal 4]
                         ↓
         full Jet target → accept prefix, correct or emit bonus
```

The four heads are independent given the shared representation. They do **not** consume one another's predictions. This CPU reference computes them in a loop, not as four simultaneous GPU kernels. The 2,048 values are scaled to L2 norm four. The 255 most frequent training target IDs plus one `other` class define the output and token embedding tables. Ties in the shortlist go to the lower token ID. The model learns `other` but cannot emit it; the best concrete ID is proposed. No draft training on evaluation outputs.

- **Fit.** 36 synthetic prompts × 48 greedy target outputs. The first 44 roots per prompt have four following labels, giving 1,584 training examples. Single-threaded C++ SGD, summed cross-entropy over four offsets per update, seed 427. The logged loss is the mean per-head online training loss in nats, not a validation score. The target and sidecar remain frozen.
- **Quality.** After freezing the head, 12 disjoint strings × 44 roots. Score the consecutive correct prefix before the first miss (0–4). Later correct guesses do not repair a miss. Token-only mode predicts each offset's most common training ID for the live token, with a global per-offset fallback. This baseline is not confined to the 255-ID shortlist. The model also gets features, so this is not an ablation of features alone. Full NextN chains four proposals without a gap threshold. The hindsight ceiling counts the initial run of in-vocabulary truth IDs, not an available online policy. These are overlapping windows on short continuations, not independent requests. Structured templates intentionally overlap in syntax.
- **Timing.** Serial Jet, practical NextN (width 4, recall prefix 8,192, gap 1, draft-tail), and learned proposals each generate exactly 48 IDs without early stopping. Both speculative paths do full target verification; the learned path uses the last committed row, not the last speculative row, for the next draft. The timer includes prompt processing, host transfers, proposal generation, verification and rejected work. It excludes loading, tokenization, fitting, the diagnostic quality pass and comparison to reference. Warm each path, then measure twice in opposite orders. NextN occupies the middle slot both times. Report medians of the per-prompt two-run means and separately the median paired per-prompt relative time change. Do not divide cohort medians to reconstruct paired savings.

The probe is intentionally short. There is no EOS, streaming, long-context, cache, production concurrency or external engine claim. The vocabulary ceiling limits **prefix coverage**, not directly wall time. No speed inference from training loss or independent offset accuracy.

## Results on Strix Halo

[Aggregate pilot records](pilot.jsonl) · Radeon 8060S / Ryzen AI Max+ 395, ROCm 7.2. Total 167.43 s including loading and data generation. In-memory head: 320,608 FP32 parameters (1,282,432 bytes); training feature array: 12,976,128 bytes. Fit: 0.457 s; online loss 4.307 → 0.681 nats. The scores below, not loss reduction, determine the decision.

| Domain | Roots | Token mode | Learned | Learned shortlist ceiling | Full NextN |
|---|---:|---:|---:|---:|---:|
| Code |132|24|61|185|404|
| Structured |132|88|191|292|528|
| Prose |132|5|10|122|188|
| Multilingual |132|26|23|104|302|
| **Total matching prefix IDs** |**528**|**143**|**285**|**703**|**1,422**|

The learned head got 163, 122, 109 and 96 individual offset predictions right, respectively, out of 528 each. Only 19 roots matched all four successors, all on structured cases. Even perfect prediction within this fixed shortlist falls short of NextN's prefix count in every domain. That ceiling does not apply to a dynamic vocabulary, another model, or a predictor that can copy other live IDs.

| 48 output IDs | Serial ms | Practical NextN ms | Learned ms | Learned vs serial, paired saving | Learned vs NextN, paired saving |
|---|---:|---:|---:|---:|---:|
| Code |985.59|475.59|1,157.19|−18.31%|−143.43%|
| Structured |1,138.15|544.61|817.91|+28.14%|−57.72%|
| Prose |1,007.66|793.49|1,481.49|−45.94%|−86.70%|
| Multilingual |1,001.48|575.68|1,318.38|−29.23%|−140.10%|
| **All** |**1,004.57**|**560.15**|**1,237.06**|**−24.25%**|**−113.02%**|

All 108 measured and warmup calls matched the target's 48 greedy IDs. Across the 12 requests (one round), the learned path accepted 150 of 1,563 paid proposals versus 362 of 515 for practical NextN. Paid counts include unused suffixes after a mismatch, not independent rejection observations. Each request needs 47 committed outputs after the prompt winner. The learned path therefore needed 414 target checks versus 202 for NextN. This explains why a small head alone is not enough. Timing includes the host reference implementation; it does not measure a hypothetical optimized GPU predictor.

**Decision: reject this proposal policy.** Zero wins over NextN by per-prompt mean wall time. Keep the exact verifier and incumbent policy. Before training another model, measure which causal candidate sets could actually cover more of the missing successors. Freeze new data for any follow-up; do not optimize on this test set.
