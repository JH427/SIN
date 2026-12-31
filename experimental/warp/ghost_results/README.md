# GHOST · can we copy four successors from a similar hidden state?

**No training, no new weights, no serving.** This is a test of one candidate source for parallel proposals, not an implementation of a trained multi-token predictor. It asks whether the final feature vector contains enough information to select a useful four-ID span from the *same request*. If copying fails even with perfect selection, speeding up the lookup alone cannot fix the coverage problem.

## Reproduce

In a clean `main` checkout on gfx1151 with the project Python environment active and the standard local Qwen4-35B-A3B UD-Q4_K_M SHNF v2 image with Q4_K predictor:

```sh
make ghost
SIN_STAGED_LOAD=1 python -m experimental.warp.ghost "$FOUR_IMAGE"
```

The [runner](../ghost.py) uses four fixed synthetic [fixtures](../../forge/elastic.py), truncated to at most 128 prompt IDs. It takes no user text or dataset. A separate [HIP library](../ghost.hip) reads the final 2,048-float mixed target row immediately before the predictor overwrites scratch. The comparison runs in memory. No hidden rows, prompts or generated IDs are saved; the runner prints [aggregate counters](retrieval.jsonl). A synchronous readback and Python cosine search are **not** a proposed inference hot path.

## What the numbers count

1. Generate 96 serial Jet IDs with stops disabled. Reset and replay the prompt and each new winner through the target. Verify the current winner against the serial run. For each of the 92 positions with four reference successors left, independently propose four IDs. These windows overlap; they are not 92 independent requests or an actual speculative schedule.
2. Only consider earlier occurrences of the current ID with a preceding input feature and **four already known** following IDs. The latest occurrence, longest matching token suffix and cosine-nearest hidden row each select one span. The feature at input position `i` precedes the known ID at `i+1`. Ties favor the latest source. No prior span means abstention, scored as zero.
3. NextN instead consumes the actual winner and then chains three predictor calls, using the full 248,320-ID vocabulary, no recall and no gap stop. Overwrite provisional predictor history on the next target step. The stored reference continuation is used to score, never to propose.
4. Count only the consecutive matching prefix, stopping at the first miss. A perfect four-ID draft scores four, not five. The **copy ceiling** uses hindsight to pick the best *available* span at each position. It cannot run online and does not bound a learned predictor or other sources.

| Prompt | Eligible / 92 | Recent | Suffix | Feature | Copy ceiling | NextN on eligible | NextN on all |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cache code |44|20|16|20|27|115|238|
| Story |25|2|2|2|2|34|121|
| Orders |88|71|84|117|142|282|295|
| Assignments |91|212|175|195|260|364|368|
| **Total** |**248 / 368**|**305**|**277**|**334**|**431**|**795**|**1,022**|

Feature retrieval beat the text baselines on orders but lost to recency on assignments. Even perfect span selection on the 248 eligible positions would recover only 431 matched successors versus NextN's 795. On all 368 positions, adding the feature proposal as a free alternative to NextN could improve the local prefix sum by **two IDs** (`feature_extra`, sum of positive differences). That is not an end-to-end speed estimate. `multiple` counts positions with more than one candidate; `*_complete` counts four matches.

**Decision:** do not replace NextN or build a GPU search index for this rule. The result is about a limited candidate set, not the feasibility of generating novel successors from hidden features. A future learned head would need separately authorized training inputs and evaluation on unseen sessions, including its actual verification and recovery costs.
