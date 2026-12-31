# TITAN II · check the routes, not just the text

[Plan](PLAN.md) · [Cases](cases.py) · [Raw aggregate results](pilot.jsonl)

A 16-ID continuation can agree while internal expert decisions have already changed. This Qwen4 pilot instruments the eight ordered expert IDs selected at every target MoE layer for each prompt position. It separately times **uninstrumented** builds. Normal inference does not collect routes.

| Arm | Change vs Jet |
|---|---|
| Stripe | Exact candidate. Interchange grid axes for wide Q8 four-output projections so adjacent X workgroups request the same weight tile on adjacent prompt subtiles. No change in lane/FMA order. Combine with VECTOR's small expert schedule during verification. This tests a bundle, not attribution to either component. |
| Guard | Positive control only. TITAN Fine three-plane integer matrix path with the 30 merged recurrent inputs restored to Jet; 170 accelerated matrices. |
| Guard-0 | Restore the first recurrent output projection too (169 accelerated matrices). Still approximate; routing and outputs are not guaranteed. |

All arms use one resident model and the original reversible TITAN panel preparation (200 matrices, 1,470,627,840 extra bytes verified, allocated for the whole screen). No disk conversion. A second, instrumented build copies one device tile of 40 × 128 × 8 IDs to separate scratch. Compare ordered lists and unordered sets separately. Count first differing sets in zero-based `[layer, row within tile]` order. `winners` counts different argmax IDs when scoring *all* positions in a forced prompt, not free generation. `stripe` also requires byte-identical full logits. The familiar `code-28` rolling case is a regression control only. The twelve new synthetic tasks use regular generated context, not independent production samples.

Wall and first-ID ms exclude model preparation, tokenization and diagnostics. One warm round and two reversed rounds per prompt, rotating the start between prompts. Report median of per-prompt mean times, and median of paired percentage savings averaged within each prompt. Wins use positive paired savings, not pooled times. Jet and Stripe outputs must match serial Jet for all 16 greedy IDs; Guard-0 differences are recorded, never considered exact. No cache or early stops. See [plan](PLAN.md) for policy.

```sh
# Standard SHNF v2 Qwen4 35B UD-Q4_K_M with Q4_K sidecar; idle gfx1151
make titan2
SIN_STAGED_LOAD=1 python -m experimental.warp.titan2 "$FOUR_IMAGE" > local-titan2.jsonl
python -m experimental.warp.titan2.report local-titan2.jsonl
# CPU only, archived results
python3 -B -m experimental.warp.titan2.report
```

## Results · Radeon 8060S

| Arm | First ID | Paired saving | Full | Paired saving | Full paired wins |
|---|---:|---:|---:|---:|---:|
| Jet | 655.09 ms | — | 879.03 ms | — | — |
| Stripe + VECTOR | 651.68 ms | 0.55% | 870.69 ms | 0.59% | 12/12 |
| Guard-0 (approximate) | 622.86 ms | 4.94% | 844.15 ms | 3.71% | 12/12 |

All 117 uninstrumented generation calls (including the separate control) matched the corresponding 16 serial Jet IDs. This alone would hide the following differences:

| Route differences vs Jet | `code-28` ordered / set | New ordered / set | New forced winner differences |
|---|---:|---:|---:|
| Stripe + VECTOR | 0 / 0 | 0 / 0 | 0 |
| Guard | 1,769 / 908 | 1 / 0 | 0 |
| Guard-0 | 0 / 0 | 83 / 36 | 0 |

The control has 5,120 layer-position rows and the new cases 122,880. The original Guard's first set switch on `code-28` is at layer 4, row 51, with six changed forced winners in that prompt. Restoring one more projection removes those differences **but does not make the path exact**. In the new Japanese case, Guard-0 first changes the expert set at layer 21, row 60 of tile two (absolute zero-based position 188). All 36 set differences are on that input. This is an observed first difference, not proof that the layer caused every later divergence.

Stripe matched all 794,624,000 audited FP32 logits (3,200 positions, including control) and ordered prompt routes. Its gain is below the 5% promotion threshold. The approximate path also falls short and changes routing. **Neither is promoted.** No counter-based claim about physical DRAM traffic or cache hit rate follows from the grid change.
