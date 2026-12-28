# Hybrid context suite

Check greedy **output IDs**, not all logits or answer quality. Each request starts with a pipeline reset. Compare serial one-row prefill and decode against tiled prefill (default 16) with MTP width 5, using the same resident model and pipeline draft defaults. This changes both prefill and decoding; it does not isolate the effect of either.

## Run from the repository root

CPU only, standard library, no checkpoint or device access:

```sh
python3 -B -m experimental.context_suite --self-test
```

This uses a byte tokenizer and a fake generator. It checks prompt lengths and tails, mode settings, repeated stop IDs, inclusive truncation and detection of injected overshoots. It does not test model behavior.

For GPU runs, set `HYBRID` locally to the supported XL GGUF with NextN. Use the matching long-context Python and HIP pipeline build on gfx1151. The harness requires `depth + count - 1` positions; a legacy engine without `context` is treated as 256 positions and cannot run these cases. No automatic shortening.

```sh
make pipeline
# Shortest quick comparison: depth 257, nine output tokens, no stop replays.
.venv/bin/python -B -m experimental.context_suite "$HYBRID" --smoke --no-stops
# All four depths, 16 tokens, including stop replays.
.venv/bin/python -B -m experimental.context_suite "$HYBRID" > context.jsonl
# Fixed-length timing only, alternating which mode goes first on each pair.
.venv/bin/python -B -m experimental.context_suite "$HYBRID" --depth 512 --depth 2048 --tile 16 -n 32 --repeat 4 --no-stops > timing.jsonl
```

`--smoke` fixes depth and count; omit `--no-stops` to exercise stops too. Stop replays each redo the entire prefill and can dominate run time.

## Actual inputs

No chat template, user corpus, randomness or previous completion. For each row below, concatenate 400 copies of its body pattern (`i` = 1 through 400, `n` = 1 + ((17 × i) mod 97), decimal), then its literal task tail. `\n` denotes one newline. Encode the entire string with the checkpoint BPE and take the **last** indicated number of IDs, so the first line may be partial. The four tasks are independent, not nested prefixes.

| Depth | Body pattern | Task tail |
| ---: | --- | --- |
| 257 | `Shelf {i}: {n} blue cups and two red bowls.\n` | `Shelf 0: nine green plates.\nWhat is on shelf 0?\nAnswer:` |
| 512 | `def scale_{i}(x):\n    return x * {n}\n\n` | `def square(x):\n    # Return x multiplied by itself.\n    return` |
| 1024 | `{i},west,{n},open\n` | `0,east,42,closed\nConvert the final CSV row to JSON using keys id, zone, load, status.\n{"id":` |
| 2048 | `On day {i} the lighthouse flashed {n} times over the calm sea.\n` | `At dawn the lamp went dark. The keeper climbed the stairs and found` |

## Read the JSONL

- `input`: exact `prompt_ids`, decoded `prompt`, task `tail`, depth and engine capacity. IDs are authoritative, including for generated text decoded with replacement. The model filename is not logged.
- `fixed`: no stop IDs, even for EOS. The first serial output per case (`reference: true`) defines the oracle. Compare every subsequent output, including serial repeats, to that same sequence. `first_difference` is zero-based, including a missing or extra token; null means exact equality.
- `stop`: after the fixed pairs, replay both modes once per distinct stop ID drawn from oracle positions 1, 2, 6, 7 and 8 (one-based, if present). Keep the original count. Expected output ends **including the first occurrence** of the chosen ID. These positions probe the first prediction and nominal draft, bonus and following-token boundaries for width 5; actual acceptance can move the boundaries. This does not certify every internal branch.
- `summary`: mismatching runs; a mismatch causes nonzero exit. A missing summary means the run did not finish normally.

For timing, compare matching `fixed` rows of equal depth and count. Pipeline `wall_ms` includes reset, prefill and generation but excludes loading the model, making prompts and writing JSON. `prefill_ms` runs through the first prediction and any initial draft work; `decode_tps` excludes the first output. `hits` and `trials` are pipeline draft counters. There is no hidden warm-up. Retain raw pairs, identify any warm-up excluded, and record the code revision, model identifier, device and build settings separately without local paths. Different tasks at different depths confound cross-depth speed comparisons.
