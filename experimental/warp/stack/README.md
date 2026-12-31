# FRACTAL II · How much state must survive a branch?

CPU-only scheduling study for SIN's Qwen4 35B [tree verifier](../gpu/README.md).
The **abstract** of Fei et al., [TreeStack, arXiv:2612.44947](https://arxiv.org/abs/2612.44947),
suggested maximum-demand-last and layer sharing. This is an independent
model, not a reproduction of their kernels, commit method or results.

From the repository root (Python standard library):

```sh
python -B -m unittest experimental.warp.stack.test_stack
python -B -m experimental.warp.stack
```

## Single-pass scoring

Use [Plan](../tree.py)'s topological parent vector: one known input at row 0,
up to 15 total nodes, logical positions below 2048. Change **only** the order
of recurrent updates, not row addresses. For one recurrent layer, read a
parent matrix and produce a writable child matrix. The last child may
replace its parent; otherwise write directly to another slot. Count even a
leaf's transient result, but not the immutable incoming bank. No spilling,
recomputation or output-only leaf shortcut during scoring.

For a leaf demand is 1. For children with demands `a >= b >= ...` visit a
maximum last: that subtree can inherit the parent slot, all others need
one retained parent beside their own slots. Demand is `max(a, 1+b)` (unary:
`a`). Direct source/destination addressing needs no separate stack copies.
The parent survives every earlier subtree; induction gives each row exactly
its serial ancestor state. Interleaving cannot lower the bound: until the
first of the two largest subtrees finishes, either the other has a live
frontier or its parent is still needed to start it. Thus the first costs
at least `b+1` at its peak, and the larger always needs at least `a`.
Demand `s` requires at least `2^(s-1)` leaves and `2^s-1` nodes, hence at
most four writable slots here. This is not a bound on all verification memory.

The simulator uses unique row labels and immutable tuples as symbolic states;
the observer sees the entire path for testing only. The test oracle tries
all legal next updates via pending-set DP, independently of DFS, and compares
all rows and all possible committed endpoints with a physical-order bank
reference. Through seven rows: 874 topologically numbered trees, 5,913
endpoints. Also checks the fixtures below, invalid inputs and byte counts.
No claim about FP32, logits, routing, predictor or kernel equivalence.

## Commit is a separate pass

After all layers, target selection can stop at **any** row. The correction
or bonus is still unconsumed. Discarding per-layer scratch destroys even a
winning leaf's earlier-layer states. Keep a replay tape per node **per
recurrent layer**: raw post-convolution K (2048), V (4096), alpha and beta
(32 each), FP32. In [delta](../../../hybrid/pipeline.hip), Q and the output
gate affect readout, not the stored update. Replay K normalization, decay,
prediction and update with unchanged weights and arithmetic, from the
incoming bank into a separate commit bank, then in place there. Publish
only after success. This models the dependencies, not numerical execution.
Without that tape or equivalent storage, recovering projected inputs could
require another model pass. Cancellation before commit needs no replay.

For `n` rows and `d` consumed inputs (root included):

- Score `30n` matrix updates; replay **another `30d`** without readout.
  At one logical state read and write per update that's `120(n+d)` MiB
  of state payload, not measured traffic. Tape writes `744960n` bytes and
  replay reads `744960d` bytes, excluding weights, packing and other work.
- As in [compact](../tree.hip), copy only path rows whose physical index
  differs from depth, forward in place. Each moves 1,089,536 bytes **each
  way**: 30 conv columns, lexical history and hidden x (8192 floats each),
  plus 10 K/V pairs (512 floats per side). Predictor refresh still required.
  Current FRACTAL does this compaction but selects a bank without replay.

## Synthetic report

Maxima over every possible endpoint, not acceptance predictions. Fork uses
`0-1-2-3-4` and `0-1-2-5-6`; comb adds a leaf at each nonterminal spine
row. Binary is perfect. Peak includes an incoming and a preallocated output
bank, shared layer scratch **and** tape, even if their lifetimes could overlap.

```text
shape n slots verify replay_max moved_max tape_B peak_B workspace_B
chain 15 1 450 450 0 11174400 139100672 1574588420
star 15 2 450 60 1 11174400 141197824 1576685572
fork 7 2 210 150 2 5214720 135238144 1570725892
comb 15 2 450 240 1 11174400 141197824 1576685572
binary 15 4 450 120 3 11174400 145392128 1580879876
```

One layer slot is `32 × 128 × 128 × 4` = 2 MiB. A bank spans 30 of 40
layers = 60 MiB. [Elastic](../../forge/elastic_results/README.md) uses
16 banks (960 MiB) vs six (360 MiB), hence +600 MiB. Its linear layout
can overwrite the start and fit 16 inputs; FRACTAL reserves the start and
fits 15. Existing allocation is fixed even for a small tree.

Our hypothetical layout costs `120 MiB + slots × 2 MiB + n × 744960 B`.
Four slots mean 8 MiB **shared**, not 8 MiB total and not 8 MiB per layer
persisting through selection. With 15 rows the upper bound is 138.66 MiB
including commit. `workspace_B` substitutes this for the 16 banks in the
[reported 2,442,120,708-byte workspace](../results/README.md), holding
KV, rings, scratch and other storage fixed. It's a projection for a redesigned
single workspace, excluding alignment changes, scheduling metadata, model,
other sessions and checkpoints. Provision to the maximum for a fixed build;
keeping the old banks for linear fallback would defeat the substitution.

**Decision:** memory hypothesis only. A chain can double the number of
matrix updates and even a root-only commit needs replay. No speed inference
or runtime change. Before integration, require independent byte comparisons
of every row, selected banks and continuations including stops and rollback,
then measure complete calls including tape, replay, compaction and catch-up
against both linear and tree controls under the [research gates](../../RESEARCH.md).
