# Gated DeltaNet: isolated recurrence and rollback (46–47)

From the repository root (Python 3.11+):

```sh
.venv/bin/python -B -m hybrid.test_delta
.venv/bin/python -B -m hybrid.test_delta --hip
```

The second command builds `hybrid/delta.hip` with `hipcc` for gfx1151 into
`build/delta/libdelta.so`. No weights or additional Python packages are needed.
This tests **one recurrent layer**, not model execution or generation.

## Tensor contract

`hybrid.delta.Reference(16, 32)` and `hybrid.delta.Device(library, 16, 32)`
start with zero state. Pass the shared library path to `Device` and use it
as a context manager. `step(q, k, v, g, beta)` takes flat `array('f')` values
for one token, one sequence. The synthetic fixtures exercise Qwen3.5-family
geometry including Qwen3.6 35B A3B (16 key groups, 32 value heads) and 27B
(16 groups, 48 heads). Head width is 128 for both keys and values.

- Q and K: `[groups,128]` after causal convolution and activation. Each key
  group serves a contiguous run of `heads/groups` value heads. Callers must
  unpack or reorder model-specific layouts before this boundary.
- V and returned output: `[heads,128]`. Log decay `g <= 0` and post-sigmoid
  update strength `beta` in `[0,1]`: one scalar each per value head.
- State `S`: `[heads,128,128]` in head/key/value order, FP32.

For each head, normalize Q and K separately by `sqrt(dot(x,x)+1e-6)`;
call these vectors `q` and `k`. The recurrence is

```text
P = exp(g) * S
r = beta * (v - kᵀ P)
S = P + k rᵀ
y = qᵀ S / sqrt(128)
```

The scalar Python reference forms the decayed matrix explicitly with double
intermediates. HIP uses a block per head, parallel norm reductions, and one
thread per value column. State remains on device between steps. Input and
output copies are synchronous; this is not a throughput benchmark.

## What a restore guarantees

`checkpoint()` copies **all** matrix entries and the token position into an
immutable host snapshot (2 MiB or 3 MiB of matrix bytes per layer). `restore(s)`
checks shape and length, overwrites the matrix, and resets the position.
Scratch tensors are overwritten by the next step. This is a full copy, not
an inverse update or a cursor rewind. Use only trusted, matching snapshots;
there is no model identity, persistence format, or concurrency control.
A complete decoder would also have to restore convolution history, attention
KV and any other mutable state. Projections, gate computation, gated output
normalization, model loading and decoder integration are outside this probe.

The tests include an analytic first write and half-decay read, a zero key,
shape rejection, and a seeded two-token prefix followed by divergent branches.
Each backend must restore exact bytes and replay both continuation outputs
and the final snapshot bit-for-bit. With `--hip`, every random step compares
all outputs and state elements against the scalar reference (absolute limit
`2e-6`, nonfinite values fail). A gfx1151 run observed these maximum errors:

| Groups / heads | Output | State |
| --- | ---: | ---: |
| 16 / 32 | 9.32e-9 or less | 2.99e-8 or less |
| 16 / 48 | 8.39e-9 or less | 2.99e-8 or less |

These short synthetic traces do not establish long-context stability or
agreement with a checkpoint's logits.
