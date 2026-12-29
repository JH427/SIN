// Lab-only Qwen4 target. A candidate node is a physical batch row, never
// a logical time step. All ancestors precede their descendants.
#include "../../hybrid/four.hip"
namespace hybrid_gpu {
constexpr int Nodes = Banks - 1, TreeLimit = 2048;
static_assert(Banks == 16 && Context >= TreeLimit + Nodes && Ring > Nodes + 9);
struct Tree {
  int n;
  u8 level[Nodes], path[Nodes][Nodes];
  __device__ int depth(int b) const { return level[b]; }
  __device__ int row(int pos, int b, int t) const {
    return t < pos ? t : pos + path[b][t - pos];
  }
  // Reserve the starting bank. Both children read the same unmodified
  // parent; rejecting the entire tree does not require a snapshot.
  __device__ int source(int b) const {
    return b ? 1 + path[b][level[b] - 1] : 0;
  }
  __device__ int dest(int b) const { return b + 1; }
};
static bool plan(Tree &t, int pos, int n, const int *parent) {
  if (!parent || n < 1 || n > Nodes || pos < 0 || pos >= TreeLimit ||
      parent[0] != -1)
    return false;
  t.n = n;
  for (int i = 1; i < n; i++) {
    int p = parent[i];
    if (p < 0 || p >= i)
      return false;
    int d = t.level[i] = t.level[p] + 1;
    if (pos + d >= TreeLimit)
      return false;
    for (int j = 0; j < d; j++)
      t.path[i][j] = t.path[p][j];
    t.path[i][d] = i;
  }
  return true;
}
static void branch_block(FourState *s, const FourLayer &a, int i, int pos,
                         int bank, Tree t) {
  auto m = &s->m;
  auto f = &s->f;
  auto l = a.l;
  int n = t.n;
  mix4(f, a.attn, m->a, n);
  if (i % 4 == 3) {
    int idx = i / 4;
    project(l.q, m->a, m->q, n);
    project(l.k, m->a, m->k, n);
    project(l.v, m->a, m->val[idx][pos], n);
    rotary<<<dim3(Heads + KV, n), 256>>>(m, l.qn, l.kn, idx, pos, t);
    attend<TreeLimit><<<dim3(Heads, n), 256>>>(m, idx, pos, nullptr, t);
    project(l.o, m->o, m->res, n);
  } else {
    int idx = i - i / 4;
    l.z = slice4(l.qkv, 8192, 4096);
    l.qkv.rows = 8192;
    l.alpha = slice4(l.beta, 32, 32);
    l.beta.rows = 32;
    project(l.qkv, m->a, m->columns, n);
    project(l.z, m->a, m->z, n);
    project(l.alpha, m->a, m->alpha, n);
    project(l.beta, m->a, m->beta, n);
    convolve<<<dim3(Channels / 256, n), 256>>>(m->conv[idx][0], m->columns,
                                               l.taps, m->q, pos, t);
    delta<0, true>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank, n, t);
    project(l.ssm_out, m->o, m->res, n);
  }
  inject4(f, m->res, n);
  mix4(f, a.ff, m->a, n);
  ffn(m, l, n);
  inject4(f, m->res, n);
}
extern "C" int tree_score(FourState *s, const FourModel *model, int pos, int n,
                          const int *parent, const int *tokens, const u8 *raw,
                          int bank, int *best) {
  Tree t{};
  if (!s || !model || !tokens || !raw || !best || bank < 0 || bank >= Banks ||
      !plan(t, pos, n, parent))
    return -1;
  Inputs inputs{};
  for (int i = 0; i < n; i++) {
    if (tokens[i] < 0 || tokens[i] >= Vocab)
      return -1;
    inputs.token[i] = tokens[i];
  }
  auto f = &s->f;
  auto m = &s->m;
  if (hipMemcpy(f->raw, raw, n * 1152, hipMemcpyHostToDevice) != hipSuccess)
    return -2;
  embed<<<dim3(8, n), 256>>>(model->embedding, inputs, m->x);
  setup4<<<dim3(8, n), 256>>>(f, m->x);
  for (int i = 0; i < 40; i++) {
    if (i == 1) {
      auto l = model->ple;
      dense<30>(l.key, f->ple, f->buf[0], n);
      dense<30>(l.value, f->ple, f->buf[1], n);
      hc4_lexical<<<dim3(4, n), 256>>>(f, l.query_norm, l.key_norm, l.conv_norm,
                                       pos);
      hc4_conv<<<dim3(32, n), 256>>>(f, l.conv, pos, t);
    }
    branch_block(s, model->layers[i], i, pos, bank, t);
  }
  mix4(f, model->final, m->a, n);
  dense<8>(model->output, m->a, m->logits, n);
  select_best<false>
      <<<dim3(256, n), 256>>>(m->logits, Vocab, m->parts, m->best);
  select_best<true><<<dim3(1, n), 256>>>(nullptr, 0, m->parts, m->best);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpy(best, m->best, n * sizeof(int), hipMemcpyDeviceToHost) !=
          hipSuccess)
    return -3;
  for (int i = 0; i < n; i++)
    if (best[i] < 0 || best[i] >= Vocab)
      return -4;
  return 0;
}
// A single thread owns each column. Increasing source indices are >= the
// destination indices, so in-place forward compaction cannot clobber a
// future read. Leave the recurrent state in its winning bank.
__global__ void compact(FourState *s, int pos, Tree t, int last) {
  int j = blockIdx.x * 256 + threadIdx.x, k = blockIdx.y;
  for (int d = 0; d <= t.level[last]; d++) {
    int b = t.path[last][d];
    if (b == d)
      continue;
    int src = pos + b, dst = pos + d;
    if (k < 30)
      s->m.conv[k][dst % Ring][j] = s->m.conv[k][src % Ring][j];
    else if (k == 30) {
      s->f.history[dst % Ring][j] = s->f.history[src % Ring][j];
      s->f.x[d * 8192 + j] = s->f.x[b * 8192 + j];
    } else if (j < Pitch) {
      int h = k - 31;
      s->m.key[h][dst][j] = s->m.key[h][src][j];
      s->m.val[h][dst][j] = s->m.val[h][src][j];
    }
  }
}
extern "C" int tree_commit(FourState *s, int pos, int n, const int *parent,
                           int last) {
  Tree t{};
  if (!s || !plan(t, pos, n, parent) || last < 0 || last >= n)
    return -1;
  compact<<<dim3(32, 41), 256>>>(s, pos, t, last);
  return hipGetLastError();
}
} // namespace hybrid_gpu

namespace hybrid_gpu {
__global__ void runner(const float *scores, int n, int top, int *result,
                       const int *recent = nullptr, int prefix = 0) {
  int j = threadIdx.x, id = n;
  float v = -INFINITY;
  for (int i = j; i < n; i += 256)
    if ((recent ? proposal_id(recent, prefix, i) : i) != top && scores[i] > v) {
      id = i;
      v = scores[i];
    }
  winner(v, id);
  __shared__ Choice part[8];
  if (!(j % 32))
    part[j / 32] = {v, id};
  __syncthreads();
  if (j < 32) {
    v = part[j % 8].score;
    id = part[j % 8].index;
    winner(v, id);
    if (j == 0)
      *result = recent && id < n ? proposal_id(recent, prefix, id) : id;
  }
}
// Exclude every copy of the winning proposal, including recall slots.
extern "C" int tree_leaf(FourState *s, int prefix, int top, int *alt) {
  if (!s || prefix < 256 || prefix > 65536 || top < 0 || top >= Vocab || !alt)
    return -1;
  auto m = &s->m;
  runner<<<1, 256>>>(m->logits, prefix + RecallSlots, top, m->best, m->recent,
                     prefix);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpy(alt, m->best, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess)
    return -2;
  return *alt >= 0 && *alt < Vocab && *alt != top ? 0 : -3;
}
// Primary path occupies the first rows. Recall is advisory; it may
// suggest a rejected token, but it never commits that token's state.
extern "C" int tree_recall(FourState *s, int pos, int n) {
  if (!s || n < 1 || n > Nodes || pos < 0 || pos > TreeLimit - n)
    return -1;
  collect_candidates<<<n, 256>>>(&s->m, pos);
  return hipGetLastError();
}
// Save the predictor hidden row at the current lowest gap, plus its
// scores. Only used between single-row draft steps; these tail rows
// are outside the live mixer and logit ranges until verification.
extern "C" int tree_draft(FourState *s, int vocab, int top, int *alternate) {
  if (!s || vocab < 256 || vocab > Vocab || top < 0 || top >= vocab)
    return -1;
  auto m = &s->m;
  auto x = s->f.x;
  auto saved = x + (Rows - 1) * 8192;
  auto scores = m->logits + (Rows - 1) * Vocab;
  if (!alternate) {
    if (hipMemcpyAsync(saved, x, 8192 * sizeof(float),
                       hipMemcpyDeviceToDevice) != hipSuccess ||
        hipMemcpyAsync(scores, m->logits, vocab * sizeof(float),
                       hipMemcpyDeviceToDevice) != hipSuccess)
      return -2;
    return 0;
  }
  if (hipMemcpyAsync(x, saved, 8192 * sizeof(float), hipMemcpyDeviceToDevice) !=
      hipSuccess)
    return -2;
  runner<<<1, 256>>>(scores, vocab, top, m->best);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpy(alternate, m->best, sizeof(int), hipMemcpyDeviceToHost) !=
          hipSuccess)
    return -3;
  return *alternate >= 0 && *alternate < vocab && *alternate != top ? 0 : -4;
}
} // namespace hybrid_gpu
