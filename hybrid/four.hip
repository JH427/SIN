// Separate gfx1151 specialization. Keep one banked verifier, two extra
// token IDs of PLE context on host and a 32-column device convolution ring.
#define SIN_FOUR
#include "pipeline.hip"
namespace hybrid_gpu {
#ifdef SIN_QSA
#include "qsa.hpp"
constexpr int FourContext = Context;
#else
constexpr int FourContext = 2048;
#endif
struct Four {
  float x[Rows * 8192];
  // Predictor fusion is twice the stream width. Never index past the
  // end of one mixer plane, even when adjacent scratch is available.
  float fused[Rows * 16384];
  float buf[3][Rows * 8192], low[Rows * 260], history[Ring][8192],
      ple[Rows * 2048];
  unsigned char raw[Rows * 1152];
#ifdef SIN_QSA
  QsaState index;
#endif
};
struct Mix {
  W norm, down, up;
};
struct Ple {
  W key, value, query_norm, key_norm, conv_norm, conv;
};
struct FourLayer {
  Layer l;
  Mix attn, ff;
};
struct FourModel {
  W embedding, output;
  Mix final;
  Ple ple;
  FourLayer layers[41];
  Mix draft;
  W successor, proposal;
#ifdef SIN_QSA
  QsaWeights index[11];
#endif
};
struct FourState {
  Memory m;
  Four f;
};
// One immutable prefix, not a second full session. KV and raw QSA keys below
// the cursor stay live. A partially filled pool is recomputed when closed.
// PLE, unlike KV, wraps and needs a private copy across long continuations.
struct FourSnapshot {
  Snapshot recurrent;
  decltype(Four::history) lexical;
};
extern "C" size_t four_snapshot_bytes() { return sizeof(FourSnapshot); }
extern "C" int four_checkpoint(FourState *s, FourSnapshot *save, int pos,
                               int bank, int restore) {
  if (!s || !save)
    return -1;
  int rc = pipeline_checkpoint(&s->m, &save->recurrent, pos, bank, restore);
  if (rc)
    return rc;
  auto live = s->f.history;
  auto parked = save->lexical;
  return hipMemcpyAsync(restore ? live : parked, restore ? parked : live,
                        sizeof(save->lexical), hipMemcpyDeviceToDevice);
}
#include "hc4.hpp"
__global__ void setup4(Four *f, const float *embedding) {
  int j = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y, i = b * 2048 + j;
  for (int g = 0; g < 4; g++)
    f->x[b * 8192 + 2048 * g + j] = embedding[i];
  const u8 *a = f->raw + 18 * (i / 32);
  f->ple[i] = iq(a + 2, i % 32, h(a));
}
// Fused source matrices concatenate QKV then gate, beta then alpha.
static W slice4(W w, int first, int count) {
  w.p += size_t(first) * w.stride;
  w.rows = count;
  return w;
}
static void block4(FourState *s, const FourModel &model, int i, int pos, int n,
                   int bank) {
  const auto &a = model.layers[i];
  auto f = &s->f;
  auto m = &s->m;
  auto l = a.l;
  mix4(f, a.attn, m->a, n);
  if (i % 4 == 3 || i == 40) {
#ifdef SIN_QSA
    auto groups = qsa(&f->index, model.index[i / 4], m->a, i / 4, pos, n);
    attention(m, l, pos, n, i / 4, groups);
#else
    attention(m, l, pos, n, i / 4);
#endif
  } else {
#ifdef SIN_TITAN
    // Unused descriptor holds the optional panel copy, never the only weights.
    if (!(n <= 6 && (l.z.kind == 308 || l.z.kind == 316)) &&
        !(n % 16 == 0 && (l.z.kind == 408 || l.z.kind == 416)))
#endif
      l.z = slice4(l.qkv, 8192, 4096);
    l.qkv.rows = 8192;
    l.alpha = slice4(l.beta, 32, 32);
    l.beta.rows = 32;
    recurrent<true>(m, l, pos, n, i - i / 4, bank);
  }
#ifdef SIN_FUSION
  mix4(f, a.ff, m->a, n, m->res);
  ffn<false>(m, l, n);
  finish_inject<<<n * 8, 256>>>(f, m);
#else
  inject4(f, m->res, n);
  mix4(f, a.ff, m->a, n);
  ffn(m, l, n);
  inject4(f, m->res, n);
#endif
}
// Normalize the full 8192-wide residual once per token, then concatenate
// each stream with the same normalized successor embedding (embedding first).
__global__ void fuse4(Four *f, const float *embedding, W en, W hn) {
  int j = threadIdx.x, b = blockIdx.x;
  float e = 0, h = 0;
  for (int i = j; i < 2048; i += 256) {
    float v = embedding[b * 2048 + i];
    e = fmaf(v, v, e);
  }
  for (int i = j; i < 8192; i += 256) {
    float v = f->x[b * 8192 + i];
    h = fmaf(v, v, h);
  }
  float se = rsqrtf(sum256(e) / 2048 + 1e-6f);
  __syncthreads();
  float sh = rsqrtf(sum256(h) / 8192 + 1e-6f);
  for (int i = j; i < 8192; i += 256) {
    auto y = f->fused + (b * 4 + i / 2048) * 4096;
    int k = i % 2048;
    y[k] = embedding[b * 2048 + k] * se * hybrid_gpu::f(en, k);
    y[k + 2048] = f->x[b * 8192 + i] * sh * hybrid_gpu::f(hn, i);
  }
}
extern "C" size_t four_bytes() { return sizeof(FourState); }
extern "C" size_t four_model_bytes() { return sizeof(FourModel); }
#ifdef SIN_TITAN
#include "../experimental/warp/titan_probe.hpp"
#endif
#ifdef SIN_CENSUS
// Instrumented build only. One externally owned target tile of route IDs.
extern "C" int census_step(int *routes, FourState *s, const FourModel *model,
                           int pos, int n, const int *tokens, const u8 *raw,
                           int bank, int predict, int score, int vocab,
                           int *best) {
  if (!routes || predict)
    return -1;
#elif defined(SIN_LIVE)
#include "../experimental/warp/live/live.hpp"
extern "C" int live_step(Live *pool, FourState *s, const FourModel *model, int pos,
                         int n, const int *tokens, const u8 *raw, int bank,
                         int predict, int score, int vocab, int *best) {
  if (!pool || !model || model->proposal.kind != 8 || vocab != LiveK ||
      (score & RecallBit) || (!predict && (score == 3) != (pos == 0)))
    return -1;
#elif defined(SIN_CRUCIBLE)
#include "../experimental/warp/crucible.hpp"
extern "C" int crucible_step(const u8 *packed, int bits, FourState *s,
                             const FourModel *model, int pos, int n,
                             const int *tokens, const u8 *raw, int bank,
                             int predict, int score, int vocab, int *best) {
  if (!model || model->output.kind != 8 || model->output.stride != 2176 ||
      (bits && (!packed || !crucible_bytes(bits))))
    return -1;
#elif defined(SIN_SIEVE)
#include "../experimental/warp/sieve.hpp"
extern "C" int sieve_step(Sieve *workspace, int k, FourState *s,
                          const FourModel *model, int pos, int n,
                          const int *tokens, const u8 *raw, int bank,
                          int predict, int score, int vocab, int *best) {
  if (!workspace || (k != 8 && k != 32 && k != 4 && k != 1) || !model ||
      model->output.kind != 8 || model->output.stride != 2176)
    return -1;
#else
extern "C" int four_step(FourState *s, const FourModel *model, int pos, int n,
                         const int *tokens, const u8 *raw, int bank,
                         int predict, int score, int vocab, int *best) {
#endif
  if (!s || !model || !tokens || !best || n < 1 || n > Rows || pos < 0 ||
      pos > FourContext - n || bank < 0 || bank >= Banks || predict < 0 ||
      predict > 2 || (predict == 2 && n != 1) || vocab < 256 || vocab > Vocab)
    return -1;
  auto f = &s->f;
  auto m = &s->m;
  bool tail = predict && (score & TailBit);
  score &= ~TailBit;
  bool recall = score & RecallBit;
  score &= ~RecallBit;
  if (recall && (vocab > 65536 || (!predict && score != 3 && n > RecallRows)))
    return -1;
  Inputs inputs{};
  for (int i = 0; i < n; i++) {
    if (tokens[i] < 0 || tokens[i] >= Vocab)
      return -1;
    inputs.token[i] = tokens[i];
  }
#ifdef SIN_LIVE
  // Single-tile prompts only. Predictor catch-up length is the number of
  // committed target rows, not the number submitted for verification.
  if (!predict)
    live_record<<<1, Rows>>>(pool, inputs, pos, n);
  else if (predict == 1) {
    live_record<<<1, Rows>>>(pool, inputs, pos + 1, n);
    if (live_build(pool, m->logits + (pos ? n - 1 : 0) * Vocab,
                   pool->history, pos + n + 1))
      return -6;
  }
#endif
  embed<<<dim3(8, n), 256>>>(predict ? model->successor : model->embedding,
                             inputs, m->x);
  if (!predict) {
    if (!raw ||
        hipMemcpy(f->raw, raw, n * 1152, hipMemcpyHostToDevice) != hipSuccess)
      return -3;
    setup4<<<dim3(8, n), 256>>>(f, m->x);
    for (int i = 0; i < 40; i++) {
      if (i == 1)
        ple4(f, model->ple, pos, n);
      block4(s, *model, i, pos, n, bank);
#ifdef SIN_CENSUS
      if (hipMemcpyAsync(routes + i * n * 8, m->ids, n * 8 * sizeof(int),
                         hipMemcpyDeviceToDevice) != hipSuccess)
        return -6;
#endif
    }
  } else {
    auto &a = model->layers[40];
    fuse4<<<n, 256>>>(f, m->x, a.l.en, a.l.hn);
    for (int b = 0; b < n * 4;) {
      int span = std::min(n * 4 - b, 16);
      if (span == 12)
        span = 8;
      project(a.l.eh, f->fused + b * 4096, f->x + b * 2048, span);
      b += span;
    }
    if (tail && (n > 1 || !score)) {
      int past = n - int(score != 0);
      mix4(f, a.attn, m->a, past);
#ifdef SIN_QSA
      auto &state = f->index;
      auto w = model->index[10];
      dense<30>(w.k, m->a, state.raw[10] + pos * 128, past);
      qsa_pool(state.pooled[10], state.raw[10], (const float *)w.kn.p, pos,
               past);
#endif
      draft_history(m, a.l, pos, past);
      if (!score)
        return hipGetLastError() == hipSuccess ? 0 : -5;
      if (hipMemcpyAsync(f->x, f->x + past * 8192, 8192 * sizeof(float),
                         hipMemcpyDeviceToDevice) != hipSuccess)
        return -4;
      pos += past;
      n = 1;
    }
    block4(s, *model, 40, pos, n, bank);
  }
  if (!score)
    return hipGetLastError() == hipSuccess ? 0 : -5;
  if (predict && n > 1 &&
      hipMemcpyAsync(f->x, f->x + (n - 1) * 8192, 8192 * sizeof(float),
                     hipMemcpyDeviceToDevice) != hipSuccess)
    return -4;
  int count = predict ? 1 : n;
  mix4(f, predict ? model->draft : model->final, m->a, count);
  W output = predict ? model->proposal : model->output;
#ifdef SIN_LIVE
  if (predict)
    return live_head(m, output, pool, score == 2, best);
#endif
  if (predict && recall)
    return recall_head(m, output, vocab, score == 2, best);
  if (predict)
    output.rows = vocab;
  const float *rows = m->a;
  if (!predict && score == 3) {
    // Prompt-only projection. Do not compact the residual streams: the
    // draft still needs all n rows after the first token has been sent.
    rows += (n - 1) * Width;
    count = 1;
  }
#ifdef SIN_SIEVE
  if (!predict && count <= 6)
    sieve(m, output, rows, count, workspace, k);
  else
#endif
  {
#ifdef SIN_CRUCIBLE
    crucible_head(output, packed, predict ? 0 : bits, rows, m->logits, count);
#else
#ifdef SIN_WAVE32
    if (output.kind == 108)
      dense<108>(output, rows, m->logits, count);
    else
#endif
      dense<8>(output, rows, m->logits, count);
#endif
    select_best<false>
        <<<dim3(256, count), 256>>>(m->logits, output.rows, m->parts, m->best);
  }
  select_best<true><<<dim3(1, count), 256>>>(nullptr, 0, m->parts, m->best);
  if (recall)
    collect_candidates<<<count, 256>>>(m, pos + n - count);
  bool margin = predict && score == 2;
  if (margin)
    gap<<<1, 256>>>(m->logits, output.rows, m->best);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpy(best, m->best, (count + int(margin)) * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess)
    return -4;
  for (int i = 0; i < count; i++)
    if (best[i] < 0 || best[i] >= output.rows)
      return -5;
  if (!predict && score == 3)
    best[n - 1] = best[0];
  return 0;
}
} // namespace hybrid_gpu
