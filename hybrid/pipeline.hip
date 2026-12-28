#include <hip/hip_runtime.h>

// Single-sequence, up to six verification rows or sixteen prompt rows. No host
// round trips between blocks.
#include "../src/jobs.hpp"
#include "../src/selection.hpp"
#include "project.hip"
#include <algorithm>
namespace pipe35 {
constexpr int Context = 256, Width = 2048, Vocab = 248320,
              State = 32 * 128 * 128;
struct W {
  const u8 *p;
  int kind, cols, rows, stride;
};
// Field order shared with pipeline.py. Missing entries are never dispatched.
struct Layer {
  W norm, post, gate, up, down, sg, su, sd, router, shared;
  W q, k, v, qn, kn, o;
  W qkv, z, alpha, beta, dt, a, taps, ssm_norm, ssm_out;
  W en, hn, eh, head_norm;
};
struct Model {
  W embedding, final, output;
  Layer layer[41];
};
constexpr int Rows = 16, Banks = 6;
struct Inputs {
  int token[Rows];
};
struct Memory {
  float state[Banks][30][State];
  float conv[30][Context][8192];
  float key[11][Context][512], val[11][Context][512];
  float x[Rows * 2048], a[Rows * 2048], q[Rows * 8192], k[Rows * 512],
      z[Rows * 4096], o[Rows * 4096], res[Rows * 2048];
  float alpha[Rows * 32], beta[Rows * 32], route[Rows * 256], prob[Rows * 8],
      shared[Rows], gate[Rows * 4096], sg[Rows * 512], sd[Rows * 2048],
      down[Rows * 16384];
  float hidden[Rows * 2048], concat[Rows * 4096], logits[Rows * Vocab];
  int ids[Rows * 8], best[Rows];
  Choice parts[Rows * 256];
  grouped::Plan plan;
};
__device__ float sig(float a) { return 1.f / (1.f + expf(-a)); }
__device__ float sum32(float a) {
  for (int i = 16; i; i /= 2)
    a += __shfl_down(a, i, 32);
  return a;
}
__device__ float sum256(float a) {
  __shared__ float s[8];
  int i = threadIdx.x;
  a = sum32(a);
  if (!(i % 32))
    s[i / 32] = a;
  __syncthreads();
  if (i < 32) {
    float r = sum32(i < 8 ? s[i] : 0.f);
    if (!i)
      s[0] = r;
  }
  __syncthreads();
  return s[0];
}
__device__ float f(W w, int i) {
  return w.kind == 0
             ? ((const float *)w.p)[i]
             : __uint_as_float(unsigned(((const uint16_t *)w.p)[i]) << 16);
}
__global__ void norm(const float *x, W w, float *y, int pitch = 2048) {
  int i = threadIdx.x;
  x += blockIdx.x * 2048;
  y += blockIdx.x * pitch;
  float s = 0;
  for (int j = i; j < 2048; j += 256)
    s = fmaf(x[j], x[j], s);
  float r = rsqrtf(sum256(s) / 2048 + 1e-6f);
  for (int j = i; j < 2048; j += 256)
    y[j] = x[j] * r * f(w, j);
}
__global__ void embed(W w, Inputs inputs, float *y) {
  int t = blockIdx.x * 256 + threadIdx.x;
  int token = inputs.token[blockIdx.y];
  auto p = w.p + size_t(token) * w.stride;
  y[blockIdx.y * 2048 + t] = value<8>(p, t);
}
__device__ inline float halfat(const u8 *p) { return h(p); }
#include "../src/dequant.hpp"
__device__ float4 signed4(unsigned v, float d) {
  return make_float4(int8_t(v) * d, int8_t(v >> 8) * d, int8_t(v >> 16) * d,
                     int8_t(v >> 24) * d);
}
template <int T> __device__ inline Eight strip(const u8 *row, int i) {
  if constexpr (T == 8) {
    const auto p = row + i / 4 * 34;
    int offset = i % 4 * 8;
    float d = h(p);
    return {signed4(load32(p + 2 + offset), d),
            signed4(load32(p + 6 + offset), d), 2 * i, 2 * i + 1};
  } else if constexpr (T == 13) {
    const auto p = row + i / 32 * 176;
    int l = i % 32, g = l / 8 * 2;
    uint4 hdr = *(const uint4 *)p;
    unsigned q = *(const unsigned *)(p + 48 + 4 * l);
    unsigned hi = *(const unsigned *)(p + 16 + 4 * (l % 8)) >> g;
    int shift = g % 4 * 8;
    unsigned sc = hdr.y >> shift, mn = hdr.z >> shift, mix = hdr.w >> shift;
    unsigned sa = g < 4 ? sc & 0x3f3f : ((sc >> 2) & 0x3030) | (mix & 0x0f0f);
    unsigned ma =
        g < 4 ? mn & 0x3f3f : ((mn >> 2) & 0x3030) | ((mix >> 4) & 0x0f0f);
    float d = h(p), m = -h(p + 2);
    int j = i / 32 * 64 + g * 8 + l % 8;
    unsigned a = (q & 0x0f0f0f0f) | ((hi & 0x01010101) << 4);
    unsigned b = ((q >> 4) & 0x0f0f0f0f) | ((hi & 0x02020202) << 3);
    return {unpack4(a, d * (sa & 63), m * (ma & 63)),
            unpack4(b, d * (sa >> 8), m * (ma >> 8)), j, j + 8};
  } else
    return decode8<T>(row, i);
}
// Dense two-row tiles share the decoded weights. Routed projections preserve
// the original top-k order. Fused gate/up avoids a materialized up tensor.
template <int T, int N, bool Glu, bool Expert, bool Down>
__global__ void gemv(W w, W up, const float *x, float *y, const int *ids) {
  int lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32,
      b = blockIdx.y;
  if (r >= w.rows)
    return;
  size_t idx = (Expert ? size_t(ids[b]) * w.rows : 0) + r;
  auto p = w.p + idx * w.stride;
  auto u = Glu ? up.p + idx * up.stride : nullptr;
  x += (Expert && !Down ? b / 8 : b) * w.cols;
  float sum[N] = {}, other[N] = {};
  if constexpr (T == 8 || T == 12 || T == 13 || T == 14) {
    auto a = (const float4 *)x;
    for (int j = lane; j < w.cols / 8; j += 32) {
      auto v = strip<T>(p, j);
      Eight t{};
      if constexpr (Glu)
        t = strip<T>(u, j);
#pragma unroll
      for (int r = 0; r < N; r++) {
        auto left = a[r * w.cols / 4 + v.i], right = a[r * w.cols / 4 + v.j];
        sum[r] = mac4(mac4(sum[r], v.lo, left), v.hi, right);
        if constexpr (Glu)
          other[r] = mac4(mac4(other[r], t.lo, left), t.hi, right);
      }
    }
  } else {
    for (int i = lane; i < w.cols; i += 32) {
      float v = value<T>(p, i);
#pragma unroll
      for (int r = 0; r < N; r++)
        sum[r] = fmaf(v, x[i + r * w.cols], sum[r]);
    }
  }
#pragma unroll
  for (int k = 0; k < N; k++) {
    float s = sum32(sum[k]);
    if constexpr (Glu)
      s = s * sig(s) * sum32(other[k]);
    if (!lane)
      y[(b + k) * w.rows + r] = s;
  }
}
template <int T, bool Glu = false>
void dense(W w, const float *x, float *y, int n, W up = {}) {
#define TILE(N)                                                                \
  case N:                                                                      \
    gemv<T, N, Glu, false, false>                                              \
        <<<(w.rows + 3) / 4, 128>>>(w, up, x, y, nullptr);                     \
    break
  switch (n) {
    TILE(1);
    TILE(2);
    TILE(3);
    TILE(4);
    TILE(5);
    TILE(6);
    TILE(8);
    TILE(16);
  }
#undef TILE
}
__global__ void add(float *x, const float *z) {
  int i = blockIdx.x * 256 + threadIdx.x;
  x[i] += z[i];
}
__global__ void finish(Memory *m) {
  int i = blockIdx.x * 256 + threadIdx.x, b = i / 2048;
  float a = m->x[i] + sig(m->shared[b]) * m->sd[i];
  for (int j = 0; j < 8; j++)
    a = fmaf(m->prob[b * 8 + j], m->down[(b * 8 + j) * 2048 + i % 2048], a);
  m->x[i] = a;
}
#include "routes.hpp"
static void moe(Memory *m, const Layer &l, int n) {
  norm<<<n, 256>>>(m->x, l.post, m->a);
  if (l.router.kind == 30)
    dense<30>(l.router, m->a, m->route, n);
  else
    dense<0>(l.router, m->a, m->route, n);
  topk<<<n, 32>>>(m->route, m->ids, m->prob, 256, 8);
  if (l.shared.kind == 30)
    dense<30>(l.shared, m->a, m->shared, n);
  else
    dense<0>(l.shared, m->a, m->shared, n);
  dense<8, true>(l.sg, m->a, m->sg, n, l.su);
  dense<8>(l.sd, m->sg, m->sd, n);
  if (n >= 4)
    grouped::schedule<<<1, 256>>>(m->ids, n * 8, &m->plan, 256);
#define EXP(T, G, D, W, X, Y)                                                  \
  do {                                                                         \
    if (n >= 4)                                                                \
      run<T, G><<<dim3(W.rows / 4, n * 8), 128>>>(&m->plan, W, l.up,           \
                                                  (const float4 *)X, Y);       \
    else                                                                       \
      gemv<T, 1, G, true, D>                                                   \
          <<<dim3(W.rows / 4, n * 8), 128>>>(W, l.up, X, Y, m->ids);           \
  } while (0)
  if (l.gate.kind == 12)
    EXP(12, true, false, l.gate, m->a, m->gate);
  else
    EXP(13, true, false, l.gate, m->a, m->gate);
  if (l.down.kind == 13)
    EXP(13, false, true, l.down, m->gate, m->down);
  else
    EXP(14, false, true, l.down, m->gate, m->down);
#undef EXP
  finish<<<n * 8, 256>>>(m);
}
__global__ void convolve(const float *history, W taps, float *qkv, int pos) {
  int j = blockIdx.x * 256 + threadIdx.x, t = pos + blockIdx.y;
  float s = 0;
  for (int k = 0; k < 4; k++)
    if (t + k >= 3)
      s = fmaf(history[(t + k - 3) * 8192 + j], f(taps, 4 * j + k), s);
  qkv[blockIdx.y * 8192 + j] = s * sig(s);
}
// First input is always consumed. Later rows land in successive banks;
// rejecting it costs a cursor decision, never a device-to-host state copy.
template <int N>
__global__ void delta(Memory *m, W bias, W a, W scale, int layer, int bank) {
  int h = blockIdx.x, j = threadIdx.x;
  __shared__ float buf[128];
  auto reduce = [&](float x) {
    buf[j] = x;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
      if (j < s)
        buf[j] += buf[j + s];
      __syncthreads();
    }
    float r = buf[0];
    __syncthreads();
    return r;
  };
  __shared__ float q[128], k[128];
  for (int b = 0; b < N; b++) {
    auto src = m->q + b * 8192;
    float qi = src[(h % 16) * 128 + j], ki = src[2048 + (h % 16) * 128 + j];
    q[j] = qi * rsqrtf((reduce(qi * qi) + 1e-6f) * 128);
    k[j] = ki * rsqrtf(reduce(ki * ki) + 1e-6f);
    __syncthreads();
    float alpha = m->alpha[b * 32 + h] + f(bias, h);
    float decay =
        expf(f(a, h) * (fmaxf(alpha, 0) + log1pf(expf(-fabsf(alpha)))));
    auto before =
        m->state[(bank + (b ? b - 1 : 0)) % Banks][layer] + h * 16384 + j;
    auto after = m->state[(bank + b) % Banks][layer] + h * 16384 + j;
    float pred = 0;
    for (int i = 0; i < 128; i++)
      pred += k[i] * (before[i * 128] * decay);
    float dx = sig(m->beta[b * 32 + h]) * (src[4096 + h * 128 + j] - pred);
    float z = 0;
    for (int i = 0; i < 128; i++) {
      float v = before[i * 128] * decay + k[i] * dx;
      after[i * 128] = v;
      z += q[i] * v;
    }
    int index = b * 4096 + h * 128 + j;
    float gate = m->z[index];
    m->o[index] = z * rsqrtf(reduce(z * z) / 128 + 1e-6f) * f(scale, j) * gate *
                  sig(gate);
  }
}
static void recurrent(Memory *m, const Layer &l, int pos, int n, int idx,
                      int bank) {
  dense<8>(l.qkv, m->a, m->conv[idx][pos], n);
  dense<8>(l.z, m->a, m->z, n);
  dense<0>(l.alpha, m->a, m->alpha, n);
  dense<0>(l.beta, m->a, m->beta, n);
  convolve<<<dim3(32, n), 256>>>(m->conv[idx][0], l.taps, m->q, pos);
  if (n == 16)
    delta<16><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 8)
    delta<8><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 6)
    delta<6><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 5)
    delta<5><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 4)
    delta<4><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 3)
    delta<3><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 2)
    delta<2><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else
    delta<1><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  dense<8>(l.ssm_out, m->o, m->res, n);
}
// Normalize and rotate exactly the first 64 channels of each text head.
__global__ void rotary(Memory *m, W qn, W kn, int idx, int pos) {
  int j = threadIdx.x, h = blockIdx.x, b = blockIdx.y;
  bool query = h < 16;
  int head = query ? h : h - 16;
  auto x = query ? m->q + b * 8192 + head * 512 : m->k + b * 512 + head * 256;
  auto y = query ? x : m->key[idx][pos + b] + head * 256;
  float a = x[j];
  float inv = rsqrtf(sum256(a * a) / 256 + 1e-6f);
  __shared__ float v[256];
  v[j] = a * inv * f(query ? qn : kn, j);
  __syncthreads();
  if (j < 64) {
    int i = j % 32;
    float s, c;
    sincosf((pos + b) * powf(1e7f, -i / 32.f), &s, &c);
    y[j] = v[j] * c + (j < 32 ? -v[j + 32] : v[j - 32]) * s;
  } else
    y[j] = v[j];
}
__global__ void attend(Memory *m, int idx, int pos) {
  int j = threadIdx.x, h = blockIdx.x, b = blockIdx.y, g = h / 8,
      n = pos + b + 1;
  auto q = m->q + b * 8192 + h * 512;
  __shared__ float scores[Context];
  int lane = j % 32;
  for (int t = j / 32; t < n; t += 8) {
    float dot = 0;
#pragma unroll
    for (int d = lane; d < 256; d += 32)
      dot = fmaf(q[d], m->key[idx][t][g * 256 + d], dot);
    dot = sum32(dot);
    if (!lane)
      scores[t] = dot / 16;
  }
  __syncthreads();
  // Broadcast a stable softmax, one score per thread. The bound is Context.
  __shared__ float maxima[8];
  float val = j < n ? scores[j] : -INFINITY, mx = val;
  for (int d = 16; d; d /= 2)
    mx = fmaxf(mx, __shfl_xor(mx, d, 32));
  if (!lane)
    maxima[j / 32] = mx;
  __syncthreads();
  mx = maxima[lane % 8];
  for (int d = 4; d; d /= 2)
    mx = fmaxf(mx, __shfl_xor(mx, d, 32));
  float coeff = expf(val - mx);
  float total = sum256(coeff);
  if (j < n)
    scores[j] = coeff / total;
  __syncthreads();
  float a = 0;
  for (int t = 0; t < n; t++)
    a += scores[t] * m->val[idx][t][g * 256 + j];
  m->o[b * 4096 + h * 256 + j] = a * sig(q[256 + j]);
}
static void attention(Memory *m, const Layer &l, int pos, int n, int idx) {
  dense<8>(l.q, m->a, m->q, n);
  dense<8>(l.k, m->a, m->k, n);
  dense<8>(l.v, m->a, m->val[idx][pos], n);
  rotary<<<dim3(18, n), 256>>>(m, l.qn, l.kn, idx, pos);
  attend<<<dim3(16, n), 256>>>(m, idx, pos);
  dense<8>(l.o, m->o, m->res, n);
}
static void block(Memory *m, const Layer &l, int i, int pos, int n, int bank) {
  norm<<<n, 256>>>(m->x, l.norm, m->a);
  if (i == 40 || i % 4 == 3)
    attention(m, l, pos, n, i / 4);
  else
    recurrent(m, l, pos, n, i - i / 4, bank);
  add<<<n * 8, 256>>>(m->x, m->res);
  moe(m, l, n);
}
// Compute the top-two logit gap for a single provisional draft. This is a
// heuristic about the predictor, never an acceptance criterion for the target.
__global__ void gap(const float *logits, int n, int *best) {
  int i = threadIdx.x, id = best[0];
  if (id < 0)
    return;
  float v = -INFINITY;
  for (int j = i; j < n; j += 256)
    if (j != id)
      v = fmaxf(v, logits[j]);
  for (int d = 16; d; d /= 2)
    v = fmaxf(v, __shfl_xor(v, d, 32));
  __shared__ float wave[8];
  if (i % 32 == 0)
    wave[i / 32] = v;
  __syncthreads();
  if (i == 0) {
    for (int k = 1; k < 8; k++)
      v = fmaxf(v, wave[k]);
    best[1] = __float_as_int(logits[id] - v);
  }
}
static int head(Memory *m, W normw, W output, int n, int *best,
                bool margin = false) {
  norm<<<n, 256>>>(m->x, normw, m->a);
  dense<8>(output, m->a, m->logits, n);
  select_best<false>
      <<<dim3(256, n), 256>>>(m->logits, output.rows, m->parts, m->best);
  select_best<true><<<dim3(1, n), 256>>>(nullptr, 0, m->parts, m->best);
  if (margin)
    gap<<<1, 256>>>(m->logits, output.rows, m->best);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpy(best, m->best, (n + int(margin)) * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess)
    return -2;
  for (int i = 0; i < n; i++)
    if (best[i] < 0 || best[i] >= output.rows)
      return -3;
  return 0;
}
extern "C" size_t pipeline_bytes() { return sizeof(Memory); }
extern "C" size_t pipeline_model_bytes() { return sizeof(Model); }
extern "C" int pipeline_reset(Memory *m) {
  return hipMemset(m->state[0], 0, sizeof(m->state[0]));
}
// predict=2 chains a speculative successor using the previous predictor hidden.
// The next verified predictor update overwrites provisional K/V at that
// position.
extern "C" int pipeline_run_v2(Memory *m, const Model *model, int pos, int n,
                               const int *tokens, int bank, int predict,
                               int score, int draft_vocab, int *best) {
  if (!m || !model || !tokens || !best || n < 1 || n > Rows || pos < 0 ||
      pos > Context - n || bank < 0 || bank >= Banks ||
      (n > Banks && n != 8 && n != 16) || predict < 0 || draft_vocab < 256 ||
      draft_vocab > Vocab || predict > 2 || (predict == 2 && n != 1))
    return -1;
  Inputs inputs{};
  for (int i = 0; i < n; i++) {
    if (tokens[i] < 0 || tokens[i] >= Vocab)
      return -1;
    inputs.token[i] = tokens[i];
  }
  if (predict == 2 && hipMemcpyAsync(m->hidden, m->x, 2048 * sizeof(float),
                                     hipMemcpyDeviceToDevice) != hipSuccess)
    return -4;
  embed<<<dim3(8, n), 256>>>(model->embedding, inputs, m->x);
  if (!predict) {
    for (int i = 0; i < 40; i++)
      block(m, model->layer[i], i, pos, n, bank);
    if (hipMemcpyAsync(m->hidden, m->x, n * 2048 * sizeof(float),
                       hipMemcpyDeviceToDevice) != hipSuccess)
      return -4;
    if (score)
      return head(m, model->final, model->output, n, best);
  } else {
    auto &l = model->layer[40];
    norm<<<n, 256>>>(m->x, l.en, m->concat, 4096);
    norm<<<n, 256>>>(m->hidden, l.hn, m->concat + 2048, 4096);
    dense<8>(l.eh, m->concat, m->x, n);
    block(m, l, 40, pos, n, bank);
    if (score) {
      if (n > 1 &&
          hipMemcpyAsync(m->x, m->x + (n - 1) * 2048, 2048 * sizeof(float),
                         hipMemcpyDeviceToDevice) != hipSuccess)
        return -4;
      // Limit only proposal work. The verifier above always scores the full
      // head.
      W proposal = model->output;
      proposal.rows = draft_vocab;
      return head(m, l.head_norm, proposal, 1, best, score == 2);
    }
  }
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
} // namespace pipe35
// Test only: compare whole vocabularies, not just winners, across tile widths.
extern "C" int pipeline_logits(pipe35::Memory *m, int n, float *out) {
  if (!m || !out || n < 1 || n > pipe35::Rows)
    return -1;
  return hipMemcpy(out, m->logits, n * pipe35::Vocab * sizeof(float),
                   hipMemcpyDeviceToHost);
}
