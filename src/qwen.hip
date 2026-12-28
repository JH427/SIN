// Qwen3: single sequence, compressed GGUF weights, all activations on gfx1151.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <new>
#include <vector>
using u8 = unsigned char;
struct Config {
  int d, h, kv, f, layers, vocab, ctx, experts, used;
  float eps, base;
};
struct Tensor {
  const u8 *p;
  int type, cols, rows, experts, threads;
};
constexpr int HD = 128, PER = 12;
// GGUF Q4_0, Q4_1, Q4_K and Q6_K. One logical scalar at index i.
__device__ inline float halfat(const u8 *p) {
  return __half2float(*reinterpret_cast<const __half *>(p));
}
template <int T> __device__ inline float value(const u8 *p, size_t i) {
  if constexpr (T == 0)
    return ((const float *)p)[i];
  if constexpr (T == 2 || T == 3) {
    constexpr int hdr = T == 2 ? 2 : 4;
    p += i / 32 * (16 + hdr);
    int j = i % 32;
    int v = (p[hdr + j % 16] >> (4 * (j / 16))) & 15;
    return T == 2 ? halfat(p) * (v - 8) : halfat(p) * v + halfat(p + 2);
  }
  if constexpr (T == 12) {
    p += i / 256 * 144;
    int g = i % 256 / 32;
    auto u = p + 4;
    int sc = g < 4 ? u[g] & 63 : (u[g + 4] & 15) | ((u[g - 4] >> 6) << 4);
    int mn = g < 4 ? u[g + 4] & 63 : (u[g + 4] >> 4) | ((u[g] >> 6) << 4);
    int v = (p[16 + (g / 2) * 32 + i % 32] >> (4 * (g % 2))) & 15;
    return halfat(p) * sc * v - halfat(p + 2) * mn;
  }
  p += i / 256 * 210;
  int j = i % 256, side = j / 128, part = j % 128 / 32;
  int lo = (p[64 * side + j % 64] >> (4 * (part / 2))) & 15;
  int hi = (p[128 + 32 * side + j % 32] >> (2 * part)) & 3;
  return (lo + 16 * hi - 32) * (int8_t)p[192 + j / 16] * halfat(p + 208);
}
__device__ inline float warp(float x) {
  for (int n = 16; n; n >>= 1)
    x += __shfl_down(x, n, 32);
  return x;
}
// Reduction helpers return the result on every thread. No scratch aliasing
// between consecutive reductions in the same block.
template <int N, bool MAX = false> __device__ float reduce(float v) {
  __shared__ float parts[N / 32];
  int t = threadIdx.x;
  for (int k = 16; k; k >>= 1) {
    float b = __shfl_down(v, k, 32);
    v = MAX ? fmaxf(v, b) : v + b;
  }
  if (t % 32 == 0)
    parts[t / 32] = v;
  __syncthreads();
  float s = parts[0];
  for (int i = 1; i < N / 32; i++)
    s = MAX ? fmaxf(s, parts[i]) : s + parts[i];
  __syncthreads();
  return s;
}
template <int T, int N>
__global__ void gemv(Tensor w, const float *x, float *y, const int *ids,
                     bool split) {
  int k = blockIdx.y, r = blockIdx.x, t = threadIdx.x;
  if (!ids)
    x += k * w.cols;
  size_t off = ((ids ? (size_t)ids[k] * w.rows : 0) + r) * w.cols;
  if (split)
    x += k * w.cols;
  float s = 0;
  for (int j = t; j < w.cols; j += N)
    s = fmaf(value<T>(w.p, off + j), x[j], s);
  if constexpr (N == 32)
    s = warp(s);
  else
    s = reduce<N>(s);
  if (t == 0)
    y[k * w.rows + r] = s;
}
__global__ void embed(Tensor w, int token, float *x) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= w.cols)
    return;
  size_t j = (size_t)token * w.cols + i;
  switch (w.type) {
#define EMB(T)                                                                 \
  case T:                                                                      \
    x[i] = value<T>(w.p, j);                                                   \
    break;
    EMB(0) EMB(2) EMB(3) EMB(12) EMB(14)
  }
}
// Fused residual addition + RMSNorm, in place on the residual stream.
__global__ void rms(float *x, const float *add, const float *w, float *out,
                    int d, float eps) {
  x += blockIdx.x * d;
  out += blockIdx.x * d;
  if (add)
    add += blockIdx.x * d;
  float s = 0;
  for (int i = threadIdx.x; i < d; i += 256) {
    float a = x[i] + (add ? add[i] : 0);
    x[i] = a;
    s += a * a;
  }
  float inv = rsqrtf(reduce<256>(s) / d + eps);
  for (int i = threadIdx.x; i < d; i += 256)
    out[i] = x[i] * w[i] * inv;
}
// Cache the residual in registers instead of loading it again after the
// reduction. Same accumulation order as rms<256>; nonstandard widths keep the
// scalar fallback.
template <int D>
__global__ void rms_cached(float *x, const float *add, const float *w,
                           float *out, float eps) {
  constexpr int M = D / 256;
  int base = blockIdx.x * D;
  float r[M], s = 0;
#pragma unroll
  for (int j = 0; j < M; j++) {
    int i = base + threadIdx.x + 256 * j;
    float a = x[i] + (add ? add[i] : 0);
    if (add)
      x[i] = a;
    r[j] = a;
    s += a * a;
  }
  float inv = rsqrtf(reduce<256>(s) / D + eps);
#pragma unroll
  for (int j = 0; j < M; j++) {
    int i = threadIdx.x + 256 * j;
    out[base + i] = r[j] * w[i] * inv;
  }
}
static void normalize(hipStream_t st, int n, float *x, const float *add,
                      const float *w, float *out, int d, float eps) {
  switch (d) {
#define NORM(D)                                                                \
  case D:                                                                      \
    rms_cached<D><<<n, 256, 0, st>>>(x, add, w, out, eps);                     \
    break;
    NORM(1024)
    NORM(2048)
    NORM(4096) default : rms<<<n, 256, 0, st>>>(x, add, w, out, d, eps);
  }
}
// Qwen3 uses split-half (NeoX) RoPE, after the head-local Q/K RMSNorm.
__global__ void qk(float *q, float *k, const float *qw, const float *kw,
                   int heads, int pos, float base, float eps) {
  int h = blockIdx.x, i = threadIdx.x;
  float *a = h < heads ? q + h * HD : k + (h - heads) * HD;
  auto w = h < heads ? qw : kw;
  float u = a[i], v = a[i + 64];
  float inv = rsqrtf(reduce<64>(u * u + v * v) / 128 + eps);
  u *= inv * w[i];
  v *= inv * w[i + 64];
  float theta = pos * powf(base, -i / 64.f), s, c;
  sincosf(theta, &s, &c);
  a[i] = u * c - v * s;
  a[i + 64] = v * c + u * s;
}
__global__ void attend(const float *q, const float *keys, const float *vals,
                       float *out, float *scratch, int heads, int kv, int n,
                       int ctx) {
  int h = blockIdx.x, t = threadIdx.x, l = t % 32;
  int group = h / (heads / kv);
  q += h * HD;
  keys += group * HD;
  vals += group * HD;
  float *scores = scratch + h * ctx;
  float mx = -INFINITY;
  for (int j = t / 32; j < n; j += 8) {
    float s = 0;
    for (int i = l; i < HD; i += 32)
      s += q[i] * keys[j * kv * HD + i];
    s = warp(s) * 0.08838834764831845f;
    if (l == 0) {
      scores[j] = s;
      mx = fmaxf(mx, s);
    }
  }
  mx = reduce<256, true>(mx);
  float sum = 0;
  for (int j = t; j < n; j += 256) {
    float v = expf(scores[j] - mx);
    scores[j] = v;
    sum += v;
  }
  sum = reduce<256>(sum);
  if (t < HD) {
    float s = 0;
    for (int j = 0; j < n; j++)
      s += scores[j] * vals[j * kv * HD + t];
    out[h * HD + t] = s / sum;
  }
}
__global__ void swiglu(float *g, const float *u, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    g[i] = u[i] * g[i] / (1 + expf(-g[i]));
}
__global__ void route(float *logits, int *ids, float *weights, int n,
                      int used) {
  float sum = 0, top = 0;
  for (int j = 0; j < used; j++) {
    int id = 0;
    for (int i = 1; i < n; i++)
      if (logits[i] > logits[id])
        id = i;
    ids[j] = id;
    if (!j)
      top = logits[id];
    weights[j] = expf(logits[id] - top);
    sum += weights[j];
    logits[id] = -INFINITY;
  }
  for (int i = 0; i < used; i++)
    weights[i] /= sum;
}
__global__ void residual(float *x, const float *y, const float *weights, int d,
                         int used) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= d)
    return;
  x += blockIdx.y * d;
  y += blockIdx.y * d * used;
  if (weights)
    weights += blockIdx.y * used;
  float s = 0;
  for (int j = 0; j < used; j++)
    s += y[j * d + i] * (weights ? weights[j] : 1.f);
  x[i] += s;
}
#include "batch.hpp"
#include "online.hpp"
#include "packed.hpp"

#include "grouped.hpp"
#include "paired.hpp"
#include "v6wmma.hpp"
struct Engine {
  bool native_pairs = false, paired_only = false;
  std::vector<u8 *> pairs;
  Q8 *quant = nullptr;
  Input *input = nullptr;
  float *tmpk, *tmpv;
  Choice *choices = nullptr;
  int *answer = nullptr;
  hipGraphExec_t replay = nullptr;
  bool graph_fuse = false;
  Config c;
  std::vector<Tensor> t;
  std::vector<void *> alloc;
  hipStream_t st = nullptr;
  float *x, *a, *q, *o, *keys, *vals, *z, *gate, *up, *scores, *logits,
      *routing, *prob;
  int *ids;
  grouped::Plan *jobs = nullptr;
  int group_min = 0;
  bool wmma = false;
  void *wmma_buf = nullptr;
  int *route_trace = nullptr;
  bool tracing = false;
  bool online = false, trace_q = false, query_valid = false;
  float *last_q = nullptr;
  int next = 0;
  float4 *park = nullptr;
  int park_len = 0, park_cap = 0;
  ~Engine() {
    if (st) {
      (void)hipStreamSynchronize(st);
      if (replay)
        (void)hipGraphExecDestroy(replay);
      (void)hipStreamDestroy(st);
    }
    if (park)
      (void)hipFree(park);
    for (auto p : alloc)
      (void)hipFree(p);
  }
  void *reserve(size_t bytes) {
    void *p = nullptr;
    auto err = hipMalloc(&p, bytes);
    if (err != hipSuccess) {
      fprintf(stderr, "HIP alloc %zu: %s\n", bytes, hipGetErrorString(err));
      return nullptr;
    }
    alloc.push_back(p);
    return p;
  }
  void mv(const Tensor &w, const float *in, float *out, bool experts = false,
          bool split = false) {
    dim3 grid(w.rows, experts ? c.used : 1);
    const int *idx = experts ? ids : nullptr;
    if (w.threads == 4 && w.type == 3) {
      quant8<<<w.cols / 32, 32, 0, st>>>(in, quant);
      int4x8<<<w.rows, 32, 0, st>>>(w, quant, out);
      return;
    }
    if (w.threads == 8 || w.threads == 64) {
#define PACK(T)                                                                \
  case T:                                                                      \
    if (w.threads == 8) {                                                      \
      packed<T, 32>                                                            \
          <<<grid, 32, 0, st>>>(w, in, out, idx, c.used, split, {}, grid.y);   \
    } else {                                                                   \
      packed<T, 64>                                                            \
          <<<grid, 64, 0, st>>>(w, in, out, idx, c.used, split, {}, grid.y);   \
    }                                                                          \
    return;
      switch (w.type) { PACK(2) PACK(3) PACK(12) PACK(14) }
    }
#define LAUNCH(T, N) gemv<T, N><<<grid, N, 0, st>>>(w, in, out, idx, split)
#define MAT(T)                                                                 \
  case T:                                                                      \
    if (w.threads == 128) {                                                    \
      LAUNCH(T, 128);                                                          \
    } else {                                                                   \
      LAUNCH(T, 32);                                                           \
    }                                                                          \
    break;
    switch (w.type) { MAT(0) MAT(2) MAT(3) MAT(12) MAT(14) }
  }
};
static size_t storage(Tensor t) {
  size_t n = (size_t)t.cols * t.rows * t.experts;
  if (t.type == 0)
    return n * 4;
  if (t.type == 2 || t.type == 3)
    return t.cols % 32 ? 0 : n / 32 * (t.type == 2 ? 18 : 20);
  if (t.cols % 256)
    return 0;
  return t.type == 12 ? n / 256 * 144 : t.type == 14 ? n / 256 * 210 : 0;
}
// Internal caller supplies [embedding, final norm, head, 12 slots per layer].
// Validate every dimension again at the native boundary before launching.
static bool matches(Config c, Tensor t, int index) {
  int d = c.d, h = c.h * HD, k = c.kv * HD, e = std::max(c.experts, 1), f = c.f;
  auto shape = [&](int cols, int rows, int experts = 1) {
    return t.cols == cols && t.rows == rows && t.experts == experts && t.p &&
           storage(t) && (t.threads == 32 || t.threads == 128);
  };
  auto norm = [&](int n) { return t.type == 0 && shape(n, 1); };
  if (index == 0 || index == 2)
    return shape(d, c.vocab);
  if (index == 1)
    return norm(d);
  switch ((index - 3) % PER) {
  case 0:
  case 7:
    return norm(d);
  case 1:
    return shape(d, h);
  case 2:
  case 3:
    return shape(d, k);
  case 4:
  case 5:
    return norm(HD);
  case 6:
    return shape(h, d);
  case 8:
  case 9:
    return shape(d, f, e);
  case 10:
    return shape(f, d, e);
  default:
    return c.experts ? (t.type == 0 && shape(d, e)) : !t.p;
  }
}
// A cache reader lends one verified payload until its next call or return
// from open. The blocking copy below completes before the mapping is released.
using ReadPair = const u8 *(*)(int);
static Engine *open_model(const Config *cfg, const Tensor *data, int count,
                          ReadPair read_pair) {
  if (!cfg || !data)
    return nullptr;
  auto c = *cfg;
  if (c.d < 1 || c.d > 8192 || c.layers < 1 || c.layers > 80 || c.h < 1 ||
      c.h > 64 || c.kv < 1 || c.kv > c.h || c.h % c.kv || c.ctx < 1 ||
      c.ctx > 16384 || c.f < 1 || c.f > 32768 || c.vocab < 1 ||
      c.vocab > 200000 || c.experts < 0 || c.experts > 256 || c.used < 1 ||
      c.used > std::min(16, std::max(1, c.experts)) ||
      count != 3 + c.layers * PER)
    return nullptr;
  if (read_pair && (c.d != shnf::D || c.f != shnf::R || c.experts != shnf::E ||
                    c.used != shnf::K))
    return nullptr;
  int dev;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&dev) != hipSuccess ||
      hipGetDeviceProperties(&prop, dev) != hipSuccess ||
      strncmp(prop.gcnArchName, "gfx1151", 7) || prop.warpSize != 32)
    return nullptr;
  std::unique_ptr<Engine> p(new Engine{});
  p->c = c;
  p->native_pairs = p->paired_only = read_pair != nullptr;
  if (hipStreamCreateWithFlags(&p->st, hipStreamNonBlocking) != hipSuccess)
    return nullptr;
  for (int i = 0; i < count; i++) {
    Tensor t = data[i];
    if (!matches(c, t, i))
      return nullptr;
    int slot = (i - 3) % PER;
    if (read_pair && (slot == 8 || slot == 9)) {
      if (t.type != 12)
        return nullptr;
      if (slot == 8) {
        auto src = read_pair((i - 3) / PER);
        if (!src)
          return nullptr;
        auto dst = (u8 *)p->reserve(shnf::bytes);
        if (!dst || hipMemcpy(dst, src, shnf::bytes, hipMemcpyHostToDevice) !=
                        hipSuccess)
          return nullptr;
        p->pairs.push_back(dst);
      }
      t.p = nullptr; // No split allocation, including during initialization.
    } else if (t.p) {
      if (i == 2 && t.p == data[0].p && t.type == data[0].type)
        t.p = p->t[0].p;
      else {
        size_t n = storage(t);
        auto dst = (u8 *)p->reserve(n);
        if (!dst || hipMemcpy(dst, t.p, n, hipMemcpyHostToDevice) != hipSuccess)
          return nullptr;
        t.p = dst;
      }
    }
    p->t.push_back(t);
  }
#define BUF(name, n)                                                           \
  p->name = (float *)p->reserve((size_t)(n) * 4);                              \
  if (!p->name)                                                                \
    return nullptr;
  p->input = (Input *)p->reserve(sizeof(Input));
  p->choices = (Choice *)p->reserve(TILE * 256 * sizeof(Choice));
  p->answer = (int *)p->reserve(TILE * sizeof(int));
  if (!p->input || !p->choices || !p->answer)
    return nullptr;
  BUF(tmpk, BATCH * c.kv * HD)
  BUF(tmpv, BATCH * c.kv * HD)
  BUF(x, BATCH * c.d)
  BUF(a, BATCH * std::max({c.d, c.f, c.h * 128}))
  BUF(q, BATCH * c.h * HD)
  BUF(o, BATCH * c.h * HD)
  BUF(z, BATCH * c.d * c.used)
  BUF(keys, (size_t)c.layers * c.ctx * c.kv * HD)
  BUF(vals, (size_t)c.layers * c.ctx * c.kv * HD)
  BUF(gate, BATCH * c.f * c.used)
  BUF(up, BATCH * c.f * c.used)
  BUF(scores, BATCH * c.ctx * c.h)
  BUF(logits, std::max({TILE * c.vocab, c.f, c.h * HD, c.d}))
  BUF(routing, BATCH * 256)
  BUF(prob, BATCH * 16) p->ids = (int *)p->reserve(BATCH * 16 * sizeof(int));
  p->quant = (Q8 *)p->reserve(sizeof(Q8) * 1024);
  if (!p->ids || !p->quant)
    return nullptr;
  return p.release();
}
extern "C" Engine *wf_q_open(const Config *cfg, const Tensor *data, int count) {
  return open_model(cfg, data, count, nullptr);
}
extern "C" Engine *wf_q_open_shnf(const Config *cfg, const Tensor *data,
                                  int count, ReadPair read_pair) {
  return read_pair ? open_model(cfg, data, count, read_pair) : nullptr;
}
extern "C" void wf_q_close(Engine *p) { delete p; }
extern "C" int wf_q_step(Engine *p, int id, int pos, float *result) {
  if (!p || p->paired_only || p->trace_q)
    return -1;
  auto c = p->c;
  auto st = p->st;
  if (id < 0 || id >= c.vocab || pos < 0 || pos >= c.ctx ||
      (pos && pos != p->next))
    return -1;
  embed<<<(c.d + 255) / 256, 256, 0, st>>>(p->t[0], id, p->x);
  for (int l = 0; l < c.layers; l++) {
    auto w = p->t.data() + 3 + l * PER;
    size_t start = (size_t)l * c.ctx * c.kv * HD;
    auto k = p->keys + start, v = p->vals + start;
    int offset = pos * c.kv * HD;
    rms<<<1, 256, 0, st>>>(p->x, nullptr, (const float *)w[0].p, p->a, c.d,
                           c.eps);
    p->mv(w[1], p->a, p->q);
    p->mv(w[2], p->a, k + offset);
    p->mv(w[3], p->a, v + offset);
    qk<<<c.h + c.kv, 64, 0, st>>>(p->q, k + offset, (const float *)w[4].p,
                                  (const float *)w[5].p, c.h, pos, c.base,
                                  c.eps);
    attend<<<c.h, 256, 0, st>>>(p->q, k, v, p->o, p->scores, c.h, c.kv, pos + 1,
                                c.ctx);
    p->mv(w[6], p->o, p->z);
    rms<<<1, 256, 0, st>>>(p->x, p->z, (const float *)w[7].p, p->a, c.d, c.eps);
    if (c.experts) {
      p->mv(w[11], p->a, p->routing);
      route<<<1, 1, 0, st>>>(p->routing, p->ids, p->prob, c.experts, c.used);
    }
    p->mv(w[8], p->a, p->gate, c.experts);
    p->mv(w[9], p->a, p->up, c.experts);
    int n = c.f * c.used;
    swiglu<<<(n + 255) / 256, 256, 0, st>>>(p->gate, p->up, n);
    p->mv(w[10], p->gate, p->z, c.experts, c.experts);
    residual<<<(c.d + 255) / 256, 256, 0, st>>>(
        p->x, p->z, c.experts ? p->prob : nullptr, c.d, c.used);
  }
  if (result) {
    rms<<<1, 256, 0, st>>>(p->x, nullptr, (const float *)p->t[1].p, p->a, c.d,
                           c.eps);
    p->mv(p->t[2], p->a, p->logits);
    if (hipMemcpyAsync(result, p->logits, c.vocab * 4, hipMemcpyDeviceToHost,
                       st) != hipSuccess)
      return -2;
  }
  if (hipGetLastError() != hipSuccess || hipStreamSynchronize(st) != hipSuccess)
    return -3;
  p->next = pos + 1;
  return 0;
}
// Probe the first matrix/expert of a shape, including the real vocabulary
// projection. Measure only resident execution; host checks samples separately.
extern "C" float wf_q_trial(Engine *p, int idx, int width, const float *in,
                            float *out) {
  if (!p || idx < 1 || idx >= (int)p->t.size() ||
      (width != 32 && width != 128 && width != 8 && width != 64 &&
       width != 4) ||
      !in || !out)
    return -1;
  auto w = p->t[idx];
  auto st = p->st;
  w.threads = width;
  if (!w.p || w.rows <= 1 ||
      w.cols > std::max({p->c.d, p->c.f, p->c.h * 128}) ||
      w.rows > std::max({p->c.vocab, p->c.f, p->c.h * 128, p->c.d}))
    return -1;
  float *buf = p->a;
  if (hipMemcpy(buf, in, w.cols * 4, hipMemcpyHostToDevice) != hipSuccess)
    return -1;
  hipEvent_t a, b;
  if (hipEventCreate(&a) != hipSuccess)
    return -1;
  if (hipEventCreate(&b) != hipSuccess) {
    (void)hipEventDestroy(a);
    return -1;
  }
  float ms = -1;
  p->mv(w, buf, p->logits);
  if (hipEventRecord(a, st) == hipSuccess) {
    for (int i = 0; i < 4; i++)
      p->mv(w, buf, p->logits);
    if (hipEventRecord(b, st) == hipSuccess &&
        hipEventSynchronize(b) == hipSuccess &&
        hipGetLastError() == hipSuccess &&
        hipMemcpy(out, p->logits, w.rows * 4, hipMemcpyDeviceToHost) ==
            hipSuccess)
      if (hipEventElapsedTime(&ms, a, b) != hipSuccess)
        ms = -1;
  }
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return ms * 250;
}
extern "C" int wf_q_set(Engine *p, int i, int width) {
  if (!p || i < 0 || i >= (int)p->t.size() ||
      (width != 32 && width != 128 && width != 8 && width != 64))
    return -1;
  p->t[i].threads = width;
  return 0;
}
extern "C" int wf_q_best(Engine *p, const float *s) {
  if (!p || !s)
    return -1;
  int k = 0;
  for (int i = 0; i < p->c.vocab; i++) {
    if (!std::isfinite(s[i]))
      return -1;
    if (s[i] > s[k])
      k = i;
  }
  return k;
}
// Scalar F32 projections (the MoE router) remain full precision. Quantized
// matrices use the selected packed wave geometry for both prefill and decode.
template <int T, int N>
static void project(Engine *p, Tensor w, const float *x, float *y, int n,
                    const int *idx, bool split, Tensor second) {
  auto st = p->st;
  int used = p->c.used;
  if (second.p) {
    packed<T, N, 1, true>
        <<<dim3(w.rows, n), N, 0, st>>>(w, x, y, idx, used, false, second, n);
  } else if (!idx && n == 2) {
    packed<T, N, 2><<<w.rows, N, 0, st>>>(w, x, y, nullptr, 1, false, {}, n);
  } else if (!idx && n >= 3 && n <= 4) {
    packed<T, N, 4><<<w.rows, N, 0, st>>>(w, x, y, nullptr, 1, false, {}, n);
  } else if (n >= TILE / 2 && !idx) {
    packed<T, N, TILE><<<dim3(w.rows, (n + TILE - 1) / TILE), N, 0, st>>>(
        w, x, y, nullptr, 1, false, {}, n);
  } else
    packed<T, N>
        <<<dim3(w.rows, n), N, 0, st>>>(w, x, y, idx, used, split, {}, n);
}
__global__ void router_matrix(const float *w, const float *x, float *y,
                              int rows) {
  int t = threadIdx.x;
  w += blockIdx.x * 2048;
  x += blockIdx.y * 2048;
  float v = 0;
#pragma unroll
  for (int i = 0; i < 16; i++)
    v = fmaf(w[i * 128 + t], x[i * 128 + t], v);
  v = reduce<128>(v);
  if (!t)
    y[blockIdx.y * rows + blockIdx.x] = v;
}
static void projection(Engine *p, Tensor w, const float *x, float *y, int n,
                       bool split = false, Tensor second = {}) {
  if (p->wmma && v6wmma::eligible(w, n) && !second.p && !split) {
    auto st = p->st;
    if (n == 32) {
      v6wmma::pack<32>(st, x, p->wmma_buf, w.cols);
      if (w.rows == 1024)
        v6wmma::project<32, 2, 4>(st, w, p->wmma_buf, y);
      else
        v6wmma::project<32, 2, 1>(st, w, p->wmma_buf, y);
    } else {
      v6wmma::pack<16>(st, x, p->wmma_buf, w.cols);
      if (w.rows == 1024)
        v6wmma::project<16, 1, 4>(st, w, p->wmma_buf, y);
      else
        v6wmma::project<16, 1, 1>(st, w, p->wmma_buf, y);
    }
    return;
  }
  const int *idx = w.experts > 1 ? p->ids : nullptr;
  if (idx)
    n *= p->c.used;
  if (!w.type) {
    if (!idx && w.cols == 2048)
      router_matrix<<<dim3(w.rows, n), 128, 0, p->st>>>((const float *)w.p, x,
                                                        y, w.rows);
    else if (!idx)
      gemv<0, 128><<<dim3(w.rows, n), 128, 0, p->st>>>(w, x, y, nullptr, false);
    else
      for (int j = 0; j < n / p->c.used; j++)
        gemv<0, 128><<<dim3(w.rows, p->c.used), 128, 0, p->st>>>(
            w, x + j * w.cols * (split ? p->c.used : 1),
            y + j * p->c.used * w.rows, idx + j * p->c.used, split);
    return;
  }
#define PROJ(T)                                                                \
  case T:                                                                      \
    if (w.threads == 64)                                                       \
      project<T, 64>(p, w, x, y, n, idx, split, second);                       \
    else                                                                       \
      project<T, 32>(p, w, x, y, n, idx, split, second);                       \
    break;
  switch (w.type) { PROJ(2) PROJ(3) PROJ(12) PROJ(14) }
}
static void forward(Engine *p, int n, bool head, bool fuse) {
  auto c = p->c;
  auto st = p->st;
  embeddings<<<dim3((c.d + 255) / 256, n), 256, 0, st>>>(p->t[0], p->input,
                                                         p->x);
  for (int l = 0; l < c.layers; l++) {
    auto w = p->t.data() + 3 + l * PER;
    size_t start = (size_t)l * c.ctx * c.kv * HD;
    auto k = p->keys + start, v = p->vals + start;
    normalize(st, n, p->x, nullptr, (const float *)w[0].p, p->a, c.d, c.eps);
    projection(p, w[1], p->a, p->q, n);
    projection(p, w[2], p->a, p->tmpk, n);
    projection(p, w[3], p->a, p->tmpv, n);
    commit<<<dim3(c.h + c.kv, n), 64, 0, st>>>(
        p->q, p->tmpk, p->tmpv, k, v, (const float *)w[4].p,
        (const float *)w[5].p, c, p->input);
    if (p->trace_q && hipMemcpyAsync(p->last_q + size_t(l) * c.h * HD,
                                     p->q + size_t(n - 1) * c.h * HD,
                                     c.h * HD * sizeof(float),
                                     hipMemcpyDeviceToDevice, st) != hipSuccess)
      p->query_valid = false;
    if (p->online)
      online::attention<<<dim3(c.h, n), 256, 0, st>>>(p->q, k, v, p->o, c,
                                                      p->input);
    else
      attention<<<dim3(c.h, n), 256, 0, st>>>(p->q, k, v, p->o, p->scores, c,
                                              p->input);
    projection(p, w[6], p->o, p->z, n);
    normalize(st, n, p->x, p->z, (const float *)w[7].p, p->a, c.d, c.eps);
    auto saved_ids = p->ids;
    if (c.experts) {
      if (p->tracing)
        p->ids = p->route_trace + l * n * c.used;
      projection(p, w[11], p->a, p->routing, n);
      topk<<<n, 32, 0, st>>>(p->routing, p->ids, p->prob, c.experts, c.used);
    }
    bool group = p->group_min && n >= p->group_min && fuse &&
                 !p->native_pairs && w[8].threads != 64 && w[10].threads != 64;
    if (group) {
      grouped::schedule<<<1, 256, 0, st>>>(p->ids, n * 8, p->jobs);
      grouped::run<12, true><<<dim3(768 / 4, n * 8), 128, 0, st>>>(
          p->jobs, w[8], w[9], (const float4 *)p->a, p->gate);
    } else if (fuse && p->native_pairs) {
      shnf::run<<<dim3(shnf::R / 4, shnf::K * n), 128, 0, st>>>(
          p->pairs[l], p->ids, (const float4 *)p->a, p->gate);
    } else if (fuse && c.experts && w[8].type && w[8].type == w[9].type) {
      projection(p, w[8], p->a, p->gate, n, false, w[9]);
    } else {
      projection(p, w[8], p->a, p->gate, n);
      projection(p, w[9], p->a, p->up, n);
      int items = n * c.f * c.used;
      swiglu<<<(items + 255) / 256, 256, 0, st>>>(p->gate, p->up, items);
    }
    if (group) {
      if (w[10].type == 12)
        grouped::run<12, false><<<dim3(2048 / 4, n * 8), 128, 0, st>>>(
            p->jobs, w[10], {}, (const float4 *)p->gate, p->z);
      else
        grouped::run<14, false><<<dim3(2048 / 4, n * 8), 128, 0, st>>>(
            p->jobs, w[10], {}, (const float4 *)p->gate, p->z);
    } else
      projection(p, w[10], p->gate, p->z, n, true);
    p->ids = saved_ids;
    residual<<<dim3((c.d + 255) / 256, n), 256, 0, st>>>(
        p->x, p->z, c.experts ? p->prob : nullptr, c.d, c.used);
  }
  if (head) {
    normalize(st, 1, p->x + (n - 1) * c.d, nullptr, (const float *)p->t[1].p,
              p->a, c.d, c.eps);
    projection(p, p->t[2], p->a, p->logits, 1);
    select_best<false>
        <<<256, 256, 0, st>>>(p->logits, c.vocab, p->choices, p->answer);
    select_best<true><<<1, 256, 0, st>>>(nullptr, 0, p->choices, p->answer);
  }
}
// No mutable host arguments in the graph. Each launch gets new position/id
// from an ordered copy. A handle owns exactly one graph variant.
extern "C" int wf_q_batch(Engine *p, const int *ids, int n, int pos, int flags,
                          float *debug) {
  if (!p || !ids || n < 1 || n > BATCH || pos < 0 || pos > p->c.ctx - n ||
      (pos && p->next != pos) || flags < 0 || flags > 7)
    return -1;
  bool head = flags & 1, graph = (flags & 2) && head && n == 1,
       fuse = flags & 4;
  if (p->trace_q && graph)
    return -1;
  p->query_valid = p->trace_q;
  if (p->paired_only && !fuse)
    return -1;
  Input packet{};
  packet.pos = pos;
  for (int i = 0; i < n; i++) {
    if (ids[i] < 0 || ids[i] >= p->c.vocab)
      return -1;
    packet.ids[i] = ids[i];
  }
  auto st = p->st;
  if (hipMemcpyAsync(p->input, &packet, sizeof(packet), hipMemcpyHostToDevice,
                     st) != hipSuccess)
    return -2;
  if (graph) {
    if (!p->replay) {
      hipGraph_t g = nullptr;
      if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) !=
          hipSuccess)
        return -3;
      forward(p, 1, true, fuse);
      if (hipStreamEndCapture(st, &g) != hipSuccess || !g)
        return -4;
      auto rc = hipGraphInstantiate(&p->replay, g, nullptr, nullptr, 0);
      (void)hipGraphDestroy(g);
      if (rc != hipSuccess)
        return -5;
      p->graph_fuse = fuse;
    }
    if (fuse != p->graph_fuse || hipGraphLaunch(p->replay, st) != hipSuccess)
      return -6;
  } else
    forward(p, n, head, fuse);
  int ans = 0;
  if (head && hipMemcpyAsync(&ans, p->answer, sizeof(int),
                             hipMemcpyDeviceToHost, st) != hipSuccess)
    return -7;
  if (head && debug &&
      hipMemcpyAsync(debug, p->logits, p->c.vocab * sizeof(float),
                     hipMemcpyDeviceToHost, st) != hipSuccess)
    return -8;
  if (hipStreamSynchronize(st) != hipSuccess || hipGetLastError() != hipSuccess)
    return -9;
  if (p->trace_q && !p->query_valid)
    return -10;
  p->next = pos + n;
  return ans;
}

// Existing layers use causal attention, so one pass over [last, proposal...]
// scores every draft position plus a bonus successor. Never trust draft hits:
// the caller commits only a verified prefix and rewinds the remainder.
extern "C" int wf_q_verify(Engine *p, const int *ids, int n, int pos,
                           int *pred) {
  if (!p || !ids || !pred || n < 1 || n > TILE || pos < 0 || pos != p->next ||
      pos > p->c.ctx - n)
    return -1;
  int rc = wf_q_batch(p, ids, n, pos, 4, nullptr);
  if (rc < 0)
    return rc;
  auto c = p->c;
  auto st = p->st;
  normalize(st, n, p->x, nullptr, (const float *)p->t[1].p, p->a, c.d, c.eps);
  projection(p, p->t[2], p->a, p->logits, n);
  select_best<false>
      <<<dim3(256, n), 256, 0, st>>>(p->logits, c.vocab, p->choices, p->answer);
  select_best<true>
      <<<dim3(1, n), 256, 0, st>>>(nullptr, 0, p->choices, p->answer);
  if (hipMemcpyAsync(pred, p->answer, n * sizeof(int), hipMemcpyDeviceToHost,
                     st) != hipSuccess ||
      hipStreamSynchronize(st) != hipSuccess || hipGetLastError() != hipSuccess)
    return -10;
  for (int j = 0; j < n; j++)
    if (pred[j] < 0 || pred[j] >= c.vocab)
      return -11;
  return 0;
}
// The unused tail remains allocated but is never visible to causal attention.
extern "C" int wf_q_rewind(Engine *p, int keep) {
  if (!p || keep < 0 || keep > p->next)
    return -1;
  if (keep != p->next)
    p->query_valid = false;
  p->next = keep;
  return 0;
}

// Opt-in, disposable model-wide plan. Toggle only at request boundaries.
extern "C" int wf_q_pairs(Engine *p, int enable) {
  if (!p || p->next || p->replay || (enable != 0 && enable != 1))
    return -1;
  if (p->paired_only)
    return enable ? p->c.layers : -2;
  if (!enable) {
    p->native_pairs = false;
    return 0;
  }
  auto c = p->c;
  if (c.d != shnf::D || c.f != shnf::R || c.experts != shnf::E ||
      c.used != shnf::K)
    return -2;
  for (int l = 0; l < c.layers; l++) {
    auto w = p->t.data() + 3 + l * PER;
    if (w[8].type != 12 || w[9].type != 12 || w[8].threads != 8)
      return -3;
  }
  while (p->pairs.size() < (size_t)c.layers) {
    auto w = p->t.data() + 3 + p->pairs.size() * PER;
    auto dst = (u8 *)p->reserve(shnf::bytes);
    if (!dst)
      return -4;
    shnf::zip<<<(shnf::bytes / 32 + 255) / 256, 256, 0, p->st>>>(
        (const uint4 *)w[8].p, (const uint4 *)w[9].p, (uint4 *)dst);
    if (hipStreamSynchronize(p->st) != hipSuccess ||
        hipGetLastError() != hipSuccess)
      return -5;
    p->pairs.push_back(dst);
  }
  p->native_pairs = true;
  return c.layers;
}

// Lab-only teacher forcing: retain the actual top-k IDs for each layer.
// No graph capture, logits or timing claims. Ordinary handles allocate nothing.
extern "C" int wf_q_routes(Engine *p, const int *ids, int n, int pos, int *out,
                           int count) {
  if (!p || !p->c.experts || n < 1 || n > BATCH || !out ||
      count != n * p->c.layers * p->c.used || p->replay)
    return -1;
  if (!p->route_trace)
    p->route_trace =
        (int *)p->reserve(sizeof(int) * BATCH * p->c.layers * p->c.used);
  if (!p->route_trace)
    return -2;
  p->tracing = true;
  int rc = wf_q_batch(p, ids, n, pos, 4, nullptr);
  p->tracing = false;
  if (rc)
    return rc;
  return hipMemcpy(out, p->route_trace, count * sizeof(int),
                   hipMemcpyDeviceToHost) == hipSuccess
             ? 0
             : -3;
}

extern "C" int wf_q_grouped(Engine *p, int minimum) {
  if (!p || p->next || p->replay || p->native_pairs || minimum < 0 ||
      minimum == 1 || minimum > BATCH)
    return -1;
  if (!minimum) {
    p->group_min = 0;
    return 0;
  }
  auto c = p->c;
  if (c.d != 2048 || c.f != 768 || c.used != 8 || c.experts != 128)
    return -2;
  int eligible = 0;
  for (int l = 0; l < c.layers; l++) {
    auto w = p->t.data() + 3 + l * PER;
    if (w[8].type != 12 || w[9].type != 12 ||
        (w[10].type != 12 && w[10].type != 14))
      return -3;
    eligible += w[8].threads != 64 && w[10].threads != 64;
  }
  if (!eligible)
    return -4;
  if (!p->jobs)
    p->jobs = (grouped::Plan *)p->reserve(sizeof(grouped::Plan));
  if (!p->jobs)
    return -5;
  p->group_min = minimum;
  return eligible;
}

// Approximate lane: FP16 packed operands. Never enable implicitly.
extern "C" int wf_q_wmma(Engine *p, int enable) {
  if (!p || p->next || p->replay || (enable != 0 && enable != 1))
    return -1;
  if (enable) {
    if (p->c.d != 4096 || p->c.experts || p->c.layers != 36 || p->c.f != 12288)
      return -2;
    size_t bytes = 0;
    for (int l = 0; l < p->c.layers; l++)
      for (int i : {1, 2, 3, 6, 8, 9, 10}) {
        Tensor w = p->t[3 + l * PER + i];
        if (!v6wmma::eligible(w, 32))
          return -3;
        bytes = std::max(bytes, v6wmma::bytes(w, 32, w.rows == 1024 ? 4 : 1));
      }
    if (!p->wmma_buf)
      p->wmma_buf = p->reserve(bytes);
    if (!p->wmma_buf)
      return -4;
  }
  p->wmma = enable;
  return 0;
}

extern "C" int wf_q_online(Engine *p, int enable) {
  if (!p || p->next || p->replay || (enable != 0 && enable != 1))
    return -1;
  p->online = enable;
  return 0;
}
extern "C" int wf_q_trace_q(Engine *p, int enable) {
  if (!p || p->next || p->replay || (enable != 0 && enable != 1))
    return -1;
  if (enable && p->park)
    return -1;
  if (enable && !p->last_q)
    p->last_q =
        (float *)p->reserve(size_t(p->c.layers) * p->c.h * HD * sizeof(float));
  if (enable && !p->last_q)
    return -2;
  p->trace_q = enable;
  return 0;
}
extern "C" int wf_q_kv(Engine *p, int layer, int positions, float *k, float *v,
                       float *q) {
  if (!p || !p->trace_q || !p->query_valid || !k || !v || !q || layer < 0 ||
      layer >= p->c.layers || positions != p->next || positions < 1)
    return -1;
  auto c = p->c;
  size_t off = size_t(layer) * c.ctx * c.kv * HD,
         bytes = size_t(positions) * c.kv * HD * sizeof(float);
  return hipMemcpy(k, p->keys + off, bytes, hipMemcpyDeviceToHost) ==
                     hipSuccess &&
                 hipMemcpy(v, p->vals + off, bytes, hipMemcpyDeviceToHost) ==
                     hipSuccess &&
                 hipMemcpy(q, p->last_q + size_t(layer) * c.h * HD,
                           c.h * HD * sizeof(float),
                           hipMemcpyDeviceToHost) == hipSuccess
             ? 0
             : -2;
}

// One alternate committed prefix per trusted handle. Swap in place to bound
// peak allocation even on A/B/A traffic; the active suffix becomes invisible.
__global__ void exchange_kv(float4 *live, float4 *parked, size_t live_pitch,
                            size_t slot_pitch, size_t save, size_t load) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  auto a = live + blockIdx.y * live_pitch;
  auto b = parked + blockIdx.y * slot_pitch;
  float4 old{};
  if (i < save)
    old = a[i];
  if (i < load)
    a[i] = b[i];
  if (i < save)
    b[i] = old;
}
extern "C" int wf_q_branch(Engine *p, int slots) {
  if (!p || slots < 0 || slots > p->c.ctx || p->replay ||
      (slots && (p->trace_q || p->wmma)))
    return -1;
  if (p->park) {
    if (hipFree(p->park) != hipSuccess)
      return -2;
    p->park = nullptr;
  }
  p->park_cap = p->park_len = 0;
  if (slots) {
    size_t bytes = 2ull * p->c.layers * p->c.kv * HD * slots * sizeof(float);
    if (hipMalloc(&p->park, bytes) != hipSuccess)
      return -3;
    p->park_cap = slots;
  }
  return 0;
}
extern "C" int wf_q_exchange(Engine *p, int save, int load) {
  if (!p || !p->park || save < 0 || load < 0 || save > p->next ||
      save > p->park_cap || load > p->park_len || (!save && !load))
    return -1;
  size_t width = p->c.kv * (HD / 4), pitch = p->park_cap * width;
  dim3 grid((std::max(save, load) * width + 255) / 256, p->c.layers);
  for (int j = 0; j < 2; j++)
    exchange_kv<<<grid, 256, 0, p->st>>>(
        (float4 *)(j ? p->vals : p->keys), p->park + j * p->c.layers * pitch,
        p->c.ctx * width, pitch, save * width, load * width);
  int next = load ? load : p->next;
  p->next = p->park_len = 0;
  if (hipStreamSynchronize(p->st) != hipSuccess ||
      hipGetLastError() != hipSuccess)
    return -2;
  p->next = next;
  p->park_len = save;
  return 0;
}
