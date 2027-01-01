#include <hip/hip_runtime.h>

// Single-sequence, six verification banks, up to 512 prompt rows. No host
// round trips between blocks.
#include "../src/jobs.hpp"
#include "../src/selection.hpp"
#include "project.hip"
#include <algorithm>
namespace hybrid_gpu {
#ifdef SIN_WAVE32
extern "C" int pipeline_wave32() { return 1; }
#endif
// Separate binaries keep the common projection and recurrence kernels
// specialized for the actual GGUF architecture. No padded activations.
#ifdef SIN_DENSE27
constexpr int Width = 5120, Layers = 64, Heads = 24, KV = 4, FF = 17408;
#else
constexpr int Width = 2048, Layers = 40, Heads = 16, KV = 2;
#endif
#ifdef SIN_LONG
constexpr int Context = 16384;
#else
constexpr int Context = 4096;
#endif
constexpr int Vocab = 248320, Inner = Heads * 256, ValueHeads = Inner / 128,
              Channels = 4096 + Inner, State = ValueHeads * 128 * 128,
              Pitch = KV * 256;
struct W {
  const u8 *p;
  int kind, cols, rows, stride;
};
// Field order shared with pipeline.py. Missing entries are never dispatched.
struct Layer {
  W norm, post, gate, up, down;
#ifndef SIN_DENSE27
  W sg, su, sd, router, shared;
#endif
  W q, k, v, qn, kn, o;
  W qkv, z, alpha, beta, dt, a, taps, ssm_norm, ssm_out;
  W en, hn, eh, head_norm;
};
struct Model {
  W embedding, final, output;
  Layer layer[Layers + 1];
};
#ifdef SIN_SPAN
constexpr int Rows = 512, Ring = 1024;
#elif defined(SIN_BULK)
constexpr int Rows = 128, Ring = 256;
#else
constexpr int Rows = 16, Ring = 32;
#endif
#ifdef SIN_ELASTIC
// Each speculative input needs a distinct rollback slot. Only the lab
// verifier pays for ten additional full recurrent states.
constexpr int Banks = 16;
extern "C" int pipeline_banks() { return Banks; }
#else
constexpr int Banks = 6;
#endif
static_assert(Rows * 8 <= grouped::Capacity);
static_assert(Ring >= Rows + 3);
constexpr int RecallRows = 16, RecallSlots = RecallRows * 256;
struct Inputs {
  int token[Rows];
};
struct Memory {
  float state[Banks][Layers * 3 / 4][State];
  // Current tile plus three prior columns fit without overlap. Rejected
  // suffixes cannot overwrite history needed to replay a committed prefix.
  float conv[Layers * 3 / 4][Ring][Channels], columns[Rows * Channels];
  float x[Rows * Width], a[Rows * Width], q[Rows * 2 * Inner], k[Rows * Pitch],
      z[Rows * Inner], o[Rows * Inner], res[Rows * Width];
  float alpha[Rows * ValueHeads], beta[Rows * ValueHeads];
  float hidden[Rows * Width], concat[Rows * Width * 2], logits[Rows * Vocab];
  int best[Rows];
  Choice parts[Rows * 256];
  int recent[RecallSlots];
#ifdef SIN_DENSE27
  float gate[Rows * FF];
#else
  float route[Rows * 256], prob[Rows * 8], shared[Rows], gate[Rows * 4096],
      sg[Rows * 512], sd[Rows * Width], down[Rows * 16384];
  int ids[Rows * 8];
  grouped::Plan plan;
#endif
#ifdef SIN_LONG
  // Long scores are scratch for one layer, one slice per active CTA. Avoid
  // fitting 16K floats plus reduction storage into a single LDS allocation.
  float attention_scores[Rows][Heads][Context];
#endif
  float key[Layers / 4 + 1][Context][Pitch],
      val[Layers / 4 + 1][Context][Pitch];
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
__global__ void norm(const float *x, W w, float *y, int pitch = Width) {
  int i = threadIdx.x;
  x += blockIdx.x * Width;
  y += blockIdx.x * pitch;
  float s = 0;
  for (int j = i; j < Width; j += 256)
    s = fmaf(x[j], x[j], s);
  float r = rsqrtf(sum256(s) / Width + 1e-6f);
  for (int j = i; j < Width; j += 256)
    y[j] = x[j] * r * f(w, j);
}
__global__ void embed(W w, Inputs inputs, float *y) {
  int t = blockIdx.x * 256 + threadIdx.x;
  int token = inputs.token[blockIdx.y];
  auto p = w.p + size_t(token) * w.stride;
  float v;
  switch (w.kind) {
  case 12:
    v = value<12>(p, t);
    break;
  case 13:
    v = value<13>(p, t);
    break;
  case 14:
    v = value<14>(p, t);
    break;
  default:
    v = value<8>(p, t);
  }
  y[blockIdx.y * Width + t] = v;
}
__device__ inline float halfat(const u8 *p) { return h(p); }
#include "../src/dequant.hpp"
__device__ float4 signed4(unsigned v, float d) {
  return make_float4(int8_t(v) * d, int8_t(v >> 8) * d, int8_t(v >> 16) * d,
                     int8_t(v >> 24) * d);
}
#ifdef SIN_FOUR
#include "iq4.hpp"
#endif
template <int T>
__device__ inline Eight strip(const u8 *row, int i, int cols = 0) {
#ifdef SIN_PRISM
  if constexpr (T == 209 || T == 210) {
    auto base = T == 209 ? row + (i / 32) * 272 : row;
    int j = T == 209 ? i % 32 : i;
    float d = h(base + 2 * (j / 4));
    uint2 q =
        reinterpret_cast<const uint2 *>(base + (T == 209 ? 16 : cols / 16))[j];
    return {signed4(q.x, d), signed4(q.y, d), 2 * i, 2 * i + 1};
  }
#endif
#ifdef SIN_FOUR
  if constexpr (T == 23)
    return iqstrip(row, i);
#endif
#ifdef SIN_WAVE32
  if constexpr (T == 108) {
    float d = h(row + 2 * (i / 4));
    uint2 q = reinterpret_cast<const uint2 *>(row + 128)[i];
    return {signed4(q.x, d), signed4(q.y, d), 2 * i, 2 * i + 1};
  } else
#endif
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
#if defined(SIN_CASCADE) || defined(SIN_SCATTER_WIDE)
#include "../experimental/warp/cascade/reduce.hpp"
#endif
// Dense two-row tiles share the decoded weights. Routed projections preserve
// the original top-k order. Fused gate/up avoids a materialized up tensor.
template <int T, int N, bool Glu, bool Expert, bool Down>
__global__ void gemv(W w, W up, const float *x, float *y, const int *ids) {
  int lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32,
      b = blockIdx.y * N;
  if (r >= w.rows)
    return;
  size_t idx = (Expert ? size_t(ids[b]) * w.rows : 0) + r;
  auto p = w.p + idx * w.stride;
  auto u = Glu ? up.p + idx * up.stride : nullptr;
  x += (Expert && !Down ? b / 8 : b) * w.cols;
  float sum[N] = {}, other[N] = {};
  if constexpr (T == 209 || T == 210 || T == 108 || T == 8 || T == 12 ||
                T == 13 || T == 14 || T == 23) {
    auto a = (const float4 *)x;
    for (int j = lane; j < w.cols / 8; j += 32) {
      auto v = strip<T>(p, j, w.cols);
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
#ifdef SIN_CASCADE
  if constexpr (T == 8 && !Glu && !Expert && N >= 6 && N <= 16) {
    float s = scatter32(sum, lane);
    unsigned k = owner32(lane);
    if (k < N)
      y[(b + k) * w.rows + r] = s;
    return;
  }
#endif
#pragma unroll
  for (int k = 0; k < N; k++) {
    float s = sum32(sum[k]);
    if constexpr (Glu)
      s = s * sig(s) * sum32(other[k]);
    if (!lane)
      y[(b + k) * w.rows + r] = s;
  }
}
#if defined(SIN_TWIN27) || defined(SIN_QUAD)
#include "twin27.hpp"
#endif
template <int T, bool Glu = false>
void dense_tile(W w, const float *x, float *y, int n, W up = {}) {
#ifdef SIN_TWIN27
  if constexpr (T == 12 || T == 14 || T == 13) {
    if (w.rows % 2 == 0) {
#define TWIN(N)                                                                \
  if (n == N) {                                                                \
    shared_outputs<T, N, Glu>                                                  \
        <<<(w.rows + 7) / 8, 128>>>(w, up, (const float4 *)x, y);              \
    return;                                                                    \
  }
      TWIN(16)
      if constexpr (!Glu) {
        TWIN(4) TWIN(5) TWIN(6) TWIN(8)
      }
#undef TWIN
    }
  }
#endif
#ifdef SIN_JET
#ifdef SIN_JET2
  constexpr int JetLimit = 16;
#else
  constexpr int JetLimit = 5;
#endif
  if constexpr (T == 8 && !Glu) {
    if (w.rows % 2 == 0 && w.cols >= 1024 && n <= JetLimit) {
#define SHORT(N)                                                               \
  if (n == N) {                                                                \
    shared_outputs<8, N, false, 2>                                             \
        <<<(w.rows + 7) / 8, 128>>>(w, up, (const float4 *)x, y);              \
    return;                                                                    \
  }
      SHORT(2) SHORT(3) SHORT(4) SHORT(5)
#ifdef SIN_JET2
      SHORT(6) SHORT(7) SHORT(8) SHORT(9) SHORT(10) SHORT(11)
      SHORT(12) SHORT(13) SHORT(14) SHORT(15) SHORT(16)
#endif
#undef SHORT
    }
  }
#endif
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
    TILE(7);
    TILE(9);
    TILE(10);
    TILE(11);
    TILE(12);
    TILE(13);
    TILE(14);
    TILE(15);
  }
#undef TILE
}
#ifdef SIN_PRISM
#include "../experimental/forge/prism.hpp"
#endif
#if defined(SIN_MATRIX64) || defined(SIN_EXPERT16)
#include "bulk_matrix.hpp"
#endif
template <int T, bool Glu = false>
static void dense(W w, const float *x, float *y, int n, W up = {}) {
#ifdef SIN_PRISM
  if constexpr (T == 8 && !Glu) {
    if (w.kind == 208)
      return prism(w, x, y, n);
    if (w.kind == 209)
      return dense<209>(w, x, y, n);
    if (w.kind == 210)
      return dense<210>(w, x, y, n);
  }
#endif
#ifdef SIN_BULK
#ifdef SIN_MATRIX64
  if constexpr (T == 8 || T == 12 || T == 13 || T == 14) {
    if (n >= 64 && w.cols % 256 == 0 && w.rows % 16 == 0 && w.rows != Vocab) {
      int blocks = n / 64;
      matrix64<T, Glu>
          <<<dim3(w.rows / 16, blocks), 128>>>(w, up, (const float4 *)x, y);
      x += blocks * 64 * w.cols;
      y += blocks * 64 * w.rows;
      n -= 64 * blocks;
      if (!n)
        return;
    }
  }
#endif
#ifdef SIN_QUAD
#if defined(SIN_SURGE) || defined(SIN_BREEZE)
  // Use complete eight-position groups, including the final partial tile.
  // Keep the short verification dispatch for any remainder. At most seven
  // rows remain, and no padding can change routing or recurrent state.
  if constexpr (T == 8 && !Glu) {
    if (n >= 16 && w.rows % 4 == 0) {
      int groups = n / 8;
#ifdef SIN_BREEZE
      // Only change wave geometry for the 4096 -> 2048 projection on
      // substantial tiles. Eight waves x two rows still covers 16 rows.
      if (w.rows == 2048 && w.cols == 4096 && n >= 64)
        shared_outputs<8, 8, false, 2><<<dim3(128, groups), 256>>>(
            w, up, (const float4 *)x, y);
      else
#endif
        shared_outputs<8, 8, false, 4>
            <<<dim3((w.rows + 15) / 16, groups), 128>>>(
                w, up, (const float4 *)x, y);
      x += groups * 8 * w.cols;
      y += groups * 8 * w.rows;
      n -= groups * 8;
      if (!n)
        return;
    }
  }
#endif
  if (n >= 32) {
    const int groups = n / 16;
    bool shared = false;
#ifdef SIN_DENSE27
    // Keep Twin27 geometry for K quants; combine independent prompt
    // subtiles into a single grid instead of launching each separately.
    if constexpr (T == 8 || T == 12 || T == 13 || T == 14) {
      if (w.rows % 2 == 0) {
        shared_outputs<T, 16, Glu><<<dim3((w.rows + 7) / 8, groups), 128>>>(
            w, up, (const float4 *)x, y);
        shared = true;
      }
    }
#else
    if constexpr ((T == 8 || T == 209 || T == 210) && !Glu) {
      if (w.rows % 4 == 0) {
#ifdef SIN_PANEL16
        // Share one decoded Q8 strip over sixteen positions instead of eight.
        shared_outputs<T, 16, false, 4><<<dim3((w.rows + 15) / 16, groups),128>>>(
            w, up, (const float4 *)x, y);
#else
        dim3 grid((w.rows + 15) / 16, groups * 2);
#ifdef SIN_STRIPE
        if constexpr (T == 8)
          grid = dim3(groups * 2, (w.rows + 15) / 16);
#endif
#ifdef SIN_EVOLVE12
        // Follow-up to the isolated grid. Both geometries cover 16 output
        // rows per block. Limit the new one to large Q8 projections.
        if (T == 8 && w.rows >= 2048 && w.rows <= 8192 &&
            w.cols >= 2048 && w.cols <= 4096) {
          shared_outputs<T, 8, false, 2><<<grid, 256>>>(
              w, up, (const float4 *)x, y);
        } else
#endif
          shared_outputs<T, 8, false, 4><<<grid, 128>>>(
              w, up, (const float4 *)x, y);
#endif
        shared = true;
      }
    }
#endif
    if (!shared)
      gemv<T, 16, Glu, false, false>
          <<<dim3((w.rows + 3) / 4, groups), 128>>>(w, up, x, y, nullptr);
    x += groups * 16 * w.cols;
    y += groups * 16 * w.rows;
    n -= groups * 16;
    if (!n)
      return;
  }
#endif
  while (n > 16) {
    dense_tile<T, Glu>(w, x, y, 16, up);
    x += 16 * w.cols;
    y += 16 * w.rows;
    n -= 16;
  }
#endif
  dense_tile<T, Glu>(w, x, y, n, up);
}
__global__ void add(float *x, const float *z) {
  int i = blockIdx.x * 256 + threadIdx.x;
  x[i] += z[i];
}
#ifdef SIN_DENSE27
static void project(W w, const float *x, float *y, int n) {
  switch (w.kind) {
  case 0:
    dense<0>(w, x, y, n);
    break;
  case 8:
    dense<8>(w, x, y, n);
    break;
  case 12:
    dense<12>(w, x, y, n);
    break;
  case 13:
    dense<13>(w, x, y, n);
    break;
  case 14:
    dense<14>(w, x, y, n);
    break;
  }
}
static void ffn(Memory *m, const Layer &l, int n) {
  norm<<<n, 256>>>(m->x, l.post, m->a);
  switch (l.gate.kind) {
  case 8:
    dense<8, true>(l.gate, m->a, m->gate, n, l.up);
    break;
  case 12:
    dense<12, true>(l.gate, m->a, m->gate, n, l.up);
    break;
  case 13:
    dense<13, true>(l.gate, m->a, m->gate, n, l.up);
    break;
  case 14:
    dense<14, true>(l.gate, m->a, m->gate, n, l.up);
    break;
  }
  project(l.down, m->gate, m->res, n);
  add<<<n *(Width / 256), 256>>>(m->x, m->res);
}
#else
static void project(W w, const float *x, float *y, int n) {
#ifdef SIN_FOUR
  if (w.kind == 13)
    return dense<13>(w, x, y, n);
  if (w.kind == 12)
    return dense<12>(w, x, y, n);
#endif
#ifdef SIN_WAVE32
  if (w.kind == 108)
    return dense<108>(w, x, y, n);
#endif
  if (w.kind == 0)
    dense<0>(w, x, y, n);
  else
    dense<8>(w, x, y, n);
}
// Stock MoE uses 256 routed logits and one independent shared gate. Issue
// both projections together, preserving the scalar per-lane FMA order.
template <int T, bool Router>
__global__ void direct2048(W w, W shared, const float *x, float *y,
                           float *gate) {
  int b = blockIdx.y, r = blockIdx.x, lane = threadIdx.x % 32;
  if (r >= w.rows + int(Router))
    return;
  auto p = (Router && r == w.rows) ? shared.p : w.p + size_t(r) * w.stride;
  float s = 0;
#pragma unroll
  for (int j = 0; j < 64; j++) {
    int k = 32 * j + lane;
    s = fmaf(value<T>(p, k), x[b * 2048 + k], s);
  }
  s = sum32(s);
  if (!lane) {
    if (Router && r == w.rows)
      gate[b] = s;
    else
      y[b * w.rows + r] = s;
  }
}

__device__ inline float finish_value(Memory *m, int i) {
  int b = i / 2048;
  float a = sig(m->shared[b]) * m->sd[i];
#ifndef SIN_FOUR
  a += m->x[i];
#endif
  for (int j = 0; j < 8; j++)
    a = fmaf(m->prob[b * 8 + j], m->down[(b * 8 + j) * 2048 + i % 2048], a);
  return a;
}
__global__ void finish(Memory *m) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float a = finish_value(m, i);
#ifdef SIN_FOUR
  m->res[i] = a;
#else
  m->x[i] = a;
#endif
}
#ifdef SIN_TITAN
#include "../experimental/warp/titan.hpp"
#include "../experimental/warp/titan_matrix.hpp"
#endif
#include "routes.hpp"
template <bool Finish = true>
static void ffn(Memory *m, const Layer &l, int n) {
#ifndef SIN_FOUR
  norm<<<n, 256>>>(m->x, l.post, m->a);
#endif
#if defined(SIN_FOUR) || defined(SIN_ROUTE_PAIR)
#if defined(SIN_ROUTE_PAIR) || defined(SIN_JET)
  if (l.router.kind == 0 && l.shared.kind == 0) {
#else
  if (n == 1 && l.router.kind == 0 && l.shared.kind == 0) {
#endif
    direct2048<0, true>
        <<<dim3(257, n), 32>>>(l.router, l.shared, m->a, m->route, m->shared);
    topk<<<n, 32>>>(m->route, m->ids, m->prob, 256, 8);
  } else
#endif
  {
    if (l.router.kind == 30)
      dense<30>(l.router, m->a, m->route, n);
    else
      dense<0>(l.router, m->a, m->route, n);
    topk<<<n, 32>>>(m->route, m->ids, m->prob, 256, 8);
    if (l.shared.kind == 30)
      dense<30>(l.shared, m->a, m->shared, n);
    else
      dense<0>(l.shared, m->a, m->shared, n);
  }
#ifdef SIN_TITAN
  if (n % 16 == 0 && l.en.kind == 416) {
    titan_dense<64>(m, l.en, m->a, m->sg, n);
    titan_dense<64>(m, l.hn, m->a, m->sd, n, false);
    titan_glu<<<2 * n, 256>>>(m->sg, m->sd);
    titan_dense<16>(m, l.eh, m->sg, m->sd, n);
  } else
#endif
  {
#ifdef SIN_FOUR
    if (l.sg.kind == 13)
      dense<13, true>(l.sg, m->a, m->sg, n, l.su);
    else if (l.sg.kind == 12)
      dense<12, true>(l.sg, m->a, m->sg, n, l.su);
    else
#endif
      dense<8, true>(l.sg, m->a, m->sg, n, l.su);
    project(l.sd, m->sg, m->sd, n);
  }
#ifdef SIN_EXPERT16
  // Never apply approximate expert products to verification rows.
  constexpr int group_min = 64;
#elif defined(SIN_ROUTE_PAIR) || defined(SIN_JET)
  constexpr int group_min = 2;
#else
  constexpr int group_min = 4;
#endif
#ifdef SIN_SOLO
  if (n >= 2 && n <= 5)
    solo_plan<<<1, 64>>>(m->ids, n * 8, &m->plan);
  else
#endif
#ifdef SIN_VECTOR
  if (n >= 2 && n <= 6)
    compact48<<<1, 64>>>(m->ids, n * 8, &m->plan);
  else
#endif
  if (n >= group_min)
    grouped::schedule<<<1, 256>>>(m->ids, n * 8, &m->plan, 256);
#define EXP(T, G, D, W, X, Y)                                                  \
  do {                                                                         \
    if (n >= group_min)                                                        \
      dispatch_jobs<T, G>(&m->plan, W, l.up, (const float4 *)X, Y, n * 8);     \
    else                                                                       \
      gemv<T, 1, G, true, D>                                                   \
          <<<dim3(W.rows / 4, n * 8), 128>>>(W, l.up, X, Y, m->ids);           \
  } while (0)
#ifdef SIN_FOUR
  if (l.gate.kind == 23)
    EXP(23, true, false, l.gate, m->a, m->gate);
  else
#endif
      if (l.gate.kind == 12)
    EXP(12, true, false, l.gate, m->a, m->gate);
  else
    EXP(13, true, false, l.gate, m->a, m->gate);
#ifdef SIN_FOUR
  if (l.down.kind == 12)
    EXP(12, false, true, l.down, m->gate, m->down);
  else
#endif
      if (l.down.kind == 13)
    EXP(13, false, true, l.down, m->gate, m->down);
  else
    EXP(14, false, true, l.down, m->gate, m->down);
#undef EXP
  if constexpr (Finish)
    finish<<<n * 8, 256>>>(m);
}
#endif
// A linear batch is its own path. The experimental tree build supplies
// a different compile-time mapping for parent banks and causal positions.
struct LinearRows {
  __device__ int depth(int b) const { return b; }
  __device__ int row(int, int, int t) const { return t; }
  __device__ int source(int b) const { return b ? b - 1 : 0; }
  __device__ int dest(int b) const { return b; }
};
template <int Stride = Channels, class Layout = LinearRows>
__global__ void convolve(float *history, const float *columns, W taps,
                         float *qkv, int pos, Layout layout = {}) {
  int j = blockIdx.x * 256 + threadIdx.x, t = pos + blockIdx.y;
  float s = 0;
  for (int k = 0; k < 4; k++) {
    int col =
        layout.row(pos, blockIdx.y, pos + layout.depth(blockIdx.y) + k - 3);
    if (col >= 0) {
      float v = col < pos ? history[(col % Ring) * Channels + j]
                          : columns[(col - pos) * Stride + j];
      s = fmaf(v, f(taps, 4 * j + k), s);
    }
  }
  history[(t % Ring) * Channels + j] = columns[blockIdx.y * Stride + j];
  qkv[blockIdx.y * Channels + j] = s * sig(s);
}
// First input is always consumed. Later rows land in successive banks;
// rejecting it costs a cursor decision, never a device-to-host state copy.
template <int N, bool SigmoidGate = false, bool Packed = SigmoidGate && N == 1,
          class Layout = LinearRows>
__global__ void delta(Memory *m, W bias, W a, W scale, int layer, int bank,
                      int rows = N, Layout layout = {}) {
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
  for (int b = 0; b < (N == 0 ? rows : N); b++) {
    auto src = m->q + b * Channels;
    float qi = src[(h % 16) * 128 + j], ki = src[2048 + (h % 16) * 128 + j];
    q[j] = qi * rsqrtf((reduce(qi * qi) + 1e-6f) * 128);
    k[j] = ki * rsqrtf(reduce(ki * ki) + 1e-6f);
    __syncthreads();
    float alpha =
        (Packed ? m->beta[64 * b + 32 + h] : m->alpha[b * ValueHeads + h]) +
        f(bias, h);
    float decay =
        expf(f(a, h) * (fmaxf(alpha, 0) + log1pf(expf(-fabsf(alpha)))));
    auto before =
        m->state[(bank + layout.source(b)) % Banks][layer] + h * 16384 + j;
    auto after =
        m->state[(bank + layout.dest(b)) % Banks][layer] + h * 16384 + j;
    float pred = 0;
    for (int i = 0; i < 128; i++)
      pred += k[i] * (before[i * 128] * decay);
    float dx = sig(m->beta[b * (Packed ? 64 : ValueHeads) + h]) *
               (src[4096 + h * 128 + j] - pred);
    float z = 0;
    for (int i = 0; i < 128; i++) {
      float v = before[i * 128] * decay + k[i] * dx;
      after[i * 128] = v;
      z += q[i] * v;
    }
    int index = b * Inner + h * 128 + j;
    float gate =
        Packed ? m->columns[b * 12288 + 8192 + h * 128 + j] : m->z[index];
    float normalized = z * rsqrtf(reduce(z * z) / 128 + 1e-6f) * f(scale, j);
    m->o[index] = (SigmoidGate ? normalized : normalized * gate) * sig(gate);
  }
}
#ifdef SIN_CARRY
#include "../experimental/warp/titan3/carry.hpp"
#endif
template <bool SigmoidGate = false>
static void recurrent(Memory *m, const Layer &l, int pos, int n, int idx,
                      int bank) {
  // For a single Qwen4 token the contiguous gate and alpha rows fit
  // unused batch scratch. Leave them there for delta instead of issuing
  // two small projections. Other architectures do not have fused weights.
  if constexpr (SigmoidGate) {
    if (n == 1) {
      W qkvz = l.qkv, ba = l.beta;
      qkvz.rows = 12288;
      ba.rows = 64;
#ifdef SIN_TITAN
      if (l.z.kind == 308)
        titan_run<false>(m, l.z, 1);
      else if (l.z.kind == 316)
        titan_run<true>(m, l.z, 1);
      else
#endif
        project(qkvz, m->a, m->columns, 1);
      project(ba, m->a, m->beta, 1);
      convolve<<<32, 256>>>(m->conv[idx][0], m->columns, l.taps, m->q, pos);
      delta<1, true><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
      project(l.ssm_out, m->o, m->res, 1);
      return;
    }
  }
#ifdef SIN_JET
  // Preserve the model's merged QKV/gate and beta/alpha rows. The gate
  // occupies the last 4096 floats of each 12288-float row; only the
  // first 8192 enter convolution history. Capacity is unchanged.
  if constexpr (SigmoidGate) {
    static_assert(Rows * Channels >= 6 * 12288 && Rows * ValueHeads >= 6 * 64);
    if (n <= 6) {
      W qkvz = l.qkv, ba = l.beta;
      qkvz.rows = 12288;
      ba.rows = 64;
#ifdef SIN_TITAN
      if (l.z.kind == 308)
        titan_run<false>(m, l.z, n);
      else if (l.z.kind == 316)
        titan_run<true>(m, l.z, n);
      else
#endif
        project(qkvz, m->a, m->columns, n);
      project(ba, m->a, m->beta, n);
      convolve<12288><<<dim3(32, n), 256>>>(m->conv[idx][0], m->columns, l.taps,
                                            m->q, pos);
      delta<0, true, true><<<32, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank, n);
      project(l.ssm_out, m->o, m->res, n);
      return;
    }
  }
#endif
#ifdef SIN_TITAN
  if (l.z.kind == 408)
    titan_prompt<false>(m, l.z, n);
  else if (l.z.kind == 416)
    titan_prompt<true>(m, l.z, n);
  else
#endif
  {
    project(l.qkv, m->a, m->columns, n);
    project(l.z, m->a, m->z, n);
  }
  project(l.alpha, m->a, m->alpha, n);
  project(l.beta, m->a, m->beta, n);
  convolve<<<dim3(Channels / 256, n), 256>>>(m->conv[idx][0], m->columns,
                                             l.taps, m->q, pos);
#ifdef SIN_CARRY
  if (SigmoidGate && n >= 32)
    carry128<<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank, n);
  else
#endif
  if (n == 7 || (n > 8 && n != 16)) {
    delta<0, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank, n);
  } else if (n == 16)
    delta<16, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 8)
    delta<8, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 6)
    delta<6, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 5)
    delta<5, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 4)
    delta<4, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 3)
    delta<3, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else if (n == 2)
    delta<2, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
  else
    delta<1, SigmoidGate>
        <<<ValueHeads, 128>>>(m, l.dt, l.a, l.ssm_norm, idx, bank);
#ifdef SIN_TITAN
  if (n % 16 == 0 && l.norm.kind == 416)
    titan_dense<128>(m, l.norm, m->o, m->res, n);
  else
#endif
    project(l.ssm_out, m->o, m->res, n);
}
// Normalize and rotate exactly the first 64 channels of each text head.
template <class Layout = LinearRows>
__global__ void rotary(Memory *m, W qn, W kn, int idx, int pos,
                       Layout layout = {}) {
  int j = threadIdx.x, h = blockIdx.x, b = blockIdx.y;
  if (gridDim.x == KV)
    h += Heads; // key-only predictor history
  bool query = h < Heads;
  int head = query ? h : h - Heads;
  auto x =
      query ? m->q + b * 2 * Inner + head * 512 : m->k + b * Pitch + head * 256;
  auto y = query ? x : m->key[idx][pos + b] + head * 256;
  float a = x[j];
  float inv = rsqrtf(sum256(a * a) / 256 + 1e-6f);
  __shared__ float v[256];
  v[j] = a * inv * f(query ? qn : kn, j);
  __syncthreads();
  if (j < 64) {
    int i = j % 32;
    float s, c;
    sincosf((pos + layout.depth(b)) * powf(1e7f, -i / 32.f), &s, &c);
    y[j] = v[j] * c + (j < 32 ? -v[j + 32] : v[j - 32]) * s;
  } else
    y[j] = v[j];
}
#ifdef SIN_QSA
template <int Capacity, bool Indexed = false, class Layout = LinearRows>
__global__ void attend(Memory *m, int idx, int pos,
                       const int (*groups)[513] = nullptr, Layout layout = {}) {
#else
template <int Capacity> __global__ void attend(Memory *m, int idx, int pos) {
  LinearRows layout;
  constexpr bool Indexed = false;
  constexpr const int (*groups)[513] = nullptr;
#endif
  int j = threadIdx.x, h = blockIdx.x, b = blockIdx.y, g = h / (Heads / KV),
      n = pos + layout.depth(b) + 1;
  if constexpr (Indexed)
    if (n >= 2052)
      n = 2048 + n % 4;
  auto q = m->q + b * 2 * Inner + h * 512;
  __shared__ float local[Capacity];
  float *scores = local;
#ifdef SIN_LONG
  if constexpr (Capacity == 1)
    scores = m->attention_scores[b][h];
#endif
  int lane = j % 32;
  for (int t = j / 32; t < n; t += 8) {
    int row = Indexed ? groups[b][t / 4] * 4 + t % 4 : layout.row(pos, b, t);
    float dot = 0;
#pragma unroll
    for (int d = lane; d < 256; d += 32)
      dot = fmaf(q[d], m->key[idx][row][g * 256 + d], dot);
    dot = sum32(dot);
    if (!lane)
      scores[t] = dot / 16;
  }
  __syncthreads();
  // Maintain the original 256-thread reduction order for short histories.
  __shared__ float maxima[8];
  float mx = -INFINITY;
  for (int t = j; t < n; t += 256)
    mx = fmaxf(mx, scores[t]);
  for (int d = 16; d; d /= 2)
    mx = fmaxf(mx, __shfl_xor(mx, d, 32));
  if (!lane)
    maxima[j / 32] = mx;
  __syncthreads();
  mx = maxima[lane % 8];
  for (int d = 4; d; d /= 2)
    mx = fmaxf(mx, __shfl_xor(mx, d, 32));
  float subtotal = 0;
  for (int t = j; t < n; t += 256) {
    float a = expf(scores[t] - mx);
    scores[t] = a;
    subtotal += a;
  }
  float total = sum256(subtotal);
  for (int t = j; t < n; t += 256)
    scores[t] /= total;
  __syncthreads();
  float a = 0;
  int t = 0;
#ifdef SIN_PREFETCH
  // Explicit lookahead gives the CU multiple independent cache-line loads
  // while retaining the reference's chronological FP32 accumulation order.
  for (; t + 15 < n; t += 16) {
    float v[16];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      int base = Indexed ? groups[b][t / 4 + u] * 4 : t + 4 * u;
#pragma unroll
      for (int k = 0; k < 4; k++)
        v[4 * u + k] = m->val[idx][base + k][g * 256 + j];
    }
#pragma unroll
    for (int u = 0; u < 16; u++)
      a += scores[t + u] * v[u];
  }
#endif
  for (; t < n; t++) {
    int row = Indexed ? groups[b][t / 4] * 4 + t % 4 : layout.row(pos, b, t);
    a += scores[t] * m->val[idx][row][g * 256 + j];
  }
  m->o[b * Inner + h * 256 + j] = a * sig(q[256 + j]);
}
#if defined(SIN_QSA) && defined(SIN_QUAD) && !defined(SIN_FAN_CONTROL)
#include "fan.hpp"
#ifndef SIN_FAN_HEADS
#define SIN_FAN_HEADS 4
#endif
extern "C" int pipeline_fan_heads() { return SIN_FAN_HEADS; }
#endif
#ifdef SIN_QSA
static void attention(Memory *m, const Layer &l, int pos, int n, int idx,
                      const int (*groups)[513] = nullptr) {
#else
static void attention(Memory *m, const Layer &l, int pos, int n, int idx) {
#endif
#ifdef SIN_TITAN
  if (n % 16 == 0 && l.post.kind == 416)
    titan_dense<64>(m, l.post, m->a, m->q, n);
  else
#endif
    project(l.q, m->a, m->q, n);
  project(l.k, m->a, m->k, n);
  project(l.v, m->a, m->val[idx][pos], n);
  rotary<<<dim3(Heads + KV, n), 256>>>(m, l.qn, l.kn, idx, pos);
  if (pos + n <= 256)
    attend<256><<<dim3(Heads, n), 256>>>(m, idx, pos);
  else if (pos + n <= 1024)
    attend<1024><<<dim3(Heads, n), 256>>>(m, idx, pos);
#ifdef SIN_QSA
#if defined(SIN_QUAD) && !defined(SIN_FAN_CONTROL)
  else if (groups && n >= 32)
    paired_attention<SIN_FAN_HEADS>
        <<<dim3(Heads / SIN_FAN_HEADS, n), 256>>>(m, idx, pos, groups);
#endif
  else if (groups)
    attend<2051, true><<<dim3(Heads, n), 256>>>(m, idx, pos, groups);
#endif
#ifdef SIN_LONG
  else if (pos + n > 4096)
    attend<1><<<dim3(Heads, n), 256>>>(m, idx, pos);
#endif
  else
    attend<4096><<<dim3(Heads, n), 256>>>(m, idx, pos);
#ifdef SIN_TITAN
  if (n % 16 == 0 && l.norm.kind == 416)
    titan_dense<128>(m, l.norm, m->o, m->res, n);
  else
#endif
    project(l.o, m->o, m->res, n);
}
// Earlier NextN rows have no downstream layer. Only their K/V (and QSA
// index keys on Four) are observable when proposing the next token.
constexpr int TailBit = 8;
extern "C" int pipeline_tail_bit() { return TailBit; }
static void draft_history(Memory *m, const Layer &l, int pos, int n) {
  if (!n)
    return;
  constexpr int idx = Layers / 4;
  project(l.k, m->a, m->k, n);
  project(l.v, m->a, m->val[idx][pos], n);
  rotary<<<dim3(KV, n), 256>>>(m, l.qn, l.kn, idx, pos);
}
static void block(Memory *m, const Layer &l, int i, int pos, int n, int bank) {
  norm<<<n, 256>>>(m->x, l.norm, m->a);
  if (i == Layers || i % 4 == 3)
    attention(m, l, pos, n, i / 4);
  else
    recurrent(m, l, pos, n, i - i / 4, bank);
  add<<<n *(Width / 256), 256>>>(m->x, m->res);
  ffn(m, l, n);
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
#include "recall.hpp"
static int head(Memory *m, W normw, W output, int n, int *best,
                bool margin = false, int collect_at = -1) {
  norm<<<n, 256>>>(m->x, normw, m->a);
  project(output, m->a, m->logits, n);
  select_best<false>
      <<<dim3(256, n), 256>>>(m->logits, output.rows, m->parts, m->best);
  select_best<true><<<dim3(1, n), 256>>>(nullptr, 0, m->parts, m->best);
  if (collect_at >= 0)
    collect_candidates<<<n, 256>>>(m, collect_at);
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
// A single-session prefix needs only one GDN bank and the three preceding
// convolution columns. KV remains in place below the protected cursor.
struct Snapshot {
  float state[Layers * 3 / 4][State], conv[Layers * 3 / 4][3][Channels];
};
__global__ void transfer_columns(Memory *m, Snapshot *s, int pos,
                                 bool restore) {
  int l = blockIdx.z, k = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
  auto &a = m->conv[l][(pos + k - 3) % Ring][j];
  auto &b = s->conv[l][k][j];
  if (restore)
    a = b;
  else
    b = a;
}
extern "C" size_t pipeline_snapshot_bytes() { return sizeof(Snapshot); }
extern "C" int pipeline_checkpoint(Memory *m, Snapshot *s, int pos, int bank,
                                   int restore) {
  if (!m || !s || pos < 3 || pos >= Context || bank < 0 || bank >= Banks)
    return -1;
  void *live = m->state[bank];
  void *parked = s->state;
  if (hipMemcpyAsync(restore ? live : parked, restore ? parked : live,
                     sizeof(s->state), hipMemcpyDeviceToDevice) != hipSuccess)
    return -2;
  transfer_columns<<<dim3(Channels / 256, 3, Layers * 3 / 4), 256>>>(m, s, pos,
                                                                     restore);
  return hipGetLastError();
}
#ifdef SIN_JET
extern "C" int pipeline_jet() { return 1; }
#endif
#ifdef SIN_QUAD
extern "C" int pipeline_quad() { return 1; }
#endif
extern "C" int pipeline_prompt_rows() { return Rows; }
extern "C" int pipeline_context() { return Context; }
extern "C" size_t pipeline_bytes() { return sizeof(Memory); }
extern "C" size_t pipeline_model_bytes() { return sizeof(Model); }
extern "C" int pipeline_reset(Memory *m) {
  if (hipMemsetAsync(m->recent, 0, sizeof(m->recent)) != hipSuccess)
    return -2;
  return hipMemset(m->state[0], 0, sizeof(m->state[0]));
}
// predict=2 chains a speculative successor using the previous predictor hidden.
// The next verified predictor update overwrites provisional K/V at that
// position.
extern "C" int pipeline_run_v2(Memory *m, const Model *model, int pos, int n,
                               const int *tokens, int bank, int predict,
                               int score, int draft_vocab, int *best) {
  if (!m || !model || !tokens || !best || n < 1 || n > Rows || pos < 0 ||
      pos > Context - n || bank < 0 || bank >= Banks || predict < 0 ||
      draft_vocab < 256 || draft_vocab > Vocab || predict > 2 ||
      (predict == 2 && n != 1))
    return -1;
  bool tail = predict && (score & TailBit);
  score &= ~TailBit;
  bool recall = score & RecallBit;
  score &= ~RecallBit;
  if (recall &&
      (draft_vocab > 65536 || (!predict && score != 3 && n > RecallRows)))
    return -1;
  Inputs inputs{};
  for (int i = 0; i < n; i++) {
    if (tokens[i] < 0 || tokens[i] >= Vocab)
      return -1;
    inputs.token[i] = tokens[i];
  }
  if (predict == 2 && hipMemcpyAsync(m->hidden, m->x, Width * sizeof(float),
                                     hipMemcpyDeviceToDevice) != hipSuccess)
    return -4;
  embed<<<dim3(Width / 256, n), 256>>>(model->embedding, inputs, m->x);
  if (!predict) {
    for (int i = 0; i < Layers; i++)
      block(m, model->layer[i], i, pos, n, bank);
    if (hipMemcpyAsync(m->hidden, m->x, n * Width * sizeof(float),
                       hipMemcpyDeviceToDevice) != hipSuccess)
      return -4;
    if (score == 3) {
      // Only the final prompt row needs a winner. All hidden rows were
      // preserved above for NextN. Never shorten the verification head.
      if (n > 1 &&
          hipMemcpyAsync(m->x, m->x + (n - 1) * Width, Width * sizeof(float),
                         hipMemcpyDeviceToDevice) != hipSuccess)
        return -4;
      return head(m, model->final, model->output, 1, best, false,
                  recall ? pos + n - 1 : -1);
    }
    if (score)
      return head(m, model->final, model->output, n, best, false,
                  recall ? pos : -1);
  } else {
    auto &l = model->layer[Layers];
    norm<<<n, 256>>>(m->x, l.en, m->concat, 2 * Width);
    norm<<<n, 256>>>(m->hidden, l.hn, m->concat + Width, 2 * Width);
    dense<8>(l.eh, m->concat, m->x, n);
    if (tail && (n > 1 || !score)) {
      int past = n - int(score != 0);
      norm<<<past, 256>>>(m->x, l.norm, m->a);
      draft_history(m, l, pos, past);
      if (!score)
        return hipGetLastError() == hipSuccess ? 0 : -5;
      if (hipMemcpyAsync(m->x, m->x + past * Width, Width * sizeof(float),
                         hipMemcpyDeviceToDevice) != hipSuccess)
        return -4;
      pos += past;
      n = 1;
    }
    block(m, l, Layers, pos, n, bank);
    if (score) {
      if (n > 1 &&
          hipMemcpyAsync(m->x, m->x + (n - 1) * Width, Width * sizeof(float),
                         hipMemcpyDeviceToDevice) != hipSuccess)
        return -4;
      // Limit only proposal work. The verifier above always scores the full
      // head.
      if (recall) {
        norm<<<1, 256>>>(m->x, l.head_norm, m->a);
        return recall_head(m, model->output, draft_vocab, score == 2, best);
      }
      W proposal = model->output;
      proposal.rows = draft_vocab;
      return head(m, l.head_norm, proposal, 1, best, score == 2);
    }
  }
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
} // namespace hybrid_gpu
// Test only: compare whole vocabularies, not just winners, across tile widths.
extern "C" int pipeline_logits(hybrid_gpu::Memory *m, int n, float *out) {
  if (!m || !out || n < 1 || n > hybrid_gpu::Rows)
    return -1;
  return hipMemcpy(out, m->logits, n * hybrid_gpu::Vocab * sizeof(float),
                   hipMemcpyDeviceToHost);
}
