#include "dequant.hpp"
template <int T> __device__ inline const u8 *rowptr(Tensor w, size_t r) {
  constexpr int size = T == 2 ? 18 : T == 3 ? 20 : T == 12 ? 144 : 210;
  return w.p + r * (w.cols / (T < 12 ? 32 : 256)) * size;
}
// Dense batches reuse each dequantized weight across B input columns.
// Indexed projections flatten token/expert pairs into grid.y instead.
template <int T, int N, int B = 1, bool GLU = false>
__global__ void packed(Tensor w, const float *x, float *y, const int *ids,
                       int used, bool split, Tensor second, int count) {
  int r = blockIdx.x, t = threadIdx.x, k = blockIdx.y;
  size_t row = (ids ? (size_t)ids[k] * w.rows : 0) + r;
  const u8 *a = rowptr<T>(w, row);
  const u8 *b = GLU ? rowptr<T>(second, row) : nullptr;
  x += (ids ? (split ? k : k / used) : k * B) * w.cols;
  float sums[B] = {}, up[B] = {};
  for (int j = t; j < w.cols / 8; j += N) {
    Eight v = decode8<T>(a, j), u;
    if constexpr (GLU)
      u = decode8<T>(b, j);
#pragma unroll
    for (int i = 0; i < B; i++) {
      const float4 *p =
          (const float4 *)(x + ((k * B + i < count) ? i : 0) * w.cols);
      float4 left = p[v.i], right = p[v.j];
      sums[i] = mac4(mac4(sums[i], v.lo, left), v.hi, right);
      if constexpr (GLU)
        up[i] = mac4(mac4(up[i], u.lo, left), u.hi, right);
    }
  }
#pragma unroll
  for (int i = 0; i < B; i++) {
    float s = N == 32 ? warp(sums[i]) : reduce<N>(sums[i]);
    if constexpr (GLU) {
      float z = N == 32 ? warp(up[i]) : reduce<N>(up[i]);
      s = z * s / (1 + expf(-s));
    }
    if (t == 0 && k * B + i < count)
      y[(k * B + i) * w.rows + r] = s;
  }
}
// Integer dot experiment, symmetric signed Q8 per activation block of 32.
// The probe is not eligible for production dispatch without accuracy parity.
struct Q8 {
  float d;
  int v[8];
};
__global__ void quant8(const float *x, Q8 *out) {
  int b = blockIdx.x, t = threadIdx.x;
  float a = x[b * 32 + t];
  float mx = fabsf(a);
  for (int i = 16; i; i >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, i, 32));
  float d = mx / 127.f;
  unsigned q = d ? ((int)rintf(a / d) & 255) : 0;
  q |= __shfl_down(q, 1, 32) << 8;
  q |= __shfl_down(q, 2, 32) << 16;
  if (t == 0)
    out[b].d = d;
  if (t % 4 == 0)
    out[b].v[t / 4] = q;
}
__global__ void int4x8(Tensor w, const Q8 *x, float *out) {
  int r = blockIdx.x, t = threadIdx.x;
  float s = 0;
  for (int j = t; j < w.cols / 8; j += 32) {
    auto p = rowptr<3>(w, r) + j / 4 * 20;
    unsigned q = load32(p + 4 + j % 4 * 4);
    int a = x[j / 4].v[j % 4], b = x[j / 4].v[4 + j % 4];
    int dot = __builtin_amdgcn_sudot4(false, q & 0x0f0f0f0f, true, a, 0, false);
    dot = __builtin_amdgcn_sudot4(false, (q >> 4) & 0x0f0f0f0f, true, b, dot,
                                  false);
    int bias = __builtin_amdgcn_sudot4(false, 0x01010101, true, a, 0, false);
    bias = __builtin_amdgcn_sudot4(false, 0x01010101, true, b, bias, false);
    s += x[j / 4].d * (halfat(p) * dot + halfat(p + 2) * bias);
  }
  s = warp(s);
  if (!t)
    out[r] = s;
}
