// gfx1151. A lane consumes one packed word (four pairs), not one scalar.
// All offsets here are in the original GGUF layout. No persistent expansion.
struct Eight {
  float4 lo, hi;
  int i, j;
};
__device__ inline unsigned load32(const u8 *p) {
  unsigned r;
  __builtin_memcpy(&r, __builtin_assume_aligned(p, 2),
                   4); // Q4_0 and Q6_K permit only half-word alignment
  return r;
}
__device__ inline float4 unpack4(unsigned a, float d, float m) {
  return make_float4(d * float(a & 255) + m, d * float(a >> 8 & 255) + m,
                     d * float(a >> 16 & 255) + m, d * float(a >> 24) + m);
}
template <int T> __device__ inline Eight decode8(const u8 *row, int lane) {
  constexpr unsigned mask = 0x0f0f0f0f;
  const int b = lane / 32, l = lane % 32;
  if constexpr (T == 2 || T == 3) {
    const auto p = row + lane / 4 * (T == 2 ? 18 : 20);
    const unsigned q = T == 3 ? *(const unsigned *)(p + 4 + 4 * (lane % 4))
                              : load32(p + 2 + 4 * (lane % 4));
    float scale = halfat(p), bias = T == 2 ? -8.f * scale : halfat(p + 2);
    int i = lane / 4 * 8 + lane % 4;
    return {unpack4(q & mask, scale, bias),
            unpack4((q >> 4) & mask, scale, bias), i, i + 4};
  } else if constexpr (T == 12) {
    const auto p = row + b * 144;
    // One aligned metadata fetch per lane, shared addresses within a wave.
    // GGUF stores high scale bits in the first eight scale bytes.
    uint4 h = *(const uint4 *)p;
    unsigned q = *(const unsigned *)(p + 16 + l * 4);
    int g = l / 8 * 2, shift = (g & 2) * 8;
    unsigned sc = h.y >> shift, mn = h.z >> shift, mixed = h.w >> shift;
    unsigned sa = g < 4 ? sc & 0x3f3f : ((sc >> 2) & 0x3030) | (mixed & 0x0f0f);
    unsigned ma =
        g < 4 ? mn & 0x3f3f : ((mn >> 2) & 0x3030) | ((mixed >> 4) & 0x0f0f);
    int s0 = sa & 63, s1 = sa >> 8, m0 = ma & 63, m1 = ma >> 8;
    float d = __half2float(__ushort_as_half(h.x)),
          m = -__half2float(__ushort_as_half(h.x >> 16));
    int i = b * 64 + g * 8 + l % 8;
    return {unpack4(q & mask, d * s0, m * m0),
            unpack4((q >> 4) & mask, d * s1, m * m1), i, i + 8};
  } else {
    const auto p = row + b * 210;
    unsigned q = load32(p + l * 4);
    unsigned hi =
        load32(p + 128 + (l / 16 * 8 + l % 8) * 4) >> ((l / 8 % 2) * 2);
    unsigned a = (q & mask) | ((hi & 0x03030303) << 4);
    unsigned z = ((q >> 4) & mask) | (hi & 0x30303030);
    int i = b * 64 + l / 16 * 32 + l % 16;
    float d = halfat(p + 208);
    int g = l / 16 * 8 + l % 16 / 4;
    float d0 = d * (int8_t)p[192 + g], d1 = d * (int8_t)p[196 + g];
    return {unpack4(a, d0, -32 * d0), unpack4(z, d1, -32 * d1), i, i + 16};
  }
}
__device__ inline float mac4(float a, float4 w, float4 x) {
  a = fmaf(w.x, x.x, a);
  a = fmaf(w.y, x.y, a);
  a = fmaf(w.z, x.z, a);
  return fmaf(w.w, x.w, a);
}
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
