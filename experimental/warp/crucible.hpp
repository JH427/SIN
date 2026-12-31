// Resident Qwen4 target head only. Each pair starts with 64 scale pairs,
// then 256 wave-lane records. No change to the file or predictor weights.
static_assert(Width == 2048 && Vocab == 248320);
constexpr int PairCount = Vocab / 2;
extern "C" size_t crucible_bytes(int bits) {
  return bits == 8 || bits == 6 ? size_t(PairCount) * (256 + 512 * bits) : 0;
}
// Q6 is a separate, lossy experiment: round to multiples of four, saturate
// and keep the original FP16 scale. No new scales or activation rounding.
__device__ inline unsigned coarse(int x) {
  int magnitude = (abs(x) + 2) / 4;
  return unsigned(x < 0 ? -magnitude : min(31, magnitude)) & 63;
}
template <int Bits> __global__ void pair_pack(const u8 *src, u8 *dst) {
  int i = threadIdx.x;
  src += size_t(blockIdx.x) * 4352 + (i / 4) * 34;
  dst += size_t(blockIdx.x) * (256 + 512 * Bits);
  if (i % 4 == 0) {
    for (int r = 0; r < 2; r++)
      for (int j = 0; j < 2; j++)
        dst[i + 2 * r + j] = src[2176 * r + j];
  }
  src += 2 + (i % 4) * 8;
  if constexpr (Bits == 8) {
    for (int r = 0; r < 2; r++)
      for (int j = 0; j < 8; j++)
        dst[256 + 16 * i + 8 * r + j] = src[2176 * r + j];
  } else {
    unsigned hi = 0;
    for (int j = 0; j < 8; j++) {
      unsigned a = coarse(int8_t(src[j])), b = coarse(int8_t(src[2176 + j]));
      dst[256 + 8 * i + j] = (a & 15) | (b << 4);
      hi |= ((a >> 4) | ((b >> 4) << 2)) << (4 * j);
    }
    reinterpret_cast<unsigned *>(dst + 2304)[i] = hi;
  }
}
extern "C" int crucible_pack(const W *w, u8 *dst, size_t bytes, int bits) {
  if (!w || !w->p || !dst || w->kind != 8 || w->rows != Vocab ||
      w->cols != Width || w->stride != 2176 || !bytes ||
      bytes != crucible_bytes(bits))
    return -1;
  if (bits == 8)
    pair_pack<8><<<PairCount, 256>>>(w->p, dst);
  else
    pair_pack<6><<<PairCount, 256>>>(w->p, dst);
  return hipGetLastError();
}
// Invert the lossless permutation, comparing every byte on device.
__global__ void pair_inverse(const u8 *src, const u8 *packed,
                             unsigned *errors) {
  int j = threadIdx.x;
  src += size_t(blockIdx.x) * 4352;
  packed += size_t(blockIdx.x) * 4352;
  for (int i = j; i < 4352; i += 256) {
    int row = i / 2176, b = i % 2176 / 34, k = i % 34;
    int offset =
        k < 2 ? 4 * b + 2 * row + k
              : 256 + 64 * b + 16 * ((k - 2) / 8) + 8 * row + (k - 2) % 8;
    if (src[i] != packed[offset])
      atomicAdd(errors, 1u);
  }
}
extern "C" int crucible_check(const u8 *src, const u8 *packed,
                              unsigned *errors) {
  if (!src || !packed || !errors)
    return -1;
  pair_inverse<<<PairCount, 256>>>(src, packed, errors);
  return hipGetLastError();
}
// Expand one group of four nibbles to four byte-aligned high-bit pairs.
__device__ inline unsigned spread_high(unsigned h) {
  unsigned t = (h & 255) | ((h & 0xff00) << 8);
  return (t & 0x000f000f) | ((t & 0x00f000f0) << 4);
}
__device__ inline uint4 unpack_pair(const u8 *p, int i) {
  auto l = reinterpret_cast<const uint2 *>(p + 256)[i];
  unsigned h = reinterpret_cast<const unsigned *>(p + 2304)[i];
  unsigned a = spread_high(h), b = spread_high(h >> 16);
  return make_uint4(((l.x & 0x0f0f0f0f) << 2) | ((a & 0x03030303) << 6),
                    ((l.y & 0x0f0f0f0f) << 2) | ((b & 0x03030303) << 6),
                    ((l.x & 0xf0f0f0f0) >> 2) | ((a & 0x0c0c0c0c) << 4),
                    ((l.y & 0xf0f0f0f0) >> 2) | ((b & 0x0c0c0c0c) << 4));
}
template <int Bits, int N>
__global__ void pair_head(const u8 *packed, const float4 *x, float *y) {
  int pair = blockIdx.x * 4 + threadIdx.x / 32;
  auto p = packed + size_t(pair) * (256 + 512 * Bits);
  float sum[2][N] = {};
  for (int i = threadIdx.x % 32; i < 256; i += 32) {
    auto scales = reinterpret_cast<const unsigned *>(p)[i / 4];
    float d = __half2float(__ushort_as_half(scales & 65535)),
          e = __half2float(__ushort_as_half(scales >> 16));
    uint4 q;
    if constexpr (Bits == 8)
      q = reinterpret_cast<const uint4 *>(p + 256)[i];
    else
      q = unpack_pair(p, i);
    auto a = signed4(q.x, d), b = signed4(q.y, d), c = signed4(q.z, e),
         f = signed4(q.w, e);
#pragma unroll
    for (int t = 0; t < N; t++) {
      auto l = x[t * 512 + 2 * i], r = x[t * 512 + 2 * i + 1];
      sum[0][t] = mac4(mac4(sum[0][t], a, l), b, r);
      sum[1][t] = mac4(mac4(sum[1][t], c, l), f, r);
    }
  }
#pragma unroll
  for (int t = 0; t < N; t++) {
    float l = sum32(sum[0][t]), r = sum32(sum[1][t]);
    if (threadIdx.x % 32 == 0)
      reinterpret_cast<float2 *>(y)[t * PairCount + pair] = make_float2(l, r);
  }
}
template <int Bits>
static void pair_launch(const u8 *p, const float *x, float *y, int n) {
#define PAIR(N)                                                                \
  case N:                                                                      \
    pair_head<Bits, N><<<PairCount / 4, 128>>>(p, (const float4 *)x, y);       \
    break
  switch (n) {
    PAIR(1);
    PAIR(2);
    PAIR(3);
    PAIR(4);
    PAIR(5);
    PAIR(6);
  }
#undef PAIR
}
static void crucible_head(W w, const u8 *p, int bits, const float *x, float *y,
                          int n) {
  if (n > 6 || !bits)
    dense<8>(w, x, y, n);
  else if (bits == 8)
    pair_launch<8>(p, x, y, n);
  else
    pair_launch<6>(p, x, y, n);
}

// Diagnostic oracle: standard Q8_0 layout, separately rounded scalar codes.
__global__ void rounded_reference(const u8 *src, u8 *dst) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int q = int8_t(src[i]);
  int rounded = int(roundf(q * 0.25f)) * 4;
  dst[i] = i % 34 < 2 ? src[i] : u8(min(124, rounded));
}
extern "C" int crucible_reference(const u8 *src, u8 *dst) {
  if (!src || !dst)
    return -1;
  rounded_reference<<<Vocab * 2176 / 256, 256>>>(src, dst);
  return hipGetLastError();
}
// Repeat just the projection on the normalized rows of a forced step.
extern "C" int crucible_probe(FourState *s, const FourModel *model, const u8 *p,
                              int bits, int n, int repeats) {
  if (!s || !model || n < 1 || n > 6 || repeats < 1 || repeats > 128 ||
      model->output.kind != 8 || model->output.stride != 2176 ||
      (bits && (!p || !crucible_bytes(bits))))
    return -1;
  for (int i = 0; i < repeats; i++)
    crucible_head(model->output, p, bits, s->m.a, s->m.logits, n);
  return hipGetLastError();
}

// Scheduling control for the two widths where Jet does not share activations
// between two outputs. Keep the conventional Q8_0 bytes and accumulation order.
extern "C" int crucible_twin(FourState *s, const FourModel *model, int n,
                             int repeats) {
  if (!s || !model || (n != 1 && n != 6) || repeats < 1 || repeats > 128 ||
      model->output.kind != 8 || model->output.stride != 2176)
    return -1;
  auto x = reinterpret_cast<const float4 *>(s->m.a);
  for (int i = 0; i < repeats; i++) {
    if (n == 1)
      shared_outputs<8, 1, false, 2>
          <<<Vocab / 8, 128>>>(model->output, W{}, x, s->m.logits);
    else
      shared_outputs<8, 6, false, 2>
          <<<Vocab / 8, 128>>>(model->output, W{}, x, s->m.logits);
  }
  return hipGetLastError();
}
