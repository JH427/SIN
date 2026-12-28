#pragma once
// Include after Tensor and HIP. gfx1151 wave32, dense Q4_1 projections only.
// Fragment layout and binary16 unpack adapted from fused.hip.
namespace v6wmma {
using H = _Float16;
using Pair = H __attribute__((ext_vector_type(2)));
using Frag = H __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
struct Block {
  H d, m;
  unsigned q[4];
};
static_assert(sizeof(Block) == 20);

// Two consecutive codes occupy the low bits of two half mantissas.
// 1024 + q has unit spacing in binary16. One packed FMA rounds to half.
__device__ __forceinline__ Pair unpack(unsigned bits, Pair d, Pair m) {
  Pair q = __builtin_bit_cast(Pair, 0x64006400u | (bits & 0x000f000fu));
  return __builtin_elementwise_fma(q - Pair{1024, 1024}, d, m);
}

template <int shift> __device__ __forceinline__ Frag decode(Block v) {
  Pair d = {v.d, v.d}, m = {v.m, v.m};
  Frag f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned b = v.q[i] >> shift;
    // Byte 1 and byte 2 swap positions to form adjacent pairs.
    unsigned p = __builtin_amdgcn_perm(b, b, 0x03010200);
    Pair a = unpack(p, d, m), c = unpack(p >> 8, d, m);
    f[4 * i] = a[0];
    f[4 * i + 1] = a[1];
    f[4 * i + 2] = c[0];
    f[4 * i + 3] = c[1];
  }
  return f;
}

template <int M> __global__ void activations(const float *x, H *a, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  a[((i % K) / 16 * M + i / K) * 16 + i % 16] = x[i];
}

// Split K into S disjoint block ranges to expose more waves for narrow K/V.
template <int M, int R, int S>
__global__ void fused(const Frag *__restrict__ x, const Block *__restrict__ w,
                      float *__restrict__ y, int N, int K) {
  int lane = threadIdx.x % 32, l = lane % 16;
  int row = blockIdx.y * R * 16;
  int col = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + l;
  int steps = K / (32 * S), start = blockIdx.z * steps;
  y += blockIdx.z * M * N;
  Acc acc[R] = {};
#pragma unroll 1
  for (int k = start; k < start + steps; ++k) {
    Block v = w[col * (K / 32) + k];
    Frag lo = decode<0>(v), hi = decode<4>(v);
#pragma unroll
    for (int i = 0; i < R; ++i) {
      int a = 2 * k * M + row + 16 * i + l;
      acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[a], lo, acc[i]);
      acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[a + M], hi, acc[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < R; ++i)
#pragma unroll
    for (int h = 0; h < 8; ++h)
      y[(row + i * 16 + 2 * h + lane / 16) * N + col] = acc[i][h];
}

template <int S>
__global__ void combine(const float *parts, float *y, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a = parts[i];
#pragma unroll
  for (int j = 1; j < S; j++)
    a += parts[i + j * count];
  y[i] = a;
}

inline bool eligible(Tensor w, int m) {
  return (m == 16 || m == 32) && w.type == 3 && w.experts == 1 &&
         ((w.cols == 4096 &&
           (w.rows == 1024 || w.rows == 4096 || w.rows == 12288)) ||
          (w.cols == 12288 && w.rows == 4096));
}
inline size_t bytes(Tensor w, int m, int s) {
  return size_t(m) * w.cols * sizeof(H) +
         (s > 1 ? size_t(s) * m * w.rows * sizeof(float) : 0);
}

template <int M>
inline void pack(hipStream_t st, const float *x, void *buf, int K) {
  activations<M><<<M * K / 128, 128, 0, st>>>(x, (H *)buf, K);
}
// Requires eligible(w,M) and hipMalloc scratch bytes(w,M,S). Caller packs
// once per distinct input on the same stream before launching projections.
template <int M, int R, int S>
inline void project(hipStream_t st, Tensor w, void *buf, float *y) {
  static_assert((M == 16 || M == 32) && (R == 1 || (R == 2 && M == 32)) &&
                (S == 1 || S == 4 || S == 16));
  int N = w.rows, K = w.cols;
  float *out = S == 1 ? y : (float *)((H *)buf + M * K);
  fused<M, R, S><<<dim3(N / 64, M / (16 * R), S), 128, 0, st>>>(
      (const Frag *)buf, (const Block *)w.p, out, N, K);
  if constexpr (S > 1)
    combine<S><<<M * N / 256, 256, 0, st>>>(out, y, M * N);
}
} // namespace v6wmma
