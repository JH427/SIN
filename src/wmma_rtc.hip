#ifndef __HIPCC_RTC__
#include <hip/hip_runtime.h>
#endif
// HIPRTC source. Specialize K,N,M at compile time; packed order
// [k/16,row,k%16].
using H = _Float16;
using Frag = H __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
struct Q41 {
  H d, m;
  unsigned char q[16];
};
static_assert(sizeof(Q41) == 20);

extern "C" __global__ void weights(const Q41 *w, H *b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int row = i / (K / 2), col = i % (K / 2);
  Q41 const &v = w[i / 16];
  unsigned q = v.q[i % 16];
  int out = ((col / 16) * 2 * N + row) * 16 + i % 16;
  b[out] = (float)v.d * (q & 15) + (float)v.m;
  b[out + N * 16] = (float)v.d * (q >> 4) + (float)v.m;
}
extern "C" __global__ void activations(const float *x, H *a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  a[((i % K) / 16 * M + i / K) * 16 + i % 16] = x[i];
}

// gfx11 wave32: input fragments replicated across half-waves, output rows
// interleaved by lane bit 4. Each wave computes R x C independent tiles.
template <int R, int C>
__device__ __forceinline__ void product(const Frag *a, const Frag *b,
                                        float *y) {
  int lane = threadIdx.x % 32, l = lane % 16;
  int row = blockIdx.y * R * 16,
      col = (blockIdx.x * 4 + threadIdx.x / 32) * C * 16;
  Acc sum[R][C] = {};
#pragma unroll 2
  for (int k = 0; k < K / 16; ++k) {
    Frag x[R], w[C];
#pragma unroll
    for (int i = 0; i < R; i++)
      x[i] = a[k * M + row + i * 16 + l];
#pragma unroll
    for (int j = 0; j < C; j++)
      w[j] = b[k * N + col + j * 16 + l];
#pragma unroll
    for (int i = 0; i < R; i++) {
#pragma unroll
      for (int j = 0; j < C; j++)
        sum[i][j] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[i], w[j], sum[i][j]);
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++) {
#pragma unroll
    for (int j = 0; j < C; j++) {
#pragma unroll
      for (int h = 0; h < 8; h++)
        y[(row + i * 16 + h * 2 + lane / 16) * N + col + j * 16 + l] =
            sum[i][j][h];
    }
  }
}
#define CASE(r, c)                                                             \
  extern "C" __global__ void mm##r##c(const Frag *a, const Frag *b,            \
                                      float *y) {                              \
    product<r, c>(a, b, y);                                                    \
  }
CASE(1, 1)
CASE(2, 1)
CASE(2, 2)
CASE(4, 1)
CASE(4, 2)
