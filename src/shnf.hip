// Standalone SHNF v1 benchmark. Use the actual Phase III template, not a
// reimplementation. Only its support types and wave helpers are local.
#include <cmath>
#include <cstdio>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <vector>
using u8 = unsigned char;
struct Tensor {
  const u8 *p;
  int type, cols, rows, experts, threads;
};
__device__ inline float halfat(const u8 *p) {
  return __half2float(*reinterpret_cast<const __half *>(p));
}
__device__ inline float warp(float x) {
  for (int n = 16; n; n >>= 1)
    x += __shfl_down(x, n, 32);
  return x;
}
template <int N> __device__ float reduce(float v) {
  static_assert(N == 32);
  return warp(v);
}
#include "packed.hpp"

constexpr int D = 2048, R = 768, E = 128, K = 8, W = 4, Row = D / 256 * 144;
// One wave per output pair; one lookup in the compiled expert directory.
__global__ void paired(const u8 *weights, const unsigned *offset,
                       const int *ids, const float4 *x, float *out) {
  int r = blockIdx.x * W + threadIdx.x / 32, k = blockIdx.y,
      t = threadIdx.x % 32;
  auto p = weights + offset[ids[k]] + 2 * r * Row;
  float s = 0, z = 0;
#pragma unroll 2
  for (int j = t; j < D / 8; j += 32) {
    Eight a = decode8<12>(p, j), b = decode8<12>(p + Row, j);
    float4 l = x[a.i], h = x[a.j];
    s = mac4(mac4(s, a.lo, l), a.hi, h);
    z = mac4(mac4(z, b.lo, l), b.hi, h);
  }
  s = warp(s);
  z = warp(z);
  if (!t)
    out[k * R + r] = z * s / (1 + expf(-s));
}

#define CHECK(call)                                                            \
  do {                                                                         \
    auto status = (call);                                                      \
    if (status != hipSuccess) {                                                \
      fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status));           \
      return -1;                                                               \
    }                                                                          \
  } while (0)
// Benchmark one token per launch; cycle through all experts before reuse.
extern "C" int bench(const u8 *gate, const u8 *up, const u8 *native,
                     const unsigned *plan, const int *routes,
                     const float *input, float *results, float *us,
                     int rounds) {
  constexpr int bytes = E * R * Row;
  hipDeviceProp_t dev{};
  CHECK(hipGetDeviceProperties(&dev, 0));
  if (dev.warpSize != 32)
    return -2;
  // One arena, all slices aligned.
  u8 *mem;
  CHECK(hipMalloc(&mem,
                  4 * bytes + E * 8 + sizeof(float) * (E / K * D + 2 * E * R)));
  auto offsets = (unsigned *)(mem + 4 * bytes);
  auto ids = (int *)(offsets + E);
  auto x = (float *)(ids + E);
  auto out = x + E / K * D;
  CHECK(hipMemcpy(mem, gate, bytes, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(mem + bytes, up, bytes, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(mem + 2 * bytes, native, 2 * bytes, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(offsets, plan, E * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(ids, routes, E * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(x, input, E / K * D * sizeof(float), hipMemcpyHostToDevice));
  Tensor a{mem, 12, D, R, E, 32}, b{mem + bytes, 12, D, R, E, 32};
  hipEvent_t start, end;
  CHECK(hipEventCreate(&start));
  CHECK(hipEventCreate(&end));
  for (int i = -2; i < rounds; i++)
    for (int j = 0; j < 2; j++) {
      int which = (i + j + 2) % 2;
      CHECK(hipEventRecord(start));
      for (int k = 0; k < E; k += K) {
        auto in = x + k / K * D;
        if (which)
          paired<<<dim3(R / W, K), 32 * W>>>(mem + 2 * bytes, offsets, ids + k,
                                             (const float4 *)in,
                                             out + (E + k) * R);
        else
          packed<12, 32, 1, true>
              <<<dim3(R, K), 32>>>(a, in, out + k * R, ids + k, K, false, b, K);
      }
      CHECK(hipGetLastError());
      CHECK(hipEventRecord(end));
      CHECK(hipEventSynchronize(end));
      float ms;
      CHECK(hipEventElapsedTime(&ms, start, end));
      if (i >= 0)
        us[2 * i + which] = ms * 1000 / (E / K);
    }
  CHECK(hipMemcpy(results, out, 2 * E * R * sizeof(float),
                  hipMemcpyDeviceToHost));
  CHECK(hipEventDestroy(start));
  CHECK(hipEventDestroy(end));
  CHECK(hipFree(mem));
  return 0;
}
