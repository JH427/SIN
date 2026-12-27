// Standalone gfx1151 prefill probe. stdin: GGUF Q4_1 projection bytes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <random>
#include <vector>

constexpr int M = 128, N = 4096, K = 4096;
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

__global__ void activations(const float *x, H *a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  a[((i % K) / 16 * M + i / K) * 16 + i % 16] = x[i];
}

// Each lane loads one block per iteration, amortized over R token tiles.
// WMMA requires the same input fragments in both halves of the wave.
template <int R>
__global__ void fused(const Frag *__restrict__ x, const Block *__restrict__ w,
                      float *__restrict__ y) {
  int lane = threadIdx.x % 32, l = lane % 16;
  int row = blockIdx.y * R * 16;
  int col = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + l;
  Acc acc[R] = {};
#pragma unroll 1
  for (int k = 0; k < K / 32; ++k) {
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

#define HIP(call)                                                              \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != hipSuccess) {                                                     \
      fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e));                \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
using Bytes = std::vector<unsigned char>;
using Floats = std::vector<float>;

// Independent host unpack, no rounding of either operand to half. Reduce in
// double.
Floats reference(const Bytes &w, const Floats &x) {
  Floats ref(M * N), row(K);
  for (int j = 0; j < N; j++) {
    for (int k = 0; k < K; k++) {
      auto p = w.data() + 20 * ((j * K + k) / 32);
      _Float16 dm[2];
      memcpy(dm, p, 4);
      row[k] = float(dm[1]) +
               float(dm[0]) * ((p[4 + k % 16] >> (k % 32 >= 16 ? 4 : 0)) & 15);
    }
    for (int i = 0; i < M; i++) {
      double s = 0;
#pragma clang loop vectorize(enable)
      for (int k = 0; k < K; k++)
        s += double(x[i * K + k]) * row[k];
      ref[i * N + j] = s;
    }
  }
  return ref;
}

int main(int argc, char **argv) {
  Bytes w(N * K / 32 * 20);
  if (fread(w.data(), 1, w.size(), stdin) != w.size())
    return 1;
  Floats x(M * K), y(M * N);
  std::mt19937 gen(34);
  for (float &v : x)
    v = (double(gen()) / 4294967296. - 0.5) * 3.464101615;
  auto ref = reference(w, x);
  double norm = 0;
  for (double r : ref)
    norm += r * r;
  if (!(norm > 0 && std::isfinite(norm)))
    return 3;
  if (argc == 2 && !strcmp(argv[1], "--cpu-only")) {
    printf("{\"reference_l2\":%.12g,\"elements\":%d}\n", sqrt(norm), M * N);
    return 0;
  }
  if (argc != 1)
    return 1;
  hipDeviceProp_t prop{};
  HIP(hipGetDeviceProperties(&prop, 0));
  if (strncmp(prop.gcnArchName, "gfx1151", 7) || prop.warpSize != 32)
    return 2;
  Block *dw;
  float *dx, *dy;
  Frag *da;
  HIP(hipMalloc(&dw, w.size()));
  HIP(hipMalloc(&dx, x.size() * sizeof(float)));
  HIP(hipMalloc(&dy, y.size() * sizeof(float)));
  HIP(hipMalloc(&da, x.size() * sizeof(H)));
  HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  auto pack = [&]() {
    activations<<<M * K / 128, 128>>>(dx, reinterpret_cast<H *>(da));
  };
  hipEvent_t begin, end;
  HIP(hipEventCreate(&begin));
  HIP(hipEventCreate(&end));
  auto time = [&](auto fun) {
    fun();
    float t[9];
    for (auto &ms : t) {
      HIP(hipEventRecord(begin));
      fun();
      HIP(hipEventRecord(end));
      HIP(hipEventSynchronize(end));
      HIP(hipEventElapsedTime(&ms, begin, end));
    }
    std::sort(t, t + 9);
    return t[4] * 1000.;
  };
  double pack_us = time(pack);
  printf(
      "{\"arch\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"weight_bytes\":%zu,"
      "\"activation_conversion_us\":%.3f,\"reference_l2\":%.12g,\"variants\":[",
      prop.gcnArchName, M, N, K, w.size(), pack_us, sqrt(norm));
  int winner = 0;
  double best = 1e30;
  auto trial = [&]<int R>() {
    auto run = [&]() {
      fused<R><<<dim3(N / 64, M / (16 * R)), 128>>>(da, dw, dy);
    };
    HIP(hipMemset(dy, 255, y.size() * sizeof(float)));
    pack();
    run();
    HIP(hipGetLastError());
    HIP(hipMemcpy(y.data(), dy, y.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
    double err = 0, mx = 0;
    for (int i = 0; i < M * N; ++i) {
      double d = double(y[i]) - ref[i];
      err += d * d;
      mx = std::max(mx, fabs(d));
    }
    double rel = sqrt(err / norm);
    if (!(rel < 0.001)) {
      fprintf(stderr, "fused%d relative L2 %g\n", R, rel);
      exit(3);
    }
    double mat = time(run), total = time([&]() {
                              pack();
                              run();
                            });
    printf("%s{\"name\":\"fused%d\",\"wmma_us\":%.3f,\"including_conversions_"
           "us\":%.3f,"
           "\"relative_l2\":%.9g,\"max_abs\":%.9g}",
           winner ? "," : "", R, mat, total, rel, mx);
    if (total < best) {
      winner = R;
      best = total;
    }
  };
  trial.operator()<2>();
  trial.operator()<4>();
  trial.operator()<8>();
  printf("],\"selected\":\"fused%d\",\"inclusive_tflops\":%.4f}\n", winner,
         2. * M * N * K / best / 1e6);
  HIP(hipEventDestroy(begin));
  HIP(hipEventDestroy(end));
  HIP(hipFree(dw));
  HIP(hipFree(dx));
  HIP(hipFree(da));
  HIP(hipFree(dy));
}
