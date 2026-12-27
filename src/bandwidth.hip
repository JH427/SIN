// hipcc -O3 -march=native --offload-arch=gfx1151 -pthread src/bandwidth.hip
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <immintrin.h>
#include <thread>
#include <vector>
#define HIP(x)                                                                 \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != hipSuccess) {                                                     \
      fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e));                   \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
constexpr size_t bytes = 1ull << 30;
constexpr int nt = 16, grid = 2048 * 256;
__global__ void scan(const uint4 *p, unsigned *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned a = 0, b = 0, c = 0, d = 0;
#pragma unroll 8
  for (int j = i; j < bytes / 16; j += grid) {
    auto v = p[j];
    a += v.x;
    b += v.y;
    c += v.z;
    d += v.w;
  }
  out[i] = a + b + c + d;
}
__attribute__((noinline)) unsigned cpu(const unsigned *p) {
  __m512i a = _mm512_setzero_si512();
  for (size_t j = 0; j < bytes / nt / 4; j += 16)
    a = _mm512_add_epi32(a, _mm512_load_si512(p + j));
  return _mm512_reduce_add_epi32(a);
}
using Clock = std::chrono::steady_clock;
int main(int argc, char **) {
  uint4 *g;
  unsigned *out;
  HIP(hipMalloc(&g, bytes));
  HIP(hipMalloc(&out, grid * 4));
  HIP(hipMemset(g, 1, bytes));
  auto run = [&] {
    scan<<<grid / 256, 256>>>(g, out);
    HIP(hipDeviceSynchronize());
  };
  run();
  unsigned check;
  HIP(hipMemcpy(&check, out, 4, hipMemcpyDeviceToHost));
  if (check != (unsigned)(0x01010101u * (bytes / grid / 4)))
    return 2;
  if (argc > 1)
    return 0; // profiler probe
  auto p = (unsigned *)aligned_alloc(64, bytes);
  if (!p)
    return 3;
  memset(p, 1, bytes);
  puts("trial,mode,seconds,cpu_GBs,gpu_GBs,total_GBs");
  for (int t = 0; t < 3; t++)
    for (int k = 0; k < 3; k++) {
      int mode = 1 + (t + k) % 3;
      std::atomic<int> ready{0};
      std::atomic<bool> go{false};
      Clock::time_point start;
      std::vector<std::thread> workers;
      long counts[nt] = {};
      long scans = 0;
      auto active = [&] {
        return Clock::now() - start < std::chrono::milliseconds(700);
      };
      if (mode & 1)
        for (int i = 0; i < nt; i++)
          workers.emplace_back([&, i] {
            auto q = p + i * (bytes / nt / 4);
            if (cpu(q) != (unsigned)(0x01010101u * (bytes / nt / 4)))
              abort();
            ++ready;
            while (!go)
              std::this_thread::yield();
            while (active()) {
              auto s = cpu(q);
              asm volatile("" ::"r"(s) : "memory");
              counts[i]++;
            }
          });
      while (ready < ((mode & 1) ? nt : 0))
        std::this_thread::yield();
      start = Clock::now();
      go = true;
      if (mode & 2)
        while (active()) {
          run();
          scans++;
        }
      for (auto &w : workers)
        w.join();
      double sec = std::chrono::duration<double>(Clock::now() - start).count();
      double c = 0, h = scans * bytes / sec / 1e9;
      for (auto n : counts)
        c += n * (bytes / nt) / sec / 1e9;
      printf("%d,%s,%.6f,%.3f,%.3f,%.3f\n", t,
             mode == 3   ? "both"
             : mode == 2 ? "gpu"
                         : "cpu",
             sec, c, h, c + h);
      fflush(stdout);
    }
  free(p);
  HIP(hipFree(g));
  HIP(hipFree(out));
}
