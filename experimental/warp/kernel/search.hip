// Closed gfx1151 Q8_0 prefill search. No arguments or runtime code generation.
#include "../../../hybrid/project.hip"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <vector>

namespace lab {
struct W {
  const u8 *p;
  int kind, cols, rows, stride;
};
__device__ inline float halfat(const u8 *p) { return h(p); }
#include "../../../src/dequant.hpp"
__device__ float sig(float a) { return 1.f / (1.f + expf(-a)); }
__device__ float sum32(float a) {
  for (int i = 16; i; i /= 2)
    a += __shfl_down(a, i, 32);
  return a;
}
__device__ float4 signed4(unsigned v, float d) {
  return make_float4(int8_t(v) * d, int8_t(v >> 8) * d, int8_t(v >> 16) * d,
                     int8_t(v >> 24) * d);
}
template <int T> __device__ inline Eight strip(const u8 *row, int i, int) {
  static_assert(T == 8);
  auto p = row + i / 4 * 34;
  int offset = i % 4 * 8;
  float d = h(p);
  return {signed4(load32(p + 2 + offset), d),
          signed4(load32(p + 6 + offset), d), 2 * i, 2 * i + 1};
}
#include "../cascade/reduce.hpp"
namespace original {
#include "../../../hybrid/twin27.hpp"
}
namespace wide {
#define SIN_SCATTER_WIDE
#include "../../../hybrid/twin27.hpp"
#undef SIN_SCATTER_WIDE
} // namespace wide
// twin27.hpp specialized to T=8, !Glu. Scatter up to 32 outputs per wave.
template <int R, int N>
__global__ void panel(W w, W, const float4 *x, float *y) {
  static_assert(R * N <= 32);
  x += blockIdx.y * N * w.cols / 4;
  y += blockIdx.y * N * w.rows;
  int lane = threadIdx.x % 32,
      row = R * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
  if (row >= w.rows)
    return;
  float acc[R * N] = {};
  for (int j = lane; j < w.cols / 8; j += 32) {
    Eight strips[R];
#pragma unroll
    for (int r = 0; r < R; r++)
      strips[r] = strip<8>(w.p + size_t(row + r) * w.stride, j, w.cols);
#pragma unroll
    for (int b = 0; b < N; b++) {
      auto l = x[b * w.cols / 4 + strips[0].i],
           hh = x[b * w.cols / 4 + strips[0].j];
#pragma unroll
      for (int r = 0; r < R; r++)
        acc[r * N + b] =
            mac4(mac4(acc[r * N + b], strips[r].lo, l), strips[r].hi, hh);
    }
  }
  float s = scatter32(acc, lane);
  unsigned k = owner32(lane);
  if (k < R * N)
    y[(k % N) * w.rows + row + k / N] = s;
}
void check(hipError_t s) {
  if (s != hipSuccess) {
    fprintf(stderr, "HIP: %s\n", hipGetErrorString(s));
    exit(1);
  }
}
void require(bool b, const char *what) {
  if (!b) {
    fprintf(stderr, "%s\n", what);
    exit(1);
  }
}
using Kernel = void (*)(W, W, const float4 *, float *);
struct Arm {
  Kernel fn;
  int r, n, block;
};
#define GRID(F, R, N)                                                          \
  {F, R, N, 32}, {F, R, N, 64}, {F, R, N, 128}, {F, R, N, 256}
#define PANEL(R, N) GRID((panel<R, N>), R, N)
const Arm arms[] = {{original::shared_outputs<8, 8, false, 4>, 4, 8, 128},
                    {wide::shared_outputs<8, 8, false, 4>, 4, 8, 128},
                    {wide::shared_outputs<8, 8, false, 4>, 4, 8, 32},
                    {wide::shared_outputs<8, 8, false, 4>, 4, 8, 64},
                    {wide::shared_outputs<8, 8, false, 4>, 4, 8, 256},
                    PANEL(1, 16),
                    PANEL(2, 8),
                    PANEL(2, 16),
                    PANEL(4, 4),
                    PANEL(8, 4)};
constexpr int count = sizeof(arms) / sizeof(arms[0]), copies = 4;
struct Shape {
  int rows, cols, tokens;
};
constexpr Shape dev[] = {{8192, 2048, 128}, {2048, 4096, 128}, {512, 2048, 64}};
constexpr Shape test[] = {{4096, 2048, 128}, {2048, 512, 128},
                          {256, 8192, 64},   {8192, 256, 128},
                          {8192, 2048, 96},  {2048, 4096, 64}};
unsigned random(unsigned &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}
// Independent scalar oracle: decode by element and reconstruct the 32 lane
// tree.
float oracle(const u8 *p, const float *x, int cols) {
  float a[32] = {};
  for (int j = 0; j < cols; j++) {
    const u8 *q = p + 34 * (j / 32);
    unsigned bits = q[0] + 256 * q[1];
    float d = std::ldexp(float(1024 + (bits & 1023)), int(bits >> 10) - 25);
    int lane = (j / 8) % 32;
    a[lane] = std::fma(d * int8_t(q[2 + j % 32]), x[j], a[lane]);
  }
  for (int k = 16; k; k /= 2)
    for (int i = 0; i < k; i++)
      a[i] += a[i + k];
  return a[0];
}
struct Events {
  hipEvent_t start, end;
  Events() {
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
  }
  ~Events() {
    check(hipEventDestroy(start));
    check(hipEventDestroy(end));
  }
};
std::vector<double> measure(int id, Shape shape, std::vector<int> active,
                            int rounds) {
  auto [rows, cols, tokens] = shape;
  int stride = cols / 32 * 34;
  size_t ws = size_t(rows) * stride, xs = tokens * cols, ys = tokens * rows;
  std::vector<u8> weights(ws * copies);
  std::vector<float> x(xs * copies), ref(ys * copies), out(ys * copies);
  unsigned seed = 427 + id;
  for (size_t j = 0; j < weights.size(); j += 34) {
    unsigned bits = 0x1400 + (random(seed) & 4095);
    weights[j] = bits;
    weights[j + 1] = bits >> 8;
    for (int i = 2; i < 34; i++)
      weights[j + i] = random(seed) >> 24;
  }
  for (float &v : x)
    v = (int(random(seed) >> 8) - 8388608) * 0x1p-23f;
  u8 *dw;
  float *dx, *dy;
  check(hipMalloc(&dw, weights.size()));
  check(hipMalloc(&dx, x.size() * 4));
  check(hipMalloc(&dy, out.size() * 4));
  check(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
  check(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  auto launch = [&](int a) {
    auto [fn, r, n, b] = arms[a];
    int step = r * (b / 32);
    require(rows % r == 0 && tokens % n == 0, "bad shape");
    for (int c = 0; c < copies; c++) {
      W w{dw + c * ws, 8, cols, rows, stride}, up{};
      const auto *input = reinterpret_cast<const float4 *>(dx + c * xs);
      auto *output = dy + c * ys;
      void *args[] = {&w, &up, &input, &output};
      check(hipLaunchKernel(reinterpret_cast<const void *>(fn),
                            dim3((rows + step - 1) / step, tokens / n), dim3(b),
                            args, 0, nullptr));
    }
    check(hipGetLastError());
  };
  for (int a : active) {
    check(hipMemset(dy, 255, out.size() * 4));
    launch(a);
    check(hipMemcpy(out.data(), dy, out.size() * 4, hipMemcpyDeviceToHost));
    if (!a) {
      ref = out;
      for (float v : ref)
        require(std::isfinite(v), "invalid reference");
      for (int c = 0; c < copies; c++)
        for (int i = 0; i < 32; i++) {
          int r = random(seed) % rows, t = random(seed) % tokens;
          float expected = oracle(weights.data() + c * ws + r * stride,
                                  x.data() + c * xs + t * cols, cols);
          require(!memcmp(&expected, &ref[c * ys + t * rows + r], 4),
                  "CPU mismatch");
        }
    } else
      require(!memcmp(ref.data(), out.data(), out.size() * 4),
              "candidate mismatch");
  }
  printf("{\"shape\":%d,\"rows\":%d,\"cols\":%d,\"tokens\":%d,\"arms\":[", id,
         rows, cols, tokens);
  for (int a : active)
    printf("%s%d", a == 0 ? "" : ",", a);
  printf("],\"exact_per_arm\":%zu,\"cpu_samples\":128,\"us\":[", ref.size());
  Events events;
  std::vector<std::vector<double>> ratios(count);
  for (int t = -1; t < rounds; t++) {
    auto order = active;
    std::rotate(order.begin(),
                order.begin() + ((id + (t < 0 ? 0 : t / 2)) % order.size()),
                order.end());
    if (t % 2 == 0)
      std::reverse(order.begin(), order.end());
    std::vector<double> us(count);
    for (int a : order) {
      check(hipEventRecord(events.start));
      launch(a);
      check(hipEventRecord(events.end));
      check(hipEventSynchronize(events.end));
      float ms;
      check(hipEventElapsedTime(&ms, events.start, events.end));
      require(ms > 0 && std::isfinite(ms), "bad time");
      us[a] = ms * 1000. / copies;
    }
    if (t < 0)
      continue;
    printf("%s[", t ? "," : "");
    for (int a : active) {
      printf("%s%.12g", a ? "," : "", us[a]);
      ratios[a].push_back(us[a] / us[1]);
    }
    printf("]");
  }
  puts("]}");
  fflush(stdout);
  check(hipFree(dw));
  check(hipFree(dx));
  check(hipFree(dy));
  std::vector<double> result(count);
  for (int a : active) {
    auto &v = ratios[a];
    std::sort(v.begin(), v.end());
    result[a] = v[rounds / 2];
  }
  return result;
}
} // namespace lab
int main() {
  using namespace lab;
  require(hybrid_device(), "requires gfx1151 wave32");
  std::vector<int> active;
  for (int a = 0; a < count; a++) {
    active.push_back(a);
    printf("{\"arm\":%d,\"r\":%d,\"n\":%d,\"block\":%d}\n", a, arms[a].r,
           arms[a].n, arms[a].block);
  }
  double score[count] = {};
  int i = 0;
  for (auto s : dev) {
    auto ratio = measure(i++, s, active, 7);
    for (int a = 1; a < count; a++)
      score[a] += std::log(ratio[a]);
  }
  int winner = std::min_element(score + 1, score + count) - score;
  printf("{\"winner\":%d}\n", winner);
  active = {0, 1};
  if (winner != 1)
    active.push_back(winner);
  for (auto s : test)
    measure(i++, s, active, 9);
}
