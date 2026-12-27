// Isolated Qwen3-8B blk.0.attn_q prefill microbenchmark; stdin = raw Q4_1.
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <iterator>
#include <random>
#include <string>
#include <vector>
#define HIP(call)                                                              \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != hipSuccess) {                                                     \
      fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e));                \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define RTC(call)                                                              \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != HIPRTC_SUCCESS) {                                                 \
      fprintf(stderr, "%s: %s\n", #call, hiprtcGetErrorString(e));             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
constexpr int M = 128, N = 4096, K = 4096;
using Clock = std::chrono::steady_clock;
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

int main() {
  Bytes w(N * K / 32 * 20);
  if (fread(w.data(), 1, w.size(), stdin) != w.size())
    return 1;
  Floats x(M * K), y(M * N);
  std::mt19937 gen(34);
  for (float &v : x)
    v = (double(gen()) / 4294967296. - 0.5) * 3.464101615;
  auto ref = reference(w, x);
  hipDeviceProp_t prop{};
  HIP(hipGetDeviceProperties(&prop, 0));
  if (strncmp(prop.gcnArchName, "gfx1151", 7) || prop.warpSize != 32)
    return 2;
  std::ifstream f("src/wmma_rtc.hip");
  std::string src((std::istreambuf_iterator<char>(f)), {});
  if (src.empty())
    return 1;
  auto start = Clock::now();
  hiprtcProgram prog;
  RTC(hiprtcCreateProgram(&prog, src.c_str(), "wmma_rtc.hip", 0, nullptr,
                          nullptr));
  const char *opts[] = {"--offload-arch=gfx1151", "-O3", "-DM=128", "-DK=4096",
                        "-DN=4096"};
  auto status = hiprtcCompileProgram(prog, 5, opts);
  size_t n;
  RTC(hiprtcGetProgramLogSize(prog, &n));
  if (n) {
    std::vector<char> log(n + 1);
    RTC(hiprtcGetProgramLog(prog, log.data()));
    fputs(log.data(), stderr);
  }
  RTC(status);
  RTC(hiprtcGetCodeSize(prog, &n));
  std::vector<char> code(n);
  RTC(hiprtcGetCode(prog, code.data()));
  RTC(hiprtcDestroyProgram(&prog));
  double compile_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  hipModule_t mod;
  HIP(hipModuleLoadData(&mod, code.data()));
  auto get = [&](const char *name) {
    hipFunction_t fn;
    HIP(hipModuleGetFunction(&fn, mod, name));
    return fn;
  };
  auto weights = get("weights"), activations = get("activations");
  void *dw, *dx, *da, *db, *dy;
  HIP(hipMalloc(&dw, w.size()));
  HIP(hipMalloc(&dx, M * K * 4));
  HIP(hipMalloc(&da, M * K * 2));
  HIP(hipMalloc(&db, N * K * 2));
  HIP(hipMalloc(&dy, M * N * 4));
  HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP(hipMemcpy(dx, x.data(), M * K * 4, hipMemcpyHostToDevice));
  void *wa[] = {&dw, &db}, *xa[] = {&dx, &da}, *ya[] = {&da, &db, &dy};
  auto launch = [](hipFunction_t fn, int gx, int gy, void **args) {
    HIP(hipModuleLaunchKernel(fn, gx, gy, 1, 128, 1, 1, 0, nullptr, args,
                              nullptr));
  };
  auto pack = [&]() {
    launch(weights, N * K / 256, 1, wa);
    launch(activations, M * K / 128, 1, xa);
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
  printf("{\"arch\":\"%s\",\"M\":128,\"N\":4096,\"K\":4096,\"hiprtc_ms\":%.3f,"
         "\"both_conversions_us\":%.3f,\"variants\":[",
         prop.gcnArchName, compile_ms, pack_us);
  double best = 1e30;
  std::string winner;
  for (auto name : {"mm11", "mm21", "mm22", "mm41", "mm42"}) {
    auto fn = get(name);
    auto run = [&]() {
      launch(fn, N / (64 * (name[3] - '0')), M / (16 * (name[2] - '0')), ya);
    };
    HIP(hipMemset(dy, 255, M * N * 4));
    pack();
    run();
    HIP(hipMemcpy(y.data(), dy, M * N * 4, hipMemcpyDeviceToHost));
    double err = 0, norm = 0, mx = 0;
    for (int i = 0; i < M * N; i++) {
      double d = double(y[i]) - ref[i];
      err += d * d;
      norm += double(ref[i]) * ref[i];
      mx = std::max(mx, fabs(d));
    }
    double rel = sqrt(err / norm);
    if (!(rel < 0.001)) {
      fprintf(stderr, "%s relative L2 %g\n", name, rel);
      return 3;
    }
    double mat = time(run), total = time([&]() {
                              pack();
                              run();
                            });
    printf("%s{\"name\":\"%s\",\"wmma_us\":%.3f,\"including_conversions_us\":%."
           "3f,\"relative_l2\":%.9g,\"max_abs\":%.9g}",
           winner.empty() ? "" : ",", name, mat, total, rel, mx);
    if (total < best) {
      winner = name;
      best = total;
    }
  }
  printf("],\"selected\":\"%s\",\"inclusive_tflops\":%.4f}\n", winner.c_str(),
         2. * M * N * K / best / 1e6);
  HIP(hipEventDestroy(begin));
  HIP(hipEventDestroy(end));
  for (void *p : {dw, dx, da, db, dy})
    HIP(hipFree(p));
  HIP(hipModuleUnload(mod));
}
