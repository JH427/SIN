// Standalone executable: compile the engine's actual packed launch, not a
// second implementation. Do not link this translation unit into libsin.
#include "qwen.hip"
#include "v6wmma.hpp"
#include <cstdlib>
#include <string>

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
Floats reference(const Bytes &w, const Floats &x, int M, int N, int K) {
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

struct Timer {
  hipEvent_t begin, end;
  Timer() {
    HIP(hipEventCreate(&begin));
    HIP(hipEventCreate(&end));
  }
  ~Timer() {
    HIP(hipEventDestroy(begin));
    HIP(hipEventDestroy(end));
  }
  template <class F> double median(F run) {
    run();
    run();
    float t[11];
    for (float &ms : t) {
      HIP(hipEventRecord(begin));
      run();
      HIP(hipEventRecord(end));
      HIP(hipEventSynchronize(end));
      HIP(hipEventElapsedTime(&ms, begin, end));
    }
    HIP(hipGetLastError());
    std::sort(t, t + 11);
    return 1000. * t[5];
  }
};

template <int M> void bench(Tensor w, bool cpu) {
  int N = w.rows, K = w.cols;
  Bytes raw(N * K / 32 * 20);
  Floats x(M * K), y(M * N);
  if (!v6wmma::eligible(w, M) ||
      fread(raw.data(), 1, raw.size(), stdin) != raw.size() ||
      fread(x.data(), 4, x.size(), stdin) != x.size() || getchar() != EOF)
    exit(1);
  auto ref = reference(raw, x, M, N, K);
  double norm = 0;
  for (double r : ref)
    norm += r * r;
  if (!(norm > 0 && std::isfinite(norm)))
    exit(3);
  printf("{\"M\":%d,\"N\":%d,\"K\":%d,\"reference_l2\":%.12g", M, N, K,
         sqrt(norm));
  if (cpu) {
    puts("}");
    return;
  }
  hipDeviceProp_t prop{};
  HIP(hipGetDeviceProperties(&prop, 0));
  if (strncmp(prop.gcnArchName, "gfx1151", 7) || prop.warpSize != 32)
    exit(2);
  Engine e{};
  e.c.used = 1;
  u8 *dw;
  float *dx, *dy;
  void *buf;
  HIP(hipMalloc(&dw, raw.size()));
  HIP(hipMalloc(&dx, x.size() * 4));
  HIP(hipMalloc(&dy, y.size() * 4));
  HIP(hipMalloc(&buf, v6wmma::bytes(w, M, 16)));
  HIP(hipMemcpy(dw, raw.data(), raw.size(), hipMemcpyHostToDevice));
  HIP(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  w.p = dw;
  Timer timer;
  auto pack = [&]() { v6wmma::pack<M>(e.st, dx, buf, K); };
  printf(",\"arch\":\"%s\",\"pack_us\":%.3f,\"variants\":[", prop.gcnArchName,
         timer.median(pack));
  bool first = true;
  auto trial = [&](const std::string &name, auto run, int split) {
    auto inclusive = [&]() {
      if (split)
        pack();
      run();
    };
    HIP(hipMemset(dy, 255, y.size() * 4));
    inclusive();
    HIP(hipGetLastError());
    HIP(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    double err = 0, mx = 0;
    for (int j = 0; j < M * N; j++) {
      double d = double(y[j]) - ref[j];
      err += d * d;
      mx = std::max(mx, fabs(d));
    }
    double rel = sqrt(err / norm);
    if (!(rel < (split ? 1e-3 : 1e-5))) {
      fprintf(stderr, "%s relative L2 %g\n", name.c_str(), rel);
      exit(3);
    }
    double total = timer.median(inclusive),
           mat = split ? timer.median(run) : total;
    printf("%s{\"name\":\"%s\",\"scratch_bytes\":%zu,\"inclusive_us\":%.3f,"
           "\"matrix_us\":%.3f,\"relative_l2\":%.9g,\"max_abs\":%.9g}",
           first ? "" : ",", name.c_str(),
           split ? v6wmma::bytes(w, M, split) : 0, total, mat, rel, mx);
    first = false;
  };
  static_assert(TILE == 8);
  trial(
      "packed32",
      [&]() { project<3, 32>(&e, w, dx, dy, M, nullptr, false, {}); }, 0);
  trial(
      "packed64",
      [&]() { project<3, 64>(&e, w, dx, dy, M, nullptr, false, {}); }, 0);
  auto fused = [&]<int R, int S>() {
    trial(
        "fused" + std::to_string(R) + "_s" + std::to_string(S),
        [&]() { v6wmma::project<M, R, S>(e.st, w, buf, dy); }, S);
  };
  fused.template operator()<1, 1>();
  fused.template operator()<1, 4>();
  if (N == 1024)
    fused.template operator()<1, 16>();
  if constexpr (M == 32) {
    fused.template operator()<2, 1>();
    fused.template operator()<2, 4>();
    if (N == 1024)
      fused.template operator()<2, 16>();
  }
  puts("]}");
  HIP(hipFree(dw));
  HIP(hipFree(dx));
  HIP(hipFree(dy));
  HIP(hipFree(buf));
}
int main(int argc, char **argv) {
  bool cpu = argc == 5 && !strcmp(argv[4], "--cpu-only");
  if (argc != 4 && !cpu)
    return 1;
  int m = atoi(argv[1]);
  Tensor w{nullptr, 3, atoi(argv[3]), atoi(argv[2]), 1, 32};
  if (!v6wmma::eligible(w, m))
    return 1;
  if (m == 16)
    bench<16>(w, cpu);
  else
    bench<32>(w, cpu);
}
