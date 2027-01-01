// Compile with the SOLO flags. Compare exactly the same 40 synthetic
// singleton Q6_K down jobs in the two real dispatch geometries.
#include "../../../hybrid/four.hip"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace hybrid_gpu;
#define OK(expr)                                                               \
  do {                                                                         \
    if ((expr) != hipSuccess)                                                  \
      std::abort();                                                            \
  } while (0)

constexpr int Jobs = 40, Outputs = 2048, Columns = 512, Bytes = 420;
__global__ void initialize(u8 *weights, int *ids, float *input) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < Jobs)
    ids[i] = i;
  if (i < Jobs * Columns)
    input[i] = ((i * 127 % 509) - 254) / 512.f;
  unsigned x = i * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  weights[i] = i % 210 == 209 ? 0x20 : x >> 24;
}
int main() {
  u8 *weights;
  int *ids;
  float *input, *wide, *solo;
  Plan *a, *b;
  constexpr size_t size = Jobs * Outputs * Bytes, out = Jobs * Outputs * 4;
  OK(hipMalloc(&weights, size));
  OK(hipMalloc(&ids, Jobs * sizeof(int)));
  OK(hipMalloc(&input, Jobs * Columns * 4));
  OK(hipMalloc(&wide, out));
  OK(hipMalloc(&solo, out));
  OK(hipMalloc(&a, sizeof(Plan)));
  OK(hipMalloc(&b, sizeof(Plan)));
  initialize<<<size / 256, 256>>>(weights, ids, input);
  grouped::schedule<<<1, 256>>>(ids, Jobs, a, 256);
  solo_plan<<<1, 64>>>(ids, Jobs, b);
  W w{weights, 14, Columns, Outputs, Bytes}, up{};
  hipEvent_t begin, end;
  OK(hipEventCreate(&begin));
  OK(hipEventCreate(&end));
  int samples = std::getenv("SIN_COUNTERS") ? 2 : 31;
  for (int turn = 0; turn < samples; ++turn) {
    for (int j = 0; j < 2; ++j) {
      bool test = (turn + j) % 2;
      OK(hipEventRecord(begin));
      if (test)
        solo_run<14, false, 5>
            <<<dim3(Outputs / 8, Jobs), 128>>>(b, w, up, (float4 *)input, solo);
      else
        run<14, false, 5>
            <<<dim3(Outputs / 4, Jobs), 128>>>(a, w, up, (float4 *)input, wide);
      OK(hipEventRecord(end));
      OK(hipEventSynchronize(end));
      float ms;
      OK(hipEventElapsedTime(&ms, begin, end));
      std::printf("{\"turn\":%d,\"arm\":\"%s\",\"us\":%.3f}\n", turn,
                  test ? "solo" : "wide", ms * 1000);
    }
  }
  std::vector<unsigned> first(out / 4), second(out / 4);
  OK(hipMemcpy(first.data(), wide, out, hipMemcpyDeviceToHost));
  OK(hipMemcpy(second.data(), solo, out, hipMemcpyDeviceToHost));
  if (first != second || first.front() == first.back())
    return 1;
  std::puts("{\"equal\":81920}");
  OK(hipEventDestroy(begin));
  OK(hipEventDestroy(end));
  OK(hipFree(a));
  OK(hipFree(b));
  OK(hipFree(input));
  OK(hipFree(ids));
  OK(hipFree(wide));
  OK(hipFree(solo));
  OK(hipFree(weights));
}
