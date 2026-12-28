// Experimental resident GGUF projections; synchronous ABI for layer validation.
#include <cstdint>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
using u8 = unsigned char;
namespace {
__device__ float h(const u8 *p) { return __half2float(*(const __half *)p); }
template <int T> __device__ float value(const u8 *p, int i) {
  if constexpr (T == 0)
    return ((const float *)p)[i];
  if constexpr (T == 30)
    return __uint_as_float(unsigned(((const uint16_t *)p)[i]) << 16);
  if constexpr (T == 8) {
    p += i / 32 * 34;
    return h(p) * int(int8_t(p[2 + i % 32]));
  }
  if constexpr (T == 14) {
    p += i / 256 * 210;
    int j = i % 256, part = (j / 32) % 4;
    int lo = (p[64 * (j / 128) + j % 64] >> (4 * (part / 2))) & 15;
    int hi = (p[128 + 32 * (j / 128) + j % 32] >> (2 * part)) & 3;
    return h(p + 208) * int(int8_t(p[192 + j / 16])) * (lo + 16 * hi - 32);
  }
  p += i / 256 * (T == 12 ? 144 : 176);
  int g = i / 32 % 8, j = i % 32;
  auto s = p + 4;
  int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) + 16 * (s[g - 4] >> 6);
  int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) + 16 * (s[g] >> 6);
  int q = (p[(T == 12 ? 16 : 48) + 32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
  if constexpr (T == 13)
    q += 16 * ((p[16 + j] >> g) & 1);
  return h(p) * sc * q - h(p + 2) * mn;
}
template <int T>
__global__ void mat(const u8 *w, int stride, int cols, const float *x,
                    float *y) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
  auto p = w + size_t(row) * stride;
  float acc = 0;
  for (int j = lane; j < cols; j += 32)
    acc = fmaf(value<T>(p, j), x[j], acc);
  for (int i = 16; i; i >>= 1)
    acc += __shfl_down(acc, i, 32);
  if (!lane)
    y[row] = acc;
}
} // namespace
extern "C" int hybrid_device() {
  int dev;
  hipDeviceProp_t prop{};
  return hipGetDevice(&dev) == hipSuccess &&
         hipGetDeviceProperties(&prop, dev) == hipSuccess &&
         prop.warpSize == 32 && !strncmp(prop.gcnArchName, "gfx1151", 7);
}
extern "C" int hybrid_project(const u8 *w, int kind, int stride, int cols,
                              int rows, const float *in, float *out,
                              float *work) {
  if (!w || !in || !out || !work || cols <= 0 || cols > 8192 || rows <= 0 ||
      rows > 262144 || rows % 4)
    return -1;
  float *y = work + 8192;
  if (hipMemcpy(work, in, cols * 4, hipMemcpyHostToDevice) != hipSuccess)
    return -2;
#define K(T)                                                                   \
  case T:                                                                      \
    mat<T><<<rows / 4, 128>>>(w, stride, cols, work, y);                       \
    break;
  switch (kind) { K(0) K(8) K(12) K(13) K(14) K(30) default : return -3; }
#undef K
  return hipGetLastError() == hipSuccess &&
                 hipMemcpy(out, y, rows * 4, hipMemcpyDeviceToHost) ==
                     hipSuccess
             ? 0
             : -4;
}
