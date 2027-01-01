// Single streaming load per lane. One small checksum per wave to
// prevent dead-code elimination. Cold source arrays exceed the caches.
#include <hip/hip_runtime.h>
#include <initializer_list>

__global__ void solo_stream(const uint4 *src, unsigned *dst) {
  auto a = src[blockIdx.x * 256 + threadIdx.x];
  unsigned v = a.x ^ a.y ^ a.z ^ a.w;
  for (int i = 16; i; i >>= 1)
    v ^= __shfl_xor(v, i, 32);
  if (!(threadIdx.x % 32))
    dst[blockIdx.x * 8 + threadIdx.x / 32] = v;
}
int main() {
  uint4 *src;
  unsigned *dst;
  constexpr size_t bytes = 512ull << 20;
  if (hipMalloc(&src, bytes) || hipMalloc(&dst, bytes / 128) ||
      hipMemset(src, 0x37, bytes))
    return 1;
  for (int mib : {64, 128, 256, 512}) {
    solo_stream<<<mib * 256, 256>>>(src, dst);
    if (hipDeviceSynchronize())
      return 2;
  }
  return hipFree(dst) || hipFree(src);
}
