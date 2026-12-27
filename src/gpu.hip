#include "internal.h"
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
__global__ void mv(const unsigned char *q, const float *x, float *out,
                   uint32_t cols) {
  int r = blockIdx.x, l = threadIdx.x;
  float s = 0;
  for (uint32_t j = 0; j < cols / 256; j++) {
    auto p = q + ((size_t)(cols / 256) * r + j) * 144, u = p + 4;
    float a = __half2float(*reinterpret_cast<const __half *>(p)),
          b = __half2float(*reinterpret_cast<const __half *>(p + 2));
    for (int g = 0; g < 8; g++) {
      int sc = g < 4 ? u[g] & 63 : (u[g + 4] & 15) | ((u[g - 4] >> 6) << 4);
      int mn = g < 4 ? u[g + 4] & 63 : (u[g + 4] >> 4) | ((u[g] >> 6) << 4);
      int w = (p[16 + 32 * (g / 2) + l] >> (4 * (g % 2))) & 15;
      s += (a * sc * w - b * mn) * x[j * 256 + g * 32 + l];
    }
  }
  for (int i = 16; i; i /= 2)
    s += __shfl_down(s, i, 32);
  if (!l)
    out[r] = s;
}
// Original synchronous copy path retained as the baseline.
extern "C" int32_t wf_hip(WF_ARGS) {
  int device;
  hipDeviceProp_t props{};
  uint8_t *d = nullptr;
  float *a = nullptr, *b = nullptr;
  const size_t bytes = (size_t)rows * (cols / 256) * 144;
  hipError_t err = hipSuccess;
#define CHECK(call)                                                            \
  do {                                                                         \
    err = (call);                                                              \
    if (err != hipSuccess)                                                     \
      goto cleanup;                                                            \
  } while (0)
  CHECK(hipGetDevice(&device));
  CHECK(hipGetDeviceProperties(&props, device));
  if (strncmp(props.gcnArchName, "gfx1151", 7) != 0 || props.warpSize != 32)
    return WF_DEVICE;
  CHECK(hipMalloc(&d, bytes));
  CHECK(hipMalloc(&a, (size_t)cols * 4));
  CHECK(hipMalloc(&b, (size_t)rows * 4));
  CHECK(hipMemcpy(d, q, bytes, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(a, x, (size_t)cols * 4, hipMemcpyHostToDevice));
  mv<<<rows, 32>>>(d, a, b, cols);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy(y, b, (size_t)rows * 4, hipMemcpyDeviceToHost));
cleanup:
  for (void *ptr : {(void *)d, (void *)a, (void *)b})
    if (ptr) {
      auto e = hipFree(ptr);
      if (err == hipSuccess)
        err = e;
    }
  return err == hipSuccess ? WF_OK : WF_HIP_ERROR + (int)err;
}

#include <new>
struct wf_session {
  void *host, *device;
  uint32_t rows, cols;
  size_t bytes;
  hipStream_t stream;
};
int32_t wf_mapped_close_v1(wf_session *s) {
  if (!s)
    return WF_INVALID;
  auto a = s->stream ? hipStreamDestroy(s->stream) : hipSuccess;
  auto b = s->host ? hipHostFree(s->host) : hipSuccess;
  delete s;
  return a != hipSuccess   ? WF_HIP_ERROR + (int)a
         : b != hipSuccess ? WF_HIP_ERROR + (int)b
                           : WF_OK;
}
int32_t wf_mapped_open_v1(uint32_t rows, uint32_t cols, wf_session **session,
                          uint8_t **weights, float **input, float **output) {
  if (!session || !weights || !input || !output)
    return WF_INVALID;
  *session = nullptr;
  *weights = nullptr;
  *input = nullptr;
  *output = nullptr;
  size_t bytes = (size_t)rows * (cols / 256) * 144;
  if (!rows || !cols || cols % 256 || rows > INT32_MAX ||
      bytes > PTRDIFF_MAX - 4ull * cols - 4ull * rows)
    return WF_SIZE;
  int dev;
  hipDeviceProp_t p{};
  auto e = hipGetDevice(&dev);
  if (e == hipSuccess)
    e = hipGetDeviceProperties(&p, dev);
  if (e != hipSuccess)
    return WF_HIP_ERROR + (int)e;
  if (strncmp(p.gcnArchName, "gfx1151", 7) || p.warpSize != 32 ||
      !p.canMapHostMemory)
    return WF_DEVICE;
  wf_session *s = new (std::nothrow) wf_session{};
  if (!s)
    return WF_DEVICE;
  s->rows = rows;
  s->cols = cols;
  s->bytes = bytes;
  e = hipHostMalloc(&s->host, bytes + 4ull * cols + 4ull * rows,
                    hipHostMallocMapped | hipHostMallocCoherent);
  if (e == hipSuccess)
    e = hipHostGetDevicePointer(&s->device, s->host, 0);
  if (e == hipSuccess)
    e = hipStreamCreateWithFlags(&s->stream, hipStreamNonBlocking);
  if (e != hipSuccess) {
    wf_mapped_close_v1(s);
    return WF_HIP_ERROR + (int)e;
  }
  *weights = (uint8_t *)s->host;
  *input = (float *)(*weights + bytes);
  *output = *input + cols;
  *session = s;
  return WF_OK;
}
int32_t wf_mapped_run_v1(wf_session *s) {
  if (!s)
    return WF_INVALID;
  auto q = (uint8_t *)s->device;
  auto x = (float *)(q + s->bytes);
  mv<<<s->rows, 32, 0, s->stream>>>(q, x, x + s->cols, s->cols);
  auto launch = hipGetLastError();
  auto sync = hipStreamSynchronize(s->stream);
  return launch != hipSuccess ? WF_HIP_ERROR + (int)launch
         : sync != hipSuccess ? WF_HIP_ERROR + (int)sync
                              : WF_OK;
}
