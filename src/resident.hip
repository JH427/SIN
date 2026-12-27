#include "engine.h"
#include <cstring>
#include <hip/hip_runtime.h>
#include <new>
// mode 0: resident device weights + pageable I/O, 1: pinned staging,
// 2: coherent mapped host weights and I/O. One allocation per arena.
struct Gpu {
  int mode;
  unsigned char *device, *host, *weights;
  float *x, *y;
  hipStream_t stream;
};
__global__ void dense(const float *w, const float *x, float *y, int cols) {
  int lane = threadIdx.x, row = blockIdx.x;
  float sum = 0;
  for (int j = lane; j < cols; j += 32)
    sum += w[row * cols + j] * x[j];
  for (int k = 16; k; k /= 2)
    sum += __shfl_down(sum, k, 32);
  if (!lane)
    y[row] = sum;
}
void gpu_close(Gpu *g) {
  if (!g)
    return;
  if (g->stream) {
    (void)hipStreamSynchronize(g->stream);
    (void)hipStreamDestroy(g->stream);
  }
  if (g->device)
    (void)hipFree(g->device);
  if (g->host)
    (void)hipHostFree(g->host);
  delete g;
}
Gpu *gpu_open(const void *image, size_t bytes, int mode) {
  Gpu *g = new (std::nothrow) Gpu{};
  if (!g)
    return nullptr;
  g->mode = mode;
  const size_t io = (F + V) * sizeof(float);
  unsigned char *base = nullptr;
  int device;
  hipDeviceProp_t p{};
#define TRY(call)                                                              \
  do {                                                                         \
    if ((call) != hipSuccess) {                                                \
      gpu_close(g);                                                            \
      return nullptr;                                                          \
    }                                                                          \
  } while (0)
  TRY(hipGetDevice(&device));
  TRY(hipGetDeviceProperties(&p, device));
  if (strncmp(p.gcnArchName, "gfx1151", 7) || p.warpSize != 32) {
    delete g;
    return nullptr;
  }
  TRY(hipStreamCreateWithFlags(&g->stream, hipStreamNonBlocking));
  if (mode == 2) {
    TRY(hipHostMalloc(&g->host, io + bytes,
                      hipHostMallocMapped | hipHostMallocCoherent));
    TRY(hipHostGetDevicePointer((void **)&base, g->host, 0));
    memcpy(g->host + io, image, bytes);
  } else {
    TRY(hipMalloc(&g->device, io + bytes));
    base = g->device;
    TRY(hipMemcpy(base + io, image, bytes, hipMemcpyHostToDevice));
    if (mode == 1) {
      TRY(hipHostMalloc(&g->host, io, hipHostMallocDefault));
    }
  }
  g->x = (float *)base;
  g->y = g->x + F;
  g->weights = base + io;
  return g;
}
int gpu_mv(Gpu *g, size_t offset, const float *x, float *y, int rows,
           int cols) {
  if (!g)
    return -1;
  if (g->host)
    memcpy(g->host, x, cols * 4);
  if (g->mode != 2 &&
      hipMemcpyAsync(g->x, g->host ? (const void *)g->host : x, cols * 4,
                     hipMemcpyHostToDevice, g->stream) != hipSuccess)
    return -1;
  dense<<<rows, 32, 0, g->stream>>>((const float *)(g->weights + offset), g->x,
                                    g->y, cols);
  if (hipGetLastError() != hipSuccess)
    return -1;
  if (g->mode != 2 &&
      hipMemcpyAsync(g->host ? (void *)(g->host + 4 * F) : y, g->y, rows * 4,
                     hipMemcpyDeviceToHost, g->stream) != hipSuccess)
    return -1;
  if (hipStreamSynchronize(g->stream) != hipSuccess)
    return -1;
  if (g->host)
    memcpy(y, g->host + 4 * F, rows * 4);
  return 0;
}
