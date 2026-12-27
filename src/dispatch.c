#include "internal.h"
#include <limits.h>
static_assert(sizeof(wf_tensor_v1) == 32 && sizeof(size_t) == 8 &&
              sizeof(float) == 4);
uint32_t wf_abi(void) { return WF_ABI; }
static bool valid(const wf_tensor_v1 *t, uint64_t bytes) {
  return t->data && !t->reserved && t->bytes == bytes && bytes <= PTRDIFF_MAX &&
         (uintptr_t)t->data <= UINTPTR_MAX - bytes &&
         (t->dtype != WF_F32 || (uintptr_t)t->data % alignof(float) == 0);
}
static bool overlaps(const wf_tensor_v1 *a, const wf_tensor_v1 *b) {
  uintptr_t p = (uintptr_t)a->data, r = (uintptr_t)b->data;
  return p < r + b->bytes && r < p + a->bytes;
}
int32_t wf_matvec_v1(uint32_t backend, const wf_tensor_v1 *w,
                     const wf_tensor_v1 *x, const wf_tensor_v1 *y) {
  if (!w || !x || !y || w->dtype != WF_Q4_K || x->dtype != WF_F32 ||
      y->dtype != WF_F32)
    return WF_INVALID;
  uint32_t rows = w->rows, cols = w->cols;
  if (!rows || rows > INT32_MAX || !cols || cols % 256 || x->rows != cols ||
      y->rows != rows || x->cols != 1 || y->cols != 1 ||
      !valid(w, (uint64_t)rows * (cols / 256) * 144) ||
      !valid(x, 4ull * cols) || !valid(y, 4ull * rows))
    return WF_SIZE;
  if (overlaps(w, y) || overlaps(x, y))
    return WF_OVERLAP;
  switch (backend) {
  case WF_GCC:
    return wf_gcc(w->data, x->data, y->data, rows, cols);
  case WF_CLANG:
    return wf_clang(w->data, x->data, y->data, rows, cols);
  case WF_HIP:
    return wf_hip(w->data, x->data, y->data, rows, cols);
  default:
    return WF_BACKEND;
  }
}
int32_t wf_q4k_v1(uint32_t backend, const uint8_t *q, size_t bytes,
                  const float *x, size_t cols, float *y, size_t rows) {
  if (cols > UINT32_MAX || rows > UINT32_MAX)
    return WF_SIZE;
  wf_tensor_v1 w = {(void *)q, bytes, rows, cols, WF_Q4_K, 0},
               a = {(void *)x, 4 * cols, cols, 1, WF_F32, 0},
               b = {y, 4 * rows, rows, 1, WF_F32, 0};
  return wf_matvec_v1(backend, &w, &a, &b);
}
