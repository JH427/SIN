#include "sin.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// Decode scales as two arrays of eight 6-bit integers. For our fixture,
// half multipliers are (1024 + low byte)/2^20 and twice that, respectively.
// Integer accumulation avoids inheriting either backend's rounding order.
static double oracle(const uint8_t *q, unsigned cols) {
  int64_t sum = 0;
  for (unsigned base = 0; base < cols; base += 256, q += 144) {
    int s[8], m[8];
    for (int i = 0; i < 4; i++) {
      s[i] = q[4 + i] % 64;
      m[i] = q[8 + i] % 64;
      s[i + 4] = 16 * (q[4 + i] / 64) + q[12 + i] % 16;
      m[i + 4] = 16 * (q[8 + i] / 64) + q[12 + i] / 16;
    }
    for (unsigned i = 0; i < 256; i++) {
      int pair = q[16 + (i / 64) * 32 + i % 32];
      int nibble = i % 64 < 32 ? pair % 16 : pair / 16;
      int a = (int)(((base + i + 2) * 37) % 251) - 125;
      sum += (int64_t)a * ((1024 + q[0]) * s[i / 32] * nibble -
                           2 * (1024 + q[2]) * m[i / 32]);
    }
  }
  return sum / 134217728.0;
}
static void verify(unsigned rows, unsigned cols) {
  size_t stride = cols / 256 * 144, bytes = rows * stride;
  uint8_t *q = malloc(bytes);
  float *x = malloc(cols * sizeof(float)), *y = malloc(rows * sizeof(float));
  assert(q && x && y);
  for (size_t i = 0; i < bytes; i++)
    q[i] = (i * 43 + i / 131 * 29) % 256;
  for (size_t i = 0; i < bytes; i += 144) {
    q[i + 1] = 20;
    q[i + 3] = 24;
  }
  for (unsigned i = 0; i < cols; i++)
    x[i] = ((int)((i + 2) * 37 % 251) - 125) / 128.f;
  wf_tensor_v1 weights = {q, bytes, rows, cols, WF_Q4_K, 0};
  wf_tensor_v1 in = {x, 4 * cols, cols, 1, WF_F32, 0};
  wf_tensor_v1 out = {y, 4 * rows, rows, 1, WF_F32, 0};
  for (unsigned backend = 1; backend <= 3; backend++) {
    for (unsigned i = 0; i < rows; i++)
      y[i] = NAN;
    int rc = wf_matvec_v1(backend, &weights, &in, &out);
    if (rc) {
      fprintf(stderr, "backend %u failed: %d\n", backend, rc);
      exit(1);
    }
    double worst = 0;
    for (unsigned i = 0; i < rows; i++) {
      double delta = fabs(y[i] - oracle(q + stride * i, cols));
      if (!(delta < 1e-4)) {
        fprintf(stderr, "backend %u row %u: error %g\n", backend, i, delta);
        exit(1);
      }
      if (delta > worst)
        worst = delta;
    }
    printf("PASS %ux%u backend %u max error %.9g\n", rows, cols, backend,
           worst);
  }
  free(q);
  free(x);
  free(y);
}
int main(void) {
  assert(wf_abi() == WF_ABI);
  uint8_t q[144] = {0};
  float x[256] = {0}, y = 17;
  assert(wf_q4k_v1(1, NULL, 144, x, 256, &y, 1) == WF_SIZE);
  assert(wf_q4k_v1(2, q, 144, x, 255, &y, 1) == WF_SIZE);
  assert(wf_q4k_v1(3, q, 143, x, 256, &y, 1) == WF_SIZE);
  assert(wf_q4k_v1(1, q, 144, x, 256, x + 1, 1) == WF_OVERLAP);
  assert(wf_q4k_v1(1, q, 144, x, SIZE_MAX, &y, 1) == WF_SIZE);
  assert(wf_matvec_v1(1, NULL, NULL, NULL) == WF_INVALID);
  assert(wf_q4k_v1(0, q, 144, x, 256, &y, 1) == WF_BACKEND);
  assert(y == 17);
  verify(1, 256);
  verify(7, 768);
  verify(2048, 4096);
}
