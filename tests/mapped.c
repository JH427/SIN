#define _POSIX_C_SOURCE 200809L
#include "sin.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
static uint64_t ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}
int main(void) {
  enum { R = 2048, C = 4096, B = R * (C / 256) * 144, N = 31 };
  wf_session *session;
  uint8_t *q;
  float *x, *y, expected[R], other[R];
  assert(wf_mapped_open_v1(R, 255, &session, &q, &x, &y) == WF_SIZE);
  assert(wf_mapped_open_v1(R, C, &session, &q, &x, &y) == 0);
  for (int i = 0; i < B; i++)
    q[i] = (i * 43 + i / 131 * 29) % 256;
  for (int i = 0; i < B; i += 144) {
    q[i + 1] = 20;
    q[i + 3] = 24;
  }
  uint64_t times[2][N];
  for (int t = -3; t < N; t++) {
    for (int i = 0; i < C; i++)
      x[i] = ((i + 3 + t) * 37 % 251 - 125) / 128.f;
    q[16] ^= 15; // CPU changes both activations and weights between dispatches
    for (int i = 0; i < R; i++)
      y[i] = NAN;
    assert(wf_q4k_v1(WF_CLANG, q, B, x, C, expected, R) == 0);
    for (int k = 0; k < 2; k++) {
      int mode = (k + t + 4) % 2;
      uint64_t start = ns();
      int rc = mode ? wf_mapped_run_v1(session)
                    : wf_q4k_v1(WF_HIP, q, B, x, C, other, R);
      uint64_t dt = ns() - start;
      assert(rc == 0);
      if (t >= 0) {
        int j = t;
        while (j && times[mode][j - 1] > dt) {
          times[mode][j] = times[mode][j - 1];
          j--;
        }
        times[mode][j] = dt;
      }
    }
    for (int i = 0; i < R; i++) {
      assert(fabsf(expected[i] - y[i]) < 1e-4f);
      assert(other[i] == y[i]);
    }
  }
  assert(wf_mapped_close_v1(session) == 0);
  printf("PASS Q4_K mapped 34 rounds, medians (31 timed): legacy HIP %.2f us, "
         "mapped %.2f us\n",
         times[0][N / 2] / 1000., times[1][N / 2] / 1000.);
}
