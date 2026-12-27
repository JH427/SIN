// FTLC cannot link into the HIP process. Specialize the five shapes at build
// time, receive an immutable image once, then exchange offsets and vectors.
#include "engine.h"
#include <immintrin.h>
#include <unistd.h>
static _Alignas(64) unsigned char image[MAX_IMAGE];
static int transfer(int fd, void *p, size_t n) {
  while (n) {
    ssize_t t = fd ? write(fd, p, n) : read(fd, p, n);
    if (t <= 0)
      return -1;
    p = (char *)p + t;
    n -= t;
  }
  return 0;
}
#define SPECIALIZE(R, C)                                                       \
  static void mv_##R##_##C(const float *w, const float *x, float *y) {         \
    for (int i = 0; i < R; i++) {                                              \
      __m256 s = _mm256_setzero_ps();                                          \
      int j = 0;                                                               \
      for (; j + 8 <= C; j += 8)                                               \
        s = _mm256_fmadd_ps(_mm256_loadu_ps(w + i * C + j),                    \
                            _mm256_loadu_ps(x + j), s);                        \
      float t[8];                                                              \
      _mm256_storeu_ps(t, s);                                                  \
      float z = 0;                                                             \
      for (int k = 0; k < 8; k++)                                              \
        z += t[k];                                                             \
      for (; j < C; j++)                                                       \
        z += w[i * C + j] * x[j];                                              \
      y[i] = z;                                                                \
    }                                                                          \
  }
SPECIALIZE(D, D)
SPECIALIZE(KV, D)
SPECIALIZE(F, D)
SPECIALIZE(D, F)
SPECIALIZE(V, D)
int main(void) {
  uint32_t n, h[3];
  float x[F], y[V];
  if (transfer(0, &n, 4) || n > MAX_IMAGE || transfer(0, image, n))
    return 1;
  while (!transfer(0, h, sizeof h)) {
    uint32_t off = h[0], r = h[1], c = h[2];
    if (off % 4 || c > F || r > V || off > n || 4 * r * c > n - off ||
        transfer(0, x, c * 4))
      return 2;
    const float *w = (const float *)(image + off);
#define CASE(R, C)                                                             \
  if (r == R && c == C)                                                        \
    mv_##R##_##C(w, x, y);                                                     \
  else
    CASE(D, D) CASE(KV, D) CASE(F, D) CASE(D, F) CASE(V, D) return 3;
    if (transfer(1, y, r * 4))
      return 4;
  }
  return 0;
}
