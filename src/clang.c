#include "block.h"
#include "engine.h"
#include "internal.h"
#include <immintrin.h>
int32_t wf_clang(WF_ARGS) {
  for (uint32_t r = 0; r < rows; r++) {
    __m512 acc = _mm512_setzero_ps();
    for (uint32_t j = 0; j < cols / 256; j++) {
      const uint8_t *p = q + ((size_t)(cols / 256) * r + j) * 144, *u = p + 4;
      for (int g = 0; g < 8; g++) {
        int sc = g < 4 ? u[g] & 63 : (u[g + 4] & 15) | ((u[g - 4] >> 6) << 4);
        int mn = g < 4 ? u[g + 4] & 63 : (u[g + 4] >> 4) | ((u[g] >> 6) << 4);
        float d = fp(p) * sc, m = fp(p + 2) * mn;
        for (int i = 0; i < 32; i += 16) {
          __m128i bytes =
              _mm_loadu_si128((const __m128i *)(p + 16 + 32 * (g / 2) + i));
          __m512i w = _mm512_cvtepu8_epi32(bytes);
          if (g % 2)
            w = _mm512_srli_epi32(w, 4);
          __m512 f =
              _mm512_cvtepi32_ps(_mm512_and_si512(w, _mm512_set1_epi32(15)));
          __m512 weight = _mm512_sub_ps(_mm512_mul_ps(f, _mm512_set1_ps(d)),
                                        _mm512_set1_ps(m));
          acc = _mm512_add_ps(
              acc,
              _mm512_mul_ps(weight, _mm512_loadu_ps(x + j * 256 + g * 32 + i)));
        }
      }
    }
    float t[16];
    _mm512_storeu_ps(t, acc);
    float s = 0;
    for (int i = 0; i < 16; i++)
      s += t[i];
    y[r] = s;
  }
  return WF_OK;
}
void clang_dense(const float *w, const float *x, float *y, int rows, int cols) {
  for (int i = 0; i < rows; i++) {
    __m512 a = _mm512_setzero_ps();
    int j = 0;
    for (; j + 16 <= cols; j += 16)
      a = _mm512_fmadd_ps(_mm512_loadu_ps(w + i * cols + j),
                          _mm512_loadu_ps(x + j), a);
    float s = _mm512_reduce_add_ps(a);
    for (; j < cols; j++)
      s += w[i * cols + j] * x[j];
    y[i] = s;
  }
}
