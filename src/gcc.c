#include "block.h"
#include "engine.h"
#include "internal.h"
int32_t wf_gcc(WF_ARGS) {
  for (uint32_t r = 0; r < rows; r++) {
    float s = 0;
    for (uint32_t j = 0; j < cols / 256; j++) {
      const uint8_t *p = q + ((size_t)(cols / 256) * r + j) * 144, *u = p + 4;
      for (int g = 0; g < 8; g++) {
        int sc = g < 4 ? u[g] & 63 : (u[g + 4] & 15) | ((u[g - 4] >> 6) << 4);
        int mn = g < 4 ? u[g + 4] & 63 : (u[g + 4] >> 4) | ((u[g] >> 6) << 4);
        float d = fp(p) * sc, m = fp(p + 2) * mn;
        for (int i = 0; i < 32; i++) {
          int w = (p[16 + 32 * (g / 2) + i] >> (4 * (g % 2))) & 15;
          s += (d * w - m) * x[j * 256 + g * 32 + i];
        }
      }
    }
    y[r] = s;
  }
  return WF_OK;
}
void gcc_dense(const float *w, const float *x, float *y, int rows, int cols) {
  for (int i = 0; i < rows; i++) {
    float s = 0;
    for (int j = 0; j < cols; j++)
      s += w[i * cols + j] * x[j];
    y[i] = s;
  }
}
