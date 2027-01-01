// GGML IQ4_NL and IQ4_XS share the same integer codebook. The latter
// applies one signed 6-bit scale per group of 32 weights.
__device__ __constant__ signed char codes[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ inline float iq(const u8 *q, int j, float d) {
  return d * codes[(q[j & 15] >> (j >= 16 ? 4 : 0)) & 15];
}
#ifdef SIN_OCTAVE
#include "../experimental/warp/velocity/octave.hpp"
#endif
__device__ inline Eight iqstrip(const u8 *row, int i) {
  auto p = row + (i / 32) * 136;
  int g = (i / 4) % 8;
  int lo = (p[4 + g / 2] >> (4 * (g & 1))) & 15;
  int hi = (p[2 + g / 4] >> (2 * (g & 3))) & 3;
  float d = h(p) * (lo + 16 * hi - 32);
  unsigned q = load32(p + 8 + (i % 32) * 4);
  auto decode = [=](unsigned a) {
#ifdef SIN_OCTAVE
    return signed4(octave(a), d);
#else
    return make_float4(d * codes[a & 15], d * codes[(a >> 8) & 15],
                       d * codes[(a >> 16) & 15], d * codes[(a >> 24) & 15]);
#endif
  };
  int j = (i / 4) * 8 + i % 4;
  return {decode(q), decode(q >> 4), j, j + 4};
}
