// Reversible byte transforms only. No floating point conversion or rounding.
#include <cstdint>
#include <cstring>
using byte = unsigned char;

// 64 scale words followed by 8 contiguous Wave32 loads of 32 signed octets
// per four lanes (one 64-bit load per lane). The input is GGML Q8_0.
extern "C" void wave_head(byte *dst, const byte *src, int rows, int reverse) {
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < 64; ++b) {
      auto s = 34 * b, d = 2 * b, q = 128 + 32 * b;
      if (reverse) {
        memcpy(dst + s, src + d, 2);
        memcpy(dst + s + 2, src + q, 32);
      } else {
        memcpy(dst + d, src + s, 2);
        memcpy(dst + q, src + s + 2, 32);
      }
    }
    src += 2176;
    dst += 2176;
  }
}
extern "C" void wave_pair(byte *dst, const byte *gate, const byte *up, int rows,
                          int stride) {
  for (int i = 0; i < rows; ++i) {
    memcpy(dst, gate, stride);
    memcpy(dst + stride, up, stride);
    dst += 2 * stride;
    gate += stride;
    up += stride;
  }
}
extern "C" void wave_split(byte *dst, const byte *src, int rows, int stride,
                           int side) {
  for (int i = 0; i < rows; ++i) {
    memcpy(dst, src + side * stride, stride);
    dst += stride;
    src += 2 * stride;
  }
}
