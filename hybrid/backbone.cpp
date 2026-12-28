// Scalar GGML row decoding, little-endian x86. No activation quantization.
#include <cstdint>
#include <cstring>

using byte = uint8_t;

template <class T> static T load(const byte *p) {
  T x;
  std::memcpy(&x, p, sizeof x);
  return x;
}
static float half(const byte *p) { return load<_Float16>(p); }

// The Python binder checks extents, block divisibility and byte ranges.
static void decode(const byte *p, int kind, int n, float *w) {
  if (kind == 0) {
    std::memcpy(w, p, n * sizeof(float));
  } else if (kind == 30) {
    for (int i = 0; i < n; ++i) {
      uint32_t bits = uint32_t(load<uint16_t>(p + 2 * i)) << 16;
      std::memcpy(w + i, &bits, 4);
    }
  } else if (kind == 8) {
    for (int i = 0; i < n; i += 32, p += 34) {
      float d = half(p);
      for (int j = 0; j < 32; ++j)
        w[i + j] = d * load<int8_t>(p + 2 + j);
    }
  } else if (kind == 14) {
    for (int i = 0; i < n; i += 256, p += 210) {
      float d = half(p + 208);
      for (int j = 0; j < 256; ++j) {
        int group = (j % 128) / 32;
        int lo = p[(j / 128) * 64 + j % 64] >> (4 * (group / 2));
        int hi = p[128 + (j / 128) * 32 + j % 32] >> (2 * group);
        int q = (lo & 15) + 16 * (hi & 3) - 32;
        w[i + j] = d * load<int8_t>(p + 192 + j / 16) * q;
      }
    }
  } else { // Q4_K / Q5_K: 8 subblocks, each with a 6-bit scale and minimum
    bool five = kind == 13;
    for (int i = 0; i < n; i += 256, p += five ? 176 : 144) {
      const byte *s = p + 4;
      const byte *low = p + (five ? 48 : 16);
      for (int g = 0; g < 8; ++g) {
        int a = g < 4 ? s[g] & 63 : (s[g + 4] & 15) + 16 * (s[g - 4] >> 6);
        int b = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) + 16 * (s[g] >> 6);
        float d = half(p) * a, m = half(p + 2) * b;
        for (int j = 0; j < 32; ++j) {
          int q = (low[32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
          if (five)
            q += 16 * ((p[16 + j] >> g) & 1);
          w[i + 32 * g + j] = d * q - m;
        }
      }
    }
  }
}

// Null x requests a single row, otherwise return a matrix-vector product.
extern "C" int sin_project(const byte *p, int kind, int cols, int rows,
                           const float *x, float *y) {
  int block, size;
  switch (kind) {
  case 0:
    block = 1;
    size = 4;
    break;
  case 30:
    block = 1;
    size = 2;
    break;
  case 8:
    block = 32;
    size = 34;
    break;
  case 12:
    block = 256;
    size = 144;
    break;
  case 13:
    block = 256;
    size = 176;
    break;
  case 14:
    block = 256;
    size = 210;
    break;
  default:
    return -1;
  }
  if (!p || !y || cols <= 0 || cols > 8192 || cols % block || rows <= 0 ||
      (!x && rows != 1))
    return -1;
  const int64_t stride = cols / block * size;
#ifdef _OPENMP
#pragma omp parallel for num_threads(10) if (rows >= 512) schedule(static)
#endif
  for (int i = 0; i < rows; ++i) {
    float w[8192];
    decode(p + i * stride, kind, cols, x ? w : y);
    if (x) {
      double acc = 0;
      for (int j = 0; j < cols; ++j)
        acc += double(w[j]) * x[j];
      y[i] = float(acc);
    }
  }
  return 0;
}
