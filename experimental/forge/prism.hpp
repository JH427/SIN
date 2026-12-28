// Measurement only. Layout 208 groups four rows. Layout 209 splits each
// 256-column stripe into scale words and payload. Layout 210 splits each
// complete row. All three permutations preserve the Q8_0 byte count.
// Four output rows x 256 columns in 1088 bytes: eight scale quartets,
// followed by two 16-byte loads per lane, one octet per output.
__global__ void prism_convert(const u8 *src, u8 *dst, int cols, bool reverse,
                              int layout) {
  int b = blockIdx.x, lane = threadIdx.x % 32, r = threadIdx.x / 32;
  int k = b % (cols / 256), row = b / (cols / 256) * 4 + r;
  int a = row * (cols / 32 * 34) + (k * 8 + lane / 4) * 34;
  int p = b * 1088;
  int d = p + 2 * ((lane / 4) * 4 + r);
  int q = p + 64 + lane * 32 + r * 8;
  if (layout == 209) {
    p = row * (cols / 32 * 34) + k * 272;
    d = p + 2 * (lane / 4);
    q = p + 16 + lane * 8;
  }
  if (layout == 210) {
    p = row * (cols / 32 * 34);
    d = p + 16 * k + 2 * (lane / 4);
    q = p + cols / 16 + 256 * k + lane * 8;
  }
  if (lane % 4 == 0) {
    for (int i = 0; i < 2; i++) {
      if (reverse)
        dst[a + i] = src[d + i];
      else
        dst[d + i] = src[a + i];
    }
  }
  a += 2 + lane % 4 * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    if (reverse)
      dst[a + i] = src[q + i];
    else
      dst[q + i] = src[a + i];
  }
}
extern "C" int prism_pack(W *w, u8 *dst, int reverse, int layout) {
  if (layout < 208 || layout > 210 || (reverse != 0 && reverse != 1))
    return -1;
  if (!w || !dst || !w->p || w->cols > 16384 || w->rows > 16384 ||
      w->cols <= 0 || w->cols % 256 || w->rows <= 0 || w->rows % 4 ||
      w->stride != w->cols / 32 * 34 || (w->kind != (reverse ? layout : 8)))
    return -1;
  prism_convert<<<(w->rows / 4) * (w->cols / 256), 128>>>(w->p, dst, w->cols,
                                                          reverse, layout);
  return hipGetLastError();
}
template <int N>
__global__ void prism_dot(W w, const float4 *x, float *y, int n) {
  int lane = threadIdx.x % 32;
  int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
  if (row >= w.rows)
    return;
  int pos = blockIdx.y * N;
  float acc[4][N] = {};
  for (int k = 0; k < w.cols / 256; k++) {
    auto base = w.p + size_t(row) * w.stride + k * 1088;
    uint2 scales = reinterpret_cast<const uint2 *>(base)[lane / 4];
    auto q = reinterpret_cast<const uint4 *>(base + 64) + lane * 2;
    uint4 u = q[0], v = q[1];
    uint2 bits[4] = {{u.x, u.y}, {u.z, u.w}, {v.x, v.y}, {v.z, v.w}};
    float4 lo[4], hi[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
      float d = __half2float(
          __ushort_as_half((r >= 2 ? scales.y : scales.x) >> (16 * (r % 2))));
      lo[r] = signed4(bits[r].x, d);
      hi[r] = signed4(bits[r].y, d);
    }
#pragma unroll
    for (int b = 0; b < N; b++) {
      auto a = x + min(pos + b, n - 1) * (w.cols / 4) + k * 64 + lane * 2;
      auto l = a[0], h = a[1];
#pragma unroll
      for (int r = 0; r < 4; r++)
        acc[r][b] = mac4(mac4(acc[r][b], lo[r], l), hi[r], h);
    }
  }
#pragma unroll
  for (int r = 0; r < 4; r++) {
#pragma unroll
    for (int b = 0; b < N; b++) {
      float z = sum32(acc[r][b]);
      if (!lane && pos + b < n)
        y[(pos + b) * w.rows + row + r] = z;
    }
  }
}
static void prism(W w, const float *x, float *y, int n) {
#define DOT(N)                                                                 \
  prism_dot<N><<<dim3((w.rows + 15) / 16, (n + N - 1) / N), 128>>>(            \
      w, (const float4 *)x, y, n)
  if (n == 1)
    DOT(1);
  else if (n <= 4)
    DOT(4);
  else
    DOT(8);
#undef DOT
}

// Render the inverse into a separate scratch buffer. Count differences
// against the actual uploaded source, not just test fixtures.
__global__ void compare_words(const unsigned *a, const unsigned *b, int words,
                              unsigned *bad) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < words && a[i] != b[i])
    atomicAdd(bad, 1u);
}
extern "C" int prism_check(W *packed, const u8 *original, u8 *scratch,
                           unsigned *bad) {
  if (!packed || !bad || !original ||
      prism_pack(packed, scratch, 1, packed->kind))
    return -1;
  int words = packed->rows * packed->stride / 4;
  compare_words<<<(words + 255) / 256, 256>>>(
      (const unsigned *)original, (const unsigned *)scratch, words, bad);
  return hipGetLastError();
}
