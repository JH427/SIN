// gfx1151 matrix experiment. One CTA decodes a 16 x 256 weight panel
// cooperatively; each wave projects a different 16-token slice against it.
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Acc8 = float __attribute__((ext_vector_type(8)));
__device__ inline Half4 narrow4(float4 v) {
  return {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
}
__device__ inline Half16 halves(Half4 a, Half4 b, Half4 c, Half4 d) {
  return {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
          c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3]};
}
constexpr int Panel = 68;
#ifdef SIN_CORRECT
constexpr int Planes = 2;
#else
constexpr int Planes = 1;
#endif
constexpr int Plane = 16 * Panel;
// Scale the small remainder before converting, to preserve subnormal bits.
__device__ inline Half4 low4(float4 x, Half4 a) {
  return narrow4(
      make_float4((x.x - float(a[0])) * 1024.f, (x.y - float(a[1])) * 1024.f,
                  (x.z - float(a[2])) * 1024.f, (x.w - float(a[3])) * 1024.f));
}
template <int T, int Waves = 4>
__device__ inline void panel_load(Half4 *panel, W w, int k) {
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
  for (int i = wave; i < 16; i += Waves) {
    auto row = w.p + size_t(blockIdx.x * 16 + i) * w.stride;
    auto v = strip<T>(row, k * 32 + lane);
    int first = i * Panel + v.i - k * 64, second = i * Panel + v.j - k * 64;
    auto l = narrow4(v.lo), r = narrow4(v.hi);
    panel[first] = l;
    panel[second] = r;
    if constexpr (Planes == 2) {
      panel[first + Plane] = low4(v.lo, l);
      panel[second + Plane] = low4(v.hi, r);
    }
  }
}
__device__ inline Acc8 mma_panel(Half16 x, const Half4 *p, Acc8 a) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
      x, halves(p[0], p[1], p[2], p[3]), a);
}
template <int T, bool Glu, int Waves>
__device__ inline Acc8 project_panel(W w, W up, const float4 *data,
                                     Half4 *panel) {
  int l = threadIdx.x % 16;
  Acc8 a = {}, b = {}, da = {}, db = {};
  for (int k = 0; k < w.cols / 256; k++) {
    panel_load<T, Waves>(panel, w, k);
    if constexpr (Glu)
      panel_load<T, Waves>(panel + Plane * Planes, up, k);
    __syncthreads();
#pragma unroll 4
    for (int i = 0; i < 64; i += 4) {
      auto p = panel + l * Panel + i;
      auto t = data + k * 64 + i;
      auto x0 = narrow4(t[0]), x1 = narrow4(t[1]), x2 = narrow4(t[2]),
           x3 = narrow4(t[3]);
      auto frag = halves(x0, x1, x2, x3);
      a = mma_panel(frag, p, a);
      if constexpr (Glu)
        b = mma_panel(frag, p + Plane * Planes, b);
      // XW ~ Xhi Whi + (Xlo Whi + Xhi Wlo)/1024. Omit low*low.
      if constexpr (Planes == 2) {
        auto rem = halves(low4(t[0], x0), low4(t[1], x1), low4(t[2], x2),
                          low4(t[3], x3));
        da = mma_panel(rem, p, da);
        da = mma_panel(frag, p + Plane, da);
        if constexpr (Glu) {
          db = mma_panel(rem, p + 2 * Plane, db);
          db = mma_panel(frag, p + 3 * Plane, db);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    if constexpr (Planes == 2) {
      a[j] += da[j] / 1024.f;
      if constexpr (Glu)
        b[j] += db[j] / 1024.f;
    }
    if constexpr (Glu)
      a[j] = a[j] * sig(a[j]) * b[j];
  }
  return a;
}
template <int T, bool Glu>
__global__ void matrix64(W w, W up, const float4 *x, float *y) {
  __shared__ Half4 panel[Plane * Planes * (Glu ? 2 : 1)];
  int row = blockIdx.y * 64 + threadIdx.x / 32 * 16, l = threadIdx.x % 16;
  auto data = x + (row + l) * (w.cols / 4);
  auto out = project_panel<T, Glu, 4>(w, up, data, panel);
#pragma unroll
  for (int j = 0; j < 8; j++)
    y[(row + 2 * j + (threadIdx.x / 16) % 2) * w.rows + blockIdx.x * 16 + l] =
        out[j];
}
