// Lab-only: one 1024-column panel, two 512-byte int4 planes and 32 scales.
struct Panel8 {
  int4 a[32], b[32];
  __half d[32];
};
static_assert(sizeof(Panel8) == 1088);
struct Token8 {
  int4 a[64], b[64], lo[64], hi[64];
  float d[64];
};
template <bool Check>
__global__ void titan_layout(const u8 *src, Panel8 *dst, unsigned *bad) {
  int i = blockIdx.x * 256 + threadIdx.x, l = i % 32;
  auto &p = dst[i / 32];
  auto q = src + i * 34;
  if constexpr (Check) {
    auto mismatch = [&](const void *data, int start, int n) {
      int count = 0;
      for (int j = 0; j < n; j++)
        count += ((const u8 *)data)[j] != q[start + j];
      return count;
    };
    int errors = mismatch(&p.d[l], 0, 2) + mismatch(&p.a[l], 2, 16) +
                 mismatch(&p.b[l], 18, 16);
    if (errors)
      atomicAdd(bad, errors);
  } else {
    p.d[l] = *(const __half *)q;
    for (int j = 0; j < 16; j++) {
      ((u8 *)&p.a[l])[j] = q[2 + j];
      ((u8 *)&p.b[l])[j] = q[18 + j];
    }
  }
}
extern "C" int titan_pack(const W *w, Panel8 *dst, unsigned *bad) {
  if (!w || !w->p || w->kind != 8 || w->cols != 2048 || w->rows != 12288 ||
      w->stride != 2176 || !dst || !bad)
    return -1;
  titan_layout<false><<<3072, 256>>>(w->p, dst, bad);
  titan_layout<true><<<3072, 256>>>(w->p, dst, bad);
  return hipGetLastError();
}
template <bool Residual>
__global__ void titan_encode(const float *x, Token8 *dst) {
  int j = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, b = j / 32,
      l = j % 32;
  float v = x[t * 2048 + j], a = fabsf(v);
  for (int i = 16; i; i /= 2)
    a = fmaxf(a, __shfl_xor(a, i));
  float d = a / 127.f, u = d ? v / d : 0;
  int q = int(rintf(u));
  auto &r = dst[t];
  if (!l)
    r.d[b] = d;
  ((u8 *)(l < 16 ? &r.a[b] : &r.b[b]))[l % 16] = u8(q);
  if constexpr (Residual)
    ((u8 *)(l < 16 ? &r.lo[b] : &r.hi[b]))[l % 16] =
        u8(int(rintf((u - q) * 254.f)));
}
__device__ inline int titan_dot(int4 a, int4 b, int acc = 0) {
  acc = __builtin_amdgcn_sudot4(true, a.x, true, b.x, acc, false);
  acc = __builtin_amdgcn_sudot4(true, a.y, true, b.y, acc, false);
  acc = __builtin_amdgcn_sudot4(true, a.z, true, b.z, acc, false);
  return __builtin_amdgcn_sudot4(true, a.w, true, b.w, acc, false);
}
template <int N, bool Residual>
__global__ void titan_mul(const Panel8 *w, const Token8 *x, float *y) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
  float acc[N] = {};
#pragma unroll
  for (int i = 0; i < 2; i++) {
    auto &p = w[r * 2 + i];
    int4 a = p.a[l], b = p.b[l];
    float d = __half2float(p.d[l]);
    int k = i * 32 + l;
#pragma unroll
    for (int t = 0; t < N; t++) {
      int q = titan_dot(b, x[t].b[k], titan_dot(a, x[t].a[k]));
      if constexpr (Residual)
        q = q * 254 + titan_dot(b, x[t].hi[k], titan_dot(a, x[t].lo[k]));
      acc[t] = fmaf(d * x[t].d[k], float(q), acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < N; t++) {
    float v = sum32(acc[t]);
    if (!l)
      y[t * 12288 + r] = Residual ? v / 254.f : v;
  }
}
template <bool Residual> static void titan_run(Memory *m, W w, int n) {
  auto x = reinterpret_cast<Token8 *>(m->logits);
  auto p = reinterpret_cast<const Panel8 *>(w.p);
  titan_encode<Residual><<<dim3(8, n), 256>>>(m->a, x);
#define TINY(N)                                                                \
  case N:                                                                      \
    titan_mul<N, Residual><<<3072, 128>>>(p, x, m->columns);                   \
    break
  switch (n) {
    TINY(1);
    TINY(2);
    TINY(3);
    TINY(4);
    TINY(5);
    TINY(6);
    TINY(8);
    TINY(16);
  }
#undef TINY
}
