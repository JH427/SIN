// A matrix fragment holds 16 output rows by one 32-code Q8 block.
// gfx1151 replicates the 16 input lanes across both halves of a wave.
using Word4 = int __attribute__((ext_vector_type(4)));
using Dot8 = int __attribute__((ext_vector_type(8)));
struct Fragment8 {
  Word4 a[16], b[16];
  __half d[16];
};
static_assert(sizeof(Fragment8) == 16 * 34);
// Three planes of up to 128 blocks per group of 16, then float scales.
static_assert(Rows == 128 &&
              sizeof(Memory::logits) >=
                  Rows * 24 * sizeof(Fragment8) + Rows * 128 * sizeof(float));
// Rearrange the previously verified panels without requantizing.
__global__ void titan_tile(const Panel8 *panels, Fragment8 *dst) {
  int index = blockIdx.x * 256 + threadIdx.x, r = index / 64, k = index % 64,
      l = r % 16;
  auto &p = panels[r * 2 + k / 32];
  auto &f = dst[(r / 16) * 64 + k];
  f.a[l] = __builtin_bit_cast(Word4, p.a[k % 32]);
  f.b[l] = __builtin_bit_cast(Word4, p.b[k % 32]);
  f.d[l] = p.d[k % 32];
}
extern "C" int titan_retile(const Panel8 *p, Fragment8 *dst) {
  if (!p || !dst)
    return -1;
  titan_tile<<<3072, 256>>>(p, dst);
  return hipGetLastError();
}
__device__ inline Dot8 tile_dot(Word4 a, Word4 b, Word4 c, Word4 d) {
  Dot8 z = {};
  z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, c, z, false);
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, d, z, false);
}
template <bool Residual, int K = 64>
__global__ void titan_matrix(const Fragment8 *w, const Fragment8 *x,
                             float *columns, float *gate, int stride) {
  int group = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 16,
      half_id = (threadIdx.x / 16) % 2;
  float acc[8] = {};
  for (int k = 0; k < K; k++) {
    auto &f = w[group * K + k];
    auto &v = x[blockIdx.y * K + k];
    auto a = f.a[l], b = f.b[l];
    auto dot = tile_dot(v.a[l], v.b[l], a, b);
    if constexpr (Residual) {
      auto &lo = x[Rows * 8 + blockIdx.y * K + k];
      dot = dot * 254 + tile_dot(lo.a[l], lo.b[l], a, b);
    }
#ifdef SIN_TITAN_FINE
    Dot8 residual = {};
    if constexpr (Residual) {
      auto &tail = x[Rows * 16 + blockIdx.y * K + k];
      residual = tile_dot(tail.a[l], tail.b[l], a, b);
    }
#endif
    // Activation scales are FP32 in a separate plane following both byte
    // payloads.
    float d = __half2float(f.d[l]);
    float scale = reinterpret_cast<const float *>(
        x + Rows * 24)[(blockIdx.y * K + k) * 16 + l];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float v = float(dot[j]);
#ifdef SIN_TITAN_FINE
      if constexpr (Residual)
        v += float(residual[j]) / 254.f;
#endif
      acc[j] = fmaf(v, d * __shfl(scale, j * 2 + half_id), acc[j]);
    }
  }
  int r = group * 16 + l;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int t = blockIdx.y * 16 + j * 2 + half_id;
    float y = Residual ? acc[j] / 254.f : acc[j];
    if (!gate)
      columns[t * stride + r] = y;
    else if (r < 8192)
      columns[t * 8192 + r] = y;
    else
      gate[t * 4096 + r - 8192] = y;
  }
}
template <bool Residual, int K = 64>
__global__ void tile_encode(const float *x, Fragment8 *dst) {
  int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, b = i / 32,
      l = i % 32, index = (t / 16) * K + b;
  float v = x[t * K * 32 + i], a = fabsf(v);
  for (int j = 16; j; j /= 2)
    a = fmaxf(a, __shfl_xor(a, j));
  float d = a / 127.f, u = d ? v / d : 0;
  int q = int(rintf(u));
  if (!l)
    reinterpret_cast<float *>(dst + Rows * 24)[index * 16 + t % 16] = d;
  auto store = [&](Fragment8 &f, int code) {
    ((u8 *)(l < 16 ? &f.a[t % 16] : &f.b[t % 16]))[l % 16] = u8(code);
  };
  store(dst[index], q);
  if constexpr (Residual) {
    float rem = (u - q) * 254.f;
    int second = int(rintf(rem));
    store(dst[Rows * 8 + index], second);
#ifdef SIN_TITAN_FINE
    store(dst[Rows * 16 + index], int(rintf((rem - second) * 254.f)));
#endif
  }
}
template <bool Residual, int K = 64>
static void titan_prompt(Memory *m, W w, int n) {
  auto x = (Fragment8 *)m->logits;
  tile_encode<Residual><<<dim3(8, n), 256>>>(m->a, x);
  titan_matrix<Residual><<<dim3(192, n / 16), 128>>>((const Fragment8 *)w.p, x,
                                                     m->columns, m->z, 8192);
}

// Direct Q8_0 conversion. Compare every byte of the destination with its
// original location in a second dispatch before binding a prompt plan.
template <bool Check>
__global__ void titan_convert(W w, Fragment8 *dst, unsigned *bad) {
  int i = blockIdx.x * 256 + threadIdx.x, k = w.cols / 32, r = i / k,
      l = r % 16;
  auto &f = dst[r / 16 * k + i % k];
  auto src = w.p + i * 34;
  int errors = 0;
  for (int j = 0; j < 34; j++) {
    u8 *ptr = j < 2    ? ((u8 *)&f.d[l]) + j
              : j < 18 ? ((u8 *)&f.a[l]) + j - 2
                       : ((u8 *)&f.b[l]) + j - 18;
    if constexpr (Check)
      errors += *ptr != src[j];
    else
      *ptr = src[j];
  }
  if constexpr (Check)
    if (errors)
      atomicAdd(bad, errors);
}
extern "C" int titan_convert_q8(const W *w, Fragment8 *dst, unsigned *bad) {
  if (!w || !w->p || !bad || !dst || w->kind != 8 || w->rows < 64 ||
      w->rows > 12288 || w->rows % 64 ||
      (w->cols != 512 && w->cols != 2048 && w->cols != 4096) ||
      w->stride != w->cols / 32 * 34)
    return -1;
  int blocks = w->rows * w->cols / 8192;
  titan_convert<false><<<blocks, 256>>>(*w, dst, bad);
  titan_convert<true><<<blocks, 256>>>(*w, dst, bad);
  return hipGetLastError();
}
template <int K>
static void titan_dense(Memory *m, W w, const float *src, float *out, int n,
                        bool pack = true) {
  auto x = (Fragment8 *)m->logits;
  if (pack)
    tile_encode<true, K><<<dim3(K / 8, n), 256>>>(src, x);
  titan_matrix<true, K><<<dim3(w.rows / 64, n / 16), 128>>>(
      (const Fragment8 *)w.p, x, out, nullptr, w.rows);
}
__global__ void titan_glu(float *gate, const float *up) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float a = gate[i];
  gate[i] = a * sig(a) * up[i];
}
