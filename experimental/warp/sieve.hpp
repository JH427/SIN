// Lab only: lossy search followed by Q8 rescoring. Not an exact argmax.
constexpr int Tile = 576, Row = Tile * 2;
struct PackedX {
  uint4 lo, hi;
  float scale;
  int bias;
};
struct Search {
  PackedX x[6][64];
  int candidate[6][8192];
};
__global__ void compress4(const u8 *src, u8 *dst) {
  int b = blockIdx.x * 256 + threadIdx.x;
  auto p = src + size_t(b) * 34;
  auto out = dst + size_t(b / 32) * Tile;
  float scale = h(p);
  int peak = 0;
  for (int i = 0; i < 32; i++)
    peak = max(peak, abs(int(int8_t(p[2 + i]))));
  __half step = __float2half_rn(fabsf(scale) * peak / 7.f);
  float d = __half2float(step);
  reinterpret_cast<__half *>(out + 512)[b % 32] = step;
  unsigned q[4] = {};
#pragma unroll
  for (int i = 0; i < 32; i++) {
    int v = d ? int(rintf(scale * int8_t(p[2 + i]) / d)) : 0;
    q[i / 8] |= unsigned(8 + max(-7, min(7, v))) << (4 * (i % 8));
  }
  reinterpret_cast<uint4 *>(out)[b % 32] = make_uint4(q[0], q[1], q[2], q[3]);
}
__global__ void packx(Search *s, const float *x) {
  int row = blockIdx.y, lane = threadIdx.x % 32,
      b = threadIdx.x / 32 + blockIdx.x * 8;
  float v = x[row * 2048 + b * 32 + lane];
  float a = fabsf(v);
  for (int step = 16; step; step /= 2)
    a = fmaxf(a, __shfl_xor(a, step));
  float d = a / 127;
  int q = d ? int(rintf(v / d)) : 0;
  auto &r = s->x[row][b];
  // Permute even and odd elements into separate words for the nibble dot.
  reinterpret_cast<u8 *>(&r)[(lane / 8) * 8 + 4 * (lane % 2) + (lane % 8) / 2] =
      u8(q);
  int total = q;
  for (int step = 16; step; step /= 2)
    total += __shfl_down(total, step);
  if (!lane) {
    r.scale = d;
    r.bias = -8 * total;
  }
}
__device__ inline int pair4(unsigned q, unsigned a, unsigned b, int acc) {
  acc = __builtin_amdgcn_sudot4(false, q & 0x0f0f0f0f, true, a, acc, false);
  return __builtin_amdgcn_sudot4(false, (q >> 4) & 0x0f0f0f0f, true, b, acc,
                                 false);
}
template <int N>
__global__ void screen4(const Search *s, const u8 *packed, float *y) {
  int lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32;
  float acc[N] = {};
#pragma unroll
  for (int t = 0; t < 2; t++) {
    auto p = packed + size_t(r) * Row + t * Tile;
    auto q = reinterpret_cast<const uint4 *>(p)[lane];
    float d = h(p + 512 + lane * 2);
#pragma unroll
    for (int i = 0; i < N; i++) {
      auto v = s->x[i][t * 32 + lane];
      int dot = pair4(q.x, v.lo.x, v.lo.y, v.bias);
      dot = pair4(q.y, v.lo.z, v.lo.w, dot);
      dot = pair4(q.z, v.hi.x, v.hi.y, dot);
      dot = pair4(q.w, v.hi.z, v.hi.w, dot);
      acc[i] = fmaf(float(dot), d * v.scale, acc[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < N; i++) {
    float z = sum32(acc[i]);
    if (!lane)
      y[i * Vocab + r] = z;
  }
}
// Keep one candidate per subgroup. Subgroups never straddle a recall partition.
template <int K> __global__ void shortlist(Search *s, const float *y) {
  int b = blockIdx.y, t = threadIdx.x, id = Vocab;
  float v = -INFINITY;
  for (int i = blockIdx.x * 256 + t; i < Vocab; i += 65536) {
    float z = y[b * Vocab + i];
    if (z > v) {
      id = i;
      v = z;
    }
  }
  for (int j = 128 / K; j; j /= 2) {
    float z = __shfl_xor(v, j);
    int r = __shfl_xor(id, j);
    if (z > v || (z == v && r < id)) {
      id = r;
      v = z;
    }
  }
  if (!(t % (256 / K)))
    s->candidate[b][blockIdx.x * K + t / (256 / K)] =
        id < Vocab ? id : int(blockIdx.x) * 256 + t;
}
// Keep four winners per wave, even if they share a lane or an 8-token subgroup.
template <bool Stripe> __global__ void rescue(Search *s, const float *y) {
  int b = blockIdx.y, t = threadIdx.x,
      start = blockIdx.x * 256 + (Stripe ? (t % 32) * 8 + t / 32 : t);
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int j = start + i * 65536;
    v[i] = j < Vocab ? y[b * Vocab + j] : -INFINITY;
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    float best = v[0];
    int id = start;
#pragma unroll
    for (int i = 1; i < 4; i++)
      if (v[i] > best) {
        best = v[i];
        id = start + i * 65536;
      }
    winner(best, id);
    if (!(t % 32))
      s->candidate[b][blockIdx.x * 32 + t / 32 * 4 + k] = id;
#pragma unroll
    for (int i = 0; i < 4; i++)
      if (start + i * 65536 == id)
        v[i] = -INFINITY;
  }
}
template <int K>
__global__ void refine(const Search *s, W w, const float4 *x, Choice *parts) {
  int b = blockIdx.y, t = threadIdx.x, lane = t % 32;
  float best = -INFINITY;
  int id = Vocab;
  x += b * 512;
  for (int k = t / 32; k < K; k += 8) {
    int r = s->candidate[b][blockIdx.x * K + k];
    auto p = w.p + size_t(r) * w.stride;
    float a = 0;
    for (int i = lane; i < 256; i += 32) {
      auto v = strip<8>(p, i);
      a = mac4(mac4(a, v.lo, x[v.i]), v.hi, x[v.j]);
    }
    a = sum32(a);
    if (a > best || (a == best && r < id)) {
      best = a;
      id = r;
    }
  }
  __shared__ Choice candidates[8];
  if (!lane)
    candidates[t / 32] = {best, id};
  __syncthreads();
  if (t < 32) {
    best = candidates[t % 8].score;
    id = candidates[t % 8].index;
    winner(best, id);
    if (!t)
      parts[b * 256 + blockIdx.x] = {best, id};
  }
}
struct Sieve {
  u8 weights[size_t(Row) * Vocab];
  Search scratch;
};
extern "C" size_t sieve_bytes() { return sizeof(Sieve); }
extern "C" int sieve_pack(Sieve *p, const u8 *src) {
  if (!p || !src)
    return -1;
  compress4<<<Vocab / 4, 256>>>(src, p->weights);
  return hipGetLastError();
}
static void sieve(Memory *m, W w, const float *x, int n, Sieve *workspace,
                  int k) {
  auto s = &workspace->scratch;
  const auto packed = workspace->weights;
  packx<<<dim3(8, n), 256>>>(s, x);
#define DOT(N)                                                                 \
  case N:                                                                      \
    screen4<N><<<Vocab / 4, 128>>>(s, packed, m->logits);                      \
    break
  switch (n) {
    DOT(1);
    DOT(2);
    DOT(3);
    DOT(4);
    DOT(5);
    DOT(6);
  }
#undef DOT
  auto run = [&]<int K>() {
    if (k == 1)
      rescue<true><<<dim3(256, n), 256>>>(s, m->logits);
    else if (k == 4)
      rescue<false><<<dim3(256, n), 256>>>(s, m->logits);
    else
      shortlist<K><<<dim3(256, n), 256>>>(s, m->logits);
    refine<K><<<dim3(256, n), 256>>>(s, w, (const float4 *)x, m->parts);
  };
  if (k == 8)
    run.template operator()<8>();
  else
    run.template operator()<32>();
}

// Diagnostic: reuse hidden activations immediately after an ordinary target
// block. No generation state or predictor history is advanced here.
extern "C" int sieve_probe(Sieve *w, Memory *m, const FourModel *model, int n,
                           int k, int reps, int *best, float *ms) {
  if (!w || !m || !model || n < 1 || n > 6 ||
      (k != 0 && k != 1 && k != 4 && k != 8 && k != 32) || reps < 1 ||
      reps > 64 || !best || !ms || model->output.kind != 8 ||
      model->output.stride != 2176)
    return -1;
  hipEvent_t a, b;
  if (hipEventCreate(&a) != hipSuccess)
    return -2;
  if (hipEventCreate(&b) != hipSuccess) {
    (void)hipEventDestroy(a);
    return -2;
  }
  auto run = [&]() {
    if (k)
      sieve(m, model->output, m->a, n, w, k);
    else {
      dense<8>(model->output, m->a, m->logits, n);
      select_best<false>
          <<<dim3(256, n), 256>>>(m->logits, Vocab, m->parts, m->best);
    }
    select_best<true><<<dim3(1, n), 256>>>(nullptr, 0, m->parts, m->best);
  };
  auto test = [&]() {
    if (hipEventRecord(a) != hipSuccess)
      return -3;
    for (int i = 0; i < reps; i++)
      run();
    if (hipEventRecord(b) != hipSuccess ||
        hipEventSynchronize(b) != hipSuccess ||
        hipEventElapsedTime(ms, a, b) != hipSuccess ||
        hipGetLastError() != hipSuccess ||
        hipMemcpy(best, m->best, n * sizeof(int), hipMemcpyDeviceToHost) !=
            hipSuccess)
      return -4;
    for (int i = 0; i < n; i++)
      if (best[i] < 0 || best[i] >= Vocab)
        return -5;
    return 0;
  };
  int rc = test();
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return rc;
}
extern "C" int sieve_input(Memory *m, float *out) {
  if (!m || !out)
    return -1;
  return hipMemcpy(out, m->a, 2048 * sizeof(float), hipMemcpyDeviceToHost);
}
