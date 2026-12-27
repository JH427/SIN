// All activations are token-major. K/V cache writes commit in a separate
// kernel before any head reads them. pos is device-resident for graph replay.
constexpr int TILE = 8, BATCH = 32;
struct Input {
  int pos, ids[BATCH];
};
__global__ void embeddings(Tensor w, const Input *in, float *x) {
  int i = blockIdx.x * 256 + threadIdx.x, token = blockIdx.y;
  if (i >= w.cols)
    return;
  size_t j = (size_t)in->ids[token] * w.cols + i;
  x += token * w.cols;
  switch (w.type) { EMB(0) EMB(2) EMB(3) EMB(12) EMB(14) }
}
__global__ void commit(float *q, const float *k, const float *v, float *kc,
                       float *vc, const float *qw, const float *kw, Config c,
                       const Input *in) {
  int h = blockIdx.x, i = threadIdx.x, j = blockIdx.y, pos = in->pos + j;
  int ix = (j * c.h + h) * HD, ik = (j * c.kv + h - c.h) * HD,
      dst = (pos * c.kv + h - c.h) * HD;
  const float *a = h < c.h ? q + ix : k + ik;
  float *b = h < c.h ? q + ix : kc + dst;
  auto w = h < c.h ? qw : kw;
  float u = a[i], z = a[i + 64];
  float inv = rsqrtf(reduce<64>(u * u + z * z) / 128 + c.eps);
  u *= inv * w[i];
  z *= inv * w[i + 64];
  float theta = pos * powf(c.base, -i / 64.f), s, co;
  sincosf(theta, &s, &co);
  b[i] = u * co - z * s;
  b[i + 64] = z * co + u * s;
  if (h >= c.h) {
    vc[dst + i] = v[ik + i];
    vc[dst + i + 64] = v[ik + i + 64];
  }
}
__global__ void attention(const float *q, const float *keys, const float *vals,
                          float *out, float *scratch, Config c,
                          const Input *in) {
  int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x, l = t % 32, w = t / 32,
      n = in->pos + b + 1;
  int off = (b * c.h + h) * HD, group = h / (c.h / c.kv), stride = c.kv * HD;
  q += off;
  out += off;
  keys += group * HD;
  vals += group * HD;
  __shared__ float local[1024], partial[8][128];
  float *scores = n <= 1024 ? local : scratch + (b * c.h + h) * c.ctx;
  float mx = -INFINITY;
  for (int j = w; j < n; j += 8) {
    float s = 0;
#pragma unroll
    for (int i = l; i < HD; i += 32)
      s += q[i] * keys[j * stride + i];
    s = warp(s) * 0.08838834764831845f;
    if (!l) {
      scores[j] = s;
      mx = fmaxf(mx, s);
    }
  }
  mx = reduce<256, true>(mx);
  float sum = 0;
  for (int j = t; j < n; j += 256) {
    float v = expf(scores[j] - mx);
    scores[j] = v;
    sum += v;
  }
  sum = reduce<256>(sum);
  float4 acc = {};
  for (int j = w; j < n; j += 8) {
    float4 a = ((const float4 *)(vals + j * stride))[l];
    float s = scores[j];
    acc.x += s * a.x;
    acc.y += s * a.y;
    acc.z += s * a.z;
    acc.w += s * a.w;
  }
  partial[w][4 * l] = acc.x;
  partial[w][4 * l + 1] = acc.y;
  partial[w][4 * l + 2] = acc.z;
  partial[w][4 * l + 3] = acc.w;
  __syncthreads();
  if (t < 128) {
    float s = 0;
    for (int i = 0; i < 8; i++)
      s += partial[i][t];
    out[t] = s / sum;
  }
}
// One wave per token. Ties go to the lowest expert id, as in the scalar router.
__device__ inline void winner(float &v, int &id) {
  for (int i = 16; i; i >>= 1) {
    float a = __shfl_xor(v, i, 32);
    int b = __shfl_xor(id, i, 32);
    if (a > v || (a == v && b < id)) {
      v = a;
      id = b;
    }
  }
}
__global__ void topk(const float *logits, int *ids, float *weights, int n,
                     int used) {
  int t = threadIdx.x, b = blockIdx.x;
  float v[8], top = 0, sum = 0, z[16];
#pragma unroll
  for (int j = 0; j < 8; j++)
    v[j] = t + 32 * j < n ? logits[b * n + t + 32 * j] : -INFINITY;
  for (int k = 0; k < used; k++) {
    float a = v[0];
    int id = t;
#pragma unroll
    for (int j = 1; j < 8; j++)
      if (v[j] > a) {
        a = v[j];
        id = t + 32 * j;
      }
    winner(a, id);
    if (t == k)
      ids[b * used + k] = id;
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (t + 32 * j == id)
        v[j] = -INFINITY;
    if (!k)
      top = a;
    z[k] = expf(a - top);
    sum += z[k];
  }
  if (t < used)
    weights[b * used + t] = z[t] / sum;
}
struct Choice {
  float score;
  int index;
};
template <bool FINAL>
__global__ void select_best(const float *x, int n, Choice *partial,
                            int *result) {
  partial += blockIdx.y * 256;
  result += blockIdx.y;
  if constexpr (!FINAL)
    x += blockIdx.y * n;
  int t = threadIdx.x, b = blockIdx.x;
  float v = -INFINITY;
  int id = 0x7fffffff;
  if constexpr (FINAL) {
    v = partial[t].score;
    id = partial[t].index;
  } else
    for (int j = b * 256 + t; j < n; j += 256 * 256) {
      float a = x[j];
      if (!isfinite(a)) {
        v = INFINITY;
        id = -1;
        break;
      }
      if (a > v) {
        v = a;
        id = j;
      }
    }
  winner(v, id);
  __shared__ Choice group[8];
  if (t % 32 == 0)
    group[t / 32] = {v, id};
  __syncthreads();
  if (t < 32) {
    v = group[t % 8].score;
    id = group[t % 8].index;
    winner(v, id);
    if (!t) {
      if constexpr (FINAL)
        *result = id;
      else
        partial[b] = {v, id};
    }
  }
}
