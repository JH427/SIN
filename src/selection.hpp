#pragma once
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
