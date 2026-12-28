// Sparse Qwen4: each CTA owns H queries from the same KV head and token.
// Keep score normalization separate per head and accumulate the selected
// values in chronological order. No change to QSA selection or pruning.
template <int H>
__global__ void paired_attention(Memory *m, int idx, int pos,
                                 const int (*groups)[513]) {
  int j = threadIdx.x, lane = j % 32, h = blockIdx.x * H, b = blockIdx.y,
      g = h / (Heads / KV), n = pos + b + 1;
  static_assert(H > 0 && (Heads / KV) % H == 0);
  if (n >= 2052)
    n = 2048 + n % 4;
  auto q = m->q + b * 2 * Inner + h * 512;
  // At most 512 complete groups and three trailing positions.
  __shared__ float scores[H][2052];
  for (int t = j / 32; t < n; t += 8) {
    int row = groups[b][t / 4] * 4 + t % 4;
    float dot[H] = {};
#pragma unroll
    for (int d = lane; d < 256; d += 32) {
      float k = m->key[idx][row][g * 256 + d];
#pragma unroll
      for (int u = 0; u < H; u++)
        dot[u] = fmaf(q[u * 512 + d], k, dot[u]);
    }
#pragma unroll
    for (int u = 0; u < H; u++) {
      float z = sum32(dot[u]);
      if (!lane)
        scores[u][t] = z / 16;
    }
  }
  __syncthreads();
  __shared__ float maxima[8];
  for (int u = 0; u < H; u++) {
    float mx = -INFINITY;
    for (int t = j; t < n; t += 256)
      mx = fmaxf(mx, scores[u][t]);
    for (int d = 16; d; d /= 2)
      mx = fmaxf(mx, __shfl_xor(mx, d, 32));
    if (!lane)
      maxima[j / 32] = mx;
    __syncthreads();
    mx = maxima[lane % 8];
    for (int d = 4; d; d /= 2)
      mx = fmaxf(mx, __shfl_xor(mx, d, 32));
    float subtotal = 0;
    for (int t = j; t < n; t += 256) {
      float a = expf(scores[u][t] - mx);
      scores[u][t] = a;
      subtotal += a;
    }
    float total = sum256(subtotal);
    for (int t = j; t < n; t += 256)
      scores[u][t] /= total;
    // sum256 scratch and maxima must not be reused before the last wave.
    __syncthreads();
  }
  float result[H] = {};
#pragma unroll 8
  for (int t = 0; t < n; t++) {
    int row = groups[b][t / 4] * 4 + t % 4;
    float v = m->val[idx][row][g * 256 + j];
#pragma unroll
    for (int u = 0; u < H; u++)
      result[u] += scores[u][t] * v;
  }
#pragma unroll
  for (int u = 0; u < H; u++)
    m->o[b * Inner + (h + u) * 256 + j] = result[u] * sig(q[u * 512 + 256 + j]);
}
