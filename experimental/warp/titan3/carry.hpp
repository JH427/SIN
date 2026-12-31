// Linear prompt tiles only. Each thread owns one column of a head's state
// for the whole tile. Do not use for a verifier: it needs intermediate banks.
__global__ void carry128(Memory *m, W bias, W a, W scale, int layer, int bank,
                         int rows) {
  int h = blockIdx.x, j = threadIdx.x;
  __shared__ float buf[128], q[128], k[128];
  auto reduce = [&](float x) {
    buf[j] = x;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
      if (j < s)
        buf[j] += buf[j + s];
      __syncthreads();
    }
    float r = buf[0];
    __syncthreads();
    return r;
  };
  float state[128];
  auto before = m->state[bank][layer] + h * 16384 + j;
#pragma unroll
  for (int i = 0; i < 128; i++)
    state[i] = before[i * 128];
  for (int b = 0; b < rows; b++) {
    auto src = m->q + b * Channels;
    float qi = src[(h % 16) * 128 + j], ki = src[2048 + (h % 16) * 128 + j];
    q[j] = qi * rsqrtf((reduce(qi * qi) + 1e-6f) * 128);
    k[j] = ki * rsqrtf(reduce(ki * ki) + 1e-6f);
    __syncthreads();
    float alpha = m->alpha[b * ValueHeads + h] + f(bias, h);
    float decay =
        expf(f(a, h) * (fmaxf(alpha, 0) + log1pf(expf(-fabsf(alpha)))));
    float pred = 0;
#pragma unroll
    for (int i = 0; i < 128; i++)
      pred += k[i] * (state[i] * decay);
    float dx =
        sig(m->beta[b * ValueHeads + h]) * (src[4096 + h * 128 + j] - pred);
    float z = 0;
#pragma unroll
    for (int i = 0; i < 128; i++) {
      // Match the reference contraction: round k*dx before the decay FMA.
      float v = fmaf(state[i], decay, k[i] * dx);
      state[i] = v;
      z += q[i] * v;
    }
    int index = b * Inner + h * 128 + j;
    float normalized = z * rsqrtf(reduce(z * z) / 128 + 1e-6f) * f(scale, j);
    m->o[index] = normalized * sig(m->z[index]);
  }
  auto after = m->state[(bank + rows - 1) % Banks][layer] + h * 16384 + j;
#pragma unroll
  for (int i = 0; i < 128; i++)
    after[i * 128] = state[i];
}
