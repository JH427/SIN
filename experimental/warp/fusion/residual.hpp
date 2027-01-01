// Keep the exact per-stream RMS reduction and residual FMA ordering.
// Each lane owns the same eight columns before and after the injection.
__global__ void inject_norm(Four *s, W weight, const float *res) {
  int b = blockIdx.y, g = blockIdx.x;
  int base = b * 8192 + g * 2048;
  float gate = s->low[b * 260 + 256 + g];
  float values[8], ss = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int j = threadIdx.x + k * 256;
    float v = fmaf(gate, res[b * 2048 + j], s->x[base + j]);
    s->x[base + j] = values[k] = v;
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(sum256(ss) / 2048 + 1e-6f);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int j = threadIdx.x + k * 256;
    s->buf[0][base + j] = values[k] * inv * f(weight, g * 2048 + j);
  }
}

// The routed sum is consumed by all four streams, then discarded. No
// materialized m->res or subsequent residual-only grid for this half.
__global__ void finish_inject(Four *s, Memory *m) {
  int i = blockIdx.x * 256 + threadIdx.x, b = i / 2048;
  float v = finish_value(m, i);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    int j = b * 8192 + g * 2048 + i % 2048;
    s->x[j] = fmaf(s->low[b * 260 + 256 + g], v, s->x[j]);
  }
}
