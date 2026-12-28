// Batched Qwen4. Each stream has its own RMS and its own slice of
// the GGUF norm vector (the unit offset is already folded into the weight).
__global__ void hc4_norm(Four *s, W weight) {
  int base = blockIdx.y * 8192 + blockIdx.x * 2048;
  float ss = 0;
  for (int j = threadIdx.x; j < 2048; j += 256) {
    float v = s->x[base + j];
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(sum256(ss) / 2048 + 1e-6f);
  for (int j = threadIdx.x; j < 2048; j += 256) {
    int i = base + j;
    s->buf[0][i] = s->x[i] * inv * f(weight, i % 8192);
  }
}

__global__ void hc4_activate(Four *s, int rows) {
  int i = threadIdx.x;
  if (i < rows) {
    int b = blockIdx.x;
    float a = s->low[b * rows + i] * 0.25f;
    if (i < 256)
      s->buf[2][b * 256 + i] = a * sig(a);
    else
      s->low[b * rows + i] = 2.f * sig(a);
  }
}

__global__ void hc4_reduce(Four *s, float *y) {
  int j = blockIdx.x * 256 + threadIdx.x;
  float mixed = 0;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    int i = blockIdx.y * 8192 + g * 2048 + j;
    mixed = fmaf(sig(s->buf[1][i]), s->buf[0][i], mixed);
  }
  y[blockIdx.y * 2048 + j] = mixed * 0.25f;
}

// dense has no 7- or 9..15-row instantiations. Split only those tails,
// keeping native tiles for the common prompt and verification lengths.
template <int T> static void hc4_dense(W w, const float *x, float *y, int n) {
  while (n > 0) {
    int tile = n == 16 ? 16 : n >= 8 ? 8 : n == 7 ? 6 : n;
    dense<T>(w, x, y, tile);
    n -= tile;
    x += tile * w.cols;
    y += tile * w.rows;
  }
}

static void hc4_project(W w, const float *x, float *y, int n) {
  if (w.kind == 13)
    hc4_dense<13>(w, x, y, n);
  else if (w.kind == 12)
    hc4_dense<12>(w, x, y, n);
  else
    hc4_dense<8>(w, x, y, n);
}

static void mix4(Four *s, Mix l, float *y, int n) {
  hc4_norm<<<dim3(4, n), 256>>>(s, l.norm);
  hc4_project(l.down, s->buf[0], s->low, n);
  // Compact the activated 256-wide input. The optional four gates remain
  // in the 260-wide low rows across the intervening attention or FFN.
  hc4_activate<<<n, 288>>>(s, l.down.rows);
  hc4_project(l.up, s->buf[2], s->buf[1], n);
  hc4_reduce<<<dim3(8, n), 256>>>(s, y);
}

__global__ void hc4_inject(Four *s, const float *res) {
  int b = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  float gate = s->low[b * 260 + 256 + i / 2048];
  s->x[b * 8192 + i] = fmaf(gate, res[b * 2048 + i % 2048], s->x[b * 8192 + i]);
}

static void inject4(Four *s, const float *res, int n) {
  hc4_inject<<<dim3(32, n), 256>>>(s, res);
}

// sum256 reuses its shared scratch; finish reading it on every wave before
// the next reduction starts.
__device__ inline float ple4_sum(float v) {
  float total = sum256(v);
  __syncthreads();
  return total;
}

__global__ void hc4_lexical(Four *s, W query_norm, W key_norm, W conv_norm,
                            int pos) {
  int b = blockIdx.y, base = blockIdx.x * 2048;
  float q[8], k[8], v[8];
  float qq = 0, kk = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    int i = base + threadIdx.x + 256 * t;
    q[t] = s->x[b * 8192 + i];
    k[t] = s->buf[0][b * 8192 + i];
    qq = fmaf(q[t], q[t], qq);
    kk = fmaf(k[t], k[t], kk);
  }
  float rq = rsqrtf(ple4_sum(qq) / 2048 + 1e-6f);
  float rk = rsqrtf(ple4_sum(kk) / 2048 + 1e-6f);
  float dot = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    int i = base + threadIdx.x + 256 * t;
    dot = fmaf(q[t] * rq * f(query_norm, i), k[t] * rk * f(key_norm, i), dot);
  }
  float score = ple4_sum(dot) / sqrtf(2048.f);
  float gate = sig(
      score == 0 ? 0.f : copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score));
  float vv = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    v[t] = gate * s->buf[1][b * 2048 + threadIdx.x + 256 * t];
    vv = fmaf(v[t], v[t], vv);
  }
  float rv = rsqrtf(ple4_sum(vv) / 2048 + 1e-6f);
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    int i = base + threadIdx.x + 256 * t;
    s->buf[2][b * 8192 + i] = v[t];
    s->history[(pos + b) % 32][i] = v[t] * rv * f(conv_norm, i);
  }
}

// Publish the whole batch before reading any taps. The ring holds both
// the nine preceding positions and all current rows without aliasing.
__global__ void hc4_conv(Four *s, W conv, int pos) {
  static_assert(9 + Rows <= 32);
  int b = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  auto taps = conv.p + i * conv.stride;
  float acc = 0;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    int p = pos + b - 9 + 3 * a;
    if (p >= 0)
      acc = fmaf(s->history[p % 32][i], h(taps + 2 * a), acc);
  }
  int j = b * 8192 + i;
  s->x[j] += s->buf[2][j] + acc * sig(acc);
}

static void ple4(Four *s, Ple l, int pos, int n) {
  if (n > 1) {
    hc4_dense<30>(l.key, s->ple, s->buf[0], n);
    hc4_dense<30>(l.value, s->ple, s->buf[1], n);
  } else {
    direct2048<30, false>
        <<<dim3(8192, n), 32>>>(l.key, {}, s->ple, s->buf[0], nullptr);
    direct2048<30, false>
        <<<dim3(2048, n), 32>>>(l.value, {}, s->ple, s->buf[1], nullptr);
  }
  hc4_lexical<<<dim3(4, n), 256>>>(s, l.query_norm, l.key_norm, l.conv_norm,
                                   pos);
  hc4_conv<<<dim3(32, n), 256>>>(s, l.conv, pos);
}
