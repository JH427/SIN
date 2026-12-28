// Qwen4 stock indexer: 4 query heads share one mean-pooled key per four
// positions. Target and successor use independent, position-addressed caches.
static_assert(Context == 16384, "SIN_QSA requires SIN_LONG");
constexpr int Pools = Context / 4;
struct QsaWeights {
  W q, k, qn, kn;
};
struct QsaScratch {
  float query[Rows * 512], scores[Rows][Pools];
  int groups[Rows][513];
};
struct QsaState {
  float raw[11][Context * 128], pooled[11][Pools * 128];
  QsaScratch scratch;
};

// One CTA per query head or newly closed pool. RoPE for a pool uses
// the first member's position, after averaging unnormalized keys.
template <bool Key>
__global__ void qsa_rotate(float *dst, const float *src, const float *norm,
                           int first) {
  int r = blockIdx.x, j = threadIdx.x;
  int pos = Key ? (first + r) * 4 : first + r / 4;
  float x = 0;
  if (j < 128) {
    if constexpr (Key) {
      for (int t = 0; t < 4; ++t)
        x += src[(pos + t) * 128 + j];
      x *= 0.25f;
    } else
      x = src[r * 128 + j];
  }
  float inv = rsqrtf(sum256(x * x) / 128 + 1e-6f);
  __shared__ float v[128];
  if (j < 128)
    v[j] = x * inv * norm[j];
  __syncthreads();
  if (j >= 128)
    return;
  float a = v[j];
  if (j < 64) {
    float sn, cs;
    sincosf(pos * powf(1e7f, -(j % 32) / 32.f), &sn, &cs);
    a = a * cs + (j < 32 ? -v[j + 32] : v[j - 32]) * sn;
  }
  dst[(Key ? first + r : r) * 128 + j] = a;
}

__global__ void qsa_score(QsaScratch *s, const float *keys, int pos) {
  int b = blockIdx.y, lane = threadIdx.x % 32;
  int g = blockIdx.x * 8 + threadIdx.x / 32;
  if (g >= (pos + b + 1) / 4)
    return;
  float score = 0;
  for (int h = 0; h < 4; ++h) {
    float dot = 0;
#pragma unroll
    for (int d = lane; d < 128; d += 32)
      dot = fmaf(s->query[b * 512 + h * 128 + d], keys[g * 128 + d], dot);
    score += fmaxf(sum32(dot), 0.f);
  }
  if (!lane)
    s->scores[b][g] = score * rsqrtf(128.f);
}

// One thread owns both members of a compare/exchange. Sort descending by
// packed (positive score, reverse index), then restore chronological order
// among winners to keep the attention accumulation in sequence order.
__device__ void qsa_sort(uint64_t *v, int count) {
  for (int span = 2; span <= count; span *= 2)
    for (int step = span / 2; step; step /= 2) {
      for (int p = threadIdx.x; p < count / 2; p += 256) {
        int i = 2 * p - (p & (step - 1));
        uint64_t a = v[i], b = v[i + step];
        if ((i & span) ? a > b : a < b) {
          v[i] = b;
          v[i + step] = a;
        }
      }
      __syncthreads();
    }
}
__global__ void qsa_select(QsaScratch *s, int pos) {
  int b = blockIdx.x, j = threadIdx.x, full = (pos + b + 1) / 4;
  auto out = s->groups[b];
  if (full <= 512) {
    for (int i = j; i <= full; i += 256)
      out[i] = i;
    return;
  }
  __shared__ uint64_t v[Pools];
  int count = 1024;
  while (count < full)
    count *= 2;
  for (int i = j; i < count; i += 256)
    v[i] = i < full ? (uint64_t(__float_as_uint(s->scores[b][i])) << 32) |
                          (Pools - i)
                    : 0;
  __syncthreads();
  qsa_sort(v, count);
  for (int i = j; i < 512; i += 256)
    v[i] = uint32_t(v[i]);
  __syncthreads();
  qsa_sort(v, 512);
  for (int i = j; i < 512; i += 256)
    out[i] = Pools - int(v[i]);
  if (!j)
    out[512] = full; // used only for the current incomplete group
}

static void qsa_pool(float *pooled, const float *raw, const float *kn, int pos,
                     int n) {
  // Rebuild every group whose last member is written, even on replay.
  // A stale speculative group stays invisible until it is closed again.
  int first = pos / 4, count = (pos + n) / 4 - first;
  if (count)
    qsa_rotate<true><<<count, 256>>>(pooled, raw, kn, first);
}
static void qsa_rank(QsaScratch *s, const float *pooled, const float *qn,
                     int pos, int n) {
  if (pos + n >= 2052) {
    qsa_rotate<false><<<4 * n, 256>>>(s->query, s->query, qn, pos);
    qsa_score<<<dim3(((pos + n) / 4 + 7) / 8, n), 256>>>(s, pooled, pos);
  }
  qsa_select<<<n, 256>>>(s, pos);
}
using QsaGroups = int[513];
static QsaGroups *qsa(QsaState *state, QsaWeights w, const float *x, int idx,
                      int pos, int n) {
  auto raw = state->raw[idx], pooled = state->pooled[idx];
  dense<30>(w.k, x, raw + pos * 128, n);
  qsa_pool(pooled, raw, (const float *)w.kn.p, pos, n);
  if (pos + n < 2052)
    return nullptr;
  auto s = &state->scratch;
  dense<30>(w.q, x, s->query, n);
  qsa_rank(s, pooled, (const float *)w.qn.p, pos, n);
  return s->groups;
}

// Host-only arguments for comparing the production selector to a CPU oracle.
extern "C" int qsa_test(const float *q, const float *k, const float *qn,
                        const float *kn, int pos, int *out) {
  if (!q || !k || !qn || !kn || !out || pos < 0 || pos >= Context)
    return -1;
  struct Test {
    QsaScratch s;
    float raw[Context * 128], pooled[Pools * 128], qn[128], kn[128];
  } *d = nullptr;
  if (hipMalloc(&d, sizeof(Test)) != hipSuccess)
    return -2;
  int n = pos + 1, groups[513];
  auto upload = [](float *dst, const float *src, int count) {
    return hipMemcpy(dst, src, count * sizeof(float), hipMemcpyHostToDevice) ==
           hipSuccess;
  };
  bool ok = upload(d->raw, k, n * 128) && upload(d->s.query, q, 512) &&
            upload(d->qn, qn, 128) && upload(d->kn, kn, 128);
  if (ok) {
    qsa_pool(d->pooled, d->raw, d->kn, 0, n);
    qsa_rank(&d->s, d->pooled, d->qn, pos, 1);
    ok = hipGetLastError() == hipSuccess &&
         hipMemcpy(groups, d->s.groups[0], sizeof(groups),
                   hipMemcpyDeviceToHost) == hipSuccess;
  }
  if (hipFree(d) != hipSuccess || !ok)
    return -3;
  int count = n < 2052 ? n : 2048 + n % 4;
  for (int i = 0; i < count; ++i)
    out[i] = groups[i / 4] * 4 + i % 4;
  return count;
}
