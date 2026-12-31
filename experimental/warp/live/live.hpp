// Included inside hybrid_gpu only for the six-bank GHOST III lab.
// Recompute the ordered-set Logits 32K policy without copying scores to host.
constexpr int LiveK = 32768, Top = 8192, Tiles = Vocab / 256;
static_assert(Tiles * 256 == Vocab && Tiles <= 1024 &&
              FourContext + 1 + Top <= LiveK);
struct Live {
  unsigned key, rank, hist[256];
  unsigned mask[Vocab / 32], offsets[Tiles];
  int ids[LiveK], history[FourContext + 1];
};
extern "C" size_t live_bytes() { return sizeof(Live); }
__device__ inline unsigned live_key(float score) {
  unsigned u = score == 0 ? 0 : __float_as_uint(score);
  return u ^ (u >> 31 ? 0xffffffffu : 0x80000000u);
}
__global__ void live_init(Live *p) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i < Vocab / 32)
    p->mask[i] = 0;
  if (i < 256)
    p->hist[i] = 0;
  if (!i) {
    p->key = 0;
    p->rank = Top;
  }
}
// Descending radix select on FP32 keys, one-based rank within the surviving
// bin.
__global__ void live_hist(Live *p, const float *x, int shift) {
  __shared__ unsigned bins[256];
  int t = threadIdx.x;
  bins[t] = 0;
  __syncthreads();
  unsigned mask = shift == 24 ? 0 : ~0u << (shift + 8);
  for (int i = blockIdx.x * 256 + t; i < Vocab; i += 256 * gridDim.x) {
    unsigned key = live_key(x[i]);
    if ((key & mask) == p->key)
      atomicAdd(&bins[(key >> shift) & 255], 1u);
  }
  __syncthreads();
  if (bins[t])
    atomicAdd(&p->hist[t], bins[t]);
}
__global__ void live_choose(Live *p, int shift) {
  unsigned rank = p->rank;
  for (int i = 255; i >= 0; i--) {
    unsigned count = p->hist[i];
    p->hist[i] = 0;
    if (rank > count)
      rank -= count;
    else if (rank) {
      p->key |= unsigned(i) << shift;
      p->rank = rank;
      rank = 0;
    }
  }
}
// Inclusive scan within one 256-thread block.
__device__ inline unsigned live_scan(unsigned v) {
  __shared__ unsigned totals[8];
  int t = threadIdx.x, lane = t % 32, w = t / 32;
  for (int i = 1; i < 32; i *= 2) {
    unsigned a = __shfl_up(v, i, 32);
    if (lane >= i)
      v += a;
  }
  if (lane == 31)
    totals[w] = v;
  __syncthreads();
  for (int i = 0; i < w; i++)
    v += totals[i];
  __syncthreads();
  return v;
}
__global__ void live_ties(Live *p, const float *x) {
  int i = blockIdx.x * 256 + threadIdx.x;
  unsigned n = live_scan(live_key(x[i]) == p->key);
  if (threadIdx.x == 255)
    p->offsets[blockIdx.x] = n;
}
__global__ void live_offsets(Live *p) {
  unsigned sum = 0;
  for (int i = 0; i < Tiles; i++) {
    unsigned v = p->offsets[i];
    p->offsets[i] = sum;
    sum += v;
  }
}
__global__ void live_top(Live *p, const float *x) {
  int i = blockIdx.x * 256 + threadIdx.x;
  unsigned key = live_key(x[i]);
  unsigned ordinal = p->offsets[blockIdx.x] + live_scan(key == p->key);
  bool keep = key > p->key || (key == p->key && ordinal <= p->rank);
  unsigned bits = __ballot(keep);
  if (!(i % 32))
    p->mask[i / 32] = bits;
}
__global__ void live_history(Live *p, const int *history, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    unsigned id = history[i];
    if (id < Vocab)
      atomicOr(&p->mask[id / 32], 1u << (id % 32));
  }
}
__global__ void live_counts(Live *p) {
  int i = blockIdx.x * 256 + threadIdx.x;
  unsigned n = live_scan((p->mask[i / 32] >> (i % 32)) & 1);
  if (threadIdx.x == 255)
    p->offsets[blockIdx.x] = n;
}
// Include every selected ID plus the first K-selected unmarked IDs. Output
// in ascending ID order for contiguous reads and deterministic argmax ties.
__global__ void live_fill(Live *p) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  unsigned selected = (p->mask[i / 32] >> (i % 32)) & 1;
  unsigned before = p->offsets[blockIdx.x] + live_scan(selected) - selected;
  unsigned total = p->rank;
  unsigned free = LiveK - total;
  if (selected || i - before < free)
    p->ids[before + min(i - before, free)] = i;
}
__global__ void live_total(Live *p) {
  unsigned sum = 0;
  for (int i = 0; i < Tiles; i++) {
    unsigned v = p->offsets[i];
    p->offsets[i] = sum;
    sum += v;
  }
  p->rank = sum;
}
extern "C" int live_build(Live *p, const float *x, const int *history, int n) {
  if (!p || !x || !history || n < 1 || n > FourContext + 1)
    return -1;
  live_init<<<(Vocab / 32 + 255) / 256, 256>>>(p);
  for (int shift = 24; shift >= 0; shift -= 8) {
    live_hist<<<256, 256>>>(p, x, shift);
    live_choose<<<1, 1>>>(p, shift);
  }
  live_ties<<<Tiles, 256>>>(p, x);
  live_offsets<<<1, 1>>>(p);
  live_top<<<Tiles, 256>>>(p, x);
  live_history<<<(n + 255) / 256, 256>>>(p, history, n);
  live_counts<<<Tiles, 256>>>(p);
  live_total<<<1, 1>>>(p);
  live_fill<<<Tiles, 256>>>(p);
  return hipGetLastError() == hipSuccess ? 0 : -2;
}
extern "C" int live_read(Live *p, int *ids) {
  if (!p || !ids)
    return -1;
  return hipMemcpy(ids, p->ids, sizeof(p->ids), hipMemcpyDeviceToHost);
}
__global__ void live_rows(Memory *m, W output, const Live *p) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  auto row = output.p + size_t(p->ids[r]) * output.stride;
  auto a = (const float4 *)m->a;
  float s = 0;
  for (int j = lane; j < Width / 8; j += 32) {
    auto v = strip<8>(row, j);
    s = mac4(mac4(s, v.lo, a[v.i]), v.hi, a[v.j]);
  }
  s = sum32(s);
  if (!lane)
    m->logits[r] = s;
}
__global__ void live_map(Memory *m, const Live *p) {
  if (m->best[0] >= 0)
    m->best[0] = p->ids[m->best[0]];
}
static int live_head(Memory *m, W output, Live *p, bool margin, int *best) {
  live_rows<<<LiveK / 4, 128>>>(m, output, p);
  select_best<false><<<256, 256>>>(m->logits, LiveK, m->parts, m->best);
  select_best<true><<<1, 256>>>(nullptr, 0, m->parts, m->best);
  if (margin)
    gap<<<1, 256>>>(m->logits, LiveK, m->best);
  live_map<<<1, 1>>>(m, p);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpy(best, m->best, (1 + int(margin)) * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess)
    return -6;
  return best[0] >= 0 && best[0] < Vocab ? 0 : -7;
}

__global__ void live_record(Live *p, Inputs input, int pos, int n) {
  if (threadIdx.x < n)
    p->history[pos + threadIdx.x] = input.token[threadIdx.x];
}
