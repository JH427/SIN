// Proposal-only recall. Each of the target argmax's 256 first-stage
// blocks already names one winner. Retain a ring of these ids on device;
// never read selected rows instead of the full target head. Rejected rows
// may suggest candidates too, but carry no logits or decoder state forward.
constexpr int RecallBit = 4;
extern "C" int pipeline_recall_slots() { return RecallSlots; }
__global__ void collect_candidates(Memory *m, int pos) {
  int x = threadIdx.x, b = blockIdx.x, id = m->parts[b * 256 + x].index;
  m->recent[((pos + b) % RecallRows) * 256 + x] =
      (id >= 0 && id < Vocab) ? id : 0;
}
__device__ inline int proposal_id(const int *recent, int prefix, int r) {
  return r < prefix ? r : recent[r - prefix];
}
#ifdef SIN_DRAFT6
#include "../experimental/forge/draft6.hpp"
#endif
// Match gemv's packed dot order. Only one hidden row is scored per draft.
template <int T>
__global__ void proposal_rows(Memory *m, W output, int prefix) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= prefix + RecallSlots)
    return;
  auto p = output.p + size_t(proposal_id(m->recent, prefix, r)) * output.stride;
  auto a = (const float4 *)m->a;
  float s = 0;
  for (int j = lane; j < Width / 8; j += 32) {
    auto v = strip<T>(p, j);
    s = mac4(mac4(s, v.lo, a[v.i]), v.hi, a[v.j]);
  }
  s = sum32(s);
  if (!lane)
    m->logits[r] = s;
}
__global__ void map_proposal(Memory *m, int prefix) {
  int id = m->best[0];
  if (id >= prefix)
    m->best[0] = m->recent[id - prefix];
}
// Repeated winners can appear in several slots and in the fixed prefix.
// Exclude every copy of the same token from the runner-up calculation.
__global__ void recall_gap(Memory *m, int prefix) {
  int i = threadIdx.x, w = m->best[0];
  if (w < 0)
    return;
  int id = proposal_id(m->recent, prefix, w);
  float v = -INFINITY;
  for (int j = i; j < prefix + RecallSlots; j += 256)
    if (proposal_id(m->recent, prefix, j) != id)
      v = fmaxf(v, m->logits[j]);
  for (int d = 16; d; d /= 2)
    v = fmaxf(v, __shfl_xor(v, d, 32));
  __shared__ float wave[8];
  if (i % 32 == 0)
    wave[i / 32] = v;
  __syncthreads();
  if (!i) {
    for (int k = 1; k < 8; k++)
      v = fmaxf(v, wave[k]);
    m->best[1] = __float_as_int(m->logits[w] - v);
  }
}
static int recall_head(Memory *m, W output, int prefix, bool margin,
                       int *best) {
  int n = prefix + RecallSlots;
#ifdef SIN_DRAFT6
  if (output.kind == 106)
    proposal6<<<(n + 3) / 4, 128>>>(m, output, prefix);
  else
#endif
#ifdef SIN_WAVE32
      if (output.kind == 108)
    proposal_rows<108><<<(n + 3) / 4, 128>>>(m, output, prefix);
  else
#endif
      if (output.kind == 8)
    proposal_rows<8><<<(n + 3) / 4, 128>>>(m, output, prefix);
#ifdef SIN_DENSE27
  else if (output.kind == 14)
    proposal_rows<14><<<(n + 3) / 4, 128>>>(m, output, prefix);
#endif
  else
    return -1;
  select_best<false><<<256, 256>>>(m->logits, n, m->parts, m->best);
  select_best<true><<<1, 256>>>(nullptr, 0, m->parts, m->best);
  if (margin)
    recall_gap<<<1, 256>>>(m, prefix);
  map_proposal<<<1, 1>>>(m, prefix);
  if (hipGetLastError() != hipSuccess ||
      hipMemcpy(best, m->best, (1 + int(margin)) * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess)
    return -2;
  return best[0] >= 0 && best[0] < Vocab ? 0 : -3;
}
