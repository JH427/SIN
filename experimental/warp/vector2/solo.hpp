#if !defined(SIN_FOUR) || !defined(SIN_QUAD) || !defined(SIN_JET) || !defined(SIN_BULK) || defined(SIN_VECTOR) || defined(SIN_EXPERT16)
#error "Use the dedicated Qwen4 vector2 build for SOLO descriptors"
#endif
// Five rows at most, eight distinct selections per row. The first slot
// for each expert builds two words; avoid a scan over 256 possible experts.
__global__ void solo_plan(const int *ids, int count, Plan *p) {
  __shared__ int a[40], used;
  int t = threadIdx.x;
  if (!t)
    used = 0;
  if (t < count)
    a[t] = ids[t];
  __syncthreads();
  if (t < count) {
    int expert = a[t];
    unsigned slots = 0, n = 0;
    for (int i = 0; i < count; ++i)
      if (a[i] == expert) {
        slots |= unsigned(i) << (6 * n);
        ++n;
      }
    if ((slots & 63) == unsigned(t)) {
      auto &job = p->jobs[atomicAdd(&used, 1)];
      job.expert = expert | (n << 8);
      job.n = slots;
    }
  }
  __syncthreads();
  if (!t)
    p->count = used;
}

// No second launch or host count read. Share down activations between
// adjacent rows, including the most frequent one-slot case.
template <int T, bool G, int Max>
__global__ void solo_run(const Plan *p, W w, W up, const float4 *x, float *y) {
  if (blockIdx.y >= p->count)
    return;
  const auto &desc = p->jobs[blockIdx.y];
  Job j{};
  j.expert = desc.expert & 255;
  j.n = desc.expert >> 8;
  j.slot[0] = desc.n & 63;
  if (j.n == 1) {
    if constexpr (G)
      apply<T, G, 1>(j, w, up, x, y);
    else
      routed<T, G, 2, 1>(j, w, up, x, y);
    return;
  }
#pragma unroll
  for (int i = 1; i < Max; ++i)
    j.slot[i] = (desc.n >> (6 * i)) & 63;
  if (j.n == 2)
    routed<T, G, G ? 1 : 2, 2>(j, w, up, x, y);
  else if constexpr (Max > 2)
    routed<T, G, G ? 1 : 2, Max>(j, w, up, x, y);
}
