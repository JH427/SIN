#pragma once
static_assert(grouped::Slots >= 6);
// One thread per selected slot. The earliest occurrence owns its group.
__global__ void compact48(const int *ids, int count, grouped::Plan *plan) {
  __shared__ int a[48], used;
  int t = threadIdx.x;
  if (!t)
    used = 0;
  if (t < count)
    a[t] = ids[t];
  __syncthreads();
  if (t < count) {
    int expert = a[t];
    unsigned long long mask = 0;
    for (int i = 0; i < count; i++)
      if (a[i] == expert)
        mask |= 1ull << i;
    if (__ffsll(mask) == t + 1) {
      grouped::Job j{};
      j.expert = expert;
      while (mask) {
        j.slot[j.n++] = __ffsll(mask) - 1;
        mask &= mask - 1;
      }
      plan->jobs[atomicAdd(&used, 1)] = j;
    }
  }
  __syncthreads();
  if (!t)
    plan->count = used;
}

// R=1: exact multiplicity through 3 and bounded tail. R=2: two rows per wave.
template <int T, bool G, int R, int B>
__device__ inline void vjob(const Job &j, W w, W u, const float4 *x, float *y) {
  if constexpr (R == 1)
    apply<T, G, B>(j, w, u, x, y);
  else
    routed<T, G, R, B>(j, w, u, x, y);
}
template <int T, bool G, int R, int Max>
__global__ void small_union(const Plan *p, W w, W u, const float4 *x,
                            float *y) {
  if (blockIdx.y >= p->count)
    return;
  const auto &j = p->jobs[blockIdx.y];
  if (j.n == 1)
    vjob<T, G, R, 1>(j, w, u, x, y);
  else if (j.n == 2)
    vjob<T, G, R, 2>(j, w, u, x, y);
  else if constexpr (Max >= 3) {
    if (j.n == 3)
      vjob<T, G, R, 3>(j, w, u, x, y);
    else if constexpr (Max >= 4) {
      if (j.n == 4)
        vjob<T, G, R, 4>(j, w, u, x, y);
      else if constexpr (Max > 4)
        vjob<T, G, R, 6>(j, w, u, x, y);
    }
  }
}
template <int T, bool G, int R>
static void small_launch(const Plan *p, W w, W u, const float4 *x, float *y,
                         int count) {
  dim3 grid(w.rows / (4 * R), count);
  if (count <= 16)
    small_union<T, G, R, 2><<<grid, 128>>>(p, w, u, x, y);
  else if (count <= 32)
    small_union<T, G, R, 4><<<grid, 128>>>(p, w, u, x, y);
  else
    small_union<T, G, R, 6><<<grid, 128>>>(p, w, u, x, y);
}
