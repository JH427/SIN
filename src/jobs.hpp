#pragma once
// partition token/rank slots by expert. No host synchronization,
// no approximation. Original slot numbers determine both stores and reduction.
namespace grouped {
#ifdef SIN_SPAN
#ifdef SIN_EXPERT16
constexpr int Slots = 16;
#else
constexpr int Slots = 8;
#endif
constexpr int Capacity = 4096;
#elif defined(SIN_BULK)
constexpr int Slots = 8, Capacity = 1024;
#else
constexpr int Slots = 4, Capacity = 256;
#endif
struct Job {
  int expert, n, slot[Slots];
};
struct Plan {
  int count;
  Job jobs[Capacity];
};
// One warp per 32 experts. Each expert can occur at most once per token.
__global__ void schedule(const int *ids, int count, Plan *plan,
                         int experts = 128) {
  __shared__ int selectors[Capacity], used;
  int t = threadIdx.x;
  if (!t)
    used = 0;
  for (int i = t; i < count; i += blockDim.x)
    selectors[i] = ids[i];
  __syncthreads();
  if (t < experts) {
    Job job{};
    job.expert = t;
    for (int j = 0; j < count; j++) {
      if (selectors[j] == t) {
        job.slot[job.n++] = j;
        if (job.n == Slots) {
          plan->jobs[atomicAdd(&used, 1)] = job;
          job.n = 0;
        }
      }
    }
    if (job.n)
      plan->jobs[atomicAdd(&used, 1)] = job;
  }
  __syncthreads();
  if (!t)
    plan->count = used;
}
} // namespace grouped
