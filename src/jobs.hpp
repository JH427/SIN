#pragma once
// partition token/rank slots by expert. No host synchronization,
// no approximation. Original slot numbers determine both stores and reduction.
namespace grouped {
struct Job {
  int expert, n, slot[4];
};
struct Plan {
  int count;
  Job jobs[256];
};
// One warp per 32 experts. Each expert can occur at most once per token.
__global__ void schedule(const int *ids, int count, Plan *plan,
                         int experts = 128) {
  __shared__ int selectors[256], used;
  int t = threadIdx.x;
  if (!t)
    used = 0;
  if (t < count)
    selectors[t] = ids[t];
  __syncthreads();
  if (t < experts) {
    Job job{};
    job.expert = t;
    for (int j = 0; j < count; j++) {
      if (selectors[j] == t) {
        job.slot[job.n++] = j;
        if (job.n == 4) {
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
