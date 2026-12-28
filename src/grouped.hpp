#include "jobs.hpp"
namespace grouped {
template <int T, bool GLU, int B>
__device__ inline void apply(Job job, Tensor w, Tensor up, const float4 *x,
                             float *y) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
  int source = job.expert * w.rows + row;
  auto a = rowptr<T>(w, source);
  auto b = GLU ? rowptr<T>(up, source) : nullptr;
  float s[B] = {}, z[B] = {};
  constexpr int K = GLU ? 2048 : 768;
  for (int i = lane; i < K / 8; i += 32) {
    Eight v = decode8<T>(a, i), u;
    if constexpr (GLU)
      u = decode8<T>(b, i);
#pragma unroll
    for (int j = 0; j < B; j++) {
      // Partially filled jobs may contain old valid slots. Never store those.
      auto p = x + (GLU ? job.slot[j] / 8 : job.slot[j]) * (K / 4);
      float4 l = p[v.i], h = p[v.j];
      s[j] = mac4(mac4(s[j], v.lo, l), v.hi, h);
      if constexpr (GLU)
        z[j] = mac4(mac4(z[j], u.lo, l), u.hi, h);
    }
  }
#pragma unroll
  for (int j = 0; j < B; j++) {
    float val = warp(s[j]);
    if constexpr (GLU)
      val = warp(z[j]) * val / (1 + expf(-val));
    if (!lane && j < job.n)
      y[job.slot[j] * w.rows + row] = val;
  }
}
template <int T, bool GLU>
__global__ void run(const Plan *plan, Tensor w, Tensor up, const float4 *x,
                    float *y) {
  if (blockIdx.y >= plan->count)
    return;
  Job job = plan->jobs[blockIdx.y];
  if (job.n == 1)
    apply<T, GLU, 1>(job, w, up, x, y);
  else if (job.n == 2)
    apply<T, GLU, 2>(job, w, up, x, y);
  else
    apply<T, GLU, 4>(job, w, up, x, y);
}
} // namespace grouped
