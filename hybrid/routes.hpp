#pragma once
using grouped::Job;
using grouped::Plan;
template <int T, bool GLU, int B>
__device__ inline void apply(Job job, W w, W up, const float4 *x, float *y) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
  int source = job.expert * w.rows + row;
  auto a = w.p + size_t(source) * w.stride;
  auto b = GLU ? up.p + size_t(source) * up.stride : nullptr;
  float s[B] = {}, z[B] = {};
  constexpr int K = GLU ? 2048 : 512;
  for (int i = lane; i < K / 8; i += 32) {
    Eight v = strip<T>(a, i), u;
    if constexpr (GLU)
      u = strip<T>(b, i);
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
    float val = sum32(s[j]);
    if constexpr (GLU)
      val = val * sig(val) * sum32(z[j]);
    if (!lane && j < job.n)
      y[job.slot[j] * w.rows + row] = val;
  }
}
template <int T, bool GLU>
__global__ void run(const Plan *plan, W w, W up, const float4 *x, float *y) {
  if (blockIdx.y >= plan->count)
    return;
  Job job = plan->jobs[blockIdx.y];
  if (job.n == 1)
    apply<T, GLU, 1>(job, w, up, x, y);
  else if (job.n == 2)
    apply<T, GLU, 2>(job, w, up, x, y);
#ifdef SIN_BULK
  else if (job.n > 4)
    apply<T, GLU, 8>(job, w, up, x, y);
#endif
  else
    apply<T, GLU, 4>(job, w, up, x, y);
}

#ifdef SIN_EXPERT16
// One wave per 16 outputs. Gather rows via the route plan and scatter
// back to token/rank slots so the FP32 reduction order is unchanged.
template <int T, bool Glu>
__global__ void expert16(const Plan *plan, W w, W up, const float4 *x,
                         float *y) {
  if (blockIdx.y >= plan->count)
    return;
  static_assert(grouped::Slots == 16);
  auto &job = plan->jobs[blockIdx.y];
  int lane = threadIdx.x % 16;
  int slot = job.slot[lane < job.n ? lane : 0];
  auto data = x + (Glu ? slot / 8 : slot) * (w.cols / 4);
  w.p += size_t(job.expert) * w.rows * w.stride;
  if constexpr (Glu)
    up.p += size_t(job.expert) * up.rows * up.stride;
  __shared__ Half4 panel[Plane * Planes * (Glu ? 2 : 1)];
  auto out = project_panel<T, Glu, 1>(w, up, data, panel);
  for (int i = 0; i < 8; i++) {
    int j = 2 * i + threadIdx.x / 16;
    if (j < job.n) {
      y[job.slot[j] * w.rows + blockIdx.x * 16 + lane] = out[i];
    }
  }
}
#endif

template <int T, bool Glu>
static void dispatch_jobs(const Plan *plan, W w, W up, const float4 *x,
                          float *y, int count) {
#ifdef SIN_SPAN
  // Sum of ceil(uses/Slots), at most Slots-1 unused lanes per expert.
  count =
      std::min(count, (count + 256 * (grouped::Slots - 1)) / grouped::Slots);
#endif
#ifdef SIN_EXPERT16
  expert16<T, Glu><<<dim3(w.rows / 16, count), 32>>>(plan, w, up, x, y);
#else
  run<T, Glu><<<dim3(w.rows / 4, count), 128>>>(plan, w, up, x, y);
#endif
}
