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
template <int T, bool GLU, int Max = 8>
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
    apply<T, GLU, Max>(job, w, up, x, y);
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

#ifdef SIN_QUAD
// For large batches, share each gathered activation across two GLU
// outputs or four down outputs. Ignore unused slots at the final store.
template <int T, bool G, int R, int N>
__device__ inline void routed(const Job &job, W w, W up, const float4 *x,
                              float *y) {
  constexpr int M = R * (G ? 2 : 1), K = G ? 2048 : 512;
  int lane = threadIdx.x % 32;
  int row = (blockIdx.x * 4 + threadIdx.x / 32) * R;
  float acc[M][N] = {};
  for (int j = lane; j < K / 8; j += 32) {
    Eight v[M];
#pragma unroll
    for (int r = 0; r < M; r++)
      v[r] = strip<T>((r >= R ? up.p : w.p) +
                          size_t(job.expert * w.rows + row + r % R) * w.stride,
                      j);
#pragma unroll
    for (int b = 0; b < N; b++) {
      auto p = x + (G ? job.slot[b] / 8 : job.slot[b]) * (K / 4);
      auto l = p[v[0].i], h = p[v[0].j];
#pragma unroll
      for (int r = 0; r < M; r++)
        acc[r][b] = mac4(mac4(acc[r][b], v[r].lo, l), v[r].hi, h);
    }
  }
#ifdef SIN_MOE_SCATTER
  // Adjacent outputs are gate/up partners. After bit reversal these
  // occupy lanes 16 apart. Every lane participates, including padding.
  if constexpr (M * N <= 32) {
    float flat[M * N];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int b = 0; b < N; ++b) {
        int j = (r * N + b) * (G ? 2 : 1);
        flat[j] = acc[r][b];
        if constexpr (G)
          flat[j + 1] = acc[r + R][b];
      }
    }
    unsigned k = owner32(lane), out = G ? k / 2 : k;
    float v = scatter32(flat, lane);
    if constexpr (G)
      v = v * sig(v) * __shfl_xor(v, 16, 32);
    int b = out % N;
    if (out < R * N && (!G || !(k & 1)) && b < job.n)
      y[job.slot[b] * w.rows + row + out / N] = v;
    return;
  }
#endif
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int b = 0; b < N; b++) {
      float s = sum32(acc[r][b]);
      if constexpr (G)
        s = s * sig(s) * sum32(acc[r + R][b]);
      if (!lane && b < job.n)
        y[job.slot[b] * w.rows + row + r] = s;
    }
  }
}
template <int T, bool G, int R>
__global__ void routepack(const Plan *plan, W w, W up, const float4 *x,
                          float *y) {
  if (blockIdx.y >= plan->count)
    return;
  Job job = plan->jobs[blockIdx.y];
  if (job.n <= 2)
    routed<T, G, R, 2>(job, w, up, x, y);
  else if (job.n <= 4)
    routed<T, G, R, 4>(job, w, up, x, y);
  else
    routed<T, G, R, 8>(job, w, up, x, y);
}
#endif
#ifdef SIN_SOLO
#include "../experimental/warp/vector2/solo.hpp"
#endif
#ifdef SIN_VECTOR
#include "../experimental/warp/vector.hpp"
#endif
template <int T, bool Glu>
static void dispatch_jobs(const Plan *plan, W w, W up, const float4 *x,
                          float *y, int count) {
#if defined(SIN_SPAN) || defined(SIN_QUAD)
#ifdef SIN_QUAD
#ifdef SIN_JET
  // Each token chooses distinct experts. With at most five tokens, no
  // expert can receive more than five assignments. Specialize before
  // dispatch so small jobs need not carry an eight-input branch.
#ifdef SIN_SOLO
  if (count <= 40) {
    dim3 grid(w.rows / (Glu ? 4 : 8), count);
    if (count <= 16)
      solo_run<T, Glu, 2><<<grid, 128>>>(plan, w, up, x, y);
    else if (count <= 32)
      solo_run<T, Glu, 4><<<grid, 128>>>(plan, w, up, x, y);
    else
      solo_run<T, Glu, 5><<<grid, 128>>>(plan, w, up, x, y);
    return;
  }
#endif
#ifdef SIN_VECTOR
  if (count <= 48) {
    small_launch<T, Glu, Glu ? 1 : 2>(plan, w, up, x, y, count);
    return;
  }
#endif
  if (count <= 40) {
    if (count <= 32)
      run<T, Glu, 4><<<dim3(w.rows / 4, count), 128>>>(plan, w, up, x, y);
    else
      run<T, Glu, 5><<<dim3(w.rows / 4, count), 128>>>(plan, w, up, x, y);
    return;
  }
#endif
  bool packed = count >= 128;
#endif
  // Sum of ceil(uses/Slots), at most Slots-1 unused lanes per expert.
  count =
      std::min(count, (count + 256 * (grouped::Slots - 1)) / grouped::Slots);
#endif
#ifdef SIN_QUAD
  if (packed) {
    constexpr int R = Glu ? 2 : 4;
    routepack<T, Glu, R>
        <<<dim3(w.rows / (4 * R), count), 128>>>(plan, w, up, x, y);
    return;
  }
#endif
#ifdef SIN_EXPERT16
  expert16<T, Glu><<<dim3(w.rows / 16, count), 32>>>(plan, w, up, x, y);
#else
  run<T, Glu><<<dim3(w.rows / 4, count), 128>>>(plan, w, up, x, y);
#endif
}
