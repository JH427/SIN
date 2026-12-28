#pragma once

// Conventional Qwen3, wave32. Same grid and 256 threads as batch.hpp.
namespace online {
__global__ void attention(const float *q, const float *keys, const float *vals,
                          float *out, Config c, const Input *in) {
  constexpr int waves = 8, tile = 4;
  static_assert(HD == 128);
  int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
  int lane = t % 32, wave = t / 32, n = in->pos + b + 1;
  int off = (b * c.h + h) * HD, group = h / (c.h / c.kv), stride = c.kv * HD;
  q += off;
  out += off;
  keys += group * HD;
  vals += group * HD;

  // Each wave owns every eighth key, keeping its own softmax state. No
  // workgroup barriers in the scan. Broadcast lane zero's reduced Q.K.
  float4 acc = {};
  float mx = -INFINITY, sum = 0;
  for (int start = wave; start < n; start += waves * tile) {
    float scores[tile], next = mx;
#pragma unroll
    for (int r = 0; r < tile; r++) {
      int j = start + r * waves;
      float s = -INFINITY;
      if (j < n) {
        float dot = 0;
#pragma unroll
        for (int i = lane; i < HD; i += 32)
          dot += q[i] * keys[j * stride + i];
        s = __shfl(warp(dot) * 0.08838834764831845f, 0, 32);
      }
      scores[r] = s;
      next = fmaxf(next, s);
    }
    // The first key of every visited tile is valid, even at the tail.
    float scale = expf(mx - next);
    mx = next;
    sum *= scale;
    acc.x *= scale;
    acc.y *= scale;
    acc.z *= scale;
    acc.w *= scale;
#pragma unroll
    for (int r = 0; r < tile; r++) {
      int j = start + r * waves;
      if (j < n) {
        float4 a = ((const float4 *)(vals + j * stride))[lane];
        float p = expf(scores[r] - mx);
        sum += p;
        acc.x += p * a.x;
        acc.y += p * a.y;
        acc.z += p * a.z;
        acc.w += p * a.w;
      }
    }
  }

  // Align all eight numerators and denominators to the same maximum.
  // n >= 1, so even an empty wave gets a well-defined zero multiplier.
  float global_max = reduce<256, true>(mx);
  float scale = expf(mx - global_max);
  __shared__ float partial[waves][HD], mass[waves];
  if (!lane)
    mass[wave] = sum * scale;
  partial[wave][4 * lane] = acc.x * scale;
  partial[wave][4 * lane + 1] = acc.y * scale;
  partial[wave][4 * lane + 2] = acc.z * scale;
  partial[wave][4 * lane + 3] = acc.w * scale;
  __syncthreads();
  if (t < HD) {
    float num = 0, den = 0;
    for (int i = 0; i < waves; i++) {
      num += partial[i][t];
      den += mass[i];
    }
    out[t] = num / den;
  }
}
} // namespace online
