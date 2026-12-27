// SHNF v1 payload, either loaded directly or zipped from resident GGUF rows.
namespace shnf {
constexpr int D = 2048, R = 768, E = 128, K = 8, Row = D / 256 * 144;
constexpr size_t bytes = 2ull * R * E * Row;
__global__ void zip(const uint4 *gate, const uint4 *up, uint4 *dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int stride = Row / 16;
  if (i >= R * E * stride)
    return;
  int j = i + i / stride * stride;
  dst[j] = gate[i];
  dst[j + stride] = up[i];
}
__global__ void run(const u8 *weights, const int *ids, const float4 *x,
                    float *out) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, k = blockIdx.y,
      t = threadIdx.x % 32;
  auto p = weights + 2 * (ids[k] * R + r) * Row;
  x += (k / K) * (D / 4);
  float s = 0, z = 0;
#pragma unroll 2
  for (int j = t; j < D / 8; j += 32) {
    Eight a = decode8<12>(p, j), b = decode8<12>(p + Row, j);
    float4 l = x[a.i], h = x[a.j];
    s = mac4(mac4(s, a.lo, l), a.hi, h);
    z = mac4(mac4(z, b.lo, l), b.hi, h);
  }
  s = warp(s);
  z = warp(z);
  if (!t)
    out[k * R + r] = z * s / (1 + expf(-s));
}
} // namespace shnf
