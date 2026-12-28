// Two output rows share each input load. Keep the same strip order, FMA
// chain and wave reduction as gemv. Only for 27B K-quants, all rows even.
template <int T, int N, bool Glu>
__global__ void two_outputs(W w, W up, const float4 *x, float *y) {
  constexpr int Streams = Glu ? 4 : 2;
  int lane = threadIdx.x % 32;
  int row = 2 * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
  if (row >= w.rows)
    return;
  float acc[Streams][N] = {};
  for (int j = lane; j < w.cols / 8; j += 32) {
    Eight strips[Streams];
#pragma unroll
    for (int r = 0; r < Streams; r++)
      strips[r] =
          strip<T>((r >= 2 ? up.p : w.p) + size_t(row + r % 2) * w.stride, j);
#pragma unroll
    for (int b = 0; b < N; b++) {
      auto l = x[b * w.cols / 4 + strips[0].i],
           h = x[b * w.cols / 4 + strips[0].j];
#pragma unroll
      for (int r = 0; r < Streams; r++)
        acc[r][b] = mac4(mac4(acc[r][b], strips[r].lo, l), strips[r].hi, h);
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
#pragma unroll
    for (int b = 0; b < N; b++) {
      float s = sum32(acc[r][b]);
      if constexpr (Glu)
        s = s * sig(s) * sum32(acc[r + 2][b]);
      if (!lane)
        y[b * w.rows + row + r] = s;
    }
  }
}
