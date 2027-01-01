// Same strip order, FMA chain and wave reduction as gemv. Each wave
// shares every activation load across R outputs. Grid Y selects a disjoint
// group of N input positions; the original Twin27 dispatch uses Y=1.
template <int T, int N, bool Glu, int R = 2>
__global__ void shared_outputs(W w, W up, const float4 *x, float *y) {
  constexpr int Streams = Glu ? 2 * R : R;
  int group = blockIdx.y, tile = blockIdx.x;
#ifdef SIN_STRIPE
  // Visit the prompt subtiles of a Q8 weight tile consecutively. Neither
  // lane assignments nor reduction order change. Only the R=4 grid flips.
  if constexpr (T == 8 && N == 8 && R == 4 && !Glu) {
    group = blockIdx.x;
    tile = blockIdx.y;
  }
#endif
  x += group * N * w.cols / 4;
  y += group * N * w.rows;
  int lane = threadIdx.x % 32;
  int row = R * (tile * (blockDim.x / 32) + threadIdx.x / 32);
  if (row >= w.rows)
    return;
  float acc[Streams][N] = {};
  for (int j = lane; j < w.cols / 8; j += 32) {
    Eight strips[Streams];
#pragma unroll
    for (int r = 0; r < Streams; r++)
      strips[r] = strip<T>(
          (r >= R ? up.p : w.p) + size_t(row + r % R) * w.stride, j, w.cols);
#pragma unroll
    for (int b = 0; b < N; b++) {
      auto l = x[b * w.cols / 4 + strips[0].i],
           h = x[b * w.cols / 4 + strips[0].j];
#pragma unroll
      for (int r = 0; r < Streams; r++)
        acc[r][b] = mac4(mac4(acc[r][b], strips[r].lo, l), strips[r].hi, h);
    }
  }
#if defined(SIN_CASCADE) || defined(SIN_SCATTER_WIDE)
#if defined(SIN_EVOLVE12) || defined(SIN_BREEZE)
  constexpr bool scatter = (R == 4 || R == 2) && N == 8;
#elif defined(SIN_SCATTER_WIDE)
  constexpr bool scatter = R == 4 && N == 8;
#else
  constexpr bool scatter = R == 2 && N >= 6;
#endif
  if constexpr (T == 8 && !Glu && scatter) {
    float flat[R * N];
#pragma unroll
    for (int i = 0; i < R * N; i++)
      flat[i] = acc[i / N][i % N];
    float s = scatter32(flat, lane);
    unsigned k = owner32(lane);
    if (k < R * N)
      y[(k % N) * w.rows + row + k / N] = s;
    return;
  }
#endif
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int b = 0; b < N; b++) {
      float s = sum32(acc[r][b]);
      if constexpr (Glu)
        s = s * sig(s) * sum32(acc[r + R][b]);
      if (!lane)
        y[b * w.rows + row + r] = s;
    }
  }
}
