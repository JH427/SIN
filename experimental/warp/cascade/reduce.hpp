// Each step assigns even outputs to the lower partner and odd outputs to
// the upper partner. Both partners participate even for an unpaired tail.
// Bit-reversed lane ownership lets us write directly without a gather.
template <int Step = 16, int N>
__device__ __forceinline__ float scatter32(const float (&a)[N], unsigned lane) {
  if constexpr (Step == 0) {
    static_assert(N == 1);
    return a[0];
  } else {
    float next[(N + 1) / 2];
    bool high = lane & Step;
#pragma unroll
    for (int i = 0; i < (N + 1) / 2; ++i) {
      float even = a[2 * i], odd = 2 * i + 1 < N ? a[2 * i + 1] : 0.f;
      float peer = __shfl_xor(high ? even : odd, Step, 32);
      next[i] = high ? peer + odd : even + peer;
    }
    return scatter32<Step / 2>(next, lane);
  }
}
__device__ __forceinline__ unsigned owner32(unsigned lane) {
  return __brev(lane) >> 27;
}
