// Offline Qwen3.6 head sensitivity. Represent SH4/6 in expanded Q8 slots so
// the stock dot product (including rounding order) is held constant.
#include "../../hybrid/pipeline.hip"
namespace hybrid_gpu {
__global__ void simulate(const u8 *src, u8 *dst, int limit) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= Vocab * 64)
    return;
  src += i * 34;
  dst += i * 34;
  float scale = h(src), peak = 0;
  for (int j = 0; j < 32; j++)
    peak = fmaxf(peak, fabsf(scale * int(int8_t(src[j + 2]))));
  __half d = __float2half_rn(peak / limit);
  *reinterpret_cast<__half *>(dst) = d;
  float step = __half2float(d);
  for (int j = 0; j < 32; j++) {
    float v = scale * int(int8_t(src[j + 2]));
    int code = step ? int(rintf(v / step)) : 0;
    dst[j + 2] = u8(min(limit, max(-limit, code)));
  }
}
extern "C" int shadow_init(const u8 *src, u8 *dst, int bits) {
  if (!src || !dst || (bits != 4 && bits != 6))
    return -1;
  simulate<<<Vocab / 4, 256>>>(src, dst, (1 << (bits - 1)) - 1);
  return hipGetLastError();
}
extern "C" int shadow_eval(Memory *m, const u8 *weights, int rows,
                           float *result) {
  if (!m || !weights || !result || rows < 1 || rows > 16)
    return -1;
  W w{weights, 8, 2048, Vocab, 2176};
  dense<8>(w, m->a, m->logits, rows);
  return pipeline_logits(m, rows, result);
}
} // namespace hybrid_gpu
