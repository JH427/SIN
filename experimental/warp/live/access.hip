// Frozen single-input projection diagnostic. No SHNF mutation or disk cache.
#include "../../../hybrid/four.hip"
namespace hybrid_gpu {
__global__ void gather_q8(const Live *pool, W w, uint4 *packed) {
  constexpr int words = 2176 / 16;
  unsigned row = blockIdx.x;
  auto src = reinterpret_cast<const uint4 *>(w.p) + pool->ids[row] * words;
  for (int j = threadIdx.x; j < words; j += blockDim.x)
    packed[row * words + j] = src[j];
}
// 0: in-place indexed; 1: gather once then dense; 2: pre-gathered (not a
// deployable control; leaves out the cost of building the transient buffer).
extern "C" int access_run(FourState *s, const FourModel *model, Live *pool,
                          u8 *temp, int mode, int depth, int repeat) {
  if (!s || !model || !pool || !temp || mode < 0 || mode > 2 || depth < 1 ||
      depth > 4 || repeat < 1 || repeat > 100)
    return -1;
  W w = model->proposal, packed = w;
  if (w.kind != 8 || w.cols != 2048 || w.stride != 2176 || w.rows != Vocab)
    return -2;
  packed.p = temp;
  packed.rows = LiveK;
  for (int r = 0; r < repeat; r++) {
    if (mode == 1)
      gather_q8<<<LiveK, 128>>>(pool, w, reinterpret_cast<uint4 *>(temp));
    for (int j = 0; j < depth; j++) {
      if (!mode)
        live_rows<<<LiveK / 4, 128>>>(&s->m, w, pool);
      else
        dense<8>(packed, s->m.a, s->m.logits, 1);
    }
  }
  return hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess
             ? 0
             : -3;
}
} // namespace hybrid_gpu
