// Lab only. Read the final mixed input of the vocabulary projection before
// the next target or predictor call reuses Memory::a. No runtime API change.
#include "../../hybrid/four.hip"

namespace hybrid_gpu {
extern "C" int ghost_read(FourState *state, int rows, float *host) {
  if (!state || !host || rows < 1 || rows > Rows)
    return -1;
  return hipMemcpy(host, state->m.a, size_t(rows) * Width * sizeof(float),
                   hipMemcpyDeviceToHost);
}
} // namespace hybrid_gpu
