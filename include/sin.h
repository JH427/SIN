#ifndef SIN_H
#define SIN_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define WF_ABI 1u
enum { WF_GCC = 1, WF_CLANG = 2, WF_HIP = 3 };
enum { WF_Q4_K = 1, WF_F32 = 2 };
enum {
  WF_OK = 0,
  WF_INVALID = 1,
  WF_SIZE = 2,
  WF_OVERLAP = 3,
  WF_BACKEND = 4,
  WF_DEVICE = 5,
  WF_HIP_ERROR = 1000
};
// V1: dense row-major host storage. Sizes must match exactly. X and Y are
// column vectors. The caller owns all memory and grants exclusive Y access
// until return. No pointers retained. HIP errors return 1000 + hipError_t.
typedef struct {
  void *data;
  uint64_t bytes;
  uint32_t rows, cols, dtype, reserved;
} wf_tensor_v1;
uint32_t wf_abi(void);
// Single-owner, calling thread stays on the same HIP device. Fill Q4_K and
// activations through these borrowed host views only BETWEEN blocking runs.
// All three views become invalid when the session is closed.
typedef struct wf_session wf_session;
int32_t wf_mapped_open_v1(uint32_t rows, uint32_t cols, wf_session **session,
                          uint8_t **weights, float **input, float **output);
int32_t wf_mapped_run_v1(wf_session *session);
int32_t wf_mapped_close_v1(wf_session *session);
// CLI generation: prints text to stdout and per-shape timings/IDs to stderr.
int32_t wf_generate_v1(const uint8_t *file, size_t length,
                       const uint8_t *prompt, size_t n, uint32_t limit,
                       const uint8_t *backend, size_t len);
int32_t wf_matvec_v1(uint32_t backend, const wf_tensor_v1 *weights,
                     const wf_tensor_v1 *x, const wf_tensor_v1 *y);
// Slice adapter for Blood: lengths are element counts, not byte counts.
int32_t wf_q4k_v1(uint32_t backend, const uint8_t *q, size_t bytes,
                  const float *x, size_t cols, float *y, size_t rows);
#ifdef __cplusplus
}
#endif
#endif
