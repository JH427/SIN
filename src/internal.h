#pragma once
#include "sin.h"
#ifdef __cplusplus
extern "C" {
#endif
#define WF_ARGS                                                                \
  const uint8_t *q, const float *x, float *y, uint32_t rows, uint32_t cols
int32_t wf_gcc(WF_ARGS);
int32_t wf_clang(WF_ARGS);
int32_t wf_hip(WF_ARGS);
#ifdef __cplusplus
}
#endif
