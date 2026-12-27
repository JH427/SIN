#pragma once
#include <stdint.h>
#include <string.h>
static inline float fp(const uint8_t *p) {
  _Float16 h;
  memcpy(&h, p, 2);
  return h;
}
