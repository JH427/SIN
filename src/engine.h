#pragma once
#include <stddef.h>
#include <stdint.h>
// Initial dense Llama profile. All dimensions verified before any dispatch.
enum {
  D = 64,
  F = 172,
  KV = 32,
  L = 5,
  H = 8,
  HD = 8,
  V = 512,
  CTX = 2048,
  MAX_IMAGE = 8 * 1024 * 1024,
  N_SHAPES = 5
};
typedef struct {
  const float *an, *q, *k, *v, *o, *fn, *gate, *up, *down;
} Layer;
typedef struct {
  unsigned char *image;
  size_t size;
  const float *embedding, *norm, *output;
  Layer layer[L];
  float eps, score[V];
  char token[V][64];
} Model;
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Gpu Gpu;
Gpu *gpu_open(const void *image, size_t bytes, int mode);
int gpu_mv(Gpu *, size_t offset, const float *x, float *y, int rows, int cols);
void gpu_close(Gpu *);
#ifdef __cplusplus
}
#endif
#ifndef __cplusplus
int model_read(Model *, const char *path);
int tokenize(const Model *, const unsigned char *s, size_t n, int ids[CTX]);
void gcc_dense(const float *, const float *, float *, int, int);
void clang_dense(const float *, const float *, float *, int, int);
typedef struct {
  const Model *m;
  int worker, fd;
  Gpu *gpu[3];
  int choice[N_SHAPES];
} Plan;
int plan_open(Plan *, const Model *, const char *mode);
int project(Plan *, const float *w, const float *x, float *y, int rows,
            int cols);
void plan_close(Plan *);
#endif
