#include "engine.h"
#include "sin.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  float keys[L][CTX][KV], values[L][CTX][KV];
  float x[D], a[D], q[D], att[D], gate[F], up[F], scores[CTX], logits[V];
} State;
static void norm(float *a, const float *x, const float *w, float eps) {
  float s = 0;
  for (int i = 0; i < D; i++)
    s += x[i] * x[i];
  float scale = 1 / sqrtf(s / D + eps);
  for (int i = 0; i < D; i++)
    a[i] = x[i] * scale * w[i];
}
static void rope(float *x, int n, int pos) {
  for (int j = 0; j < n; j += 2) {
    float theta = pos * powf(10000.f, -(float)(j % HD) / HD);
    float c = cosf(theta), s = sinf(theta), u = x[j], v = x[j + 1];
    x[j] = u * c - v * s;
    x[j + 1] = u * s + v * c;
  }
}
static void attention(State *s, int layer, int pos) {
  for (int h = 0; h < H; h++) {
    int kv = h / (D / KV) * HD;
    float *q = s->q + h * HD, *z = s->att + h * HD;
    float max = -INFINITY, sum = 0;
    for (int t = 0; t <= pos; t++) {
      const float *k = s->keys[layer][t] + kv;
      float dot = 0;
      for (int j = 0; j < HD; j++)
        dot += k[j] * q[j];
      s->scores[t] = dot / sqrtf(HD);
      max = fmaxf(max, s->scores[t]);
    }
    for (int t = 0; t <= pos; t++) {
      s->scores[t] = expf(s->scores[t] - max);
      sum += s->scores[t];
    }
    memset(z, 0, HD * sizeof(float));
    for (int t = 0; t <= pos; t++) {
      float p = s->scores[t] / sum;
      const float *v = s->values[layer][t] + kv;
      for (int j = 0; j < HD; j++)
        z[j] += p * v[j];
    }
  }
}
static int step(Plan *p, State *s, int token, int pos, bool logits) {
  const Model *m = p->m;
  memcpy(s->x, m->embedding + token * D, sizeof s->x);
  for (int i = 0; i < L; i++) {
    const Layer *l = m->layer + i;
    float *k = s->keys[i][pos], *v = s->values[i][pos];
    norm(s->a, s->x, l->an, m->eps);
    if (project(p, l->q, s->a, s->q, D, D) ||
        project(p, l->k, s->a, k, KV, D) || project(p, l->v, s->a, v, KV, D))
      return -1;
    rope(s->q, D, pos);
    rope(k, KV, pos);
    attention(s, i, pos);
    if (project(p, l->o, s->att, s->a, D, D))
      return -1;
    for (int j = 0; j < D; j++)
      s->x[j] += s->a[j];
    norm(s->a, s->x, l->fn, m->eps);
    if (project(p, l->gate, s->a, s->gate, F, D) ||
        project(p, l->up, s->a, s->up, F, D))
      return -1;
    for (int j = 0; j < F; j++)
      s->gate[j] = s->gate[j] / (1 + expf(-s->gate[j])) * s->up[j];
    if (project(p, l->down, s->gate, s->a, D, F))
      return -1;
    for (int j = 0; j < D; j++)
      s->x[j] += s->a[j];
  }
  if (!logits)
    return 0;
  norm(s->a, s->x, m->norm, m->eps);
  if (project(p, m->output, s->a, s->logits, V, D))
    return -1;
  int best = 0;
  for (int i = 0; i < V; i++) {
    if (!isfinite(s->logits[i]))
      return -1;
    if (s->logits[i] > s->logits[best])
      best = i;
  }
  return best;
}
static void emit(const Model *m, int id) {
  if (id < 3)
    return;
  if (id < 259) {
    int c = id - 3;
    if (c == '\n' || c == '\t' || (c >= 32 && c != 127))
      putchar(c);
    return;
  }
  const char *s = m->token[id];
  while (*s) {
    if (!strncmp(s, "▁", 3)) {
      putchar(' ');
      s += 3;
    } else {
      unsigned char c = *s++;
      if (c >= 32 && c != 127)
        putchar(c);
    }
  }
}
int32_t wf_generate_v1(const uint8_t *file, size_t length,
                       const uint8_t *prompt, size_t n, uint32_t limit,
                       const uint8_t *backend, size_t len) {
  char path[4096], mode[16];
  if (!file || !length || length >= sizeof path || memchr(file, 0, length) ||
      !backend || !len || len >= sizeof mode || memchr(backend, 0, len) ||
      !limit || limit > CTX || (!prompt && n) || n > CTX - 2)
    return WF_INVALID;
  memcpy(path, file, length);
  path[length] = 0;
  memcpy(mode, backend, len);
  mode[len] = 0;
  Model m = {0};
  Plan p = {0};
  State *s = NULL;
  int ids[CTX], result = WF_INVALID;
  if (model_read(&m, path))
    goto done;
  int count = tokenize(&m, prompt, n, ids);
  if (count < 1 || count + limit - 1 > CTX) {
    fprintf(stderr, "Context exceeds 2048 positions\n");
    goto done;
  }
  result = WF_BACKEND;
  if (plan_open(&p, &m, mode))
    goto done;
  s = calloc(1, sizeof *s);
  if (!s)
    goto done;
  int next = 0;
  for (int pos = 0; pos < count; pos++) {
    next = step(&p, s, ids[pos], pos, pos == count - 1);
    if (next < 0)
      goto done;
  }
  int generated[CTX], num = 0;
  for (uint32_t t = 0; t < limit; t++) {
    generated[num++] = next;
    if (next == 2)
      break;
    emit(&m, next);
    fflush(stdout);
    if (t + 1 < limit) {
      next = step(&p, s, next, count + t, true);
      if (next < 0)
        goto done;
    }
  }
  putchar('\n');
  fflush(stdout);
  fprintf(stderr, "prompt=%d generated IDs:", count);
  for (int i = 0; i < num; i++)
    fprintf(stderr, " %d", generated[i]);
  fputc('\n', stderr);
  result = WF_OK;
done:
  plan_close(&p);
  free(s);
  free(m.image);
  return result;
}
