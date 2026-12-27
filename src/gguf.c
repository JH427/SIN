#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Bounded little-endian GGUF v3 reader. Reject unknown metadata/types rather
// than accidentally accepting a different tokenizer, RoPE or tensor layout.
typedef struct {
  const unsigned char *p;
  size_t left;
} Reader;
static bool take(Reader *r, void *out, size_t n) {
  if (n > r->left)
    return false;
  memcpy(out, r->p, n);
  r->p += n;
  r->left -= n;
  return true;
}
#define GET(r, x) take(r, &(x), sizeof(x))
static bool text(Reader *r, char *out, size_t cap) {
  uint64_t n;
  if (!GET(r, n) || !n || n >= cap || !take(r, out, n) || memchr(out, 0, n))
    return false;
  out[n] = 0;
  return true;
}
static const struct {
  const char *key;
  uint32_t val;
} nums[] = {{"tokenizer.ggml.unknown_token_id", 0},
            {"tokenizer.ggml.bos_token_id", 1},
            {"tokenizer.ggml.eos_token_id", 2},
            {"tokenizer.ggml.seperator_token_id", UINT32_MAX},
            {"tokenizer.ggml.padding_token_id", UINT32_MAX},
            {"llama.context_length", CTX},
            {"llama.embedding_length", D},
            {"llama.feed_forward_length", F},
            {"llama.attention.head_count", H},
            {"llama.attention.head_count_kv", KV / HD},
            {"llama.block_count", L},
            {"llama.rope.dimension_count", HD}};
static bool metadata(Reader *r, Model *m) {
  char keys[19][96];
  for (int i = 0; i < 19; i++) {
    char *k = keys[i];
    uint32_t t;
    if (!text(r, k, 96) || !GET(r, t))
      return false;
    for (int j = 0; j < i; j++)
      if (!strcmp(keys[j], k))
        return false;
    if (t == 4) {
      uint32_t v;
      bool ok = false;
      if (!GET(r, v))
        return false;
      for (size_t j = 0; j < sizeof(nums) / sizeof(*nums); j++)
        if (!strcmp(k, nums[j].key) && v == nums[j].val)
          ok = true;
      if (!ok)
        return false;
    } else if (t == 6) {
      if (strcmp(k, "llama.attention.layer_norm_rms_epsilon") ||
          !GET(r, m->eps) || !(m->eps > 0 && m->eps < 1))
        return false;
    } else if (t == 8) {
      char val[128];
      if (!text(r, val, sizeof val))
        return false;
      if (strcmp(k, "general.name") && ((strcmp(k, "tokenizer.ggml.model") &&
                                         strcmp(k, "general.architecture")) ||
                                        strcmp(val, "llama")))
        return false;
    } else if (t == 9) {
      uint32_t sub;
      uint64_t len;
      if (!GET(r, sub) || !GET(r, len) || len != V)
        return false;
      if (!strcmp(k, "tokenizer.ggml.tokens") && sub == 8) {
        for (int j = 0; j < V; j++)
          if (!text(r, m->token[j], sizeof m->token[j]))
            return false;
      } else if (!strcmp(k, "tokenizer.ggml.scores") && sub == 6) {
        if (!GET(r, m->score))
          return false;
        for (int j = 0; j < V; j++)
          if (!isfinite(m->score[j]))
            return false;
      } else if (!strcmp(k, "tokenizer.ggml.token_type") && sub == 5) {
        for (int j = 0; j < V; j++) {
          uint32_t type;
          if (!GET(r, type) || type != (j == 0    ? 2u
                                        : j < 3   ? 3u
                                        : j < 259 ? 6u
                                                  : 1u))
            return false;
        }
      } else
        return false;
    } else
      return false;
  }
  return true;
}
typedef struct {
  char name[64];
  uint64_t cols, rows, off;
} Tensor;
static const float *find(Tensor *t, unsigned char *base, const char *name,
                         int rows, int cols) {
  for (int i = 0; i < 48; i++)
    if (!strcmp(t[i].name, name) && t[i].cols == (uint64_t)cols &&
        t[i].rows == (uint64_t)rows)
      return (float *)(base + t[i].off);
  return NULL;
}
static bool parse(Model *m) {
  Reader r = {m->image, m->size};
  uint32_t magic, version;
  uint64_t count, keys;
  if (!GET(&r, magic) || magic != 0x46554747 || !GET(&r, version) ||
      version != 3 || !GET(&r, count) || count != 48 || !GET(&r, keys) ||
      keys != 19 || !metadata(&r, m))
    return false;
  Tensor ts[48] = {0};
  for (int i = 0; i < 48; i++) {
    Tensor *t = ts + i;
    uint32_t rank, type;
    if (!text(&r, t->name, sizeof t->name) || !GET(&r, rank) ||
        (rank != 1 && rank != 2) || !GET(&r, t->cols))
      return false;
    if (rank == 1)
      t->rows = 1;
    else if (!GET(&r, t->rows) || t->rows <= 1)
      return false;
    if (!t->cols || t->cols > V || t->rows > V || !GET(&r, type) || type != 0 ||
        !GET(&r, t->off) || t->off % 32 || t->off > m->size)
      return false;
  }
  size_t start = (m->size - r.left + 31) & ~(size_t)31;
  for (int i = 0; i < 48; i++) {
    uint64_t end = ts[i].off + 4 * ts[i].rows * ts[i].cols;
    if (start + end > m->size)
      return false;
    for (int j = 0; j < i; j++)
      if (ts[j].off < end &&
          ts[i].off < ts[j].off + 4 * ts[j].cols * ts[j].rows)
        return false;
    const float *p = (const float *)(m->image + start + ts[i].off);
    for (uint64_t k = 0; k < ts[i].cols * ts[i].rows; k++)
      if (!isfinite(p[k]))
        return false;
  }
  unsigned char *base = m->image + start;
  m->embedding = find(ts, base, "token_embd.weight", V, D);
  m->norm = find(ts, base, "output_norm.weight", 1, D);
  m->output = find(ts, base, "output.weight", V, D);
  for (int i = 0; i < L; i++) {
    Layer *l = m->layer + i;
    char key[64];
#define BIND(field, name, rows, cols)                                          \
  do {                                                                         \
    snprintf(key, sizeof key, "blk.%d." name ".weight", i);                    \
    l->field = find(ts, base, key, rows, cols);                                \
    if (!l->field)                                                             \
      return false;                                                            \
  } while (0)
    BIND(an, "attn_norm", 1, D);
    BIND(q, "attn_q", D, D);
    BIND(k, "attn_k", KV, D);
    BIND(v, "attn_v", KV, D);
    BIND(o, "attn_output", D, D);
    BIND(fn, "ffn_norm", 1, D);
    BIND(gate, "ffn_gate", F, D);
    BIND(up, "ffn_up", F, D);
    BIND(down, "ffn_down", D, F);
  }
  return m->embedding && m->norm && m->output;
}
int model_read(Model *m, const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    perror("GGUF");
    return -1;
  }
  m->image = malloc(MAX_IMAGE + 1);
  if (!m->image) {
    fclose(f);
    return -1;
  }
  m->size = fread(m->image, 1, MAX_IMAGE + 1, f);
  int bad = ferror(f);
  fclose(f);
  if (bad || m->size > MAX_IMAGE || !parse(m)) {
    fprintf(stderr, "Unsupported or invalid GGUF: expected stories260K F32 "
                    "Llama v3 profile\n");
    return -1;
  }
  return 0;
}
// SentencePiece BPE for the stories vocabulary. Decode the whitespace marker
// before merging; fallback byte tokens never participate in a merge.
int tokenize(const Model *m, const unsigned char *s, size_t n, int ids[CTX]) {
  if (n > CTX - 2)
    return -1;
  int count = 1;
  ids[0] = 1;
  for (size_t i = 0; i <= n && n; i++) {
    unsigned char c = i ? s[i - 1] : ' ';
    char symbol[4] = {(char)c, 0};
    if (c == ' ')
      strcpy(symbol, "▁");
    int token = 3 + c;
    for (int j = 259; j < V; j++)
      if (!strcmp(symbol, m->token[j])) {
        token = j;
        break;
      }
    ids[count++] = token;
  }
  for (;;) {
    float best = -INFINITY;
    int idx = -1, merged = -1;
    for (int i = 1; i < count - 1; i++) {
      if (ids[i] < 259 || ids[i + 1] < 259)
        continue;
      char pair[128];
      snprintf(pair, sizeof pair, "%s%s", m->token[ids[i]],
               m->token[ids[i + 1]]);
      for (int j = 259; j < V; j++)
        if (m->score[j] > best && !strcmp(pair, m->token[j])) {
          best = m->score[j];
          idx = i;
          merged = j;
        }
    }
    if (idx < 0)
      break;
    ids[idx] = merged;
    memmove(ids + idx + 1, ids + idx + 2, (count - idx - 2) * sizeof *ids);
    count--;
  }
  return count;
}
