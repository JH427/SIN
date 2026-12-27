#define _GNU_SOURCE
#include "engine.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static const char *names[] = {"gcc",    "clang",  "ftlc",
                              "device", "pinned", "mapped"};
static const int shapes[N_SHAPES][2] = {
    {D, D}, {KV, D}, {F, D}, {D, F}, {V, D}};
static int io(int fd, void *data, size_t n, bool sending) {
  while (n) {
    ssize_t k =
        sending ? send(fd, data, n, MSG_NOSIGNAL) : recv(fd, data, n, 0);
    if (k < 0 && errno == EINTR)
      continue;
    if (k <= 0)
      return -1;
    data = (char *)data + k;
    n -= k;
  }
  return 0;
}
static int worker_open(Plan *p) {
  char path[PATH_MAX];
  ssize_t len = readlink("/proc/self/exe", path, sizeof path - 1);
  if (len < 1 || len >= PATH_MAX - 16)
    return -1;
  path[len] = 0;
  char *slash = strrchr(path, '/');
  if (!slash)
    return -1;
  strcpy(slash + 1, "worker");
  int s[2];
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, s))
    return -1;
  posix_spawn_file_actions_t a;
  if (posix_spawn_file_actions_init(&a)) {
    close(s[0]);
    close(s[1]);
    return -1;
  }
  char *args[] = {path, NULL};
  pid_t pid;
  int fail = posix_spawn_file_actions_adddup2(&a, s[1], 0) ||
             posix_spawn_file_actions_adddup2(&a, s[1], 1) ||
             posix_spawn(&pid, path, &a, NULL, args, environ);
  posix_spawn_file_actions_destroy(&a);
  close(s[1]);
  if (fail) {
    close(s[0]);
    return -1;
  }
  p->worker = pid;
  p->fd = s[0];
  uint32_t bytes = p->m->size;
  struct timeval timeout = {5, 0};
  setsockopt(p->fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
  setsockopt(p->fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
  return io(p->fd, &bytes, 4, true) || io(p->fd, p->m->image, bytes, true) ? -1
                                                                           : 0;
}
static void release(Plan *p, int b) {
  if (b == 2 && p->worker > 0) {
    close(p->fd);
    while (waitpid(p->worker, NULL, 0) < 0 && errno == EINTR) {
    }
    p->worker = 0;
  }
  if (b >= 3) {
    gpu_close(p->gpu[b - 3]);
    p->gpu[b - 3] = NULL;
  }
}
void plan_close(Plan *p) {
  for (int b = 2; b < 6; b++)
    release(p, b);
}
static int execute(Plan *p, int b, const float *w, const float *x, float *y,
                   int r, int c) {
  uint32_t h[] = {(uint32_t)((const unsigned char *)w - p->m->image), r, c};
  switch (b) {
  case 0:
    gcc_dense(w, x, y, r, c);
    break;
  case 1:
    clang_dense(w, x, y, r, c);
    break;
  case 2: {
    unsigned char msg[12 + F * 4];
    memcpy(msg, h, 12);
    memcpy(msg + 12, x, c * 4);
    return io(p->fd, msg, 12 + c * 4, true) || io(p->fd, y, r * 4, false) ? -1
                                                                          : 0;
  }
  default:
    return gpu_mv(p->gpu[b - 3], h[0], x, y, r, c);
  }
  return 0;
}
int project(Plan *p, const float *w, const float *x, float *y, int rows,
            int cols) {
  for (int i = 0; i < N_SHAPES; i++)
    if (shapes[i][0] == rows && shapes[i][1] == cols)
      return execute(p, p->choice[i], w, x, y, rows, cols);
  return -1;
}
static uint64_t now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static bool valid(Plan *p, int b, const float *w, int r, int c, float *x) {
  float y[V];
  for (int trial = 0; trial < 2; trial++) {
    for (int j = 0; j < c; j++)
      x[j] = ((j * 37 + trial * 73) % 251 - 125) / 128.f;
    for (int i = 0; i < r; i++)
      y[i] = NAN;
    if (execute(p, b, w, x, y, r, c))
      return false;
    for (int i = 0; i < r; i++) {
      double ref = 0;
      for (int j = 0; j < c; j++)
        ref += (double)w[i * c + j] * x[j];
      if (!(fabs(y[i] - ref) < 1e-4 + 1e-5 * fabs(ref)))
        return false;
    }
  }
  return true;
}
int plan_open(Plan *p, const Model *m, const char *mode) {
  p->m = m;
  int force = -1;
  if (strcmp(mode, "auto")) {
    for (int i = 0; i < 6; i++)
      if (!strcmp(mode, names[i]))
        force = i;
    if (force < 0) {
      fprintf(stderr, "mode: auto|gcc|clang|ftlc|device|pinned|mapped\n");
      return -1;
    }
  }
  bool available[6] = {0};
  for (int i = 0; i < 6; i++)
    if (force < 0 || i == force) {
      if (i < 2)
        available[i] = true;
      else if (i == 2)
        available[i] = !worker_open(p);
      else
        available[i] =
            (p->gpu[i - 3] = gpu_open(m->image, m->size, i - 3)) != NULL;
      if (!available[i])
        fprintf(stderr, "%s unavailable\n", names[i]);
    }
  const Layer *l = m->layer;
  const float *sample[] = {l->q, l->k, l->gate, l->down, m->output};
  bool keep[6] = {0};
  for (int s = 0; s < N_SHAPES; s++) {
    int r = shapes[s][0], c = shapes[s][1];
    const float *w = sample[s];
    float x[F], y[V];
    bool ok[6];
    uint64_t times[6][7] = {0}, best = UINT64_MAX;
    int winner = -1;
    for (int b = 0; b < 6; b++) {
      ok[b] = available[b] && valid(p, b, w, r, c, x);
      if (available[b] && !ok[b])
        fprintf(stderr, "rejected %s %dx%d\n", names[b], r, c);
    }
    // Rotate the first candidate and include transfers, synchronization and
    // IPC.
    for (int t = 0; t < 7; t++)
      for (int j = 0; j < 6; j++) {
        int b = (t + j) % 6;
        if (!ok[b])
          continue;
        uint64_t begin = now();
        for (int k = 0; k < 8; k++)
          if (execute(p, b, w, x, y, r, c)) {
            ok[b] = false;
            break;
          }
        uint64_t dt = now() - begin;
        int k = t;
        while (k && times[b][k - 1] > dt) {
          times[b][k] = times[b][k - 1];
          k--;
        }
        times[b][k] = dt;
      }
    fprintf(stderr, "%dx%d ns:", r, c);
    for (int b = 0; b < 6; b++)
      if (ok[b]) {
        fprintf(stderr, " %s=%lu", names[b], (unsigned long)(times[b][3] / 8));
        if (times[b][3] < best) {
          best = times[b][3];
          winner = b;
        }
      }
    if (winner < 0) {
      fprintf(stderr, " no verified backend\n");
      return -1;
    }
    fprintf(stderr, " -> %s\n", names[winner]);
    p->choice[s] = winner;
    keep[winner] = true;
  }
  for (int b = 2; b < 6; b++)
    if (!keep[b])
      release(p, b);
  return 0;
}
