// Persistent FTLC worker. Little-endian u32 frames on Horizon (x86-64).
#include <stdint.h>
#include <unistd.h>

#define MAX_HISTORY (1u << 20)
static uint32_t tokens[MAX_HISTORY], z[MAX_HISTORY];

static int transfer(int fd, void *data, size_t bytes) {
  char *p = data;
  while (bytes) {
    ssize_t done = fd ? write(fd, p, bytes) : read(fd, p, bytes);
    if (done <= 0)
      return -1;
    p += done;
    bytes -= done;
  }
  return 0;
}

// Z on the reversed history: z[d] is the longest suffix repeated d
// tokens earlier. [left, right) is the furthest prefix match seen so far.
static uint32_t linear(uint32_t n) {
  uint32_t left = 0, right = 0, best = 0, distance = 0;
  for (uint32_t d = 1; d < n && n - d > best; ++d) {
    uint32_t len = 0;
    if (d < right) {
      len = z[d - left];
      if (len > right - d)
        len = right - d;
    }
    while (len < n - d && tokens[n - 1 - len] == tokens[n - 1 - len - d])
      ++len;
    z[d] = len;
    if (d + len > right) {
      left = d;
      right = d + len;
    }
    if (len > best) {
      best = len;
      distance = d;
    }
  }
  return distance;
}

static uint32_t lookup(uint32_t n, uint32_t budget) {
  uint32_t best = 0, distance = 0;
  for (uint32_t d = 1; d < n && n - d > best; ++d) {
    uint32_t len = 0;
    while (len < n - d) {
      if (!budget)
        return linear(n);
      --budget;
      if (tokens[n - 1 - len] != tokens[n - 1 - len - d])
        break;
      ++len;
    }
    if (len > best) {
      best = len;
      distance = d;
    }
  }
  return distance;
}

int main(void) {
  uint32_t header[3];
  while (!transfer(0, header, sizeof header)) {
    uint32_t n = header[0], limit = header[1];
    if (n < 2 || n > MAX_HISTORY || !limit || limit >= n ||
        transfer(0, tokens, 4 * n))
      return 1;
    uint32_t distance = lookup(n, header[2]);
    uint32_t count = distance < limit ? distance : limit;
    if (transfer(1, &count, 4) || transfer(1, tokens + n - distance, 4 * count))
      return 2;
  }
  return 0;
}
