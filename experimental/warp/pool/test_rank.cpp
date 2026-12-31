// Independent scalar oracle: compare to full sort and filter, including ties.
#include "rank.cpp"
#include <cassert>
#include <limits>
#include <random>
int main() {
  constexpr int n = 248320;
  std::vector<float> scores(n, 0);
  std::vector<int> order(n), top(8192), blocks(256);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(427);
  for (int test = 0; test < 3; test++) {
    if (test == 1)
      for (float &x : scores)
        x = float(int(rng() % 10007) - 5000);
    if (test == 2) {
      scores.back() = 1e6f;
      scores[65536] = 1e6f;
    }
    assert(pool_rank(scores.data(), blocks.data(), top.data()) == 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    });
    assert(std::equal(top.begin(), top.end(), order.begin()));
    std::vector<bool> seen(256);
    int used = 0;
    for (auto id : order) {
      int block = (id % 65536) / 256;
      if (!seen[block]) {
        seen[block] = true;
        assert(id == blocks[used++]);
      }
    }
    assert(used == 256);
  }
  scores[123] = std::numeric_limits<float>::quiet_NaN();
  assert(pool_rank(scores.data(), blocks.data(), top.data()) != 0);
}
