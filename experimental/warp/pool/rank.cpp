// CPU diagnostic only. Mirror select_best's interleaved 256-token blocks.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
extern "C" int pool_rank(const float *scores, int *blocks, int *top) {
  constexpr int N = 248320;
  if (!scores || !blocks || !top)
    return -1;
  auto better = [scores](int i, int j) {
    return scores[i] > scores[j] || (scores[i] == scores[j] && i < j);
  };
  std::vector<int> ids(N);
  std::iota(ids.begin(), ids.end(), 0);
  for (int i = 0; i < N; i++) {
    if (!std::isfinite(scores[i]))
      return -2;
    int b = i / 256 % 256;
    if (i == 256 * b || better(i, blocks[b]))
      blocks[b] = i;
  }
  std::sort(blocks, blocks + 256, better);
  std::nth_element(ids.begin(), ids.begin() + 8192, ids.end(), better);
  std::sort(ids.begin(), ids.begin() + 8192, better);
  std::copy_n(ids.begin(), 8192, top);
  return 0;
}
