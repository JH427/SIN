// Model-free check. The same live token must yield four distinct successors
// for each of two separable features; no amount of token-only lookup suffices.
#include "head.cpp"
#include <cassert>
#include <limits>
#include <memory>

int main() {
  constexpr int n = 32;
  auto m = std::make_unique<Model>();
  std::array<float, D * n> x{};
  std::array<int, (L + 1) * n> y{};
  int result[L];
  double loss[12];
  for (int i = 0; i < n; i++) {
    x[i * D + i % 2] = 1;
    y[i * (L + 1)] = 5;
    for (int j = 0; j < L; j++)
      y[i * (L + 1) + j + 1] = 20 * (i % 2) + j;
  }
  assert(learned_bytes() == sizeof(Model));
  assert(learned_fit(m.get(), x.data(), y.data(), n, loss) == 0);
  assert(loss[11] < loss[0]);
  for (int i = 0; i < 2; i++) {
    assert(learned_predict(m.get(), x.data() + i * D, 5, result) == 0);
    assert(std::equal(result, result + L, y.begin() + i * (L + 1) + 1));
  }
  assert(learned_predict(m.get(), x.data(), K, result) != 0);
  assert(learned_fit(m.get(), x.data(), y.data(), Max + 1, loss) != 0);
  x[0] = std::numeric_limits<float>::infinity();
  assert(learned_predict(m.get(), x.data(), 5, result) != 0);
}
