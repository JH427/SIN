// Fixed-size CPU feasibility reference. The caller owns the in-memory weights.
// No filesystem, device, tokenizer or production inference dependencies.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>

namespace {
constexpr int D = 2048, H = 96, K = 256, L = 4, Max = 1584;
struct Model {
  float shared[D][H], token[K][H], bias[H];
  float weight[L][K][H], offset[L][K];
};
struct Work {
  float x[D], h[H], logit[L][K];
};

bool project(const Model &m, const float *row, int token, Work &w) {
  if (token < 0 || token >= K)
    return false;
  float power = 0;
  for (int i = 0; i < D; i++)
    power += row[i] * row[i];
  if (!(power > 0) || !std::isfinite(power))
    return false;
  float scale = 4 / std::sqrt(power);
  for (int j = 0; j < H; j++)
    w.h[j] = m.bias[j] + m.token[token][j];
  for (int i = 0; i < D; i++) {
    float x = w.x[i] = row[i] * scale;
    for (int j = 0; j < H; j++)
      w.h[j] += x * m.shared[i][j];
  }
  for (auto &h : w.h)
    h = std::tanh(h);
  // All four predictions use the same hidden row; no predicted ID feeds another
  // head.
  for (int d = 0; d < L; d++)
    for (int k = 0; k < K; k++) {
      float s = m.offset[d][k];
#pragma omp simd reduction(+ : s)
      for (int j = 0; j < H; j++)
        s += w.h[j] * m.weight[d][k][j];
      if (!std::isfinite(s))
        return false;
      w.logit[d][k] = s;
    }
  return true;
}

bool update(Model &m, const float *row, const int *ids, float rate,
            double &loss) {
  Work w;
  if (!project(m, row, ids[0], w))
    return false;
  float dh[H] = {};
  for (int d = 0; d < L; d++) {
    int target = ids[1 + d];
    if (target < 0 || target >= K)
      return false;
    auto &z = w.logit[d];
    float peak = *std::max_element(z, z + K), sum = 0;
    loss += peak - z[target];
    for (auto &v : z) {
      v = std::exp(v - peak);
      sum += v;
    }
    loss += std::log(sum);
    for (int k = 0; k < K; k++) {
      float grad = rate * (z[k] / sum - float(k == target));
      m.offset[d][k] -= grad;
      for (int j = 0; j < H; j++) {
        auto &val = m.weight[d][k][j];
        dh[j] += grad * val;
        val -= grad * w.h[j];
      }
    }
  }
  for (int j = 0; j < H; j++) {
    dh[j] *= 1 - w.h[j] * w.h[j];
    m.bias[j] -= dh[j];
    m.token[ids[0]][j] -= dh[j];
  }
  for (int i = 0; i < D; i++)
    for (int j = 0; j < H; j++)
      m.shared[i][j] -= w.x[i] * dh[j];
  return true;
}
} // namespace
extern "C" size_t learned_bytes() { return sizeof(Model); }
extern "C" int learned_fit(Model *m, const float *x, const int *labels, int n,
                           double *loss) {
  if (!m || !x || !labels || !loss || n < 1 || n > Max)
    return -1;
  std::mt19937 rng(427);
  std::uniform_real_distribution<float> init(-0.1f, 0.1f);
  for (auto &r : m->shared)
    for (float &v : r)
      v = init(rng);
  for (auto &r : m->token)
    for (float &v : r)
      v = init(rng);
  for (auto &head : m->weight)
    for (auto &r : head)
      for (float &v : r)
        v = init(rng);
  std::fill_n(m->bias, H, 0.f);
  for (auto &r : m->offset)
    std::fill_n(r, K, 0.f);
  std::array<int, Max> order;
  std::iota(order.begin(), order.end(), 0);
  for (int epoch = 0; epoch < 12; epoch++) {
    std::shuffle(order.begin(), order.begin() + n, rng);
    double total = 0;
    for (int i = 0; i < n; i++) {
      int b = order[i];
      if (!update(*m, x + b * D, labels + b * (1 + L),
                  0.03f / (1 << (epoch / 4)), total))
        return -2;
    }
    loss[epoch] = total / (n * L);
  }
  return 0;
}
extern "C" int learned_predict(const Model *m, const float *x, int token,
                               int *out) {
  Work w;
  if (!m || !x || !out || !project(*m, x, token, w))
    return -1;
  for (int d = 0; d < L; d++) {
    auto z = w.logit[d];
    out[d] = std::max_element(z, z + K - 1) - z;
  }
  return 0;
}
