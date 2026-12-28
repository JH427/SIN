// CPU reference fast path: same state layout as delta.Reference.
#include <cmath>
extern "C" void transition(float *state, const float *q, const float *k,
                           const float *v, const float *g, const float *beta,
                           float *y) {
  for (int h = 0; h < 32; h++) {
    auto a = state + h * 128 * 128;
    auto Q = q + h / 2 * 128, K = k + h / 2 * 128;
    double nq = 1e-6, nk = 1e-6;
    for (int i = 0; i < 128; i++) {
      nq += double(Q[i]) * Q[i];
      nk += double(K[i]) * K[i];
    }
    nq = 1 / std::sqrt(nq * 128);
    nk = 1 / std::sqrt(nk);
    double decay = std::exp(double(g[h])), d[128] = {}, o[128] = {};
    for (int i = 0; i < 128; i++)
      for (int j = 0; j < 128; j++)
        d[j] += K[i] * nk * (decay * a[128 * i + j]);
    for (int j = 0; j < 128; j++)
      d[j] = beta[h] * (v[h * 128 + j] - d[j]);
    for (int i = 0; i < 128; i++)
      for (int j = 0; j < 128; j++) {
        double next = decay * a[128 * i + j] + K[i] * nk * d[j];
        a[128 * i + j] = float(next);
        o[j] += Q[i] * nq * next;
      }
    for (int j = 0; j < 128; j++)
      y[h * 128 + j] = float(o[j]);
  }
}
