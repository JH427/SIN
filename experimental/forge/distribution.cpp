// Read-only CPU comparison of teacher-forced full-vocabulary distributions.
#include <algorithm>
#include <cmath>
extern "C" int compare_rows(const float *ref, const float *alt, int n,
                            double *out) {
  constexpr int V = 248320;
  for (int row = 0; row < n; row++, ref += V, alt += V, out += 4) {
    int a = std::max_element(ref, ref + V) - ref,
        b = std::max_element(alt, alt + V) - alt;
    double s = 0, t = 0, k = 0, error = 0, power = 0, peak = 0;
    for (int i = 0; i < V; i++) {
      if (!std::isfinite(ref[i]) || !std::isfinite(alt[i]))
        return -1;
      double x = ref[i], y = alt[i], p = std::exp(x - ref[a]);
      s += p;
      t += std::exp(y - alt[b]);
      k += p * (x - y);
      error += (x - y) * (x - y);
      power += x * x;
      peak = std::max(peak, std::abs(x - y));
    }
    if (!power)
      return -2;
    out[0] = a == b;
    out[1] = std::sqrt(error / power);
    out[2] = peak;
    out[3] = k / s + std::log(t / s) + (double(alt[b]) - ref[a]);
  }
  return 0;
}
