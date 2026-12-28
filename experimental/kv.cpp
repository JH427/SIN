// Host-only codec and final-query GQA replay. No engine or accelerator headers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int D = 128;
using Row = std::array<float, D>;
using Half = std::array<_Float16, D>;
struct alignas(16) Q8 {
  float scale[4];
  int8_t code[D];
};
struct alignas(16) Q4 {
  float bias[4], scale[4];
  uint8_t code[D / 2];
};
static_assert(sizeof(Row) == 512 && sizeof(Half) == 256 && sizeof(Q8) == 144 &&
              sizeof(Q4) == 96);

// Orthogonal and self-inverse, fixed order; no sign table or learned state.
void hadamard(Row &x) {
  for (int step = 1; step < D; step *= 2)
    for (int b = 0; b < D; b += 2 * step)
      for (int i = b; i < b + step; ++i) {
        float a = x[i], c = x[i + step];
        x[i] = a + c;
        x[i + step] = a - c;
      }
  for (auto &v : x)
    v /= std::sqrt(float(D));
}
void encode(Row &p, const Row &x) { p = x; }
void decode(Row &x, const Row &p) { x = p; }
void encode(Half &p, const Row &x) { std::copy(x.begin(), x.end(), p.begin()); }
void decode(Row &x, const Half &p) { std::copy(p.begin(), p.end(), x.begin()); }
void encode(Q8 &p, const Row &x) {
  for (int b = 0; b < D; b += 32) {
    auto [lo, hi] = std::minmax_element(x.begin() + b, x.begin() + b + 32);
    float s = p.scale[b / 32] = std::max(std::abs(*lo), std::abs(*hi)) / 127;
    for (int i = b; i < b + 32; i++)
      p.code[i] = s ? std::clamp(std::round(x[i] / s), -127.f, 127.f) : 0;
  }
}
void decode(Row &x, const Q8 &p) {
  for (int i = 0; i < D; i++)
    x[i] = p.scale[i / 32] * p.code[i];
}
void encode(Q4 &p, const Row &x) {
  for (int b = 0; b < D; b += 32) {
    auto [lo, hi] = std::minmax_element(x.begin() + b, x.begin() + b + 32);
    float s = p.scale[b / 32] = (*hi - *lo) / 15;
    p.bias[b / 32] = *lo;
    auto code = [&](int i) {
      return s ? int(std::clamp(std::round((x[i] - *lo) / s), 0.f, 15.f)) : 0;
    };
    for (int i = b; i < b + 32; i += 2)
      p.code[i / 2] = code(i) | (code(i + 1) << 4);
  }
}
void decode(Row &x, const Q4 &p) {
  for (int i = 0; i < D; i++)
    x[i] = p.bias[i / 32] +
           p.scale[i / 32] * ((p.code[i / 2] >> (4 * (i % 2))) & 15);
}
struct Error {
  double diff = 0, norm = 0, peak = 0;
  void add(double a, double b) {
    diff += (a - b) * (a - b);
    norm += a * a;
    peak = std::max(peak, std::abs(a - b));
  }
  double relative() const { return diff == 0 ? 0 : std::sqrt(diff / norm); }
};

template <class Packed>
double roundtrip(const float *src, std::vector<float> &dst, bool rotate) {
  std::vector<Packed> payload(dst.size() / D);
  Row x;
  for (size_t r = 0; r < payload.size(); ++r) {
    std::copy_n(src + r * D, D, x.begin());
    if (rotate)
      hadamard(x);
    encode(payload[r], x);
  }
  Error e;
  for (size_t r = 0; r < payload.size(); ++r) {
    decode(x, payload[r]);
    if (rotate)
      hadamard(x);
    for (int i = 0; i < D; ++i) {
      size_t j = r * D + i;
      dst[j] = x[i];
      e.add(src[j], x[i]);
    }
  }
  return e.relative();
}
struct Attention {
  std::vector<double> prob;
  double out[D]{};
  Attention(const float *q, const float *k, const float *v, int n, int stride)
      : prob(n) {
    for (int t = 0; t < n; ++t) {
      double dot = 0;
      for (int i = 0; i < D; ++i)
        dot += double(q[i]) * k[t * stride + i];
      prob[t] = dot / std::sqrt(double(D));
    }
    double mx = *std::max_element(prob.begin(), prob.end()), sum = 0;
    for (auto &s : prob)
      sum += (s = std::exp(s - mx));
    for (int t = 0; t < n; ++t) {
      prob[t] /= sum;
      for (int i = 0; i < D; ++i)
        out[i] += prob[t] * v[t * stride + i];
    }
  }
};

template <class Packed>
void evaluate(bool rotate, int n, int kv, int h, const float *k, const float *v,
              const float *q, double *m) {
  std::vector<float> dk(n * kv * D), dv(n * kv * D);
  m[0] = 2. * n * kv * sizeof(Packed);
  m[1] = roundtrip<Packed>(k, dk, rotate);
  m[2] = roundtrip<Packed>(v, dv, rotate);
  double mean = 0, worst = 0;
  Error out;
  for (int j = 0; j < h; ++j) {
    int off = (j / (h / kv)) * D;
    Attention a(q + j * D, k + off, v + off, n, kv * D),
        b(q + j * D, dk.data() + off, dv.data() + off, n, kv * D);
    double tv = 0;
    for (int t = 0; t < n; ++t)
      tv += std::abs(a.prob[t] - b.prob[t]) / 2;
    mean += tv / h;
    worst = std::max(worst, tv);
    for (int i = 0; i < D; ++i)
      out.add(a.out[i], b.out[i]);
  }
  m[3] = mean;
  m[4] = worst;
  m[5] = out.relative();
  m[6] = out.peak;
}
} // namespace

extern "C" int kv_oracle(int mode, int n, int kv, int h, const float *k,
                         const float *v, const float *q, double *m) try {
  if (!k || !v || !q || !m || n < 1 || n > 16384 || kv < 1 || h < kv ||
      h > 64 || h % kv)
    return -1;
  auto valid = [](float x) { return std::isfinite(x) && std::abs(x) <= 65504; };
  if (!std::all_of(k, k + n * kv * D, valid) ||
      !std::all_of(v, v + n * kv * D, valid) ||
      !std::all_of(q, q + h * D, valid))
    return -2;
  switch (mode) {
  case 0:
    evaluate<Row>(false, n, kv, h, k, v, q, m);
    break;
  case 1:
    evaluate<Half>(false, n, kv, h, k, v, q, m);
    break;
  case 2:
    evaluate<Q8>(false, n, kv, h, k, v, q, m);
    break;
  case 3:
  case 4:
    evaluate<Q4>(mode == 4, n, kv, h, k, v, q, m);
    break;
  default:
    return -1;
  }
  return std::all_of(m, m + 7, [](double x) { return std::isfinite(x); }) ? 0
                                                                          : -3;
} catch (...) {
  return -4;
}
