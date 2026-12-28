#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sin_journal {
using Buffer = std::vector<float>;
static_assert(sizeof(float) == 4);
enum class Mode { journal, snapshots, recompute };

// Append-only mock attention rows and predictor handoff. Only rows below
// position() are published; a rejected suffix is overwritten before reuse.
struct Row {
    std::array<float, 4> target_kv, predictor_kv, hidden;
};

// One linear trial at a time. Input per layer: raw QKV, log decay, beta.
// Projected layers are supplied independently, not a transformer forward.
template <int H> class Trial {
    static_assert(H == 32 || H == 48);
    static constexpr int D = 128, K = 16 * D, V = H * D;

  public:
    static constexpr int C = 2 * K + V, input = C + 2 * H, state = 3 * C + V * D;
    static constexpr int record = input + K + V, window = 8;

  private:
    const Mode mode;
    const int layers;
    const Buffer taps;
    std::vector<Buffer> states;
    Buffer pending, scratch, result;
    std::vector<Row> rows;
    size_t pos = 0;
    int count = -1;

    static void shift(float *history, const float *raw) {
        std::copy_n(history + C, 2 * C, history);
        std::copy_n(raw, C, history + 2 * C);
    }

    // Keep the same FP32 operation order on the score and replay paths.
    static void update(float *s, const float *kv, const float *controls) {
        for (int h = 0; h < H; ++h, s += D * D) {
            const float *k = kv + (h / (H / 16)) * D;
            const float *v = kv + K + h * D;
            const float decay = std::exp(controls[h]);
            float r[D] = {};
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    r[j] += k[i] * (s[i * D + j] * decay);
            for (int j = 0; j < D; ++j)
                r[j] = controls[H + h] * (v[j] - r[j]);
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    s[i * D + j] = s[i * D + j] * decay + k[i] * r[j];
        }
    }

    void forward(Buffer &dest, const float *x, float *log) {
        float *a = scratch.data();
        for (int l = 0; l < layers; ++l, x += input) {
            float *history = dest.data() + l * state;
            const float *w = taps.data() + l * 4 * C;
            for (int j = 0; j < C; ++j) {
                float z = w[3 * C + j] * x[j];
                for (int t = 0; t < 3; ++t)
                    z += history[t * C + j] * w[t * C + j];
                a[j] = z / (1.f + std::exp(-z));
            }
            for (int b = 0; b < 2 * K; b += D) {
                float norm = 0;
                for (int i = b; i < b + D; ++i)
                    norm += a[i] * a[i];
                float scale = 1.f / std::sqrt((norm + 1e-6f) * (b < K ? D : 1));
                for (int i = b; i < b + D; ++i)
                    a[i] *= scale;
            }
            if (log) {
                std::copy_n(x, input, log);
                std::copy_n(a + K, K + V, log + input);
                log += record;
            }
            shift(history, x);
            float *s = history + 3 * C;
            update(s, a + K, x + C);
            for (int h = 0; h < H; ++h, s += D * D) {
                const float *q = a + (h / (H / 16)) * D;
                float *y = result.data() + l * V + h * D;
                std::fill_n(y, D, 0.f);
                for (int i = 0; i < D; ++i)
                    for (int j = 0; j < D; ++j)
                        y[j] += q[i] * s[i * D + j];
            }
        }
    }

    void validate(const Buffer &x) const {
        if (x.size() != size_t(layers * input) || pos + size_t(std::max(count, 0)) >= rows.size())
            throw std::invalid_argument("shape or context");
        for (int i = 0; i < layers * input; ++i) {
            const int j = i % input;
            if (!std::isfinite(x[i]) || (j >= C && j < C + H && x[i] > 0) ||
                (j >= C + H && (x[i] < 0 || x[i] > 1)))
                throw std::invalid_argument("invalid projected input");
        }
    }

  public:
    Trial(Mode m, int n, const Buffer &weights, size_t context)
        : mode(m), layers(n), taps(weights), scratch(C), rows(context) {
        if (n < 1 || n > 48 || taps.size() != size_t(n * 4 * C) ||
            !std::all_of(taps.begin(), taps.end(), [](float f) { return std::isfinite(f); }))
            throw std::invalid_argument("taps");
        states.resize(mode == Mode::snapshots ? window + 1 : 2);
        for (auto &s : states)
            s.resize(n * state);
        if (mode != Mode::snapshots)
            pending.resize(window * n * (mode == Mode::journal ? record : input));
        result.resize(n * V);
    }
    size_t position() const { return pos; }
    const Row &row(size_t i) const {
        if (i >= pos)
            throw std::out_of_range("uncommitted");
        return rows[i];
    }
    const Buffer &committed() const { return states[0]; }
    size_t state_bytes() const {
        size_t bytes = 0;
        for (auto &s : states)
            bytes += sizeof(float) * s.capacity();
        return bytes;
    }
    size_t pending_bytes() const { return sizeof(float) * pending.capacity(); }
    void reset() {
        count = -1;
        pos = 0;
        std::fill(states[0].begin(), states[0].end(), 0.f);
    }
    void begin() {
        if (count != -1)
            throw std::logic_error("nested trial");
        if (mode != Mode::snapshots)
            states[1] = states[0];
        count = 0;
    }
    // Output scratch valid until the next operation. Outside a trial,
    // step directly consumes a token without creating a checkpoint.
    const Buffer &step(const Buffer &x, const Row &row) {
        if (count == window)
            throw std::length_error("trial full");
        validate(x);
        if (count < 0) {
            forward(states[0], x.data(), nullptr);
            rows[pos++] = row;
        } else {
            if (mode == Mode::snapshots) {
                states[count + 1] = states[count];
                forward(states[count + 1], x.data(), nullptr);
            } else {
                if (mode == Mode::recompute)
                    std::copy(x.begin(), x.end(), pending.begin() + count * layers * input);
                forward(states[1], x.data(),
                        mode == Mode::journal ? pending.data() + count * layers * record : nullptr);
            }
            rows[pos + count++] = row;
        }
        return result;
    }
    void commit(int keep) {
        if (keep < 0 || keep > count)
            throw std::logic_error("invalid consumed prefix");
        if (keep && mode == Mode::snapshots)
            states[0].swap(states[keep]);
        else if (keep && keep == count)
            states[0].swap(states[1]);
        else
            for (int i = 0; i < keep; ++i) {
                if (mode == Mode::recompute) {
                    forward(states[0], pending.data() + i * layers * input, nullptr);
                    continue;
                }
                for (int l = 0; l < layers; ++l) {
                    const float *p = pending.data() + (i * layers + l) * record;
                    float *history = states[0].data() + l * state;
                    shift(history, p);
                    update(history + 3 * C, p + input, p + C);
                }
            }
        pos += keep;
        count = -1;
    }
    void cancel() { commit(0); }
};
} // namespace sin_journal
