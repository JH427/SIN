#include "journal.hpp"
#include "mtp.hpp"
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <string>

using namespace sin_journal;

Buffer random_data(int n, unsigned seed) {
    std::mt19937 rng(seed);
    Buffer b(n);
    for (auto &x : b)
        x = std::uniform_real_distribution<float>(-1, 1)(rng);
    return b;
}

template <int H> Buffer token(int n, unsigned seed) {
    using T = Trial<H>;
    auto x = random_data(n * T::input, seed);
    for (int i = 0; i < n; ++i)
        for (int h = 0; h < H; ++h) {
            int j = i * T::input + T::C + h;
            x[j] = -std::abs(x[j]);
            x[j + H] = std::abs(x[j + H]);
        }
    return x;
}

Row row(int i) {
    float f = float(i);
    return {{f, f + 1, f + 2, f + 3}, {-f, -f - 1, -f - 2, -f - 3}, {2 * f, 3 * f, 4 * f, 5 * f}};
}

template <int H> void bench(int n) {
    using T = Trial<H>;
    auto w = random_data(n * 4 * T::C, 5);
    std::vector<Buffer> inputs;
    for (int i = 0; i < 9; ++i)
        inputs.push_back(token<H>(n, 110 + i));
    for (auto mode : {Mode::snapshots, Mode::journal, Mode::recompute}) {
        T t(mode, n, w, 256);
        std::cout << H << " heads mode " << int(mode) << " states " << t.state_bytes()
                  << " pending " << t.pending_bytes() << std::endl;
        for (int k : {1, 4, 8}) {
            using Clock = std::chrono::steady_clock;
            std::vector<double> tail, whole;
            float checksum = 0;
            for (int rep = 0; rep < 6; ++rep) {
                t.reset();
                t.step(inputs[8], row(8));
                auto start = Clock::now();
                t.begin();
                for (int i = 0; i < 8; ++i)
                    checksum += t.step(inputs[i], row(i))[i];
                auto mid = Clock::now();
                t.commit(k);
                checksum += t.step(inputs[8], row(8))[0];
                auto end = Clock::now();
                if (rep) {
                    tail.push_back(std::chrono::duration<double, std::milli>(end - mid).count());
                    whole.push_back(std::chrono::duration<double, std::milli>(end - start).count());
                }
            }
            std::sort(tail.begin(), tail.end());
            std::sort(whole.begin(), whole.end());
            std::cout << k << " tail " << tail[2] << " whole " << whole[2] << " check " << checksum
                      << std::endl;
        }
    }
}

#ifdef NDEBUG
#error tests require assertions
#endif

template <class E, class F> void rejects(F f) {
    try {
        f();
    } catch (const E &) {
        return;
    }
    assert(false);
}
void equal(const Buffer &a, const Buffer &b) {
    assert(a.size() == b.size());
    assert(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
    for (float f : a)
        assert(std::isfinite(f));
}
template <int H> void compare(const Trial<H> &a, const Trial<H> &b) {
    assert(a.position() == b.position());
    for (size_t i = 0; i < a.position(); ++i) {
        auto x = a.row(i), y = b.row(i);
        assert(x.target_kv == y.target_kv && x.predictor_kv == y.predictor_kv &&
               x.hidden == y.hidden);
    }
    equal(a.committed(), b.committed());
}

// A single impulse at t=0 hits only the oldest tap at t=3.
template <int H> void impulse() {
    using T = Trial<H>;
    Buffer w(4 * T::C), x(T::input), z(T::input);
    for (int i : {0, 2048, 4096})
        w[i] = x[i] = 1;
    z[T::C + H] = 1;
    T t(Mode::journal, 1, w, 5);
    t.begin();
    t.step(x, {});
    t.step(z, {});
    t.step(z, {});
    t.step(x, {});
    t.commit(3);
    const auto &y = t.step(z, {});
    double u = 1 / (1 + std::exp(-1.));
    assert(std::abs(y[0] - u * u * u / ((u * u + 1e-6) * std::sqrt(128.))) < 1e-6);
    for (size_t j = 1; j < y.size(); ++j)
        assert(y[j] == 0);
    t.begin();
    t.step(x, {});
    rejects<std::invalid_argument>([&] { t.step(z, {}); });
    t.cancel();
    assert(t.position() == 4);
}

template <int H> void differential() {
    using T = Trial<H>;
    constexpr int n = 2;
    auto w = random_data(n * 4 * T::C, 21);
    T j(Mode::journal, n, w, 256), s(Mode::snapshots, n, w, 256), r(Mode::recompute, n, w, 256);
    // Serial oracle never enters a trial, only sees consumed inputs.
    T serial(Mode::journal, n, w, 256);
    auto direct = [&](int id) {
        auto x = token<H>(n, id);
        auto &y = serial.step(x, row(id));
        for (auto t : {&j, &s, &r})
            equal(y, t->step(x, row(id)));
    };
    for (int i = 0; i < 4; ++i)
        direct(i);
    for (int keep = 0; keep <= 8; ++keep) {
        for (auto t : {&j, &s, &r})
            t->begin();
        rejects<std::logic_error>([&] { j.begin(); });
        for (int i = 0; i < 8; ++i) {
            int id = 100 + keep * 8 + i;
            auto x = token<H>(n, id);
            auto &y = s.step(x, row(id));
            equal(y, j.step(x, row(id)));
            equal(y, r.step(x, row(id)));
            if (i < keep)
                equal(y, serial.step(x, row(id)));
        }
        rejects<std::length_error>([&] { j.step({}, {}); });
        rejects<std::logic_error>([&] { j.commit(9); });
        rejects<std::out_of_range>([&] { j.row(j.position()); });
        for (auto t : {&j, &s, &r}) {
            t->commit(keep); // Includes EOS at any consumed depth, excludes bonus.
            compare(serial, *t);
        }
        direct(500 + keep);
        for (auto t : {&j, &s, &r})
            compare(serial, *t);
    }
    // The checkpoint equals consumed depth only on this linear chain.
    sin_mtp::Tree tree{};
    tree.count = 3;
    j.begin();
    for (int i = 0; i < 3; ++i) {
        tree.edges[i] = {i, i + 1};
        tree.target[i] = i + 1;
        j.step(token<H>(n, i), row(i));
    }
    auto eos = sin_mtp::verify(tree, 4, 2);
    assert(eos.valid && eos.emitted == 2 && eos.checkpoint == 2);
    j.commit(eos.checkpoint);
    for (int i = 0; i < 2; ++i)
        serial.step(token<H>(n, i), row(i));
    compare(serial, j);
    assert(j.row(j.position() - 1).hidden == row(1).hidden);
    j.begin();
    j.step(token<H>(n, 1), row(1));
    auto bad = token<H>(n, 2);
    bad.back() = 2;
    rejects<std::invalid_argument>([&] { j.step(bad, {}); });
    j.cancel();
    compare(serial, j);
    rejects<std::logic_error>([&] { j.commit(0); });
    j.begin();
    j.step(token<H>(n, 9), row(9));
    j.reset();
    T fresh(Mode::journal, n, w, 256);
    for (int length : {1, 2, 3, 4, 7, 8, 31, 32, 33}) {
        for (int i = 0; i < length;) {
            j.begin();
            int k = std::min(8, length - i);
            for (int b = 0; b < k; ++b, ++i) {
                auto x = token<H>(n, 900 + i);
                equal(j.step(x, row(i)), fresh.step(x, row(i)));
            }
            j.commit(k);
        }
        compare(fresh, j);
    }
}
int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        bench<32>(30);
        bench<48>(48);
        return 0;
    }
    if (argc != 1)
        return 2;
    impulse<32>();
    impulse<48>();
    differential<32>();
    differential<48>();
    std::cout << "journal CPU differential passed: 16/32 and 16/48\n";
}
