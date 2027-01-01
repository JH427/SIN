// Isolated FRACTAL II state proof. No model ABI or serving entry points.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>

#define HIP(expr)                                                              \
  do {                                                                         \
    hipError_t err = (expr);                                                   \
    if (err != hipSuccess) {                                                   \
      fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(err));              \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

constexpr int Layers = 30, Banks = 16, Max = Banks - 1, ValueHeads = 32;
constexpr int Inner = 4096, Channels = 8192, State = 128 * Inner;
using Bank = float[Layers][State];
struct Tape {
  float kv[6144], alpha[32], beta[32];
};
static_assert(sizeof(Tape) * Layers == 744960 && sizeof(Bank) == 62914560);
struct Input {
  float q[Max * Channels], z[Max * Inner], alpha[Max * 32], beta[Max * 32];
  float bias[32], a[32], scale[128];
};
struct Output {
  float o[Max * Inner];
};

// Adapt storage only: one pointer table per layer for the actual delta kernel.
using W = const float *;
__device__ float f(W w, int i) { return w[i]; }
struct Memory {
  Bank *state;
  float *q, *z, *alpha, *beta, *o, *columns;
};
struct LinearRows {}; // unused default template argument
struct Full {
  int parent[Max];
  __device__ int source(int b) const { return parent[b] + 1; }
  __device__ int dest(int b) const { return b + 1; }
};
struct Next {
  __device__ int source(int) const { return 0; }
  __device__ int dest(int) const { return 0; }
};
#include "reference.inc"

struct Step {
  int row, src, dst;
};
struct Plan {
  Step steps[Max];
  int count;
};

// The tape survives the layer. Q and Z are used only by the scorer.
__global__ void save(const Input *in, Tape *tape) {
  int row = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
  if (j < 6144)
    tape[row].kv[j] = in->q[row * Channels + 2048 + j];
  if (j < 32) {
    tape[row].alpha[j] = in->alpha[row * 32 + j];
    tape[row].beta[j] = in->beta[row * 32 + j];
  }
}

// During scoring each CTA owns a head; all layers reuse the same scratch.
// During commit layers are independent: each CTA owns a (layer,head) pair.
template <bool Replay, bool Audit = false>
__global__ void scheduled(const Input *in, Output *out, const Tape *tape,
                          const float *start, float *slots, Plan plan, int n,
                          const Bank *expected = nullptr, int layer = 0,
                          unsigned *bad = nullptr) {
  int h = blockIdx.x, j = threadIdx.x, base = h * 16384 + j;
  if constexpr (Replay) {
    in += blockIdx.y;
    start += blockIdx.y * State;
    slots += blockIdx.y * State;
    tape += blockIdx.y * n;
  }
  __shared__ float tmp[128], q[128], k[128];
  auto sum = [&](float v) {
    tmp[j] = v;
    __syncthreads();
    for (int d = 64; d; d >>= 1) {
      if (j < d)
        tmp[j] += tmp[j + d];
      __syncthreads();
    }
    float r = tmp[0];
    __syncthreads();
    return r;
  };
  unsigned errors = 0;
  for (int t = 0; t < plan.count; t++) {
    auto [row, src, dst] = plan.steps[t];
    int a = row * 32 + h, x = (h % 16) * 128 + j;
    const float *kv;
    float alpha, beta;
    if constexpr (Replay) {
      kv = tape[row].kv;
      alpha = tape[row].alpha[h];
      beta = tape[row].beta[h];
    } else {
      kv = in->q + row * Channels + 2048;
      alpha = in->alpha[a];
      beta = in->beta[a];
      float v = in->q[row * Channels + x];
      q[j] = v * rsqrtf((sum(v * v) + 1e-6f) * 128);
    }
    float key = kv[x];
    k[j] = key * rsqrtf(sum(key * key) + 1e-6f);
    __syncthreads();
    alpha += in->bias[h];
    float decay =
        expf(in->a[h] * (fmaxf(alpha, 0) + log1pf(expf(-fabsf(alpha)))));
    auto before = (src < 0 ? start : slots + src * State) + base;
    auto after = slots + dst * State + base;
    float pred = 0;
    for (int i = 0; i < 128; i++)
      pred += k[i] * (before[128 * i] * decay);
    float dx = sig(beta) * (kv[2048 + h * 128 + j] - pred), z = 0;
    for (int i = 0; i < 128; i++) {
      float v = fmaf(before[128 * i], decay, k[i] * dx);
      after[128 * i] = v;
      if constexpr (!Replay)
        z += q[i] * v;
    }
    if constexpr (Audit) {
      for (int i = 0; i < 128; i++) {
        float actual = after[128 * i],
              ref = expected[row][layer][base + 128 * i];
        errors += !isfinite(actual) ||
                  __float_as_uint(actual) != __float_as_uint(ref);
      }
    }
    if constexpr (!Replay) {
      int idx = row * Inner + h * 128 + j;
      float norm = z * rsqrtf(sum(z * z) / 128 + 1e-6f) * in->scale[j];
      out->o[idx] = norm * sig(in->z[idx]);
    }
    // All threads must finish reading shared keys before the next row.
    __syncthreads();
  }
  if constexpr (Audit)
    if (errors)
      atomicAdd(bad, errors);
}

__global__ void compare(const float *x, const float *y, int count,
                        unsigned *bad) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < count &&
      (!isfinite(x[i]) || __float_as_uint(x[i]) != __float_as_uint(y[i])))
    atomicAdd(bad, 1u);
}

template <class T> T *alloc(int n) {
  void *p;
  HIP(hipMalloc(&p, n * sizeof(T)));
  return static_cast<T *>(p);
}
static unsigned seed = 427;
static float sample() {
  seed = 1664525u * seed + 1013904223u;
  return (int(seed >> 8) - 8388608) * 0x1p-23f;
}
static void check(unsigned *bad, const char *phase) {
  unsigned count;
  HIP(hipGetLastError());
  HIP(hipMemcpy(&count, bad, sizeof(count), hipMemcpyDeviceToHost));
  if (count) {
    fprintf(stderr, "%s: %u mismatches\n", phase, count);
    exit(1);
  }
}

int main() {
  hipDeviceProp_t prop{};
  HIP(hipGetDeviceProperties(&prop, 0));
  if (strncmp(prop.gcnArchName, "gfx1151", 7) != 0 || prop.warpSize != 32)
    return 2;
  auto ref = alloc<Bank>(Banks), start = alloc<Bank>(1),
       commit = alloc<Bank>(1);
  auto in = alloc<Input>(Layers), next = alloc<Input>(Layers);
  auto gold = alloc<Output>(Layers), out = alloc<Output>(Layers);
  auto mem = alloc<Memory>(2 * Layers);
  auto bad = alloc<unsigned>(1);
  HIP(hipMemset(bad, 0, sizeof(unsigned)));
  for (int l = 0; l < Layers; l++) {
    auto initial = new float[State];
    for (int i = 0; i < State; i++)
      initial[i] = sample() * .125f;
    HIP(hipMemcpy(ref[0][l], initial, State * 4, hipMemcpyHostToDevice));
    HIP(hipMemcpy(start[0][l], initial, State * 4, hipMemcpyHostToDevice));
    delete[] initial;
    Input host{};
    for (auto &v : host.bias)
      v = sample();
    for (auto &v : host.a)
      v = -.05f - .25f * (sample() + 1);
    for (auto &v : host.scale)
      v = 1 + .5f * sample();
    for (int phase = 0; phase < 2; phase++) {
      for (auto &v : host.q)
        v = sample();
      for (auto &v : host.z)
        v = sample();
      for (auto &v : host.alpha)
        v = sample();
      for (auto &v : host.beta)
        v = sample();
      auto p = (phase ? next : in) + l;
      Memory view{ref, p->q, p->z, p->alpha, p->beta, gold[l].o, nullptr};
      HIP(hipMemcpy(p, &host, sizeof(host), hipMemcpyHostToDevice));
      HIP(hipMemcpy(mem + phase * Layers + l, &view, sizeof(view),
                    hipMemcpyHostToDevice));
    }
  }
  // Positive control for the bit comparator: inject one NaN at the very
  // end of a private allocation. Comparing only a prefix must not pass.
  HIP(hipMemcpy(commit, start, sizeof(Bank), hipMemcpyDeviceToDevice));
  HIP(hipMemset(&commit[0][Layers - 1][State - 1], 0xff, sizeof(float)));
  compare<<<Layers * State / 256, 256>>>(commit[0][0], start[0][0],
                                         Layers * State, bad);
  unsigned detected;
  HIP(hipGetLastError());
  HIP(hipMemcpy(&detected, bad, sizeof(detected), hipMemcpyDeviceToHost));
  if (detected != 1)
    return 5;
  HIP(hipMemset(bad, 0, sizeof(unsigned)));
  hipEvent_t begin, end;
  HIP(hipEventCreate(&begin));
  HIP(hipEventCreate(&end));
  auto time = [&](auto launch) {
    HIP(hipEventRecord(begin));
    launch();
    HIP(hipGetLastError());
    HIP(hipEventRecord(end));
    HIP(hipEventSynchronize(end));
    float ms;
    HIP(hipEventElapsedTime(&ms, begin, end));
    return ms;
  };
  int n, slots;
  while (scanf("%d%d", &n, &slots) == 2) {
    if (n < 1 || n > Max || slots < 1 || slots > 4)
      return 3;
    Full full{};
    Plan plan{};
    plan.count = n;
    for (int i = 0; i < n; i++) {
      auto &s = plan.steps[i];
      if (scanf("%d%d%d%d", &full.parent[i], &s.row, &s.src, &s.dst) != 4 ||
          full.parent[i] < (i ? 0 : -1) || full.parent[i] >= i || s.row < 0 ||
          s.row >= n || s.src < -1 || s.src >= slots || s.dst < 0 ||
          s.dst >= slots)
        return 4;
    }
    auto scratch = alloc<float>(slots * State);
    auto tape = alloc<Tape>(Layers * n);
    auto baseline = [&]() {
      for (int l = 0; l < Layers; l++)
        delta<0, true><<<32, 128>>>(mem + l, in[l].bias, in[l].a, in[l].scale,
                                    l, 0, n, full);
    };
    auto score = [&]() {
      for (int l = 0; l < Layers; l++) {
        save<<<dim3(24, n), 256>>>(in + l, tape + l * n);
        scheduled<false><<<32, 128>>>(in + l, out + l, nullptr, start[0][l],
                                      scratch, plan, n);
      }
    };
    auto replay = [&](Plan path) {
      scheduled<true><<<dim3(32, Layers), 128>>>(in, nullptr, tape, start[0][0],
                                                 commit[0][0], path, n);
    };
    auto readout = [&](int rows) {
      for (int l = 0; l < Layers; l++)
        compare<<<rows * 16, 256>>>(gold[l].o, out[l].o, rows * Inner, bad);
      check(bad, "readout");
    };
    baseline();
    for (int l = 0; l < Layers; l++)
      scheduled<false, true><<<32, 128>>>(in + l, out + l, nullptr, start[0][l],
                                          scratch, plan, n, ref + 1, l, bad);
    check(bad, "transient");
    readout(n);
    score();
    readout(n);
    Plan paths[Max]{};
    int longest = 0;
    for (int b = 0; b < n; b++) {
      Plan &p = paths[b];
      for (int i = b; i >= 0; i = full.parent[i])
        p.count++;
      int i = b;
      for (int t = p.count - 1; t >= 0; t--) {
        p.steps[t] = {i, t ? 0 : -1, 0};
        i = full.parent[i];
      }
      if (p.count > paths[longest].count)
        longest = b;
    }
    replay(paths[longest]);
    HIP(hipDeviceSynchronize());
    for (int r = 0; r < 6; r++) {
      float a, b;
      auto combined = [&]() {
        score();
        replay(paths[longest]);
      };
      if (r % 2) {
        b = time(combined);
        a = time(baseline);
      } else {
        a = time(baseline);
        b = time(combined);
      }
      float c = time(score), d = time([&]() { replay(paths[longest]); });
      printf("time %.7g %.7g %.7g %.7g\n", a, b, c, d);
    }
    readout(n);
    // Destroy shared scratch before every-endpoint validation. Replay has no
    // pointer to scratch and uses only saved rows and static layer parameters.
    HIP(hipFree(scratch));
    scratch = alloc<float>(State); // one slot for forced successor checks
    for (int b = 0; b < n; b++) {
      HIP(hipMemset(commit, 0xff, sizeof(Bank)));
      replay(paths[b]);
      compare<<<Layers * State / 256, 256>>>(commit[0][0], ref[b + 1][0],
                                             Layers * State, bad);
      check(bad, "commit");
      // After the endpoint check, consume a distinct, fixed successor. Only
      // that reference bank changes; no other endpoint reads it again.
      Plan one{};
      one.count = 1;
      one.steps[0] = {0, -1, 0};
      for (int l = 0; l < Layers; l++) {
        delta<0, true><<<32, 128>>>(mem + Layers + l, next[l].bias, next[l].a,
                                    next[l].scale, l, b + 1, 1, Next{});
        scheduled<false, true><<<32, 128>>>(next + l, out + l, nullptr,
                                            commit[0][l], scratch, one, 1,
                                            ref + b + 1, l, bad);
      }
      check(bad, "successor");
      readout(1);
      printf("commit %d %d\n", b, paths[b].count);
    }
    compare<<<Layers * State / 256, 256>>>(start[0][0], ref[0][0],
                                           Layers * State, bad);
    check(bad, "rollback");
    HIP(hipFree(tape));
    HIP(hipFree(scratch));
  }
  HIP(hipEventDestroy(begin));
  HIP(hipEventDestroy(end));
  HIP(hipDeviceReset());
}
