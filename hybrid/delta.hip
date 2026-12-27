// Single sequence, one layer. All host tensors are contiguous FP32.
#include <hip/hip_runtime.h>
#include <cmath>

namespace {
constexpr int D = 128;

// Each lane owns a whole column of S. Adjacent lanes walk contiguous values.
__global__ void update(float *state, const float *input, float *out, int groups, int heads) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int group = h / (heads / groups);
    const float *v = input + 2 * groups * D;
    const float *g = v + heads * D;
    const float *beta = g + heads;
    const float qi = input[group * D + j];
    const float ki = input[(groups + group) * D + j];
    __shared__ float q[D], k[D];
    q[j] = qi * qi;
    k[j] = ki * ki;
    __syncthreads();
    for (int stride = D / 2; stride; stride /= 2) {
        if (j < stride) {
            q[j] += q[j + stride];
            k[j] += k[j + stride];
        }
        __syncthreads();
    }
    float qs = rsqrtf((q[0] + 1e-6f) * D);
    float ks = rsqrtf(k[0] + 1e-6f);
    __syncthreads();
    q[j] = qi * qs;
    k[j] = ki * ks;
    __syncthreads();

    float *column = state + h * D * D + j;
    float decay = expf(g[h]);
    float prediction = 0;
    for (int i = 0; i < D; ++i)
        prediction += k[i] * (column[i * D] * decay);
    float innovation = beta[h] * (v[h * D + j] - prediction);
    float result = 0;
    for (int i = 0; i < D; ++i) {
        float next = column[i * D] * decay + k[i] * innovation;
        column[i * D] = next;
        result += q[i] * next;
    }
    out[h * D + j] = result;
}
} // namespace

// Caller owns a device allocation: [state | q,k,v,g,beta | output].
extern "C" int delta_step(float *base, const float *in, float *out, int groups, int heads) {
    if (!base || !in || !out || groups < 1 || heads < 1 || heads > 128 || heads % groups)
        return hipErrorInvalidValue;
    float *x = base + heads * D * D;
    int n = (2 * groups + heads) * D + 2 * heads;
    hipError_t status = hipMemcpy(x, in, n * sizeof(float), hipMemcpyHostToDevice);
    if (status != hipSuccess) return status;
    update<<<heads, D>>>(base, x, x + n, groups, heads);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    return hipMemcpy(out, x + n, heads * D * sizeof(float), hipMemcpyDeviceToHost);
}
