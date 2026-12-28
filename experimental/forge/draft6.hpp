// Experimental proposal-only SH6. Never bind this representation to a target.
// Each lane encodes a 32-element Q8_0 block in one 1024-column tile.
constexpr int SH6Tile = 832;
__global__ void pack6(const u8 *src, u8 *dst) {
  int b = blockIdx.x * 256 + threadIdx.x, lane = b % 32;
  auto p = src + size_t(b) * 34;
  auto q = dst + size_t(b / 32) * SH6Tile;
  float d = h(p), peak = 0;
#pragma unroll
  for (int j = 0; j < 32; j++)
    peak = fmaxf(peak, fabsf(d * int8_t(p[2 + j])));
  __half step = __float2half_rn(peak / 31.f);
  reinterpret_cast<__half *>(q + 768)[lane] = step;
  unsigned planes[6] = {};
#pragma unroll
  for (int j = 0; j < 32; j++) {
    int v = __half2float(step)
                ? int(rintf((d * int8_t(p[2 + j])) / __half2float(step)))
                : 0;
    unsigned code = unsigned(min(31, max(-31, v))) & 63;
    planes[j / 8] |= (code & 15) << (4 * (j % 8));
    planes[4 + j / 16] |= (code >> 4) << (2 * (j % 16));
  }
#pragma unroll
  for (int j = 0; j < 6; j++)
    reinterpret_cast<unsigned *>(q)[32 * j + lane] = planes[j];
}
extern "C" int sh6_encode(const u8 *src, u8 *dst) {
  if (!src || !dst)
    return -1;
  pack6<<<Vocab / 4, 256>>>(src, dst);
  return hipGetLastError();
}
__global__ void proposal6(Memory *m, W output, int prefix) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= prefix + RecallSlots)
    return;
  auto row = output.p + size_t(proposal_id(m->recent, prefix, r)) * 2 * SH6Tile;
  float s = 0;
#pragma unroll
  for (int tile = 0; tile < 2; tile++) {
    auto p = row + tile * SH6Tile;
    float d = h(p + 768 + lane * 2);
    auto v = reinterpret_cast<const unsigned *>(p) + lane;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      int low = (v[32 * (j / 8)] >> (4 * (j % 8))) & 15;
      int high = (v[32 * (4 + j / 16)] >> (2 * (j % 16))) & 3;
      int code = ((low + 16 * high) ^ 32) - 32;
      s = fmaf(d * code, m->a[1024 * tile + 32 * lane + j], s);
    }
  }
  s = sum32(s);
  if (!lane)
    m->logits[r] = s;
}
