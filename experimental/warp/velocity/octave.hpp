// IQ4_XS: use two eight-entry tables and a high-bit byte selector. The
// four unsigned selectors are independent. Sign-extend only after lookup.
__device__ inline unsigned octave(unsigned packed) {
  const unsigned low = packed & 0x07070707u;
  unsigned a = __builtin_amdgcn_perm(0xf6eaddcf, 0xbfad9881, low);
  unsigned b = __builtin_amdgcn_perm(0x71594535, 0x26190d01, low);
  unsigned choose = 0x03020100 | ((packed & 0x08080808) >> 1);
  return __builtin_amdgcn_perm(b, a, choose);
}
