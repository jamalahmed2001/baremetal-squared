/* Shared n_fma* for BAREMETAL_LIFT_NATIVE_FMA lifts. Same NaN rules as h_fma* / fma1f. */
#include "rt.h"

static float nan3f(float r, float a, float b, float c) {
  u32 br, ba, bb, bc; memcpy(&br, &r, 4); memcpy(&ba, &a, 4); memcpy(&bb, &b, 4); memcpy(&bc, &c, 4);
  if ((br << 1) > 0xFF000000u && (ba << 1) <= 0xFF000000u && (bb << 1) <= 0xFF000000u && (bc << 1) <= 0xFF000000u) br = 0xFFC00000u;
  memcpy(&r, &br, 4); return r;
}
static double nan3d(double r, double a, double b, double c) {
  u64 br, ba, bb, bc; memcpy(&br, &r, 8); memcpy(&ba, &a, 8); memcpy(&bb, &b, 8); memcpy(&bc, &c, 8);
  if ((br << 1) > 0xFFE0000000000000ull && (ba << 1) <= 0xFFE0000000000000ull && (bb << 1) <= 0xFFE0000000000000ull && (bc << 1) <= 0xFFE0000000000000ull) br = 0xFFF8000000000000ull;
  memcpy(&r, &br, 8); return r;
}
static float fma1f(float a, float b, float c, int ng, int sc) {
  if (a != a) return a;
  if (b != b) return b;
  if (c != c) return c;
  return nan3f(fmaf(ng ? -a : a, b, sc ? -c : c), a, b, c);
}
static double fma1d(double a, double b, double c, int ng, int sc) {
  if (a != a) return a;
  if (b != b) return b;
  if (c != c) return c;
  return nan3d(fma(ng ? -a : a, b, sc ? -c : c), a, b, c);
}

X128 n_fma_ps(X128 a, X128 b, X128 c, int ng, int sc) {
  X128 r; for (int k = 0; k < 4; k++) r.f[k] = fma1f(a.f[k], b.f[k], c.f[k], ng, sc); return r;
}
X128 n_fma_pd(X128 a, X128 b, X128 c, int ng, int sc) {
  X128 r; for (int k = 0; k < 2; k++) r.g[k] = fma1d(a.g[k], b.g[k], c.g[k], ng, sc); return r;
}
X128 n_fma_ss(X128 d, X128 a, X128 b, X128 c, int ng, int sc) {
  d.f[0] = fma1f(a.f[0], b.f[0], c.f[0], ng, sc); return d;
}
X128 n_fma_sd(X128 d, X128 a, X128 b, X128 c, int ng, int sc) {
  d.g[0] = fma1d(a.g[0], b.g[0], c.g[0], ng, sc); return d;
}
X128 n_fmas_ps(X128 a, X128 b, X128 c, int sub) {
  X128 r; for (int k = 0; k < 4; k++) r.f[k] = fma1f(a.f[k], b.f[k], c.f[k], 0, (k & 1) != sub); return r;
}
X128 n_fmas_pd(X128 a, X128 b, X128 c, int sub) {
  X128 r; for (int k = 0; k < 2; k++) r.g[k] = fma1d(a.g[k], b.g[k], c.g[k], 0, (k & 1) != sub); return r;
}
