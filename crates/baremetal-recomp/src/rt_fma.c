/* Shared n_fma* for BAREMETAL_LIFT_NATIVE_FMA lifts. Uses fma1f/fma1d from rt.h. */
#include "rt.h"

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
