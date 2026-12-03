/* Shared n_v* for BAREMETAL_LIFT_NATIVE_SIMD lifts. NEON where it maps; NaN rules match h_v*. */
#include "rt.h"
#include <arm_neon.h>
#include <string.h>

static inline float32x4_t x2f(X128 x) {
  float32x4_t v;
  memcpy(&v, &x, 16);
  return v;
}
static inline uint64x2_t x2q(X128 x) {
  uint64x2_t v;
  memcpy(&v, &x, 16);
  return v;
}
static inline X128 f2x(float32x4_t v) {
  X128 r;
  memcpy(&r, &v, 16);
  return r;
}
static inline X128 q2x(uint64x2_t v) {
  X128 r;
  memcpy(&r, &v, 16);
  return r;
}

static inline X128 nanprop4(X128 r, X128 a, X128 b) {
  for (int k = 0; k < 4; k++) r.f[k] = nanprop_f(r.f[k], a.f[k], b.f[k]);
  return r;
}

X128 n_vaddps(X128 a, X128 b) { return nanprop4(f2x(vaddq_f32(x2f(a), x2f(b))), a, b); }
X128 n_vsubps(X128 a, X128 b) { return nanprop4(f2x(vsubq_f32(x2f(a), x2f(b))), a, b); }
X128 n_vmulps(X128 a, X128 b) { return nanprop4(f2x(vmulq_f32(x2f(a), x2f(b))), a, b); }

X128 n_vaddss(X128 a, X128 b) {
  a.f[0] = nanprop_f(vgetq_lane_f32(vaddq_f32(x2f(a), x2f(b)), 0), a.f[0], b.f[0]);
  return a;
}
X128 n_vsubss(X128 a, X128 b) {
  a.f[0] = nanprop_f(vgetq_lane_f32(vsubq_f32(x2f(a), x2f(b)), 0), a.f[0], b.f[0]);
  return a;
}
X128 n_vmulss(X128 a, X128 b) {
  a.f[0] = nanprop_f(vgetq_lane_f32(vmulq_f32(x2f(a), x2f(b)), 0), a.f[0], b.f[0]);
  return a;
}

X128 n_vxorps(X128 a, X128 b) { return q2x(veorq_u64(x2q(a), x2q(b))); }
X128 n_vandps(X128 a, X128 b) { return q2x(vandq_u64(x2q(a), x2q(b))); }
X128 n_vpxor(X128 a, X128 b) { return n_vxorps(a, b); }

X128 n_vshufps(X128 a, X128 b, int m) {
  X128 r;
  r.f[0] = a.f[m & 3];
  r.f[1] = a.f[(m >> 2) & 3];
  r.f[2] = b.f[(m >> 4) & 3];
  r.f[3] = b.f[(m >> 6) & 3];
  return r;
}

X128 n_vblendps(X128 a, X128 b, int m) {
  uint32x4_t mask = {(m & 1) ? ~0u : 0u, (m & 2) ? ~0u : 0u, (m & 4) ? ~0u : 0u, (m & 8) ? ~0u : 0u};
  return f2x(vbslq_f32(mask, x2f(b), x2f(a)));
}

X128 n_vblendvps(X128 a, X128 b, X128 m) {
  int32x4_t ms;
  memcpy(&ms, &m, 16);
  uint32x4_t mask = vcltzq_s32(ms);
  return f2x(vbslq_f32(mask, x2f(b), x2f(a)));
}

X128 n_vhaddps(X128 a, X128 b) {
  float32x2_t sa = vpadd_f32(vget_low_f32(x2f(a)), vget_high_f32(x2f(a)));
  float32x2_t sb = vpadd_f32(vget_low_f32(x2f(b)), vget_high_f32(x2f(b)));
  X128 r;
  r.f[0] = nanprop_f(vget_lane_f32(sa, 0), a.f[0], a.f[1]);
  r.f[1] = nanprop_f(vget_lane_f32(sa, 1), a.f[2], a.f[3]);
  r.f[2] = nanprop_f(vget_lane_f32(sb, 0), b.f[0], b.f[1]);
  r.f[3] = nanprop_f(vget_lane_f32(sb, 1), b.f[2], b.f[3]);
  return r;
}
