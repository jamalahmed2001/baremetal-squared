/* Exactness check for the NEON fast paths in rt_vec.h (-DRT_NEON_HELPERS): every fast path must give the
 * same bits as its scalar helper (<name>_scalar) for every input. Inputs: edge values (signed zeros,
 * denormals, infinities, quiet and signalling NaNs with payloads, limits, values that overflow or cancel
 * in an FMA), random bits and random normal values.
 * Each FPCR setting in `fpcrs` repeats the float checks: rounding modes, flush-to-zero, default NaN, and
 * alternate handling (AH, with FIZ) where the core has it (FEAT_AFP; elsewhere those bits read as zero).
 * Prints one line per helper with its case count; any mismatch prints the inputs and exits 1. */
#define IMAGE_BASE 0x140000000ull
#include "rt.h"
#include <stdio.h>
#include <stdlib.h>

static u64 rng = 0x9E3779B97F4A7C15ull;
static u64 next64(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static u32 next32(void) { return (u32)(next64() >> 16); }

static const u32 edge_f[] = {
  0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
  0x3f800000, 0xbf800000, 0x3f800001, 0x3f7fffff, 0x40000000, 0xc0000000, 0x3effffff, 0x33800000,
  0x7f7fffff, 0xff7fffff, 0x7f000000, 0x7e800000, 0x7f800000, 0xff800000,
  0x7fc00000, 0xffc00000, 0x7fc00001, 0xffc12345, 0x7f800001, 0xff800001, 0x7fa00000, 0x7fbfffff,
  0x00400000, 0x0000ffff, 0x1f800000, 0x5f800000, 0x3f000000, 0x4b000000, 0x4b800000, 0xcb7fffff,
  0x477fe000, 0x477ff000, 0x38800000, 0x387fc000, 0x33000000, 0x33000001, 0xc77fefff, 0x7e7fffff,
};
static const u64 edge_d[] = {
  0, 0x8000000000000000ull, 1, 0x8000000000000001ull, 0x000fffffffffffffull, 0x0010000000000000ull,
  0x3ff0000000000000ull, 0xbff0000000000000ull, 0x3ff0000000000001ull, 0x3fefffffffffffffull,
  0x7fefffffffffffffull, 0xffefffffffffffffull, 0x7fe0000000000000ull, 0x7ff0000000000000ull,
  0xfff0000000000000ull, 0x7ff8000000000000ull, 0xfff8000000000000ull, 0x7ff8000000000001ull,
  0x7ff0000000000001ull, 0xfff4000000000000ull, 0x0008000000000000ull, 0x3ca0000000000000ull,
};
#define NEF (sizeof edge_f / sizeof edge_f[0])
#define NED (sizeof edge_d / sizeof edge_d[0])

/* One float lane: an edge value, random bits, or a random value of moderate size. */
static u32 lane_f(void) {
  u32 k = next32() % 8;
  if (k < 3) return edge_f[next32() % NEF];
  if (k < 5) return next32();
  return (next32() & 0x80000000u) | ((100 + next32() % 56) << 23) | (next32() & 0x7fffff);
}
static u64 lane_d(void) {
  u32 k = next32() % 8;
  if (k < 3) return edge_d[next32() % NED];
  if (k < 5) return next64();
  return (next64() & 0x8000000000000000ull) | ((u64)(1000 + next32() % 48) << 52) | (next64() & 0xfffffffffffffull);
}
static X128 vec_f(void) { X128 r; for (int k = 0; k < 4; k++) r.d[k] = lane_f(); return r; }
static X128 vec_d(void) { X128 r; for (int k = 0; k < 2; k++) r.q[k] = lane_d(); return r; }
/* c close to -(a*b), so the FMA cancels to a small or zero result. */
static X128 cancel_f(X128 a, X128 b) { X128 c; for (int k = 0; k < 4; k++) { c.f[k] = -(a.f[k] * b.f[k]); if (next32() & 1) c.d[k] ^= next32() & 3; } return c; }
static X128 cancel_d(X128 a, X128 b) { X128 c; for (int k = 0; k < 2; k++) { c.g[k] = -(a.g[k] * b.g[k]); if (next32() & 1) c.q[k] ^= next32() & 3; } return c; }

static long fails;
static long counts[32];
static const char *names[32];
static void check(int id, const char *name, X128 fast, X128 slow, const X128 *in, int nin, int arg) {
  counts[id]++; names[id] = name;
  if (fast.q[0] == slow.q[0] && fast.q[1] == slow.q[1]) return;
  if (fails++ < 20) {
    printf("MISMATCH %s arg=%d fast=%016llx%016llx scalar=%016llx%016llx in:", name, arg,
           (unsigned long long)fast.q[1], (unsigned long long)fast.q[0], (unsigned long long)slow.q[1], (unsigned long long)slow.q[0]);
    for (int i = 0; i < nin; i++) printf(" %016llx%016llx", (unsigned long long)in[i].q[1], (unsigned long long)in[i].q[0]);
    printf("\n");
  }
}

static u64 get_fpcr(void) { u64 v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static void set_fpcr(u64 v) { __asm__ volatile("msr fpcr, %0" : : "r"(v) : "memory"); }
/* The FPCR bits a setting really took (AH and FIZ read as zero without FEAT_AFP). */
static u64 get_fpcr_in(u64 want, u64 base) { set_fpcr((base & ~(0xfull << 22 | 3ull)) | want); u64 v = get_fpcr() & (0xfull << 22 | 3ull); set_fpcr(base); return v; }

__attribute__((noinline)) static void float_round(long iters) {
  for (long it = 0; it < iters; it++) {
    X128 a = vec_f(), b = vec_f(), c = (it & 3) == 3 ? cancel_f(a, b) : vec_f(), d = vec_f();
    X128 in[4] = { a, b, c, d };
    for (int m = 0; m < 4; m++) {
      int ng = m & 1, sc = m >> 1;
      check(0, "fma_ps", h_fma_ps(a, b, c, ng, sc), h_fma_ps_scalar(a, b, c, ng, sc), in, 3, m);
      check(1, "fma_ss", h_fma_ss(d, a, b, c, ng, sc), h_fma_ss_scalar(d, a, b, c, ng, sc), in, 4, m);
    }
    check(2, "vaddps", h_vaddps(a, b), h_vaddps_scalar(a, b), in, 2, 0);
    check(3, "vsubps", h_vsubps(a, b), h_vsubps_scalar(a, b), in, 2, 0);
    check(4, "vmulps", h_vmulps(a, b), h_vmulps_scalar(a, b), in, 2, 0);
    check(5, "vdivps", h_vdivps(a, b), h_vdivps_scalar(a, b), in, 2, 0);
    check(6, "vhaddps", h_vhaddps(a, b), h_vhaddps_scalar(a, b), in, 2, 0);
    for (int p = 0; p < 32; p++) check(7, "vcmpps", h_vcmpps(a, b, p), h_vcmpps_scalar(a, b, p), in, 2, p);
    for (int i = 0; i < 8; i++) check(8, "vcvtps2ph", h_vcvtps2ph(a, i), h_vcvtps2ph_scalar(a, i), in, 1, i);
    check(9, "vblendvps", h_vblendvps(a, b, c), h_vblendvps_scalar(a, b, c), in, 3, 0);
    X128 ad = vec_d(), bd = vec_d(), cd = (it & 3) == 3 ? cancel_d(ad, bd) : vec_d();
    X128 ind[4] = { ad, bd, cd, d };
    for (int m = 0; m < 4; m++) {
      int ng = m & 1, sc = m >> 1;
      check(14, "fma_pd", h_fma_pd(ad, bd, cd, ng, sc), h_fma_pd_scalar(ad, bd, cd, ng, sc), ind, 3, m);
      check(15, "fma_sd", h_fma_sd(d, ad, bd, cd, ng, sc), h_fma_sd_scalar(d, ad, bd, cd, ng, sc), ind, 4, m);
    }
    check(18, "vaddpd", h_vaddpd(ad, bd), h_vaddpd_scalar(ad, bd), ind, 2, 0);
    check(19, "vsubpd", h_vsubpd(ad, bd), h_vsubpd_scalar(ad, bd), ind, 2, 0);
    check(20, "vmulpd", h_vmulpd(ad, bd), h_vmulpd_scalar(ad, bd), ind, 2, 0);
    check(21, "vdivpd", h_vdivpd(ad, bd), h_vdivpd_scalar(ad, bd), ind, 2, 0);
  }
}

int main(int argc, char **argv) {
  long iters = argc > 1 ? atol(argv[1]) : 200000;
  u64 base = get_fpcr();
#ifdef RT_FPCR_AH
  /* -DRT_FPCR_AH: the fix-ups rely on FPCR.AH, so only settings with AH apply. Without FEAT_AFP the bit reads as 0. */
  const u64 fpcrs[] = { 2ull, 3ull, 2ull | 1ull << 22, 2ull | 3ull << 22, 2ull | 1ull << 24, 2ull | 1ull << 25 };
  if (!(get_fpcr_in(2ull, base) & 2ull)) { printf("SKIP: no FEAT_AFP\nPASS: 0 mismatches\n"); return 0; }
  set_fpcr((base & ~(0xfull << 22 | 3ull)) | 2ull);
#else
  const u64 fpcrs[] = { 0, 1ull << 22, 2ull << 22, 3ull << 22, 1ull << 24, 1ull << 25, 3ull << 24, 1ull << 1, 3ull };
#endif
  /* Every edge triple for the FMA forms. */
  for (unsigned i = 0; i < NEF; i++) for (unsigned j = 0; j < NEF; j++) for (unsigned k = 0; k < NEF; k++) {
    X128 a, b, c; for (int l = 0; l < 4; l++) { a.d[l] = edge_f[i]; b.d[l] = edge_f[j]; c.d[l] = edge_f[(k + l) % NEF]; }
    X128 in[3] = { a, b, c };
    for (int m = 0; m < 4; m++) check(0, "fma_ps", h_fma_ps(a, b, c, m & 1, m >> 1), h_fma_ps_scalar(a, b, c, m & 1, m >> 1), in, 3, m);
  }
  for (unsigned i = 0; i < NED; i++) for (unsigned j = 0; j < NED; j++) for (unsigned k = 0; k < NED; k++) {
    X128 a, b, c; for (int l = 0; l < 2; l++) { a.q[l] = edge_d[i]; b.q[l] = edge_d[j]; c.q[l] = edge_d[(k + l) % NED]; }
    X128 in[3] = { a, b, c };
    for (int m = 0; m < 4; m++) check(14, "fma_pd", h_fma_pd(a, b, c, m & 1, m >> 1), h_fma_pd_scalar(a, b, c, m & 1, m >> 1), in, 3, m);
  }
#ifdef RT_FPCR_AH
  set_fpcr(base);
#endif
  /* pshufb: every index byte in every position, then random tables and indices. */
  for (int v = 0; v < 256; v++) {
    X128 a = vec_f(), b; for (int k = 0; k < 16; k++) b.b[k] = (u8)(v + 37 * k);
    X128 in[2] = { a, b };
    check(16, "vpshufb", h_vpshufb(a, b), h_vpshufb_scalar(a, b), in, 2, v);
  }
  for (long it = 0; it < iters; it++) {
    X128 a = vec_f(), b, c = vec_f(); for (int k = 0; k < 4; k++) b.d[k] = next32();
    X128 in[2] = { a, b };
    check(16, "vpshufb", h_vpshufb(a, b), h_vpshufb_scalar(a, b), in, 2, 0);
    X128 p, q; for (int k = 0; k < 4; k++) { u32 r = next32(); p.d[k] = (r & 1) ? r : (u32)(s32)(s16)r ^ (r & 0x10000u); q.d[k] = next32() >> (next32() & 31); }
    X128 inp[2] = { p, q };
    check(17, "vpackssdw", h_vpackssdw(p, q), h_vpackssdw_scalar(p, q), inp, 2, 0);
    check(9, "vblendvps", h_vblendvps(a, c, b), h_vblendvps_scalar(a, c, b), in, 2, 0);
  }
  /* The float checks under each FPCR setting: default, the three other rounding modes, FZ, DN, FZ + DN. */
  for (unsigned f = 0; f < sizeof fpcrs / sizeof fpcrs[0]; f++) {
    long before = fails;
    set_fpcr((base & ~(0xfull << 22 | 3ull)) | fpcrs[f]);
    float_round(f == 0 ? iters : iters / 4);
    set_fpcr(base);
    u64 got = get_fpcr_in(fpcrs[f], base);
    printf("fpcr %#llx (read back %#llx): %ld mismatches\n", (unsigned long long)fpcrs[f], (unsigned long long)got, fails - before);
  }
  for (int i = 0; i < 32; i++) if (names[i]) printf("%-10s %ld cases\n", names[i], counts[i]);
  printf("%s: %ld mismatches\n", fails ? "FAIL" : "PASS", fails);
  return fails != 0;
}
