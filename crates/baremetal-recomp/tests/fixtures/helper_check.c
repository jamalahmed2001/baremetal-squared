/* Bit-exact check of every out-of-line vector helper in rt_vec.h (#912 piece 1.4). helper_check.rs reads the
 * helpers from the preprocessed runtime and writes helpers_gen.h: one entry per helper that takes X128 and
 * integer arguments and returns X128. A helper with an alternative path (<name> and <name>_scalar both
 * defined, as -DRT_NEON_HELPERS makes them) is compared with its scalar reference; any other helper is run
 * against itself, a smoke check (crash, undefined or input-dependent results) that turns into the real
 * comparison as soon as the helper gets an alternative path.
 * Inputs: an exhaustive grid of edge values (float, double and integer lanes) over the last three vector
 * operands, then seeded random vectors. Integer arguments run every value in their range when the grid point
 * allows it, else a random one. Each FPCR setting (the rounding modes and the flush-to-zero and default-NaN
 * modes the MXCSR rounding and FTZ/DAZ controls would map to) repeats the grid and part of the random round.
 * Usage: helper_check [iterations per helper] [seed]. Exits 1 on any mismatch. */
#define IMAGE_BASE 0x140000000ull
#include "rt.h"
#include <stdio.h>
#include <stdlib.h>

#include "helper_inputs.h"

typedef X128 (*HF)(const X128 *v, const int *n);
typedef struct {
  const char *name;
  int alt, nx, ni, range[4];
  HF fast, ref;
  long cases, fails;
} Helper;

#include "helpers_gen.h"

#define NH (sizeof helpers / sizeof helpers[0])

/* Integer lanes: zero, ones, sign and saturation limits, byte and word patterns. */
static const u32 edge_i[] = {
  0, 1, 0xffffffff, 0x7f, 0x80, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000,
  0xffff8000, 0xffffff80, 0x80808080, 0x7f7f7f7f, 0x0f0f0f0f, 0x8f8f8f8f, 0x01020304, 0x0000001f, 0x0000003f,
};
#define NEI (sizeof edge_i / sizeof edge_i[0])

static long fails;
static u64 cur_fpcr;

static void check(Helper *h, const X128 *v, const int *n) {
  X128 got = h->fast(v, n), want = h->ref(v, n);
  h->cases++;
  if (got.q[0] == want.q[0] && got.q[1] == want.q[1]) return;
  h->fails++;
  if (fails++ >= 20) return;
  printf("MISMATCH %s fpcr=%#llx ints:", h->name, (unsigned long long)cur_fpcr);
  for (int i = 0; i < h->ni; i++) printf(" %d", n[i]);
  printf(" in:");
  for (int i = 0; i < h->nx; i++) printf(" %016llx%016llx", (unsigned long long)v[i].q[1], (unsigned long long)v[i].q[0]);
  printf(" want=%016llx%016llx got=%016llx%016llx\n", (unsigned long long)want.q[1], (unsigned long long)want.q[0],
         (unsigned long long)got.q[1], (unsigned long long)got.q[0]);
}

/* Every integer combination when there are at most 32, else one random combination. */
static void check_ints(Helper *h, const X128 *v) {
  int n[4] = { 0 }, combos = 1;
  for (int i = 0; i < h->ni; i++) combos *= h->range[i];
  if (combos > 32) {
    for (int i = 0; i < h->ni; i++) n[i] = (int)(next32() % (u32)h->range[i]);
    check(h, v, n);
    return;
  }
  for (int c = 0; c < combos; c++) {
    for (int i = 0, r = c; i < h->ni; i++) { n[i] = r % h->range[i]; r /= h->range[i]; }
    check(h, v, n);
  }
}

static X128 vec_i(void) { X128 r; for (int k = 0; k < 4; k++) r.d[k] = edge_i[next32() % NEI]; return r; }
static X128 vec_any(void) {
  switch (next32() % 4) {
  case 0: return vec_f();
  case 1: return vec_d();
  case 2: return vec_i();
  default: { X128 r; r.q[0] = next64(); r.q[1] = next64(); return r; }
  }
}

/* The grid over the last min(nx, 3) operands: operand j's lane l takes edge (index_j + l * j) mod N, so the
 * first grid operand is a broadcast and the others pair it with several values at once. */
static void grid(Helper *h, const void *edges, unsigned ne, int width) {
  int g = h->nx < 3 ? h->nx : 3, lanes = 16 / width;
  long total = 1;
  for (int j = 0; j < g; j++) total *= ne;
  X128 v[4];
  for (long c = 0; c < total; c++) {
    for (int i = 0; i < h->nx - g; i++) v[i] = vec_any();
    long d = c;
    for (int j = 0; j < g; j++) {
      unsigned r = (unsigned)(d % ne);
      d /= ne;
      X128 *x = &v[h->nx - g + j];
      for (int l = 0; l < lanes; l++) {
        unsigned e = (r + (unsigned)(l * j)) % ne;
        if (width == 4) x->d[l] = ((const u32 *)edges)[e]; else x->q[l] = ((const u64 *)edges)[e];
      }
    }
    check_ints(h, v);
  }
}

static void random_round(Helper *h, long iters) {
  X128 v[4];
  int n[4] = { 0 };
  for (long it = 0; it < iters; it++) {
    for (int i = 0; i < h->nx; i++) v[i] = vec_any();
    for (int i = 0; i < h->ni; i++) n[i] = (int)(next32() % (u32)h->range[i]);
    check(h, v, n);
  }
}

static u64 get_fpcr(void) { u64 v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static void set_fpcr(u64 v) { __asm__ volatile("msr fpcr, %0" : : "r"(v) : "memory"); }

int main(int argc, char **argv) {
  long iters = argc > 1 ? atol(argv[1]) : 20000;
  if (argc > 2) rng = strtoull(argv[2], 0, 0) | 1;
  printf("seed %#llx, %ld random cases per helper\n", (unsigned long long)rng, iters);
  /* Default, the three other rounding modes, FZ, DN, FZ + DN. */
  const u64 fpcrs[] = { 0, 1ull << 22, 2ull << 22, 3ull << 22, 1ull << 24, 1ull << 25, 3ull << 24 };
  u64 base = get_fpcr();
  for (unsigned f = 0; f < sizeof fpcrs / sizeof fpcrs[0]; f++) {
    long before = fails;
    cur_fpcr = fpcrs[f];
    set_fpcr((base & ~(0xfull << 22 | 3ull)) | fpcrs[f]);
    for (unsigned i = 0; i < NH; i++) {
      Helper *h = &helpers[i];
      grid(h, edge_f, NEF, 4);
      grid(h, edge_d, NED, 8);
      grid(h, edge_i, NEI, 4);
      random_round(h, f == 0 ? iters : iters / 4);
    }
    set_fpcr(base);
    printf("fpcr %#llx: %ld mismatches\n", (unsigned long long)fpcrs[f], fails - before);
  }
  for (unsigned i = 0; i < NH; i++)
    printf("%-5s %-20s %9ld cases %ld mismatches\n", helpers[i].alt ? "alt" : "self", helpers[i].name, helpers[i].cases,
           helpers[i].fails);
  printf("%s: %ld mismatches\n", fails ? "FAIL" : "PASS", fails);
  return fails != 0;
}
