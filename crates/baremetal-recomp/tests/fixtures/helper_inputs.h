/* Inputs shared by the vector-helper checks (neon_helpers.c, helper_check.c): a xorshift generator, edge
 * values (signed zeros, denormals, limits, infinities, quiet and signalling NaNs with payloads, values that
 * overflow or cancel in an FMA or round to a half), and lane generators that mix edge values, random bits and
 * random values of moderate size. Include after rt.h. */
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
