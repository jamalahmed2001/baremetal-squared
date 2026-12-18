/* Native host replacements and check-mode verifiers for signature-matched guest library routines (L2). */
#ifndef RT_HOST_LIB_H
#define RT_HOST_LIB_H
#if defined(RT_TSO) || defined(RT_TSO_ALL)
#define RT_HL_ACQ() __atomic_thread_fence(__ATOMIC_ACQUIRE)
#define RT_HL_REL() __atomic_thread_fence(__ATOMIC_RELEASE)
#else
#define RT_HL_ACQ() ((void)0)
#define RT_HL_REL() ((void)0)
#endif
static inline void rt_hl_fail(u32 rva, const char *n, u64 got, u64 want) {
  fprintf(stderr, "rt_host_lib mismatch at rva %#x (%s): host=%#llx lifted=%#llx\n", rva, n, (unsigned long long)got, (unsigned long long)want);
  rt_trap("host_lib check mismatch");
}
static inline void rt_host_memcpy(Cpu *c) { RT_HL_REL(); if (c->r[8]) memmove((void *)c->r[1], (const void *)c->r[2], (size_t)c->r[8]); RT_HL_ACQ(); c->r[0] = c->r[1]; c->r[4] += 8; }
static inline void rt_host_memmove(Cpu *c) { rt_host_memcpy(c); }
static inline void rt_host_memset(Cpu *c) { RT_HL_REL(); if (c->r[8]) memset((void *)c->r[1], (int)(c->r[2] & 0xff), (size_t)c->r[8]); c->r[0] = c->r[1]; c->r[4] += 8; }
static inline void rt_host_memcmp(Cpu *c) { int r = c->r[8] ? memcmp((const void *)c->r[1], (const void *)c->r[2], (size_t)c->r[8]) : 0; RT_HL_ACQ(); c->r[0] = (u32)(r < 0 ? -1 : r > 0 ? 1 : 0); c->r[4] += 8; }
static inline void rt_host_strlen(Cpu *c) { c->r[0] = (u64)strlen((const char *)c->r[1]); RT_HL_ACQ(); c->r[4] += 8; }
static inline void rt_host_wcslen(Cpu *c) { const u16 *p = (const u16 *)c->r[1]; u64 n = 0; while (p[n]) n++; RT_HL_ACQ(); c->r[0] = n; c->r[4] += 8; }
static inline void rt_host_strcmp(Cpu *c) { int r = strcmp((const char *)c->r[1], (const char *)c->r[2]); RT_HL_ACQ(); c->r[0] = (u32)(r < 0 ? -1 : r > 0 ? 1 : 0); c->r[4] += 8; }
static inline void rt_host_strchr(Cpu *c) { c->r[0] = (u64)(uintptr_t)strchr((const char *)c->r[1], (int)(c->r[2] & 0xff)); RT_HL_ACQ(); c->r[4] += 8; }
static inline void rt_host_sqrt(Cpu *c) { double a = c->x[0].g[0]; c->x[0].g[0] = nanfix_d(sqrt(a), a, a); c->r[4] += 8; }
static inline void rt_host_sqrtf(Cpu *c) { float a = c->x[0].f[0]; c->x[0].f[0] = nanfix_f(sqrtf(a), a, a); c->r[4] += 8; }
static inline void rt_host_spin_lock_u32(Cpu *c) { u32 *p = (u32 *)c->r[1]; while (__atomic_exchange_n(p, 1u, __ATOMIC_ACQUIRE) != 0u) while (__atomic_load_n(p, __ATOMIC_RELAXED) != 0u) __asm__ volatile("yield" ::: "memory"); c->r[4] += 8; }
static inline void rt_host_spin_unlock_u32(Cpu *c) { __atomic_store_n((u32 *)c->r[1], 0u, __ATOMIC_RELEASE); c->r[4] += 8; }
static inline void rt_host_atomic_inc_u32(Cpu *c) { c->r[0] = (u32)(__atomic_fetch_add((u32 *)c->r[1], 1u, __ATOMIC_SEQ_CST) + 1u); c->r[4] += 8; }
static inline void rt_host_atomic_dec_u32(Cpu *c) { c->r[0] = (u32)(__atomic_fetch_sub((u32 *)c->r[1], 1u, __ATOMIC_SEQ_CST) - 1u); c->r[4] += 8; }
static inline void rt_hl_chk_u64(Cpu *c, RtFn h, RtFn o, u32 rva, const char *n) { Cpu r = *c, g = *c; o(&r); h(&g); if (g.r[4] != r.r[4] || g.r[0] != r.r[0]) rt_hl_fail(rva, n, g.r[0], r.r[0]); *c = r; }
static inline void rt_hl_chk_cmp(Cpu *c, RtFn h, RtFn o, u32 rva, const char *n) { Cpu r = *c, g = *c; o(&r); h(&g); s32 a = (s32)g.r[0], b = (s32)r.r[0]; if (g.r[4] != r.r[4] || (a < 0) != (b < 0) || (a > 0) != (b > 0)) rt_hl_fail(rva, n, g.r[0], r.r[0]); *c = r; }
static inline void rt_hl_chk_f64(Cpu *c, RtFn h, RtFn o, u32 rva, const char *n) { Cpu r = *c, g = *c; o(&r); h(&g); if (g.r[4] != r.r[4] || g.x[0].q[0] != r.x[0].q[0]) rt_hl_fail(rva, n, g.x[0].q[0], r.x[0].q[0]); *c = r; }
static inline void rt_hl_chk_f32(Cpu *c, RtFn h, RtFn o, u32 rva, const char *n) { Cpu r = *c, g = *c; o(&r); h(&g); if (g.r[4] != r.r[4] || g.x[0].d[0] != r.x[0].d[0]) rt_hl_fail(rva, n, g.x[0].d[0], r.x[0].d[0]); *c = r; }
static inline void rt_hl_chk_w(Cpu *c, RtFn h, RtFn o, u32 rva, const char *n, u32 init, int rax) {
  u32 wr = init, wh = init; Cpu r = *c, g = *c; r.r[1] = (u64)&wr; g.r[1] = (u64)&wh; o(&r); h(&g);
  if (g.r[4] != r.r[4] || wh != wr || (rax && g.r[0] != r.r[0])) rt_hl_fail(rva, n, ((u64)wh << 32) | (u32)g.r[0], ((u64)wr << 32) | (u32)r.r[0]);
  o(c);
}
#define RT_HL_M64(N, F) static inline void rt_host_##N(Cpu *c) { c->x[0].g[0] = F(c->x[0].g[0]); c->r[4] += 8; } \
  static inline void rt_host_check_##N(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_f64(c, rt_host_##N, o, rva, #N); }
#define RT_HL_M32(N, F) static inline void rt_host_##N(Cpu *c) { c->x[0].f[0] = F(c->x[0].f[0]); c->r[4] += 8; } \
  static inline void rt_host_check_##N(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_f32(c, rt_host_##N, o, rva, #N); }
RT_HL_M64(floor, floor) RT_HL_M64(ceil, ceil) RT_HL_M64(trunc, trunc)
RT_HL_M32(floorf, floorf) RT_HL_M32(ceilf, ceilf) RT_HL_M32(truncf, truncf)
static inline void rt_host_check_sqrt(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_f64(c, rt_host_sqrt, o, rva, "sqrt"); }
static inline void rt_host_check_sqrtf(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_f32(c, rt_host_sqrtf, o, rva, "sqrtf"); }
static inline void rt_host_check_memcmp(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_cmp(c, rt_host_memcmp, o, rva, "memcmp"); }
static inline void rt_host_check_strcmp(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_cmp(c, rt_host_strcmp, o, rva, "strcmp"); }
static inline void rt_host_check_strlen(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_u64(c, rt_host_strlen, o, rva, "strlen"); }
static inline void rt_host_check_wcslen(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_u64(c, rt_host_wcslen, o, rva, "wcslen"); }
static inline void rt_host_check_strchr(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_u64(c, rt_host_strchr, o, rva, "strchr"); }
static inline void rt_host_check_spin_lock_u32(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_w(c, rt_host_spin_lock_u32, o, rva, "spin_lock_u32", 0u, 0); }
static inline void rt_host_check_spin_unlock_u32(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_w(c, rt_host_spin_unlock_u32, o, rva, "spin_unlock_u32", 1u, 0); }
static inline void rt_host_check_atomic_inc_u32(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_w(c, rt_host_atomic_inc_u32, o, rva, "atomic_inc_u32", 7u, 1); }
static inline void rt_host_check_atomic_dec_u32(Cpu *c, RtFn o, u32 rva) { rt_hl_chk_w(c, rt_host_atomic_dec_u32, o, rva, "atomic_dec_u32", 7u, 1); }
static inline void rt_host_check_memcpy(Cpu *c, RtFn o, u32 rva) {
  u64 dst = c->r[1], src = c->r[2], len = c->r[8], rsp0 = c->r[4];
  u8 *snap = 0, *out = 0;
  if (len > 0 && len <= (4u << 20)) { snap = (u8 *)malloc((size_t)len); out = (u8 *)malloc((size_t)len); if (snap && out) memcpy(snap, (const void *)src, (size_t)len); }
  Cpu ref = *c, host = *c; o(&ref);
  if (snap && out) {
    host.r[1] = (u64)out; host.r[2] = (u64)snap; rt_host_memcpy(&host);
    if (memcmp((const void *)dst, out, (size_t)len) != 0) rt_hl_fail(rva, "memcpy:bytes", dst, len);
    if (host.r[0] != (u64)out || ref.r[0] != dst) rt_hl_fail(rva, "memcpy:rax", host.r[0], ref.r[0]);
  } else { rt_host_memcpy(&host); if (host.r[0] != ref.r[0]) rt_hl_fail(rva, "memcpy:rax", host.r[0], ref.r[0]); }
  free(snap); free(out);
  if (ref.r[4] != rsp0 + 8) rt_hl_fail(rva, "memcpy:rsp", rsp0 + 8, ref.r[4]);
  *c = ref;
}
static inline void rt_host_check_memmove(Cpu *c, RtFn o, u32 rva) { rt_host_check_memcpy(c, o, rva); }
static inline void rt_host_check_memset(Cpu *c, RtFn o, u32 rva) {
  u64 dst = c->r[1], len = c->r[8], rsp0 = c->r[4];
  u8 *out = (len > 0 && len <= (4u << 20)) ? (u8 *)malloc((size_t)len) : 0;
  Cpu ref = *c, host = *c; o(&ref);
  if (out) {
    host.r[1] = (u64)out; rt_host_memset(&host);
    if (memcmp((const void *)dst, out, (size_t)len) != 0) rt_hl_fail(rva, "memset:bytes", dst, len);
    if (host.r[0] != (u64)out || ref.r[0] != dst) rt_hl_fail(rva, "memset:rax", host.r[0], ref.r[0]);
    free(out);
  } else if (ref.r[0] != dst) rt_hl_fail(rva, "memset:rax", dst, ref.r[0]);
  if (ref.r[4] != rsp0 + 8) rt_hl_fail(rva, "memset:rsp", rsp0 + 8, ref.r[4]);
  *c = ref;
}
#endif
