/* Runtime for lifted code: dispatch, imports, callbacks, CPUID. See docs/recompiler.md ("Runtime").
 * Prototype host and the real one share this file; the pluggable parts are rt_set_fallback (unresolved
 * targets) and the imports the host binds. */
#include "rt.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <signal.h>
#include <dlfcn.h>
#include <sys/ucontext.h>

#ifndef RT_MULTI
u8 *IMG; /* one image, compiled into the same dylib as the runtime */
#endif

static __thread u8 *tl_gs, *tl_lo, *tl_hi;
extern __thread u64 rt_resume_va;
static int env_flag_on(const char *name, int def_on);

/* VICTORY_TRACE_TRAP_IMPORTS: per-thread last-N import ring dumped by rt_trap (off = no cost). */
#define TRAP_IMPORT_RING_MAX 64
typedef struct {
  const char *name;
  u64 rax;
} TrapImport;
static __thread TrapImport trap_imps[TRAP_IMPORT_RING_MAX];
static __thread unsigned trap_imp_i;
static __thread unsigned trap_imp_n;
static __thread unsigned trap_imp_cap; /* 0 = unset/off, else 1..TRAP_IMPORT_RING_MAX */

static unsigned trap_import_cap(void) {
  if (trap_imp_cap) return trap_imp_cap;
  const char *e = getenv("VICTORY_TRACE_TRAP_IMPORTS");
  if (!e || !e[0] || e[0] == '0' || !strcmp(e, "false") || !strcmp(e, "no") || !strcmp(e, "off")) {
    trap_imp_cap = TRAP_IMPORT_RING_MAX + 1; /* sentinel: off */
    return 0;
  }
  unsigned n = 32;
  if (e[0] >= '1' && e[0] <= '9') {
    char *end = 0;
    unsigned long v = strtoul(e, &end, 10);
    if (end != e && v > 0) n = (unsigned)v;
  }
  if (n > TRAP_IMPORT_RING_MAX) n = TRAP_IMPORT_RING_MAX;
  trap_imp_cap = n;
  return n;
}

static void note_trap_import(const char *name, u64 rax) {
  unsigned cap = trap_import_cap();
  if (!cap || cap > TRAP_IMPORT_RING_MAX) return;
  trap_imps[trap_imp_i % cap] = (TrapImport){ .name = name, .rax = rax };
  trap_imp_i++;
  if (trap_imp_n < cap) trap_imp_n++;
}

static void dump_trap_imports(void) {
  unsigned cap = trap_import_cap();
  if (!cap || cap > TRAP_IMPORT_RING_MAX || !trap_imp_n) return;
  uint64_t tid = 0;
  pthread_threadid_np(0, &tid);
  fprintf(stderr, "rt_trap: last %u imports on thread %llu (oldest first):\n",
          trap_imp_n, (unsigned long long)tid);
  unsigned start = trap_imp_i - trap_imp_n;
  for (unsigned k = 0; k < trap_imp_n; k++) {
    TrapImport *e = &trap_imps[(start + k) % cap];
    fprintf(stderr, "rt_trap:   [%u] %s rax=%#llx\n", k, e->name ? e->name : "?",
            (unsigned long long)e->rax);
  }
}

void rt_trap(const char *why) {
  /* Wine-LKG: title int3/ud2 asserts — soft-return past the call (debugger step-over). */
  if (why && !strcmp(why, "int3/ud2")) {
    const char *e = getenv("VICTORY_SKIP_INT3");
    int on = !e || !(e[0] == '0' || !strcmp(e, "false") || !strcmp(e, "no") || !strcmp(e, "off"));
    if (on) {
      static unsigned n;
      unsigned k = ++n;
      if (k <= 8 || (k & (k - 1)) == 0)
        fprintf(stderr, "rt: SKIP_INT3 soft-return #%u from %p\n", k, __builtin_return_address(0));
      return;
    }
  }
  if (rt_resume_va) fprintf(stderr, "rt_trap: last resume address %#llx\n", (unsigned long long)rt_resume_va);
  /* Which lifted function trapped: its symbol (f_<rva> or fb_<rva>) and the image it is in. */
  Dl_info di;
  if (dladdr(__builtin_return_address(0), &di) && di.dli_sname)
    fprintf(stderr, "rt_trap: %s (in %s, %s)\n", why, di.dli_sname, di.dli_fname ? di.dli_fname : "?");
  else fprintf(stderr, "rt_trap: %s\n", why);
  dump_trap_imports();
  if (getenv("RT_TRAP_TLS") && tl_gs) { u64 *arr = *(u64 **)(tl_gs + 0x58); fprintf(stderr, "rt_trap: gs=%p tls_array=%p [0]=%llx [1]=%llx epoch0=%d\n", (void*)tl_gs, (void*)arr, arr ? (unsigned long long)arr[0] : 0, arr ? (unsigned long long)arr[1] : 0, arr && arr[0] ? *(int*)(arr[0] + 4) : 0); }
  abort();
}

/* ---- dispatch: one table per lifted image ----
 * A process can hold several images (the exe and the DLLs it ships), each a lifted unit of its own (a dylib that
 * defines IMG, rt_table and rt_unit; see rt_unit.c) registered by rt_image_add. An address belongs to the image whose
 * mapped range holds it. Built with -DRT_MULTI the runtime has no unit of its own; without it, a single image
 * compiled in beside the runtime is registered by rt_init(img, size). */
typedef struct {
  u8 *base; u64 size;
  const RtEntry *tab; unsigned n;
  u32 *hash;    /* index + 1 into tab, 0 = empty */
  u32 shift;
  const void *dylib; /* base of the dylib holding the lifted code, to tell a fault in it from one in the host */
} RtImg;
#define MAX_IMAGES 32
static RtImg images[MAX_IMAGES];
static unsigned n_images;

static inline u32 hash_of(const RtImg *m, u32 rva) { return (rva * 0x9E3779B1u) >> m->shift; }

static unsigned image_add(u8 *base, u64 size, const RtEntry *tab, unsigned n, u8 **slot) {
  if (n_images == MAX_IMAGES) rt_trap("too many lifted images");
  RtImg *m = &images[n_images];
  memset(m, 0, sizeof *m);
  m->base = base; m->size = size; m->tab = tab; m->n = n;
  u32 bits = 4;
  while ((1u << bits) < n * 2u) bits++;
  m->shift = 32 - bits;
  m->hash = calloc((size_t)1 << bits, sizeof(u32));
  if (!m->hash) rt_trap("out of memory building the dispatch hash");
  for (unsigned i = 0; i < n; i++) {
    u32 h = hash_of(m, tab[i].rva);
    while (m->hash[h]) h = (h + 1) & ((1u << bits) - 1);
    m->hash[h] = i + 1;
  }
  Dl_info di;
  m->dylib = dladdr(tab, &di) ? di.dli_fbase : 0;
  if (slot) *slot = base;
  __atomic_store_n(&n_images, n_images + 1, __ATOMIC_RELEASE); /* published once filled: other threads dispatch meanwhile */
  return n_images - 1;
}

void rt_image_add(u8 *base, u64 size, const RtUnit *u) { image_add(base, size, u->tab, *u->n, u->img); }

#ifdef RT_MULTI
void rt_init(u8 *img, u64 size) { (void)img; (void)size; rt_trap("rt_init: this runtime has no unit of its own (rt_image_add)"); }
#else
void rt_init(u8 *img, u64 size) {
  if (n_images) rt_trap("rt_init: an image is already attached");
  image_add(img, size, rt_table, rt_table_n, &IMG);
}
#endif

static inline const RtEntry *lookup(const RtImg *m, u32 rva) {
  u32 mask = (1u << (32 - m->shift)) - 1;
  for (u32 h = hash_of(m, rva); m->hash[h]; h = (h + 1) & mask)
    if (m->tab[m->hash[h] - 1].rva == rva) return &m->tab[m->hash[h] - 1];
  return 0;
}

/* The image holding the host instruction `pc`, by the dylib it is in: its base address, or 0. */
u64 rt_image_of_pc(u64 pc) {
  Dl_info di;
  if (!dladdr((void *)pc, &di)) return 0;
  for (unsigned i = 0; i < n_images; i++) if (images[i].dylib == di.dli_fbase) return (u64)images[i].base;
  return 0;
}

/* ---- imports ---- */
#define MAX_IMPORTS 16384
static _Alignas(16) u8 imp_area[MAX_IMPORTS * 16];
static RtImport imps[MAX_IMPORTS];
static unsigned n_imps;
static __thread const RtImport *rt_cur_imp; /* the import this thread is inside */
static __thread Cpu *rt_cur; /* innermost Cpu of this thread's lifted code that entered the host */
static __thread Cpu *rt_run; /* the Cpu of this thread's innermost rt_call_guest: what lifted code is running on */

u64 rt_import_bind(const RtImport *m) {
  if (n_imps == MAX_IMPORTS) rt_trap("too many imports");
  unsigned i = n_imps++;
  imps[i] = *m;
  imps[i].name = strdup(m->name ? m->name : "?");
  return (u64)(imp_area + (size_t)i * 16);
}
const char *rt_current_import(void) { return rt_cur_imp ? rt_cur_imp->name : 0; }
const char *rt_import_name(u64 t) {
  return t >= (u64)imp_area && t < (u64)(imp_area + sizeof imp_area) ? imps[(t - (u64)imp_area) / 16].name : 0;
}

typedef u64 (*FnI)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);
typedef double (*FnD)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);
typedef float (*FnF)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);
/* Narrow float/int callees: world frames burn ~66k CRT math crossings/frame through the 16+8 trampoline. */
typedef float (*FnF1)(float);
typedef float (*FnF2)(float, float);
typedef double (*FnD1)(double);
typedef double (*FnD2)(double, double);
typedef u64 (*FnI1)(u64);

static RtGuestImportHook guest_import_enter_hook;
static RtGuestImportHook guest_import_leave_hook;
void rt_set_guest_import_hooks(RtGuestImportHook enter, RtGuestImportHook leave) {
  guest_import_enter_hook = enter;
  guest_import_leave_hook = leave;
}

/* VICTORY_IMPORT_LEAF=1: float leafs and 1-int (QPC-shaped) skip frame-time import hooks. */
static int import_leaf_on(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("VICTORY_IMPORT_LEAF");
    v = e && e[0] && e[0] != '0';
  }
  return v;
}

/* Pure float/double args, ≤2, float/double result: exp2f / powf / atan2f shape. */
static int is_float_leaf(const RtImport *m) {
  if (m->raw || m->argc == 0 || m->argc > 2 || m->bmask || m->hmask) return 0;
  if (m->ret != RT_RET_F32 && m->ret != RT_RET_F64) return 0;
  unsigned all = (1u << m->argc) - 1;
  return ((m->fmask | m->smask) & all) == all;
}

/* Single integer arg, integer/void result: QueryPerformanceCounter shape (not WFSO ii>w). */
static int is_int1_leaf(const RtImport *m) {
  if (m->raw || m->argc != 1 || m->bmask || m->hmask) return 0;
  if (m->fmask | m->smask) return 0;
  return m->ret == RT_RET_I32 || m->ret == RT_RET_I64 || m->ret == RT_RET_VOID;
}

static int try_float_leaf(Cpu *c, const RtImport *m) {
  if (!is_float_leaf(m)) return 0;
  if (m->ret == RT_RET_F32) {
    if (m->argc == 1) c->x[0].f[0] = ((FnF1)m->fn)(c->x[0].f[0]);
    else c->x[0].f[0] = ((FnF2)m->fn)(c->x[0].f[0], c->x[1].f[0]);
  } else {
    if (m->argc == 1) c->x[0].g[0] = ((FnD1)m->fn)(c->x[0].g[0]);
    else c->x[0].g[0] = ((FnD2)m->fn)(c->x[0].g[0], c->x[1].g[0]);
  }
  return 1;
}

static int try_int1_leaf(Cpu *c, const RtImport *m) {
  if (!is_int1_leaf(m)) return 0;
  u64 r = ((FnI1)m->fn)(c->r[1]); /* rcx */
  if (m->ret == RT_RET_I32) c->r[0] = (u32)r;
  else if (m->ret == RT_RET_I64) c->r[0] = r;
  return 1;
}

static void import_call(Cpu *c, const RtImport *m) {
  Cpu *saved = rt_cur;
  const RtImport *saved_imp = rt_cur_imp;
  rt_cur = c;
  rt_cur_imp = m;
  /* RT_TRACE_IMPORTS=1: one line per import call (thread, name, the first four integer arguments, and the result
   * below), the sequence to compare against another host. */
  static int trace = -1;
  if (trace < 0) trace = getenv("RT_TRACE_IMPORTS") != 0;
  if (trace) {
    uint64_t tid; pthread_threadid_np(0, &tid);
    fprintf(stderr, "imp t%llu %s(%llx,%llx,%llx,%llx)\n", (unsigned long long)tid, m->name, (unsigned long long)c->r[1], (unsigned long long)c->r[2], (unsigned long long)c->r[8], (unsigned long long)c->r[9]);
  }
  /* Leaf fast path: direct narrow call. With VICTORY_IMPORT_LEAF=1, skip import hooks (drops Imports count). */
  int leaf = import_leaf_on();
  if (!m->raw && (is_float_leaf(m) || is_int1_leaf(m))) {
    if (!leaf && guest_import_enter_hook) guest_import_enter_hook();
    if (try_float_leaf(c, m) || try_int1_leaf(c, m)) {
      if (!leaf && guest_import_leave_hook) guest_import_leave_hook();
      if (trace) fprintf(stderr, "  = %llx\n", (unsigned long long)c->r[0]);
      note_trap_import(m->name, c->r[0]);
      rt_cur = saved;
      rt_cur_imp = saved_imp;
      c->r[4] += 8;
      return;
    }
    if (!leaf && guest_import_leave_hook) guest_import_leave_hook();
  }
  if (guest_import_enter_hook) guest_import_enter_hook();
  if (m->raw) {
    m->raw(c);
  } else {
    static const u8 reg[4] = { 1, 2, 8, 9 }; /* rcx rdx r8 r9 */
    u64 ia[16] = {0}; double da[8] = {0};
    unsigned ni = 0, nf = 0;
    for (unsigned i = 0; i < m->argc; i++) {
      int isf = (m->fmask | m->smask) >> i & 1;
      u64 v = i < 4 ? (isf ? c->x[i].q[0] : c->r[reg[i]]) : ld64((u8 *)(c->r[4] + 8 + 8 * (u64)i));
      if (m->bmask >> i & 1) v &= 0xff; else if (m->hmask >> i & 1) v &= 0xffff; /* Apple arm64 callees may assume extended narrow arguments */
      if (isf) { if (nf == 8) rt_trap("more than 8 floating-point import arguments"); memcpy(&da[nf++], &v, 8); }
      else { if (ni == 16) rt_trap("more than 16 integer import arguments"); ia[ni++] = v; }
    }
    switch (m->ret) {
    case RT_RET_F64: c->x[0].g[0] = ((FnD)m->fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], ia[6], ia[7], ia[8], ia[9], ia[10], ia[11], ia[12], ia[13], ia[14], ia[15], da[0], da[1], da[2], da[3], da[4], da[5], da[6], da[7]); break;
    case RT_RET_F32: c->x[0].f[0] = ((FnF)m->fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], ia[6], ia[7], ia[8], ia[9], ia[10], ia[11], ia[12], ia[13], ia[14], ia[15], da[0], da[1], da[2], da[3], da[4], da[5], da[6], da[7]); break;
    default: {
      u64 r = ((FnI)m->fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], ia[6], ia[7], ia[8], ia[9], ia[10], ia[11], ia[12], ia[13], ia[14], ia[15], da[0], da[1], da[2], da[3], da[4], da[5], da[6], da[7]);
      /* A 32-bit result leaves the upper half of x0 undefined on arm64; Windows code reads eax. */
      c->r[0] = m->ret == RT_RET_I32 ? (u32)r : m->ret == RT_RET_VOID ? c->r[0] : r;
    }
    }
  }
  if (guest_import_leave_hook) guest_import_leave_hook();
  if (trace) fprintf(stderr, "  = %llx\n", (unsigned long long)c->r[0]);
  note_trap_import(m->name, c->r[0]);
  rt_cur = saved;
  rt_cur_imp = saved_imp;
  c->r[4] += 8; /* the import's `ret`: pop the return address the call pushed */
}

/* ---- unresolved targets ---- */
static RtFallback fallback;
static u64 seen[2048];
static unsigned n_seen;
static pthread_mutex_t seen_lock = PTHREAD_MUTEX_INITIALIZER;
void rt_set_fallback(RtFallback f) { fallback = f; }
u64 rt_unresolved_count(void) { return n_seen; }

void rt_unresolved(Cpu *c, u64 t) {
  pthread_mutex_lock(&seen_lock);
  int fresh = 1;
  for (unsigned i = 0; i < n_seen; i++) if (seen[i] == t) fresh = 0;
  if (fresh && n_seen < 2048) seen[n_seen++] = t;
  pthread_mutex_unlock(&seen_lock);
  if (fresh) {
    const RtImg *in = 0;
    for (unsigned i = 0; i < n_images; i++) if (t - (u64)images[i].base < images[i].size) in = &images[i];
    fprintf(stderr, "rt: unresolved guest target %#llx (%s, rva %#llx)\n", (unsigned long long)t,
            in ? "inside an image, not a lifted function start" : "outside every image",
            (unsigned long long)(in ? t - (u64)in->base : t));
  }
  if (fallback) { fallback(c, t); return; }
  /* Wine-LKG: garbage/unlifted indirect call — soft-return like a void callee (rax=0, pop ret). */
  if (env_flag_on("VICTORY_SKIP_UNRESOLVED", 1)) {
    static unsigned n;
    unsigned k = ++n;
    if (k <= 8 || (k & (k - 1)) == 0)
      fprintf(stderr, "rt: SKIP_UNRESOLVED soft-return #%u target %#llx\n", k, (unsigned long long)t);
    c->r[0] = 0;
    c->r[4] += 8;
    return;
  }
  fprintf(stderr, "rt: no fallback installed\n");
  abort();
}

void rt_dispatch(Cpu *c, u64 target) {
  // One-entry TLS IC: hot indirect calls often repeat the same target.
  static __thread u64 ic_target;
  static __thread void (*ic_fn)(Cpu *);
  static __thread const RtImport *ic_imp;
  if (__builtin_expect(target == ic_target, 1)) {
    if (ic_fn) {
      ic_fn(c);
      return;
    }
    if (ic_imp) {
      import_call(c, ic_imp);
      return;
    }
  }
  for (unsigned i = 0, n = __atomic_load_n(&n_images, __ATOMIC_ACQUIRE); i < n; i++) {
    const RtImg *m = &images[i];
    u64 rva = target - (u64)m->base;
    if (__builtin_expect(rva < m->size, 1)) {
      const RtEntry *e = lookup(m, (u32)rva);
      if (__builtin_expect(e != 0, 1)) {
        ic_target = target;
        ic_fn = e->fn;
        ic_imp = 0;
        e->fn(c);
        return;
      }
      rt_unresolved(c, target);
      return;
    }
  }
  if (target - (u64)imp_area < sizeof imp_area) {
    unsigned i = (unsigned)((target - (u64)imp_area) / 16);
    if (i < n_imps) {
      ic_target = target;
      ic_fn = 0;
      ic_imp = &imps[i];
      import_call(c, &imps[i]);
      return;
    }
  }
  rt_unresolved(c, target);
}

/* ---- guest threads and callbacks ---- */

void rt_thread_init(u8 *gs, u8 *lo, u8 *hi) { tl_gs = gs; tl_lo = lo; tl_hi = hi; }

static void thread_defaults(void) {
  if (!tl_hi) {
    size_t n = 1 << 20;
    tl_lo = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (tl_lo == MAP_FAILED) rt_trap("cannot allocate a guest stack");
    tl_hi = tl_lo + n;
  }
  if (!tl_gs) {
    tl_gs = calloc(1, 0x2000);
    st64(tl_gs + 0x30, (u64)tl_gs); st64(tl_gs + 0x08, (u64)tl_hi); st64(tl_gs + 0x10, (u64)tl_lo);
  }
}

/* One per rt_call_guest in progress on this thread: where its fake return address is, and the Cpu of the host call it was
 * made from (null at the bottom). An unwind that gets to the bottom of a callback continues in that guest frame. */
typedef struct RtCb { struct RtCb *prev; u64 slot; Cpu *host; } RtCb;
static __thread RtCb *rt_cb_top;

int rt_callback_context(u64 slot, Cpu *regs, u64 *rip, u64 *rsp) {
  for (RtCb *cb = rt_cb_top; cb; cb = cb->prev) {
    if (cb->slot != slot) continue;
    if (!cb->host) return 0;
    *regs = *cb->host;
    *rip = ld64((u8 *)cb->host->r[4]);
    *rsp = cb->host->r[4] + 8;
    return 1;
  }
  return 0;
}

u64 rt_call_guest(u64 target, const u64 *args, u32 n, u32 fmask, u64 *xmm0) {
  static const u8 reg[4] = { 1, 2, 8, 9 };
  thread_defaults();
  Cpu c; memset(&c, 0, sizeof c);
  c.gs_base = (u64)tl_gs;
  /* Below the innermost running frame (minus a margin for what the host call itself may have used), else the stack top. */
  /* On the stack's top, a margin: the callee may read stack arguments of an import call past what the caller wrote. */
  u64 top = rt_cur ? rt_cur->r[4] - 0x200 : (u64)tl_hi - 0x100;
  top &= ~15ull;
  u64 need = (0x28 + 8 * (n > 4 ? n - 4 : 0) + 15) & ~15ull;
  u64 sp = top - need - 8; /* rsp = 8 mod 16 after the (fake) call */
  if (sp < (u64)tl_lo + 0x1000) rt_trap("guest stack overflow in a callback");
  st64((u8 *)sp, 0);
  for (u32 i = 0; i < n; i++) {
    if (i < 4) { if (fmask >> i & 1) c.x[i].q[0] = args[i]; else c.r[reg[i]] = args[i]; }
    else st64((u8 *)(sp + 8 + 8 * (u64)i), args[i]);
  }
  c.r[4] = sp;
  Cpu *saved = rt_cur, *saved_run = rt_run;
  RtCb cb = { rt_cb_top, sp, saved };
  rt_cb_top = &cb;
  rt_cur = 0; rt_run = &c; /* the callee is the new innermost frame; an import it calls sets rt_cur itself */
  /* Belt RtFrame so SEH→rt_resume has a longjmp pad when no-pad lifts push none. */
  RtFrame fr;
  rt_frame_enter(&fr, &c);
  if (_setjmp(fr.jb)) {
    if (rt_resume_call) rt_resume_enter(&c);
    else if (rt_resume_va) {
      u64 cont = rt_resume_va;
      rt_resume_va = 0;
      rt_dispatch(&c, cont);
    }
  } else {
    rt_dispatch(&c, target);
  }
  rt_frame_leave(&fr);
  rt_cur = saved; rt_run = saved_run;
  rt_cb_top = cb.prev;
  if (xmm0) *xmm0 = c.x[0].q[0];
  return c.r[0];
}

/* ---- CPUID, XGETBV, RDTSC: the console's CPU ----
 * The Xbox Series X is a custom Zen 2 part (8 cores, 16 threads, 3.8 GHz, AVX2/FMA/BMI2/AES/PCLMUL/SHA/ADX, no
 * AVX-512). What victory-hle reports (IsProcessorFeaturePresent: SSE..SSE4.2, RDTSC, NX, CX16, XSAVE, RDRAND) is a
 * subset of this. The family/model and brand string are those of a retail Zen 2 (family 17h, model 71h) with the
 * console's core count; the title's own CPU checks are the only consumer, so only feature bits matter. */
#define B(n) (1u << (n))
static const u32 F1_ECX = B(0) | B(1) | B(3) | B(9) | B(12) | B(13) | B(19) | B(20) | B(22) | B(23) | B(25) | B(26) | B(27) | B(28) | B(29) | B(30);
/* SSE3 PCLMUL MONITOR SSSE3 FMA CX16 SSE4.1 SSE4.2 MOVBE POPCNT AES XSAVE OSXSAVE AVX F16C RDRAND (no hypervisor bit) */
static const u32 F1_EDX = 0x178BFBFF; /* FPU .. SSE2, HTT, as every Zen */
/* leaf 7: FSGSBASE BMI1 AVX2 SMEP BMI2 INVPCID RDSEED ADX SMAP CLFLUSHOPT CLWB SHA */
static const u32 F7_EBX = B(0) | B(3) | B(5) | B(7) | B(8) | B(10) | B(18) | B(19) | B(20) | B(23) | B(24) | B(29);
/* 0x80000001 ecx: LAHF, CMP_LEGACY, ABM (lzcnt), SSE4A, MISALIGNSSE, 3DNOWPREFETCH, OSVW, TOPOEXT ... */
static const u32 FX1_ECX = 0x75C237FB;
static const u32 FX1_EDX = 0x2FD3FBFF; /* SYSCALL, NX, MMXEXT, FXSR_OPT, 1G pages, RDTSCP, LM */

/* Per-thread virtual APIC id for VICTORY_CPU_TOPOLOGY=1|unique (HLE calls rt_set_vcpu).
 * Without it every leaf returned id 0, so per-core queues all collapsed. */
static __thread u32 rt_vcpu;
static __thread int rt_vcpu_set;
static __thread int rt_vcpu_counted;
static __thread u32 rt_vcpu_counted_id;
static _Atomic int rt_topo_cached = -1;
static _Atomic u32 rt_vcpu_id_counts[64];

static int rt_topo_on(void) {
  int v = atomic_load(&rt_topo_cached);
  if (v >= 0) return v;
  const char *e = getenv("VICTORY_CPU_TOPOLOGY");
  v = (e && (!strcmp(e, "1") || !strcmp(e, "on") || !strcmp(e, "unique") || !strcmp(e, "unique-check"))) ? 1 : 0;
  atomic_store(&rt_topo_cached, v);
  return v;
}

static void rt_vcpu_uncount(void) {
  if (!rt_vcpu_counted) return;
  if (rt_vcpu_counted_id < 64) {
    atomic_fetch_sub_explicit(&rt_vcpu_id_counts[rt_vcpu_counted_id], 1, memory_order_relaxed);
  }
  rt_vcpu_counted = 0;
}

void rt_set_vcpu(u32 id) {
  id &= 0xffu;
  rt_vcpu_uncount();
  rt_vcpu = id;
  rt_vcpu_set = 1;
  if (id < 64) {
    atomic_fetch_add_explicit(&rt_vcpu_id_counts[id], 1, memory_order_relaxed);
    rt_vcpu_counted_id = id;
    rt_vcpu_counted = 1;
  }
}

void rt_clear_vcpu(void) {
  rt_vcpu_uncount();
  rt_vcpu_set = 0;
  rt_vcpu = 0;
}

u32 rt_get_vcpu(void) {
  return (rt_topo_on() && rt_vcpu_set) ? rt_vcpu : 0;
}

void rt_vcpu_census(u32 *live, u32 *distinct) {
  u32 l = 0, d = 0;
  for (u32 i = 0; i < 64; i++) {
    u32 c = atomic_load_explicit(&rt_vcpu_id_counts[i], memory_order_relaxed);
    if (c) {
      l += c;
      d++;
    }
  }
  if (live) *live = l;
  if (distinct) *distinct = d;
}

static u32 rt_apic_id(void) { return rt_get_vcpu(); }

void rt_cpuid(u32 leaf, u32 sub, u32 *a, u32 *b, u32 *c, u32 *d) {
  static const char brand[48] = "AMD Custom APU (Xbox Series X, Zen 2 emulated)";
  u32 apic = rt_apic_id();
  *a = *b = *c = *d = 0;
  switch (leaf) {
  case 0: *a = 0x10; *b = 0x68747541; *d = 0x69746e65; *c = 0x444d4163; break; /* "AuthenticAMD" in ebx, edx, ecx */
  case 1: *a = 0x00870F10; *b = (apic << 24) | (16u << 16) | (8u << 8); *c = F1_ECX; *d = F1_EDX; break;
  case 6: *a = 4; break; /* ARAT */
  case 7: if (sub == 0) { *b = F7_EBX; *c = B(2) | B(22); } break; /* UMIP, RDPID */
  case 0xB: /* x2APIC topology: SMT level (2 threads), then core level (16 logical); edx = x2APIC id */
    if (sub == 0) { *a = 1; *b = 2; *c = 0x100; *d = apic; }
    else if (sub == 1) { *a = 4; *b = 16; *c = 0x201; *d = apic; }
    break;
  case 0xD:
    if (sub == 0) { *a = 7; *b = *c = 0x340; } else if (sub == 1) *a = 0xF; /* x87+SSE+AVX state; XSAVEOPT/C, XGETBV1 */
    else if (sub == 2) { *a = 0x100; *b = 0x240; } /* AVX high halves */
    break;
  case 0x80000000: *a = 0x8000001F; *b = 0x68747541; *d = 0x69746e65; *c = 0x444d4163; break;
  case 0x80000001: *a = 0x00870F10; *c = FX1_ECX; *d = FX1_EDX; break;
  case 0x80000002: case 0x80000003: case 0x80000004: {
    const char *p = brand + 16 * (leaf - 0x80000002);
    memcpy(a, p, 4); memcpy(b, p + 4, 4); memcpy(c, p + 8, 4); memcpy(d, p + 12, 4);
    break;
  }
  case 0x80000007: *d = B(8); break; /* invariant TSC */
  case 0x80000008: *a = 0x3030; *c = 0x400F; break; /* 48-bit physical and virtual, 16 threads */
  default: break;
  }
}
u64 rt_xgetbv(u32 index) { return index == 0 ? 7 : 0; } /* x87 | SSE | AVX */
/* One tick per nanosecond, the same 1 GHz the HLE reports for the performance counter. */
u64 rt_rdtsc(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* ---- exceptions: frames, resuming at a landing pad, faults in lifted code ---- */
static __thread RtFrame *rt_frames;
__thread u64 rt_resume_va;
__thread u64 rt_resume_ret_va;
__thread int rt_resume_call;

void rt_frame_enter(RtFrame *fr, Cpu *c) {
  fr->prev = rt_frames; fr->c = c; fr->entry_rsp = c->r[4]; fr->cur = rt_cur; fr->cur_imp = rt_cur_imp; fr->cb = rt_cb_top;
  rt_frames = fr;
}
void rt_frame_leave(RtFrame *fr) { rt_frames = fr->prev; }

/* Is `va` the start of a lifted function (not a landing pad)? */
static int is_function_start(u64 va) {
  for (unsigned i = 0, n = __atomic_load_n(&n_images, __ATOMIC_ACQUIRE); i < n; i++) {
    const RtImg *m = &images[i];
    if (va - (u64)m->base < m->size) { const RtEntry *e = lookup(m, (u32)(va - (u64)m->base)); return e && !e->pad; }
  }
  return 0;
}

void rt_resume(const u64 *gpr, const X128 *xmm, u64 rip, u64 ret) {
  /* Frames of deeper functions have their entry rsp at or below the unwound rsp; the target is the first above. */
  RtFrame *fr = rt_frames;
  while (fr && fr->entry_rsp <= gpr[4]) fr = fr->prev;
  /* Soft: title-word rsp bump left every frame <= gpr[4]; use top instead of trap. */
  if (!fr) {
    fr = rt_frames;
    if (fr) fprintf(stderr, "rt_resume: no frame above rsp=%#llx; soft-using top entry_rsp=%#llx\n",
                    (unsigned long long)gpr[4], (unsigned long long)fr->entry_rsp);
  }
  if (!fr) rt_trap("no frame to resume in");
  Cpu *c = fr->c;
  memcpy(c->r, gpr, sizeof c->r);
  memcpy(c->x, xmm, sizeof c->x);
  rt_frames = fr; rt_cur = fr->cur; rt_cur_imp = (const RtImport *)fr->cur_imp; rt_run = c; rt_cb_top = (RtCb *)fr->cb;
  rt_resume_va = rip; rt_resume_ret_va = ret; rt_resume_call = is_function_start(rip);
  longjmp(fr->jb, 1);
}

/* After the longjmp, in a frame whose function was asked to "call" `rt_resume_va`. */
void rt_resume_enter(Cpu *c) {
  u64 target = rt_resume_va;
  rt_resume_call = 0;
  c->r[4] -= 8;
  st64((u8 *)c->r[4], rt_resume_ret_va);
  rt_dispatch(c, target);
  rt_trap("a function entered by an unwind returned");
}

static RtFaultHook fault_hook;
static RtWatchHook watch_hook;
static __thread RtFault fault_info;
static struct sigaction old_action[32];
static int is_unit_dylib(const void *base) {
  for (unsigned i = 0; i < n_images; i++) if (images[i].dylib == base) return 1;
  return 0;
}

void rt_watch_install(RtWatchHook hook) { watch_hook = hook; }

/* ---- store hook: watched ranges without mprotect (reports/arm-store-hook.md) ---- */
enum { RT_STORE_RANGES = 64, RT_STORE_OPEN = 4096 };
static RtDirtyFn store_dirty_fn;
static RtSlotFn store_slot_fn;
/* Lifted units load this symbol by name (`_rt_store_hook_on`); must stay global. */
volatile int rt_store_hook_on;
static u64 store_page, store_page_mask;
static unsigned store_n;
static u64 store_lo[RT_STORE_RANGES], store_hi[RT_STORE_RANGES];
static u64 store_opened[RT_STORE_OPEN];
static volatile int store_open_overflow;
static volatile u32 store_gen;
static __thread u32 tls_store_gen;
static __thread u64 tls_last_page;
static __thread int tls_last_hit;
/* Last page this thread already opened (added / known in the open table) this generation.
 * Invalidated only when tls_store_gen != store_gen — nothing else is written. */
static __thread u64 tls_added_page;

void rt_store_hook_install(RtDirtyFn dirty) { store_dirty_fn = dirty; }
void rt_store_hook_install_slot(RtSlotFn slot) { store_slot_fn = slot; }

void rt_store_hook_clear(void) {
  rt_store_hook_on = 0;
  store_n = 0;
  store_open_overflow = 0;
  memset(store_opened, 0, sizeof store_opened);
  store_gen++;
}

int rt_store_hook_armed(void) { return rt_store_hook_on; }
int rt_store_hook_overflowed(void) { return store_open_overflow; }

/* 1 ⇒ caller should mark dirty (first sight or open-table overflow). */
static int store_open_add(u64 page) {
  if (page == 0) return 0;
  u64 start = (page * 0x9E3779B97F4A7C15ull >> 32) % RT_STORE_OPEN;
  for (unsigned i = 0; i < RT_STORE_OPEN; i++) {
    u64 *slot = &store_opened[(start + i) % RT_STORE_OPEN];
    u64 cur = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (cur == page) return 0;
    if (cur == 0) {
      u64 expected = 0;
      if (__atomic_compare_exchange_n(slot, &expected, page, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return 1;
      if (expected == page) return 0;
    }
  }
  store_open_overflow = 1;
  return 1;
}

static int page_in_ranges(u64 page) {
  u64 pend = page + store_page;
  for (unsigned i = 0; i < store_n; i++) {
    if (store_lo[i] < pend && store_hi[i] > page) return 1;
  }
  return 0;
}

int rt_store_hook_arm(const u64 *starts, const u64 *ends, unsigned n, u64 page) {
  rt_store_hook_clear();
  if (!page || (page & (page - 1)) || !store_dirty_fn) return 0;
  if (n > RT_STORE_RANGES) return 0;
  store_page = page;
  store_page_mask = page - 1;
  for (unsigned i = 0; i < n; i++) {
    if (ends[i] <= starts[i]) continue;
    store_lo[store_n] = starts[i];
    store_hi[store_n] = ends[i];
    store_n++;
  }
  /* Sort by start for stable TLS behaviour; lookup stays linear over ≤64. */
  for (unsigned i = 1; i < store_n; i++) {
    u64 lo = store_lo[i], hi = store_hi[i];
    unsigned j = i;
    while (j > 0 && store_lo[j - 1] > lo) {
      store_lo[j] = store_lo[j - 1];
      store_hi[j] = store_hi[j - 1];
      j--;
    }
    store_lo[j] = lo;
    store_hi[j] = hi;
  }
  rt_store_hook_on = store_n > 0;
  return rt_store_hook_on;
}

/* Lifted units may call the slow path by name (cold-path symbol). Keep a thin hot wrapper. */
void rt_note_store_n_slow(u8 *p, u64 n);
void rt_note_store_n(u8 *p, u64 n) {
  if (!rt_store_hook_on) return;
  rt_note_store_n_slow(p, n);
}

void rt_note_store_n_slow(u8 *p, u64 n) {
  if (!rt_store_hook_on) return;
  if (tls_store_gen != store_gen) {
    tls_store_gen = store_gen;
    tls_last_page = ~(u64)0;
    tls_last_hit = 0;
    tls_added_page = ~(u64)0;
  }
  if (!n) n = 1;
  u64 addr = (u64)(uintptr_t)p;
  u64 end = addr + n;
  u64 page = addr & ~store_page_mask;
  u64 last = (end - 1) & ~store_page_mask;
  /* Already opened this generation: still note every store for slot marks (#43). */
  if (page == last && page == tls_added_page) {
    if (store_slot_fn) store_slot_fn(addr, n);
    return;
  }
  int any_hit = 0;
  for (;;) {
    int hit;
    if (page == tls_last_page) hit = tls_last_hit;
    else {
      hit = page_in_ranges(page);
      tls_last_page = page;
      tls_last_hit = hit;
    }
    if (hit) {
      any_hit = 1;
      if (page != tls_added_page) {
        if (store_open_add(page) && store_dirty_fn) store_dirty_fn(page);
        tls_added_page = page;
      }
    }
    if (page == last) break;
    page += store_page;
  }
  if (any_hit && store_slot_fn) store_slot_fn(addr, n);
}

/* Runs on the faulting thread after the signal handler returned into it: the stack is the thread's own, below the
 * fault. The guest's rsp is what the last spill says; frames for callbacks go well below it. */
static void fault_entry(void) {
  static __thread Cpu below;
  below = *fault_info.run;
  below.r[4] -= 0x10000;
  rt_cur = &below; rt_cur_imp = 0;
  fault_hook(&fault_info);
  fprintf(stderr, "rt: the fault hook returned\n");
  abort();
}

static int env_flag_on(const char *name, int def_on) {
  const char *e = getenv(name);
  if (!e) return def_on;
  return !(e[0] == '0' || !strcmp(e, "false") || !strcmp(e, "no") || !strcmp(e, "off"));
}

static int skip_div0_on(void) { return env_flag_on("VICTORY_SKIP_DIV0", 1); }
static int skip_null_env_on(void) { return env_flag_on("VICTORY_SKIP_NULL_WRITE", 1); }

/* Wine-LKG soft #DE: return into the RT_DE site so host `udiv`/`sdiv` runs; SIGFPE soft-skips those. */
void rt_de(Cpu *c, u64 ip, int overflow) {
  if (skip_div0_on()) {
    fprintf(stderr, "rt: SKIP_DIV0 soft-return guest %#llx ovf=%d\n",
            (unsigned long long)ip, overflow);
    (void)c;
    return;
  }
  if (!fault_hook) rt_trap("#DE");
  c->rip = ip;
  /* SIGFPE with FPE_INTDIV (1) or FPE_INTOVF (2), as a real divide fault would arrive; `addr` is the instruction. */
  fault_info = (RtFault){ 8, overflow ? 2 : 1, 0, (u64)__builtin_return_address(0), ip, c };
  fault_entry();
  __builtin_unreachable();
}

/* UDIV/SDIV (data-processing 2-source): opcode 000010 / 000011. */
static int decode_udiv_sdiv(u32 insn, int *rd, int *rn, int *rm) {
  if ((insn & 0x7FE0FC00u) == 0x1AC00800u || (insn & 0x7FE0FC00u) == 0x1AC00C00u) {
    *rd = (int)(insn & 31u);
    *rn = (int)((insn >> 5) & 31u);
    *rm = (int)((insn >> 16) & 31u);
    return 1;
  }
  return 0;
}

static u64 *arm64_x(ucontext_t *uc, int r) {
  if (r < 0 || r > 30) return 0;
  if (r <= 28) return &uc->uc_mcontext->__ss.__x[r];
  if (r == 29) return &uc->uc_mcontext->__ss.__fp;
  return &uc->uc_mcontext->__ss.__lr; /* x30 */
}

/* Soft-skip host integer divide-by-zero after soft rt_de return (Rd=Rn=0 → quot and rem both 0). */
static int skip_host_div0(ucontext_t *uc, u64 pc) {
  u32 insn = *(u32 *)(uintptr_t)pc;
  int rd, rn, rm;
  if (!decode_udiv_sdiv(insn, &rd, &rn, &rm)) return 0;
  u64 *prd = arm64_x(uc, rd), *prn = arm64_x(uc, rn);
  if (prd) *prd = 0;
  if (prn) *prn = 0;
  uc->uc_mcontext->__ss.__pc = pc + 4;
  fprintf(stderr, "rt: SKIP_DIV0 host udiv/sdiv pc %#llx -> %#llx rd=x%d rn=x%d\n",
          (unsigned long long)pc, (unsigned long long)(pc + 4), rd, rn);
  return 1;
}

static void on_fault(int sig, siginfo_t *si, void *uctx) {
  ucontext_t *uc = uctx;
  u64 pc = uc->uc_mcontext->__ss.__pc, sp = uc->uc_mcontext->__ss.__sp;
  Dl_info di;
  /* Write watch: reopen + retry before SEH. Do not require ESR WnR (SIGBUS may omit it). */
  if ((sig == SIGSEGV || sig == SIGBUS) && watch_hook) {
    u64 addr = (u64)(uintptr_t)si->si_addr;
    if (!addr) addr = uc->uc_mcontext->__es.__far;
    if (watch_hook(addr, pc)) return;
  }
  /* Ours only if lifted code (this dylib) was running on a guest call. */
  if (rt_run && fault_hook && dladdr((void *)pc, &di) && is_unit_dylib(di.dli_fbase)) {
    /* Soft-skip host null before SEH (no-pad lifts → rt_resume trap). */
    if (skip_null_env_on() && si->si_addr == 0 && (sig == SIGSEGV || sig == SIGBUS)) {
      fprintf(stderr, "rt: SKIP_NULL host pc %#llx -> %#llx\n",
              (unsigned long long)pc, (unsigned long long)(pc + 4));
      uc->uc_mcontext->__ss.__pc = pc + 4;
      return;
    }
    /* Soft-skip host udiv/sdiv #DE after rt_de soft-return (Wine LKG). */
    if (skip_div0_on() && sig == SIGFPE && skip_host_div0(uc, pc)) return;
    fault_info = (RtFault){ (u32)sig, (u32)si->si_code, (u32)uc->uc_mcontext->__es.__esr, pc, (u64)si->si_addr, rt_run };
    uc->uc_mcontext->__ss.__sp = (sp - 256) & ~15ull; /* below the red zone */
    uc->uc_mcontext->__ss.__pc = (u64)fault_entry;
    return;
  }
  /* Not ours: the previous action takes the fault again once we return (or immediately, if it was a handler). */
  sigaction(sig, &old_action[sig], 0);
}

void rt_fault_install(RtFaultHook hook) {
  fault_hook = hook;
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = on_fault;
  sa.sa_flags = SA_SIGINFO;
  sigemptyset(&sa.sa_mask);
  static const int sigs[] = { SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP };
  for (unsigned i = 0; i < sizeof sigs / sizeof *sigs; i++) sigaction(sigs[i], &sa, &old_action[sigs[i]]);
}
