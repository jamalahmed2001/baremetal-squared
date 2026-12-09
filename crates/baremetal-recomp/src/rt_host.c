/* Runtime for lifted code: dispatch, imports, callbacks, CPUID. See docs/recompiler.md ("Runtime").
 * Prototype host and the real one share this file; the pluggable parts are rt_set_fallback (unresolved
 * targets) and the imports the host binds. */
#include "rt.h"
#include <pthread.h>
#include <sys/mman.h>
#include <time.h>
#include <signal.h>
#include <dlfcn.h>
#include <sys/ucontext.h>

#ifndef RT_MULTI
u8 *IMG; /* one image, compiled into the same dylib as the runtime */
#endif

static __thread u8 *tl_gs, *tl_lo, *tl_hi;

/* FPCR.AH while lifted code runs (-DRT_FPCR_AH, rt.h): set on every entry from the host, cleared for host code
 * the lifted code calls (imports, the fallback, the fault hook), so the host keeps its usual float behaviour. */
#ifdef RT_FPCR_AH
#include <sys/sysctl.h>
static void fpcr_ah_check(void) {
  static int ok;
  if (__atomic_load_n(&ok, __ATOMIC_RELAXED)) return;
  int afp = 0; size_t n = sizeof afp;
  if (sysctlbyname("hw.optional.arm.FEAT_AFP", &afp, &n, 0, 0) != 0 || !afp)
    rt_trap("this lift was built with BAREMETAL_LIFT_FPCR_AH, which needs FEAT_AFP (M2 or later): lift again without it");
  __atomic_store_n(&ok, 1, __ATOMIC_RELAXED);
}
#define GUEST_FP_ENTER() u64 fp_saved = rt_fpcr(); rt_set_fpcr(fp_saved | RT_FPCR_AH_BIT)
#define HOST_FP_ENTER() u64 fp_saved = rt_fpcr(); rt_set_fpcr(fp_saved & ~RT_FPCR_AH_BIT)
#define FP_LEAVE() rt_set_fpcr(fp_saved)
#ifdef RT_FPCR_AH_CHECK
/* =check: a result the NaN fix-up changed, so lifted code ran without AH. Logs the first few, counts the rest. */
static u64 nanfix_mismatches;
void rt_nanfix_mismatch(u64 got, u64 want) {
  u64 n = __atomic_fetch_add(&nanfix_mismatches, 1, __ATOMIC_RELAXED);
  if (n < 8 || (n & (n - 1)) == 0)
    fprintf(stderr, "rt: BAREMETAL_LIFT_FPCR_AH=check: NaN %#llx where x86 gives %#llx (FPCR %#llx; %llu so far)\n",
            (unsigned long long)got, (unsigned long long)want, (unsigned long long)rt_fpcr(), (unsigned long long)n + 1);
}
#endif
#else
#define GUEST_FP_ENTER() (void)0
#define HOST_FP_ENTER() (void)0
#define FP_LEAVE() (void)0
#endif
/* BAREMETAL_LIFT_WRITE_SPILL=check: a spill left out a register the function changed. Logs the first few. */
static u64 write_spill_mismatches;
void rt_write_spill_mismatch(const char *fn, int reg) {
  u64 n = __atomic_fetch_add(&write_spill_mismatches, 1, __ATOMIC_RELAXED);
  if (n < 8 || (n & (n - 1)) == 0)
    fprintf(stderr, "rt: BAREMETAL_LIFT_WRITE_SPILL=check: %s spilled without %s%d (%llu so far)\n", fn,
            reg < 16 ? "r" : reg < 32 ? "x" : "xh", reg % 16, (unsigned long long)n + 1);
}
extern __thread u64 rt_resume_va;
void rt_trap(const char *why) {
  if (rt_resume_va) fprintf(stderr, "rt_trap: last resume address %#llx\n", (unsigned long long)rt_resume_va);
  /* Which lifted function trapped: its symbol (f_<rva> or fb_<rva>) and the image it is in. */
  Dl_info di;
  if (dladdr(__builtin_return_address(0), &di) && di.dli_sname)
    fprintf(stderr, "rt_trap: %s (in %s, %s)\n", why, di.dli_sname, di.dli_fname ? di.dli_fname : "?");
  else fprintf(stderr, "rt_trap: %s\n", why);
  /* BAREMETAL_TRAP_TLS=1: also the thread's TLS array (its first two slots and the first one's epoch). */
  if (getenv("BAREMETAL_TRAP_TLS") && tl_gs) { u64 *arr = *(u64 **)(tl_gs + 0x58); fprintf(stderr, "rt_trap: gs=%p tls_array=%p [0]=%llx [1]=%llx epoch0=%d\n", (void*)tl_gs, (void*)arr, arr ? (unsigned long long)arr[0] : 0, arr ? (unsigned long long)arr[1] : 0, arr && arr[0] ? *(int*)(arr[0] + 4) : 0); }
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
/* Registration (images, imports) can come from several threads at once (a DLL loaded or a COM object made on a title
 * thread): writers take this lock, fill the entry, then publish the count with a release store. Readers load the count
 * with acquire and never take the lock, so dispatch stays lock-free. */
static pthread_mutex_t register_lock = PTHREAD_MUTEX_INITIALIZER;
static unsigned n_images;
static inline unsigned images_n(void) { return __atomic_load_n(&n_images, __ATOMIC_ACQUIRE); }

static inline u32 hash_of(const RtImg *m, u32 rva) { return (rva * 0x9E3779B1u) >> m->shift; }

/* `only`: the image must be the first (rt_init's single image), checked under the lock so two callers cannot both pass. */
static unsigned image_add(u8 *base, u64 size, const RtEntry *tab, unsigned n, u8 **slot, int only) {
  /* Built outside the lock (the hash takes a while for a big image); only the slot and the count need it. */
  RtImg m = { .base = base, .size = size, .tab = tab, .n = n };
  u32 bits = 4;
  while ((1u << bits) < n * 2u) bits++;
  m.shift = 32 - bits;
  m.hash = calloc((size_t)1 << bits, sizeof(u32));
  if (!m.hash) rt_trap("out of memory building the dispatch hash");
  for (unsigned i = 0; i < n; i++) {
    u32 h = hash_of(&m, tab[i].rva);
    while (m.hash[h]) h = (h + 1) & ((1u << bits) - 1);
    m.hash[h] = i + 1;
  }
  Dl_info di;
  m.dylib = dladdr(tab, &di) ? di.dli_fbase : 0;
  pthread_mutex_lock(&register_lock);
  unsigned at = n_images;
  if (only && at) rt_trap("rt_init: an image is already attached");
  if (at == MAX_IMAGES) rt_trap("too many lifted images");
  images[at] = m;
  if (slot) *slot = base;
  __atomic_store_n(&n_images, at + 1, __ATOMIC_RELEASE); /* published once filled: other threads dispatch meanwhile */
  pthread_mutex_unlock(&register_lock);
  return at;
}

void rt_image_add(u8 *base, u64 size, const RtUnit *u) { image_add(base, size, u->tab, *u->n, u->img, 0); }

#ifdef RT_MULTI
void rt_init(u8 *img, u64 size) { (void)img; (void)size; rt_trap("rt_init: this runtime has no unit of its own (rt_image_add)"); }
#else
void rt_init(u8 *img, u64 size) {
  image_add(img, size, rt_table, rt_table_n, &IMG, 1);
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
  for (unsigned i = 0, n = images_n(); i < n; i++) if (images[i].dylib == di.dli_fbase) return (u64)images[i].base;
  return 0;
}

/* ---- imports ---- */
#define MAX_IMPORTS 16384
static _Alignas(16) u8 imp_area[MAX_IMPORTS * 16];
static RtImport imps[MAX_IMPORTS];
static unsigned n_imps; /* published like n_images: under register_lock, release store after the entry */
static __thread const RtImport *rt_cur_imp; /* the import this thread is inside */
static __thread Cpu *rt_cur; /* innermost Cpu of this thread's lifted code that entered the host */
static __thread Cpu *rt_run; /* the Cpu of this thread's innermost rt_call_guest: what lifted code is running on */

u64 rt_import_bind(const RtImport *m) {
  char *name = strdup(m->name ? m->name : "?");
  pthread_mutex_lock(&register_lock);
  unsigned i = n_imps;
  if (i == MAX_IMPORTS) rt_trap("too many imports");
  imps[i] = *m;
  imps[i].name = name;
  __atomic_store_n(&n_imps, i + 1, __ATOMIC_RELEASE);
  pthread_mutex_unlock(&register_lock);
  return (u64)(imp_area + (size_t)i * 16);
}
const char *rt_current_import(void) { return rt_cur_imp ? rt_cur_imp->name : 0; }
const char *rt_import_name(u64 t) {
  if (t < (u64)imp_area || t >= (u64)(imp_area + sizeof imp_area)) return 0;
  unsigned i = (unsigned)((t - (u64)imp_area) / 16);
  return i < __atomic_load_n(&n_imps, __ATOMIC_ACQUIRE) ? imps[i].name : 0;
}

typedef u64 (*FnI)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);
typedef double (*FnD)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);
typedef float (*FnF)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);

static void import_call(Cpu *c, const RtImport *m) {
  Cpu *saved = rt_cur;
  const RtImport *saved_imp = rt_cur_imp;
  rt_cur = c;
  rt_cur_imp = m;
  HOST_FP_ENTER();
  /* BAREMETAL_TRACE_IMPORTS=1 (the switch the Rosetta path's bridge reads, `0` off as there): one line per import
   * call (thread, name, the first four integer arguments, and the result below), the sequence to compare against
   * another host. */
  static int trace = -1;
  if (trace < 0) { const char *v = getenv("BAREMETAL_TRACE_IMPORTS"); trace = v && strcmp(v, "0") != 0; }
  if (trace) {
    uint64_t tid; pthread_threadid_np(0, &tid);
    fprintf(stderr, "imp t%llu %s(%llx,%llx,%llx,%llx)\n", (unsigned long long)tid, m->name, (unsigned long long)c->r[1], (unsigned long long)c->r[2], (unsigned long long)c->r[8], (unsigned long long)c->r[9]);
  }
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
  if (trace) fprintf(stderr, "  = %llx\n", (unsigned long long)c->r[0]);
  FP_LEAVE();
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
u64 rt_unresolved_count(void) { pthread_mutex_lock(&seen_lock); u64 n = n_seen; pthread_mutex_unlock(&seen_lock); return n; }

/* ---- descriptor-site notes (BAREMETAL_DESC_SITES, #536) ---- */

static RtDescNote desc_note; /* installed through rt_desc_install; a no-op until then */
void rt_desc_install(RtDescNote f) { desc_note = f; }
void rt_desc_note(Cpu *c, u64 dst, u64 len) { (void)c; if (desc_note) desc_note(dst, len); }

/* ---- split locked accesses (#979): the locked RMW whose operand crosses a 16-byte line ---- */

/* Every straddling locked access runs inside this mutex (rt.h `RT_SPLITS`): the critical section pairs the
 * plain read with the plain write, so split locks are atomic against each other where no arm64 atomic is
 * single-copy atomic across a 16-byte line. The fences give the x86 locked instruction's full-barrier
 * ordering; the mutex's own acquire and release would be enough, but this path is cold and exact is cheap. */
static pthread_mutex_t split_lock = PTHREAD_MUTEX_INITIALIZER;

/* The plain read and write of `bits` bits at `p`: a straddling operand is unaligned but never crosses a page,
 * so plain accesses are fine — only the atomic forms fault there. */
static u64 sp_ld(const u8 *p, unsigned bits) {
  switch (bits) {
  case 8: return *p;
  case 16: { u16 v; memcpy(&v, p, 2); return v; }
  case 32: { u32 v; memcpy(&v, p, 4); return v; }
  default: { u64 v; memcpy(&v, p, 8); return v; }
  }
}
static void sp_st(u8 *p, unsigned bits, u64 v) {
  switch (bits) {
  case 8: *p = (u8)v; break;
  case 16: { u16 t = (u16)v; memcpy(p, &t, 2); break; }
  case 32: { u32 t = (u32)v; memcpy(p, &t, 4); break; }
  default: memcpy(p, &v, 8); break;
  }
}

u64 rt_split_fetch(u8 *p, unsigned bits, int op, u64 v) {
  pthread_mutex_lock(&split_lock);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  u64 old = sp_ld(p, bits), nw = old;
  switch (op) {
  case RT_SP_ADD: nw = old + v; break;
  case RT_SP_SUB: nw = old - v; break;
  case RT_SP_SUBR: nw = v - old; break;
  case RT_SP_AND: nw = old & v; break;
  case RT_SP_OR: nw = old | v; break;
  case RT_SP_XOR: nw = old ^ v; break;
  case RT_SP_XCHG: nw = v; break;
  default: break; /* an unknown op leaves the memory alone: never emitted */
  }
  sp_st(p, bits, nw & MASK(bits));
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  pthread_mutex_unlock(&split_lock);
  return old;
}

u64 rt_split_cmpxchg(u8 *p, unsigned bits, u64 exp, u64 want) {
  pthread_mutex_lock(&split_lock);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  u64 old = sp_ld(p, bits);
  if (old == exp) sp_st(p, bits, want & MASK(bits));
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  pthread_mutex_unlock(&split_lock);
  return old;
}

void rt_unresolved(Cpu *c, u64 t) {
  pthread_mutex_lock(&seen_lock);
  int fresh = 1;
  for (unsigned i = 0; i < n_seen; i++) if (seen[i] == t) fresh = 0;
  if (fresh && n_seen < 2048) seen[n_seen++] = t;
  pthread_mutex_unlock(&seen_lock);
  if (fresh) {
    const RtImg *in = 0;
    for (unsigned i = 0, n = images_n(); i < n; i++) if (t - (u64)images[i].base < images[i].size) in = &images[i];
    fprintf(stderr, "rt: unresolved guest target %#llx (%s, rva %#llx)\n", (unsigned long long)t,
            in ? "inside an image, not a lifted function start" : "outside every image",
            (unsigned long long)(in ? t - (u64)in->base : t));
  }
  if (!fallback) { fprintf(stderr, "rt: no fallback installed\n"); abort(); }
  HOST_FP_ENTER();
  fallback(c, t);
  FP_LEAVE();
}

/* The host address rt_dispatch returns to, set before an unresolved target goes to the fallback. Guest [rsp] is no
 * return address when the dispatch is a jump (a switch case: it read a local, rva 0x2e00c of .rdata). */
static __thread u64 rt_from;
/* The guest address of the lifted function (f_<rva> / fb_<rva>) the unresolved dispatch returns into, or 0. For a
 * dispatch in tail position (a jump) the C compiler's tail call makes that the caller of the function that jumped. */
u64 rt_unresolved_caller(void) {
  Dl_info di;
  if (!rt_from || !dladdr((void *)rt_from, &di) || !di.dli_sname) return 0;
  const char *s = di.dli_sname;
  if (!strncmp(s, "fb_", 3)) s += 3; else if (!strncmp(s, "f_", 2)) s += 2; else return 0;
  char *end;
  u64 rva = strtoull(s, &end, 16);
  if (*end) return 0;
  for (unsigned i = 0, n = images_n(); i < n; i++) if (images[i].dylib == di.dli_fbase) return (u64)images[i].base + rva;
  return 0;
}

void rt_dispatch(Cpu *c, u64 target) {
  for (unsigned i = 0, n = images_n(); i < n; i++) {
    const RtImg *m = &images[i];
    u64 rva = target - (u64)m->base;
    if (__builtin_expect(rva < m->size, 1)) {
      const RtEntry *e = lookup(m, (u32)rva);
      if (__builtin_expect(e != 0, 1)) { e->fn(c); return; }
      rt_from = (u64)__builtin_return_address(0);
      rt_unresolved(c, target);
      return;
    }
  }
  if (target - (u64)imp_area < sizeof imp_area) {
    unsigned i = (unsigned)((target - (u64)imp_area) / 16);
    if (i < __atomic_load_n(&n_imps, __ATOMIC_ACQUIRE)) { import_call(c, &imps[i]); return; }
  }
  rt_from = (u64)__builtin_return_address(0);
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
#ifdef RT_FPCR_AH
  fpcr_ah_check();
#endif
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
  GUEST_FP_ENTER();
  rt_dispatch(&c, target);
  FP_LEAVE();
  rt_cur = saved; rt_run = saved_run;
  rt_cb_top = cb.prev;
  if (xmm0) *xmm0 = c.x[0].q[0];
  return c.r[0];
}

/* ---- CPUID, XGETBV, RDTSC: the console's CPU ----
 * The Xbox Series X is a custom Zen 2 part (8 cores, 16 threads, 3.8 GHz, AVX2/FMA/BMI2/AES/PCLMUL/SHA/ADX, no
 * AVX-512; the GDK reference confirms AVX2, BMI and FMA and no AVX-512). What victory-hle reports (IsProcessorFeaturePresent: SSE..SSE4.2, RDTSC, NX, CX16, XSAVE, RDRAND) is a
 * subset of this. Guess: the family/model and brand string are those of a retail Zen 2 (family 17h, model 71h) with
 * the console's core count, not read from a console; the title's own CPU checks are the only consumer, so only
 * feature bits matter. */
#define B(n) (1u << (n))
static const u32 F1_ECX = B(0) | B(1) | B(3) | B(9) | B(12) | B(13) | B(19) | B(20) | B(22) | B(23) | B(25) | B(26) | B(27) | B(28) | B(29) | B(30);
/* SSE3 PCLMUL MONITOR SSSE3 FMA CX16 SSE4.1 SSE4.2 MOVBE POPCNT AES XSAVE OSXSAVE AVX F16C RDRAND (no hypervisor bit) */
static const u32 F1_EDX = 0x178BFBFF; /* FPU .. SSE2, HTT, as every Zen */
/* leaf 7: FSGSBASE BMI1 AVX2 SMEP BMI2 INVPCID RDSEED ADX SMAP CLFLUSHOPT CLWB SHA */
static const u32 F7_EBX = B(0) | B(3) | B(5) | B(7) | B(8) | B(10) | B(18) | B(19) | B(20) | B(23) | B(24) | B(29);
/* 0x80000001 ecx: LAHF, CMP_LEGACY, ABM (lzcnt), SSE4A, MISALIGNSSE, 3DNOWPREFETCH, OSVW, TOPOEXT ... */
static const u32 FX1_ECX = 0x75C237FB;
static const u32 FX1_EDX = 0x2FD3FBFF; /* SYSCALL, NX, MMXEXT, FXSR_OPT, 1G pages, RDTSCP, LM */

void rt_cpuid(u32 leaf, u32 sub, u32 *a, u32 *b, u32 *c, u32 *d) {
  static const char brand[48] = "AMD Custom APU (Xbox Series X, Zen 2 emulated)";
  *a = *b = *c = *d = 0;
  switch (leaf) {
  case 0: *a = 0x10; *b = 0x68747541; *d = 0x69746e65; *c = 0x444d4163; break; /* "AuthenticAMD" in ebx, edx, ecx */
  case 1: *a = 0x00870F10; *b = 16u << 16 | 8u << 8; *c = F1_ECX; *d = F1_EDX; break;
  case 6: *a = 4; break; /* ARAT */
  case 7: if (sub == 0) { *b = F7_EBX; *c = B(2) | B(22); } break; /* UMIP, RDPID */
  case 0xB: /* x2APIC topology: SMT level (2 threads), then core level (16 logical) */
    if (sub == 0) { *a = 1; *b = 2; *c = 0x100; } else if (sub == 1) { *a = 4; *b = 16; *c = 0x201; }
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
  for (unsigned i = 0, n = images_n(); i < n; i++) {
    const RtImg *m = &images[i];
    if (va - (u64)m->base < m->size) { const RtEntry *e = lookup(m, (u32)(va - (u64)m->base)); return e && !e->pad; }
  }
  return 0;
}

void rt_resume(const u64 *gpr, const X128 *xmm, u64 rip, u64 ret) {
  /* Frames of deeper functions have their entry rsp at or below the unwound rsp; the target is the first above. */
  RtFrame *fr = rt_frames;
  while (fr && fr->entry_rsp <= gpr[4]) fr = fr->prev;
  if (!fr) rt_trap("no frame to resume in");
  Cpu *c = fr->c;
  memcpy(c->r, gpr, sizeof c->r);
  memcpy(c->x, xmm, sizeof c->x);
  rt_frames = fr; rt_cur = fr->cur; rt_cur_imp = (const RtImport *)fr->cur_imp; rt_run = c; rt_cb_top = (RtCb *)fr->cb;
  rt_resume_va = rip; rt_resume_ret_va = ret; rt_resume_call = is_function_start(rip);
#ifdef RT_FPCR_AH
  rt_set_fpcr(rt_fpcr() | RT_FPCR_AH_BIT);
#endif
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
static __thread RtFault fault_info;
static struct sigaction old_action[32];
static int is_unit_dylib(const void *base) {
  for (unsigned i = 0, n = images_n(); i < n; i++) if (images[i].dylib == base) return 1;
  return 0;
}

/* Runs on the faulting thread after the signal handler returned into it: the stack is the thread's own, below the
 * fault. The guest's rsp is what the last spill says; frames for callbacks go well below it. */
static void fault_entry(void) {
  static __thread Cpu below;
  below = *fault_info.run;
  below.r[4] -= 0x10000;
  rt_cur = &below; rt_cur_imp = 0;
#ifdef RT_FPCR_AH
  rt_set_fpcr(rt_fpcr() & ~RT_FPCR_AH_BIT);
#endif
  fault_hook(&fault_info);
  fprintf(stderr, "rt: the fault hook returned\n");
  abort();
}

void rt_de(Cpu *c, u64 ip, int overflow) {
  if (!fault_hook) rt_trap("#DE");
  c->rip = ip;
  /* SIGFPE with FPE_INTDIV (1) or FPE_INTOVF (2), as a real divide fault would arrive; `addr` is the instruction. */
  fault_info = (RtFault){ 8, overflow ? 2 : 1, 0, (u64)__builtin_return_address(0), ip, c };
  fault_entry();
  __builtin_unreachable();
}

static void on_fault(int sig, siginfo_t *si, void *uctx) {
  ucontext_t *uc = uctx;
  u64 pc = uc->uc_mcontext->__ss.__pc, sp = uc->uc_mcontext->__ss.__sp;
  Dl_info di;
  /* Ours only if lifted code (this dylib) was running on a guest call. */
  if (rt_run && fault_hook && dladdr((void *)pc, &di) && is_unit_dylib(di.dli_fbase)) {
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
