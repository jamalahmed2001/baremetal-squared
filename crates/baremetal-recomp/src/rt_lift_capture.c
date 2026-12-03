/* BAREMETAL_LIFT_CAPTURE: entry Cpu + fault-tracked pages for offline lift-bench. Default off. */
#include "rt.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { CAP_PAGE = 4096, CAP_MAX_FNS = 8, CAP_MAX_RANGES = 4096, CAP_MAX_PAGES = 65536 };
enum { CAP_MAGIC = 0x4c434d42u, CAP_VER = 1 };

typedef struct { u8 *base; u64 size; } CapRange;
typedef struct {
  char name[64];
  u32 rva;
  u64 target;
  int left;
  int wrote;
} CapFn;
typedef struct { u8 *base; u64 size; } CapImg;

static int cap_on;
static int cap_inited;
static CapFn cap_fns[CAP_MAX_FNS];
static int cap_nfn;
static char cap_dir[PATH_MAX];
static CapRange cap_ranges[CAP_MAX_RANGES];
static int cap_nranges;
static CapImg cap_imgs[32];
static unsigned cap_nimgs;
static pthread_mutex_t cap_lock = PTHREAD_MUTEX_INITIALIZER;

static __thread int cap_active;
static __thread Cpu cap_entry;
static __thread u64 cap_pages[CAP_MAX_PAGES];
static __thread u8 *cap_bytes;
static __thread int cap_npages;
static __thread struct sigaction cap_old_segv;
static __thread u64 cap_img;
static __thread u64 cap_img_size;

static int page_ok(u64 va) {
  if (!va) return 0;
  char vec = 0;
  return mincore((void *)(va & ~(u64)(CAP_PAGE - 1)), CAP_PAGE, &vec) == 0 || errno == EAGAIN;
}

static int in_ranges(u64 va) {
  for (int i = 0; i < cap_nranges; i++) {
    u64 b = (u64)cap_ranges[i].base, e = b + cap_ranges[i].size;
    if (va >= b && va < e) return 1;
  }
  return 0;
}

void rt_lift_capture_note(u8 *base, u64 size) {
  if (!base || !size) return;
  if (!cap_inited) {
    const char *e = getenv("BAREMETAL_LIFT_CAPTURE");
    if (!e || !*e) return;
  } else if (!cap_on) {
    return;
  }
  pthread_mutex_lock(&cap_lock);
  u64 b = (u64)base & ~(u64)(CAP_PAGE - 1);
  u64 end = ((u64)base + size + CAP_PAGE - 1) & ~(u64)(CAP_PAGE - 1);
  for (int i = 0; i < cap_nranges; i++) {
    u64 rb = (u64)cap_ranges[i].base, re = rb + cap_ranges[i].size;
    if (b <= re && end >= rb) {
      u64 nb = b < rb ? b : rb, ne = end > re ? end : re;
      cap_ranges[i].base = (u8 *)nb;
      cap_ranges[i].size = ne - nb;
      pthread_mutex_unlock(&cap_lock);
      return;
    }
  }
  if (cap_nranges < CAP_MAX_RANGES) {
    cap_ranges[cap_nranges].base = (u8 *)b;
    cap_ranges[cap_nranges].size = end - b;
    cap_nranges++;
  }
  pthread_mutex_unlock(&cap_lock);
}

void rt_lift_capture_image(u8 *base, u64 size) {
  if (cap_nimgs < 32) {
    cap_imgs[cap_nimgs].base = base;
    cap_imgs[cap_nimgs].size = size;
    cap_nimgs++;
  }
  rt_lift_capture_note(base, size);
  for (int i = 0; i < cap_nfn; i++) {
    if (cap_fns[i].target) continue;
    if (cap_fns[i].rva < size) cap_fns[i].target = (u64)base + cap_fns[i].rva;
  }
}

static void add_seed_page(u64 va) {
  if (!page_ok(va)) return;
  u64 p = va & ~(u64)(CAP_PAGE - 1);
  rt_lift_capture_note((u8 *)p, CAP_PAGE);
}

static void seed_from_cpu(Cpu *c) {
  for (int i = 0; i < 16; i++) {
    add_seed_page(c->r[i]);
    add_seed_page(c->r[i] - CAP_PAGE);
    add_seed_page(c->r[i] + CAP_PAGE);
  }
  if (c->r[4]) {
    u64 sp = c->r[4] & ~(u64)(CAP_PAGE - 1);
    for (int i = 0; i < 64; i++) add_seed_page(sp - (u64)i * CAP_PAGE);
    for (int i = 0; i < 4; i++) add_seed_page(sp + (u64)i * CAP_PAGE);
  }
  if (c->gs_base) {
    add_seed_page(c->gs_base);
    add_seed_page(c->gs_base + 0x1000);
    rt_lift_capture_note((u8 *)c->gs_base, 0x2000);
  }
  for (int i = 0; i < 16; i++) {
    u64 va = c->r[i] & ~(u64)(CAP_PAGE - 1);
    if (!page_ok(va)) continue;
    for (int off = 0; off < CAP_PAGE; off += 8) {
      u64 q;
      memcpy(&q, (void *)(va + (u64)off), 8);
      add_seed_page(q);
    }
  }
}

static int parse_hex_rva(const char *name, u32 *out) {
  const char *s = name;
  if (s[0] == 'f' && s[1] == '_') s += 2;
  char *end = 0;
  unsigned long long v = strtoull(s, &end, 16);
  if (!end || *end || v > 0xffffffffull) return -1;
  *out = (u32)v;
  return 0;
}

static void cap_init(void) {
  if (cap_inited) return;
  cap_inited = 1;
  const char *e = getenv("BAREMETAL_LIFT_CAPTURE");
  if (!e || !*e) return;
  char buf[512];
  snprintf(buf, sizeof buf, "%s", e);
  char *parts[CAP_MAX_FNS + 2];
  int np = 0;
  for (char *p = strtok(buf, ","); p && np < CAP_MAX_FNS + 2; p = strtok(0, ",")) parts[np++] = p;
  if (np < 2) {
    fprintf(stderr, "rt: BAREMETAL_LIFT_CAPTURE needs <fn>[,<fn>...],<count>\n");
    return;
  }
  char *end = 0;
  long count = strtol(parts[np - 1], &end, 10);
  if (!end || *end || count < 1 || count > 100000) {
    fprintf(stderr, "rt: BAREMETAL_LIFT_CAPTURE count bad\n");
    return;
  }
  for (int i = 0; i < np - 1 && cap_nfn < CAP_MAX_FNS; i++) {
    CapFn *f = &cap_fns[cap_nfn];
    memset(f, 0, sizeof *f);
    snprintf(f->name, sizeof f->name, "%s", parts[i]);
    if (parse_hex_rva(f->name, &f->rva) != 0) {
      fprintf(stderr, "rt: bad capture fn %s\n", f->name);
      continue;
    }
    f->left = (int)count;
    cap_nfn++;
  }
  if (!cap_nfn) return;
  const char *dir = getenv("BAREMETAL_LIFT_CAPTURE_DIR");
  if (dir && *dir) {
    snprintf(cap_dir, sizeof cap_dir, "%s", dir);
  } else {
    const char *cache = getenv("BAREMETAL_CACHE_DIR");
    if (cache && *cache) snprintf(cap_dir, sizeof cap_dir, "%s/lift-capture", cache);
    else {
      const char *home = getenv("HOME");
      snprintf(cap_dir, sizeof cap_dir, "%s/.cache/baremetal/lift-capture", home ? home : "");
    }
  }
  mkdir(cap_dir, 0755);
  cap_on = 1;
  fprintf(stderr, "rt: lift capture on -> %s (%d fns, count %ld)\n", cap_dir, cap_nfn, count);
  for (unsigned im = 0; im < cap_nimgs; im++) {
    for (int i = 0; i < cap_nfn; i++) {
      if (cap_fns[i].target) continue;
      if (cap_fns[i].rva < cap_imgs[im].size)
        cap_fns[i].target = (u64)cap_imgs[im].base + cap_fns[i].rva;
    }
  }
}

static int record_page(u64 va) {
  u64 p = va & ~(u64)(CAP_PAGE - 1);
  for (int i = 0; i < cap_npages; i++) if (cap_pages[i] == p) return 0;
  if (cap_npages >= CAP_MAX_PAGES || !cap_bytes) return -1;
  memcpy(cap_bytes + (size_t)cap_npages * CAP_PAGE, (void *)p, CAP_PAGE);
  cap_pages[cap_npages++] = p;
  return 0;
}

static void cap_on_fault(int sig, siginfo_t *si, void *uctx) {
  (void)sig;
  (void)uctx;
  if (!cap_active || !si || !si->si_addr) {
    sigaction(SIGSEGV, &cap_old_segv, 0);
    return;
  }
  u64 va = (u64)si->si_addr;
  u64 p = va & ~(u64)(CAP_PAGE - 1);
  if (!in_ranges(va)) {
    int near = 0;
    for (int i = 0; i < cap_npages && !near; i++) {
      u64 d = p > cap_pages[i] ? p - cap_pages[i] : cap_pages[i] - p;
      if (d <= (u64)CAP_PAGE * 4) near = 1;
    }
    if (!near) {
      sigaction(SIGSEGV, &cap_old_segv, 0);
      return;
    }
    rt_lift_capture_note((u8 *)p, CAP_PAGE);
  }
  if (mprotect((void *)p, CAP_PAGE, PROT_READ | PROT_WRITE) != 0) {
    sigaction(SIGSEGV, &cap_old_segv, 0);
    return;
  }
  record_page(p);
}

static void protect_ranges(int enable) {
  int prot = enable ? PROT_NONE : (PROT_READ | PROT_WRITE);
  for (int i = 0; i < cap_nranges; i++) {
    u8 *b = cap_ranges[i].base;
    u64 n = cap_ranges[i].size;
    if (!b || !n) continue;
    for (u64 off = 0; off < n; off += CAP_PAGE) {
      mprotect(b + off, CAP_PAGE, prot);
    }
  }
}

static int write_capture(CapFn *fn, Cpu *exit_cpu) {
  char path[PATH_MAX];
  int idx = fn->wrote;
  snprintf(path, sizeof path, "%s/%s.%d.bmcl", cap_dir, fn->name, idx);
  int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (fd < 0) {
    fprintf(stderr, "rt: lift capture open %s failed\n", path);
    return -1;
  }
  u32 magic = CAP_MAGIC, ver = CAP_VER, rva = fn->rva, np = (u32)cap_npages;
  u32 cpu_sz = (u32)sizeof(Cpu);
  char name[64];
  memset(name, 0, sizeof name);
  snprintf(name, sizeof name, "%s", fn->name);
  if (write(fd, &magic, 4) != 4) goto fail;
  if (write(fd, &ver, 4) != 4) goto fail;
  if (write(fd, &rva, 4) != 4) goto fail;
  if (write(fd, &cpu_sz, 4) != 4) goto fail;
  if (write(fd, name, 64) != 64) goto fail;
  if (write(fd, &cap_img, 8) != 8) goto fail;
  if (write(fd, &cap_img_size, 8) != 8) goto fail;
  if (write(fd, &cap_entry, sizeof cap_entry) != (ssize_t)sizeof cap_entry) goto fail;
  if (write(fd, exit_cpu, sizeof *exit_cpu) != (ssize_t)sizeof *exit_cpu) goto fail;
  if (write(fd, &np, 4) != 4) goto fail;
  for (int i = 0; i < cap_npages; i++) {
    if (write(fd, &cap_pages[i], 8) != 8) goto fail;
    if (write(fd, cap_bytes + (size_t)i * CAP_PAGE, CAP_PAGE) != CAP_PAGE) goto fail;
  }
  close(fd);
  fn->wrote++;
  fprintf(stderr, "rt: lift capture wrote %s pages=%d\n", path, cap_npages);
  return 0;
fail:
  close(fd);
  unlink(path);
  return -1;
}

int rt_lift_capture_try(Cpu *c, u64 target, RtFn fn) {
  cap_init();
  if (!cap_on || cap_active) return 0;
  CapFn *hit = 0;
  for (int i = 0; i < cap_nfn; i++) {
    if (cap_fns[i].left <= 0) continue;
    if (cap_fns[i].target == target) {
      hit = &cap_fns[i];
      break;
    }
    for (unsigned im = 0; im < cap_nimgs; im++) {
      if (target >= (u64)cap_imgs[im].base && target < (u64)cap_imgs[im].base + cap_imgs[im].size &&
          (u32)(target - (u64)cap_imgs[im].base) == cap_fns[i].rva) {
        cap_fns[i].target = target;
        hit = &cap_fns[i];
        break;
      }
    }
    if (hit) break;
  }
  if (!hit) return 0;

  cap_bytes = mmap(0, (size_t)CAP_MAX_PAGES * CAP_PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (cap_bytes == MAP_FAILED) {
    fprintf(stderr, "rt: lift capture mmap failed\n");
    return 0;
  }
  cap_npages = 0;
  cap_entry = *c;
  cap_img = 0;
  cap_img_size = 0;
  for (unsigned im = 0; im < cap_nimgs; im++) {
    if (target >= (u64)cap_imgs[im].base && target < (u64)cap_imgs[im].base + cap_imgs[im].size) {
      cap_img = (u64)cap_imgs[im].base;
      cap_img_size = cap_imgs[im].size;
      break;
    }
  }
  seed_from_cpu(c);
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = cap_on_fault;
  sa.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGSEGV, &sa, &cap_old_segv);
  cap_active = 1;
  protect_ranges(1);
  fn(c);
  protect_ranges(0);
  cap_active = 0;
  sigaction(SIGSEGV, &cap_old_segv, 0);
  write_capture(hit, c);
  hit->left--;
  munmap(cap_bytes, (size_t)CAP_MAX_PAGES * CAP_PAGE);
  cap_bytes = 0;
  return 1;
}
