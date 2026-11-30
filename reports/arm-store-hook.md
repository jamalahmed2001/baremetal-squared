# Arm64 lifter store hook — change signal with no page faults

Date: 2026-11-28  
Branch: `perf/arm-store-hook` (from `perf/arm-cp-fix`)  
Extends: `reports/arm-change-signal.md` deliverable **(B)**; measured write-watch loss in the task brief.

## Why (measured; not re-derived)

`VICTORY_CHANGE_PROPORTIONAL=1` with the **write-watch** (A) made the frame worse (wall 483 → 735 ms,
`lock_held` 298 → 535, `sync_prepare` 71 → 129, `hold_sync` 40 → 99): one fault + `mprotect` + reopen
**per dirty page per interval**, and that cost exceeded the remirror / texture reads it saved. The
*ideas* (only read what changed; same DIRTY oracle) are right; the mechanism is wrong on arm.

The lift owns every title store. A store into a watched descriptor heap or texture staging can mark
the page dirty in the host **without a fault**. Legal only on arm (native host + lift).

## Design

### Where the hook sits

The lifter already splits memory traffic (`docs/recompiler.md`, Memory ordering):

| Emit | Meaning | Hook? |
|---|---|---|
| `sst*` (`sst8`…`sst64`, `sst128`, `sstf`, `sstg`) | Shared (not `rsp`, not `gs:`) | **Yes** — descriptor / staging traffic |
| plain `st*` on `rsp` / `gs:` | Guest stack, TEB | **No** — cannot be a watched heap/staging range |
| `h_maskst_*` | AVX2 masked stores (lanes via plain `st*`) | **Yes** — call `rt_note_store` per enabled lane address |
| `rep movs` / `stos` destinations | String stores to `[rdi]` | **Yes** — note each destination page the copy touches |
| `lock` / `__atomic_*` RMW | Rare into heaps | **Yes** — `rt_note_store(p)` on the RMW address (and both pages if a 16-byte op straddles) |

`shared_accesses` already rewrites non-local `st*`/`ld*`/`st128`… into `s*`. SIMD moves that go through
that path become `sst128`. Unaligned forms still call the same helpers (`memcpy` inside); the hook
sees the pointer and size.

Plain `st*` used **inside** helpers (`h_maskst_*`, atomics) are not renamed by `shared_accesses`, so
those helpers (and the string / atomic emit paths) must call the note API explicitly. Missing any of
these is the silent-skip failure mode — tests cover scalar, unaligned, and SIMD shared stores.

### Per-store check (must beat a fault)

Armed only while change-proportional has published ranges (`rt_store_hook_arm`). When the flag is
off / never armed, every `sst*` is today's store plus **one predicted-not-taken branch** on a
process-global `rt_store_hook_on` flag (load + `cbz`), inlined from `rt.h` (see `reports/recomp-audit.md`).
Older `.o` still `bl` a thin exported `rt_note_store_n` that does the same check.

When armed:

1. **TLS cache**: last page base + “watched?” bit. Same-page streaming stores pay ~2–3 instructions
   after the first.
2. **Miss**: binary-search the ≤64 published `[start,end)` ranges (sorted by start) — `log2(64) ≈ 6`
   compares. No page-bitset of the whole VA space; ranges stay compact and exact (no false negative).
3. **Hit, first time this interval**: mark page dirty (same `DIRTY` Sites table remirror/sync already
   read) and remember the page as “opened” in a C-side open set so later stores to that page skip the
   dirty insert (open-once, mirroring write-watch).
4. **Size**: `rt_note_store_n(p, n)` notes every page `[p, p+n)` touches (unaligned `sst128` /
   string copies that straddle a 16 KiB boundary).

No `mprotect`, no signal, no reopen. Host (device) writes that dirty a watched page still call
`mark_dirty` from Rust as today.

### How dirtiness reaches remirror / sync

Unchanged consumers: `change_proportional::skip_clean_record` / `skip_clean_texture` read
`victory_platform::watch::{armed, page_dirty, dirty_overflowed}`.

The store hook feeds that table:

- C hot path calls an installed `RtDirtyFn(page)` → `watch::mark_dirty`.
- `watch::watch` on aarch64 under the flag **publishes ranges to the lift** (`rt_store_hook_arm`) and
  sets `ARMED`, but **does not** `mprotect` those pages (store-hook mode). Rosetta / non-lift keeps
  the write-watch path.
- Overflow of the dirty Sites table, or failure to publish, clears `ARMED` / sets overflow → skips
  fail toward a full read.

### Correctness

| Rule | Behaviour |
|---|---|
| Every store into a claimed watched range must note its page(s) | Hook on all shared / mask / string / atomic store paths above |
| Flag off | No arm, no hook work beyond the cold branch; today's full remirror / sync |
| Never armed / publish failed | No skips |
| Dirty table overflow | No skips this interval |
| Range past 64 slots / not armable | That heap/texture treated fully dirty (existing rule) |
| Stale `librt.dylib` without store-hook symbols | Do not claim store-hook mode; keep write-watch or leave unarmed → full read |

**Never:** “unwatched / missed hook ⇒ assume clean.” Fail toward the full read.

### Cost budget and prediction

Title ≈ 22M instructions / frame, ≈ 30% `mov`. Shared stores are a fraction of those movs; call it
~2–3M `sst*` / frame as an order-of-magnitude upper bound for the check.

| Mode | Extra per shared store | Frame order (3M stores) |
|---|---|---|
| Flag off | ~1–2 instr (flag load + NT branch) | ≪ 1 ms |
| Armed, miss (common) | TLS + ~6 range compares | low single-digit ms if unlucky; TLS helps streams |
| Armed, first hit / page | + dirty insert (once / page / interval) | ~tens–hundreds of pages, not millions of calls |
| Write-watch (A), measured | 1 fault+mprotect / dirty page | **+250 ms** wall in the cited run |

**Prediction (offline → frame):** see measured bench below. Armed-miss is ~14–17 ns/store on this
machine; 3M × 17 ns ≈ **52 ms** upper bound if every shared store paid the miss path — still far
below the ~250 ms write-watch tax, and real traffic misses cheaply after the TLS page cache while
only watched pages call `mark_dirty` once per interval. Confirmed numbers in
[Offline measurement](#offline-measurement).

## Prototype shape

1. **`rt.h` / `rt_host.c`**: `rt_note_store` / `rt_note_store_n`, `rt_store_hook_arm` /
   `rt_store_hook_clear`, `rt_store_hook_install(dirty_fn)`; wrap `sst*` (and mask/string/atomic
   call sites) to note then store. Runtime gate; no rebuild of lifted units required for the flag
   (only `librt.dylib` + any TU that `#include`s the updated `rt.h` for inlines — see rebuild).
2. **`victory_rt`**: `dlsym` the new symbols; expose arm/clear/install to the host.
3. **`victory_platform::watch`**: on aarch64 store-hook path, publish without `mprotect`; still
   clear/set `ARMED` and DIRTY as today.
4. **`change_proportional::arm`**: unchanged call shape; watch chooses the mechanism.
5. **Tests**: litmus — every store form into a watched range dirties the page; overflow / inactive →
   no false clean. Bench — ns / store for flag-off, armed-miss, armed-hit.

Default remains **off** (`VICTORY_CHANGE_PROPORTIONAL` unset).

## Dylib rebuild

`rt_host.c` / `rt.h` are compiled with `-DRT_MULTI` into `$VICTORY_LIFT_DIR/rt/librt.dylib` **outside
the repo**. Inlines in `rt.h` are also baked into each lifted unit dylib at unit compile time, so a
header change needs a **runtime rebuild and a unit rebuild** before an in-game run. Offline tests
that compile their own `rt_host.c` + `rt.h` into a scratch dylib do not use the game lift dir.

Exact command used for a lift-dir runtime refresh (after copying `rt.h` next to `rt_host.c`):

```bash
# From the repo root; LIFT is your VICTORY_LIFT_DIR (outside the repo).
LIFT="${VICTORY_LIFT_DIR:?}"
cp crates/victory-recomp/src/rt.h crates/victory-recomp/src/rt_host.c "$LIFT/rt/"
clang -arch arm64 -O2 -Wno-unused -DRT_MULTI -dynamiclib \
  -I "$LIFT/rt" "$LIFT/rt/rt_host.c" -o "$LIFT/rt/librt.dylib"
```

Lifted image units that `#include "rt.h"` must be recompiled against the new header for `sst*`
wrappers to note stores; a stale unit with old inlines silently omits the hook — treat as
uninstrumented and do not enable dirty skips until units are rebuilt (or keep write-watch). This
branch's offline litmus builds a fresh scratch dylib from the in-tree sources.

## Offline measurement

### Litmus

```text
$ cargo test -p victory-recomp --test store_hook -- --nocapture
test store_hook_litmus_every_shared_store_dirties ... ok
# driver: scalar sst8/16/32/64, sst128 aligned, unaligned straddle across two watched
# pages, h_maskst_d lane, disarmed ⇒ no dirty, plain st64 while armed ⇒ no dirty
litmus ok
```

### Bench (ns / store) and frame prediction

```text
bench ns/store plain=0.813 disarmed=2.126 armed_miss=17.198 armed_hit=17.026
prediction: 3e6 shared stores * armed_miss 17.198 ns = 51.6 ms frame upper bound
```

vs write-watch measured regression ~+250 ms wall. Hook upper bound ≪ fault tax; in-game confirm
still needed (not run here).

### Package tests (native arm64)

```text
$ cargo test -p victory-recomp --test store_hook
# 2 passed
$ cargo test -p victory-platform --lib
# 12 passed
$ cargo test -p victory-gpu --lib
# 605 passed; 15 ignored
$ cargo test -p victory-hle --lib
# 301 passed; 1 ignored
$ cargo test -p victory-rt --test native --test testpe
# 2 passed (dylib rebuilt from in-tree rt_host.c / rt.h)
```

### Dylib rebuild command used (lift dir refresh)

```bash
LIFT="${VICTORY_LIFT_DIR:?}"
cp crates/victory-recomp/src/rt.h crates/victory-recomp/src/rt_host.c "$LIFT/rt/"
clang -arch arm64 -O2 -Wno-unused -DRT_MULTI -dynamiclib \
  -I "$LIFT/rt" "$LIFT/rt/rt_host.c" -o "$LIFT/rt/librt.dylib"
```

Offline litmus/bench compiled the same sources into a scratch binary with `-DRT_MULTI` (not the
game lift dir). Lifted units that `#include "rt.h"` must be recompiled for inlined `sst*` wrappers.

## Out of scope

- Game run / in-process confirm (human or agent with the game).
- Page-granular partial texture read (still key-level skip).
- Rosetta store hook (x86 host has no lift `sst*`).
