# PORTARM — Johnny Metal host onto native arm64 (`ship/v2`)

Date: 2026-12-01  
Worktree: `upstream/wt-portarm` branch `perf/portarm-AF` (= `ship/v2` tip + class-1)  
**Do not push.**

## 1. Named multiple — host term table (ours vs his)

### Ours (settled world band, VICTORY / BareMetalVI Metal host)

Source: `upstream/runs/cleanfind-ph-20261201-082605` score (`PARALLEL_HOST=1`, n=2172 > 250).  
`file`: Mach-O x86_64 (Rosetta guest + our native Metal host). Same host terms the brief cites at wall 195.7 / 5.1 fps.

```
world_band_3000_6000_n=2172
  wall_med    195.7
  lock_held_med    147.2
  hold_sync_med    72.6
  hold_submit_med    54.7
  remirror_med    33.0
  execute_med    73.8
  sync_prepare_med    4.9
  idle_starved_med    46.2
  gpu_busy_med    120.8
  wall_med_fps 5.11
```

| term | ours med ms | what it is |
|---|---:|---|
| wall | 195.7 | present interval |
| lock_held | 147.2 | TITLE hold sum (host) |
| **hold_sync** | **72.6** | TITLE: census / begin_sync / apply_probes / stage bookkeep |
| **hold_submit** | **54.7** | TITLE: gpu_written + submit_synced / pump → execute |
| remirror | 33.0 | descriptor table remirror inside prep/execute |
| execute | 73.8 | NativeHost::execute (prep+remirror+backend; also under timer) |
| sync_prepare | 4.9 | offlock detile/hash (not inside HoldSync) |
| idle_starved | 46.2 | GPU opportunity idle (see below) |
| gpu_busy | 120.8 | merged CB GPU busy |

**NAMED MULTIPLE: `hold_sync + hold_submit` = 127.3 ms** (most of `lock_held` 147.2).  
Brief’s 83.8 + 74.5 is the same pair on another sample; cleanfind medians above are the STEADY paste.

GPU idle (two meters — do not conflate):

| meter | value | meaning |
|---|---|---|
| `idle_starved / (idle_starved+gpu_busy)` on PH world | 46.2/(46.2+120.8) ≈ **28%** | cleanfind STEADY |
| `gpu_idle / gpu_span` (feed-rate / wall reports) | **~0.80–0.83** (e.g. run 992 idle 391.4 / span 480.9) | gaps while host preps next `execute` under TITLE — this is the brief’s “~90% GPU idle” |
| starved early frames | `idle_starved≈90` with `gpu_busy≈5` | same shape, not world median |

**CONFIRMED** ([Our hold_sync blocking path](f8fe7b55-d98e-42f1-a97c-c79c4906ceea)): HoldSync/HoldSubmit are **TITLE CPU timers**, not GPU `waitUntilCompleted`. Hot path already GPU-waits blits via SharedEvent; residency-set submit already chains `MTLFence`. Residual idle is host prep between commits under TITLE.

### His (JOHNNY / `VICTORY_GPU=metal` sample)

Source: Johnny README Mission 1 steady-state (M5 Pro 64 GB, Series S 1280×720, warm cache) — he has no `hold_*` TITLE meters; frame ≈ GPU.

| term | his | notes |
|---|---|---|
| wall / frame | **36.6 ms** (27.35 fps) | README sample `f27c246` |
| GPU | **26.5 ms** | frame is GPU time |
| upload | **2.4 ms** | host texture upload |
| present | **0.22 ms** | |
| wineserver CPU | **~1%** | host does not block under a TITLE lock |
| hold_sync | **~0** | no TITLE HoldSync; MTLFence encoder ordering |
| hold_submit | **~0** | async “victory metal submit” + completion workers; guest records while GPU runs |
| remirror | **n/a** | descriptor heap mirroring in shared MTLBuffer (not our remirror scan) |

### Side-by-side (host work / blocking)

| term | ours | his | ours ÷ his |
|---|---:|---:|---:|
| wall | 195.7 | 36.6 | **5.3×** |
| **hold_sync + hold_submit** | **127.3** | **≲2.4 (upload) / ~0 block** | **~53× vs upload; ≫20× vs ~0 host block** |
| remirror | 33.0 | ~0 (mirrored heaps) | large |
| execute | 73.8 | (inside GPU/submit worker, not guest-lock) | — |
| GPU busy | 120.8 | 26.5 | different content scale; his GPU fills the frame |

**CONFIRMED:** the term where we are the multiple is **`hold_sync + hold_submit` (127.3 ms)** — host CPU work serialized under TITLE. His host orders GPU work with **MTLFence** (every encoder wait/update; no `waitUntilCompleted` in `metal-bridge.sh`) and **async submit/completion workers**; the host does not sit in those holds ([Johnny host sync model](914868ca-1f7b-44ca-bf1a-d1c94338e467)).

Code cites (his): `refs/johnny/tools/macos/metal-bridge.sh` fence + `END_*/COMPUTE/BLIT` (~62–65, ~2154–2162); `refs/johnny/crates/victory-gpu/src/metal/queue.rs` workers (~611–815).  
Code cites (ours): `crates/victory-gpu/src/native/glue.rs` HoldSync/HoldSubmit (~842–976); `SUBMIT_ORDER` (~796–811); execute “Never waits” but still TITLE-held (`host.rs` ~5659–5669).

## 2. Classes ported

| # | class | status | commit | wall after | GPU-idle after |
|---|---|---|---|---|---|
| 0 | baseline (named term) | **CONFIRMED** table above | — | wall 195.7 (cleanfind PH) **world** | `gpu_idle/gpu_span` ~80% (feed-rate); PH `idle_starved` share ~28% |
| 1 | sync model (fence / non-blocking host) | **CONFIRMED landed; offline FLAT** (below) | see §2.1 | **world BLOCKED** this session (no game) | — |
| 2 | descriptor-heap mirroring + zero-copy MTLBuffer heaps (Johnny ranks 3–4) | **CONFIRMED landed; offline FLAT / remirror BLOCKED-offline** (§7) | `53675a5c` + `d0c22f87` | **world BLOCKED** (no game) | — |
| 3 | shader/pipeline disk cache + descriptor path | not started | | | |
| 4 | guest-arch-neutral rest | not started | | | |

Skipped on purpose: `VICTORY_NATIVE_CLEAR_LOOPS` / SSE4A (x86-only; we stay arm64). No TITLE yield.

### 2.1 Class 1 — what landed

Flag: `VICTORY_SYNC_MODEL=1` (aliases `fence` / `async`). **Off by default** (= main paths).

1. **MTLFence always-on** when flag set (`victory-metal` `gfx.rs`): every encoder wait/updates a fence even without residency-set ordering (Johnny `metal-bridge.sh` shape).
2. **Async submit worker** (`sync_model.rs` + `glue.rs`): guest `HoldSubmit` only `hold_segments`; `victory native submit` worker takes TITLE and `pump()`s. Not TITLE yield mid-piece. `SUBMIT_ORDER` still held across the wait so PresentX cannot interleave mid-upload/encode.
3. **Offline harness ported**: `victory replay-host` / `victory-host-replay` (census + submit stand-ins). Remirror dialect stubbed (exit 2) — not needed for world-522.

**ASSUMED:** guest-thread `HoldSubmit` shrinks under the flag (hold_segments only); worker still attributes encode/remirror under `HoldSubmit`, so aggregate `lock_held` / wall need class 2 (zero-copy heaps) to cut remirror CPU under TITLE. Offline stand-ins do not exercise live TITLE HoldSubmit.

## 3. Arm64 build + tests

```
$ file target/release/victory
target/release/victory: Mach-O 64-bit executable arm64

$ cargo test -p victory-gpu --lib host_replay
running 4 tests
... ok (4 passed)
```

Full `cargo test -p victory-gpu`: matches tip — known tip fail `a_description_placed_again_over_other_bytes_is_read_again_at_once`; full serial suite SIGSEGV after `view_addresses_never_dereference_native_resource_keys` also reproduces on clean tip (not class-1). Flag-off path unchanged.

## 4. Offline replay (PRELIMINARY gate only) — labelled **replay**

Capture: `captures/world-522` (outside repo). Capture census: `host_ms=214.9`, `hold_submit_ms=91.0`, `cb_count=51`.  
Brief quote 223.1 / 233–251 is the same envelope (± noise); this file’s census line is 214.9.

| | BEFORE (`VICTORY_SYNC_MODEL` unset) | AFTER (`VICTORY_SYNC_MODEL=1`) |
|---|---|---|
| **replay** host_ms (3-run) | 243.1 / 209.1 / 207.4 | 207.4 / 207.3 / 211.5 |
| **replay** submit_ms (hold_submit stand-in) | 119.5 / 118.9 / 120.1 | 118.6 / 118.5 / 118.5 |
| **replay** cb_count | 51 MATCH | 51 MATCH |
| **replay** hold_sync | n/a (census has no `hold_sync_ms`; prep stand-in only) | same |
| **replay** wall | n/a (offline host envelope, not present interval) | n/a |
| **world** hold_sync / hold_submit / wall | **BLOCKED** — no game this session | **BLOCKED** |

Paste (median-ish AFTER run 2):

```
host-replay (FOLLOW_CHANGED):
  capture: host=214.9 follow=0.0 prep=41.4 sync=0.0 backend=0.0 hold_submit=91.0 cb_count=51 host_jsonl=true
  replay:  host=207.309 follow=0.003 prep=207.305 sync=0.000 backend=0.000 submit_ms=118.512 cb_count=51 frames=1
  band: capture_host=214.9 replay_host=207.309 tol=±21.5 → IN_BAND
  band: capture_hold_submit=91.0 replay_submit=118.512 tol=±10.0 → OUT_OF_BAND
  cbs: capture=51 replay=51 → MATCH
```

**Class 1 offline: FLAT** — submit_ms ~119 before ≈ ~118 after (noise); cbs MATCH. Harness stand-ins do not encode under TITLE, so they cannot show a HoldSubmit cut. Absolute hold_submit vs quiet 91 remains OUT_OF_BAND on this dense legacy frame (known from offline-submits).

## 5. Verdict

| claim | status |
|---|---|
| Term named with pasted ours/his table | **CONFIRMED** — `hold_sync+hold_submit` 127.3 ms (**world**) |
| Class 1 sync model committed (flag-gated) | **CONFIRMED** — fence + async submit worker; flag-off = main |
| Offline replay before/after | **CONFIRMED FLAT** (**replay** numbers above) |
| World wall / hold_* moved | **BLOCKED** — no game; deferred until box free (n>250) |
| Native arm64 `file` | **CONFIRMED** |

## 6. Next (superseded by §7)

Class 2 landed offline (ranks 3–4). World A/B of class 1+2 when the game lock is free — command in §7.4.

## 7. Class 2 / Johnny ranks 3–4 (PORTARM3, offline)

Date tip: `d0c22f87` on `perf/portarm-AF` (after class-1 `bcdcb7c4`). **Do not push.** No game this session.

### 7.1 Rank 3 — descriptor-heap mirroring (`53675a5c`)

Flag: `VICTORY_HEAP_MIRROR=1` (off by default). Ahead: `VICTORY_ASYNC_HEAP_SYNC=1` (needs `VICTORY_HEAP_MIRROR` + `VICTORY_SYNC_MODEL`; pause 8 ms with `=1`).

- `native/heap_mirror.rs` + `NativeHost::sync_heaps` / `sync_heaps_ahead` (Johnny `descriptor.rs` sync_heaps / sync_heaps_ahead shape).
- Once per `execute`, sync dirty descriptor slots before the per-draw remirror walk; dirty-only remirror visits when the watch oracle is armed.
- After sync-model pump, one ahead round under HoldSync with a time budget; leftovers go to the next submit sync.
- Flag-off = main remirror path (**CONFIRMED** by construction + unit tests `native::heap_mirror::*`).

### 7.2 Rank 4 — zero-copy shared MTLBuffer heaps (`d0c22f87`)

Flag: `VICTORY_METAL_PHYSICAL_HEAPS=1` (off by default).

- `victory-metal/src/physical.rs`: `MetalPhysicalHeap` + `metal_detach_view` via **libc** `mach_vm_remap` / `mmap(MAP_FIXED|MAP_ANON)` — arm64 (no x86 `SYS_mmap` asm).
- `xmem_physical`: when flag on, pools are Metal buffers; title map = `alias_view`, unmap = `metal_detach_view`; flag-off keeps `PagePool` + `mach_vm_map`.
- Tests: `victory-metal` `physical::*` (alias/detach roundtrip) **ok**; `victory-hle` `xmem_physical::*` 18/18 **ok**.

### 7.3 Arm64 build + tests

```
$ file target/release/victory
target/release/victory: Mach-O 64-bit executable arm64

$ cargo test -p victory-gpu --lib host_replay
running 4 tests … ok

$ cargo test -p victory-gpu --lib heap_mirror
running 2 tests … ok

$ cargo test -p victory-metal --lib physical
running 2 tests … ok

$ cargo test -p victory-hle --lib modules::xmem_physical
18 passed; 1 ignored
```

Full `cargo test -p victory-gpu --lib`: same tip fail `a_description_placed_again_over_other_bytes_is_read_again_at_once` then suite SIGSEGV (known tip; not class-2). Flag-off paths unchanged.

### 7.4 Offline replay — labelled **replay** (class 1+2 flags)

Capture: `captures/world-522`. Remirror dialect still stubbed (`--remirror` exits 2) → **remirror = BLOCKED-offline** (not “0”).

| | BEFORE (all class1+2 unset) | AFTER (`SYNC_MODEL=1 HEAP_MIRROR=1 ASYNC_HEAP_SYNC=1 METAL_PHYSICAL_HEAPS=1`) |
|---|---|---|
| **replay** host_ms (3-run) | 250.0 / 231.4 / 230.4 | 253.4 / 240.6 / 250.5 |
| **replay** submit_ms | 120.4 / 120.9 / 121.7 | 127.0 / 121.2 / 122.3 |
| **replay** remirror | **BLOCKED-offline** (dialect stubbed) | **BLOCKED-offline** |
| **replay** cb_count | 51 MATCH | 51 MATCH |
| **world** wall / hold_sync / hold_submit / remirror | **BLOCKED** — no game | **BLOCKED** |

Paste (BEFORE run 2):

```
host-replay (FOLLOW_CHANGED):
  capture: host=214.9 follow=0.0 prep=41.4 sync=0.0 backend=0.0 hold_submit=91.0 cb_count=51 host_jsonl=true
  replay:  host=231.431 follow=0.008 prep=231.423 sync=0.000 backend=0.000 submit_ms=120.939 cb_count=51 frames=1
  band: capture_host=214.9 replay_host=231.431 tol=±21.5 → IN_BAND
  cbs: capture=51 replay=51 → MATCH
```

Paste (AFTER run 2):

```
host-replay (FOLLOW_CHANGED):
  capture: host=214.9 follow=0.0 prep=41.4 sync=0.0 backend=0.0 hold_submit=91.0 cb_count=51 host_jsonl=true
  replay:  host=240.602 follow=0.008 prep=240.594 sync=0.000 backend=0.000 submit_ms=121.213 cb_count=51 frames=1
  band: capture_host=214.9 replay_host=240.602 tol=±21.5 → OUT_OF_BAND
  cbs: capture=51 replay=51 → MATCH
```

**Class 2 offline: FLAT** (host/submit noise; no remirror signal). Harness stand-ins do not TITLE-remirror or XMem-map; world band is the measurement.

### 7.5 World A/B — ready, **not run**

Script: `reports/portarm-class2-world-ab.sh` (scores via `reports/score-world-band.py`).

```bash
/usr/bin/lockf -k /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock \
  ./reports/portarm-class2-world-ab.sh /path/to/game
```

Env ON leg: `VICTORY_SYNC_MODEL=1 VICTORY_HEAP_MIRROR=1 VICTORY_ASYNC_HEAP_SYNC=1 VICTORY_METAL_PHYSICAL_HEAPS=1` plus PH stack (`TRACE_FRAME_TIME`, `PARALLEL_HOST`, …). Prints world_band medians for `wall` / `hold_sync` / `hold_submit` / `remirror` (bar: n>250, draws 3000–6000). `SECONDS_N=900` default.

### 7.6 Verdict (class 2)

| claim | status |
|---|---|
| Rank 3 heap mirroring committed | **CONFIRMED** — `53675a5c`, flag-off = main |
| Rank 4 MetalPhysicalHeap committed | **CONFIRMED** — `d0c22f87`, arm64 libc remap, flag-off = PagePool |
| Native arm64 `file` | **CONFIRMED** |
| Offline replay host/submit | **CONFIRMED FLAT** (**replay** table above) |
| Offline remirror delta | **BLOCKED-offline** — remirror dialect stubbed |
| World wall / hold_* / remirror | **BLOCKED** — no game; use §7.5 when lock free |
