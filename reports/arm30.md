# ARM30 — host off the critical path (arm64)

Date: 2026-12-01  
Worktree: `upstream/wt-arm30` branch `perf/arm30-AF` (on `ship/v2` tip + consolidations)  
**Do not push.**

## 1. Crash culprit — CONFIRMED

### Method
90 s smokes via shared harness (`arm-capture.sh`, `VICTORY_BUDGET=90`) on portarm bin `f6b1fc86b0b1a80e`, lean base `VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8`, flags **one at a time**.

| leg | n | last frame | late mirrors med/max | bad |
|---|---:|---:|---|---:|
| BASE | 4100 | 1920 | 106 / 7937 | 0 |
| SYNC_MODEL | 4101 | 2012 | 106 / 9259 | 0 |
| **HEAP_MIRROR** | **4102** | **2032** | **596 / 39974** | **0** |
| ASYNC_HEAP_SYNC | 4103 | 1984 | 107 / 9166 | 0 |
| METAL_PHYSICAL_HEAPS | 4104 | 1984 | 106 / 11976 | 0 |

Pairwise (120 s, pre-fix): HEAP alone late_max 91k; HEAP+SYNC+ASYNC late_max 162k.  
ALL4 150 s pre-fix (n=4110): late_max **461743**, world_med **461743** (1 sample).

### Known-bad reproduce (prior ON leg n=9203)
```
ARM EXIT n=9203 rc=3 frame=2638
world_band mirrors_med 422349.0  draws_med 4983.5
```

**First bad line** (log `next-009203-…-30512.log`):
```
pending queue work or incomplete fence: ["fence 0x87b560dc0: signal of 3 requested 3.5s ago, GPU at 2; producer queue … still held (not submitted)", …]
```
Then:
```
metal: command buffer failed: NSError { code: 2, … "Caused GPU Timeout Error …" …}
metal: a command buffer failed, was lost or was left at a stop; paid 1 fence signals and 0 value writes on the CPU
```

**Culprit flag: `VICTORY_HEAP_MIRROR`.** Alone it inflates late mirrors; with SYNC+ASYNC(+PHYSICAL) it reaches ~10× world mirrors and the fence/CB timeout crash. ASYNC_HEAP_SYNC alone is inert without HEAP_MIRROR+SYNC_MODEL. METAL_PHYSICAL alone ≈ BASE.

## 2. Fix — CONFIRMED

Commit `ae9ac645` — *gpu: clip HEAP_MIRROR sync to live slots and skip current stamps*

1. `sync_heaps` intersects dirty/leftover ranges with **live** slots only (`mirrored` ∪ `pending_mirror` ∪ `title_views`) — no blind `0..heap.count`.
2. `mirror_index` no-ops when stamp/pending already current for the same record/deps (stops ahead-round force-redo).

Tests: `cargo test -p victory-gpu --lib heap_mirror` → 4 passed (1 ignored bench).

### Post-fix ALL4 smoke (150 s, fixed bin `d16ccd1fea060675`, n=4130)
```
ARM EXIT n=4130 rc=143 frame=2752   # past crash frame 2638
bad_count 0   timeouts=0
late_med 72  late_max 32380   (was 1066 / 461743 on pre-fix ALL4)
```
**CONFIRMED:** survives past 2638; mirror inflation cut ~15× on late window. Flag-off path unchanged.

## 3. Consolidated commits (one class each) — CONFIRMED

Order on `perf/arm30-AF` (oldest → newest), after `ship/v2` tip `2b5f904e`:

| # | class | commit | notes |
|---|---|---|---|
| 1 | #644 submit-prep cuts | `d657f4c0` | decode written views in place; keep page-table last pair |
| 2 | #698 batch descriptor sync | `c81889ac` | `VICTORY_DESCRIPTOR_BATCH_SYNC` off by default; Refs #537 |
| 3 | SYNC_MODEL | `1037fdb1` | fence + async submit (`bcdcb7c4`) |
| 4 | HEAP_MIRROR | `2afa8625` | sync_heaps / ahead (`53675a5c`) |
| 5 | METAL_PHYSICAL_HEAPS | `7af822fa` | zero-copy MTLBuffer (`d0c22f87`) |
| 6 | residency defer | `98cd3fbb` | Johnny 87102a0 |
| 7 | RO transition skip | `40faba60` | Johnny 87102a0 |
| 8 | stride write_volatile drop | `3f6406cf` | Johnny 87102a0 |
| 9 | archive shards | `ea086b81` | lock-free + 32MiB |
| 10 | HEAP_MIRROR fix | `ae9ac645` | live-slot clip + stamp no-op |

`file target-arm30/release/victory` → **Mach-O 64-bit executable arm64**.  
`cargo test -p victory-gpu` focused modules green per class; full `--lib` still tip-SIGSEGV (pre-existing).

## 4. World band — (running / paste below)

**BEFORE** (cleanfind PH world, named term; Rosetta guest + our host):
```
world_band_3000_6000_n=2172
  wall_med    195.7
  hold_sync_med    72.6
  hold_submit_med    54.7
  remirror_med    33.0
  # hold_sync+hold_submit = 127.3
```

**AFTER** winning flags on consolidated tip:
`VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8 VICTORY_SYNC_MODEL=1 VICTORY_HEAP_MIRROR=1 VICTORY_METAL_PHYSICAL_HEAPS=1 VICTORY_DESCRIPTOR_BATCH_SYNC=1`  
(`VICTORY_ASYNC_HEAP_SYNC` left **off** — amplifier; not required after fix)

*(paste from n=4140 when 900 s band completes)*

## 5. Verdict so far

| claim | status |
|---|---|
| Culprit = HEAP_MIRROR | **CONFIRMED** |
| First bad = pending fence → CB GPU timeout @ ~2638 | **CONFIRMED** (9203) |
| Fix cuts mirrors / survives past crash frame | **CONFIRMED** (4130) |
| Consolidated tree + arm64 binary | **CONFIRMED** |
| World hold_sync+hold_submit DOWN / wall → ~23 ms GPU | **PENDING** band 4140 |
