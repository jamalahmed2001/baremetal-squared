# Steals 5: zero-copy audit + upload arena (offline host harness)

Branch: `perf/steals5` (from `integ/v3` @ `c52a1174`)  
Worktree: `upstream/wt-steals5`  
Device: Apple Silicon; Spotlight indexing disabled on the worktree (mdutil invalid-op / unknown state)  
Harness: `victory-host-replay` / `victory replay-host` (no game)  
Captures (outside repo): `captures/world-522`, `captures/world-host-141833`, `captures/host-synth-follow`, `captures/host-stress-large`  
Binary tip: `target-steals5/release/victory-host-replay` @ `c52a1174`  
Binary after: `target-steals5-next/release/victory-host-replay` @ `2c05d310`

## Quoted bottleneck (world band)

```
wall 254 = host 162 + title parked 92 ; GPU works 23, idles 228 (90%)
host 162 = hold_submit 91 + hold_list 23 + hold_mirror 19 + hold_fence 18 + hold_sync 8 + timer 2
inside execute 108: prep 52 · remirror 29 · mirror 17 · follow 12
per frame: 83,891 mirrors · 8,201 table scans · 28,933 list_local · 69 command buffers · 17 submits
```

Offline covers `execute`/`prep`/`mirror`/`follow` (and remirror dialect). It does **not** cover `hold_submit`.

## Commits

| | hash | steal |
|---|---|---|
| 1 | `2c05d310` | `VICTORY_UPLOAD_ARENA=1` — pr/100 list upload pools |
| — | — | pr910 MetalHost / zero-copy title memory — **already present** |
| — | — | pr921 / pr922 write guards / inplace marked — **BLOCKED** (Wine) |
| — | — | pr924 DEFER_RECORD — **BLOCKED** (Wine) |
| — | — | pr/536 + pr/359 — **already present** |
| — | — | pr/595 sync width — **already present** (`VICTORY_SYNC_THREADS`); stash BLOCKED |
| — | — | pr/301 list snapshots — **already present** |
| — | — | Hydra `FLIGHT_DEDUP` / `PENDING_FAST` — **already present** (steals3); `GPU_RO_SKIP` BLOCKED |

---

## Offline baselines (CONFIRMED)

### world-522 (census stand-in; no `host.jsonl`)

```
host-replay (FOLLOW_CHANGED):
  capture: host=223.1 follow=0.0 prep=44.6 sync=0.0 backend=0.0 host_jsonl=false
  replay:  host=239.469 follow=0.001 prep=239.468 sync=0.000 backend=0.000 frames=320
  band: capture_host=223.1 replay_host=239.469 tol=±22.3 → IN_BAND
```

Prep here is the blob-touch stand-in across 320 frames (not live remirror). Still IN_BAND vs capture `host_ms`.

### host-synth-follow (census follow/prep/sync)

```
  capture: host=221.6 follow=71.0 prep=74.0 sync=74.0 backend=18.0
  replay:  host=230.401 follow=37.044 prep=0.088 sync=193.268 → IN_BAND
```

### world-host-141833 (remirror dialect, ~80 s)

```
cmds=279541 remirror=2172.381 remirrors=279541 mirrors=10476334
table_scan=406707 mirrored_hash=3888ef159c346adde3026f692c1d3c64b0fe98bf50cc3b9f8512f586e3c9d690
```

### host-stress-large (remirror hash)

```
remirror=0.231 mirrors=1024 mirrored_hash=7be54623816d2b80e8a18c7ba8f79e43f0077239fdc1b558ff8cd20091b85e6e
```

---

## 1. Sibling `pr910` — MetalHost scaffold + zero-copy title memory

**What:** Wine `MetalHost` via `winemetal` + `newBufferWithBytesNoCopy` over title pages. Sibling README cites Ahmet’s branch preparing **140 → 32 ms** by aliasing more title memory (#771).

**Already present?** **Yes (CONFIRMED)** for the zero-copy half on this native recomp:
- `victory-metal` `wrap_title_memory` / stitch → `newBufferWithBytesNoCopy` + Shared (`reports/unified-memory.md`).
- Translator `Options::zero_copy_memory: true` (`native/shaders.rs`).
- Wine `MetalHost` backend scaffold (`victory-gpu/src/metal.rs` on sibling) is **N/A** — native already talks Metal directly; no winemetal.

**Adaptation:** none. Backend trait refactor in earlier pr910 commits is Wine-only.

**Offline `host_ms`:** n/a — no switch to A/B; path is always on.

**Moved the frame?** **No new steal** — already the production path. Residual prep (~52 ms) is descriptor remirror + texture sync, not title-buffer memcpy. Picture: **ASSUMED** (unchanged code).

---

## 2. Sibling `pr921` / `pr922` — write guards + inplace marked

**What:** `VICTORY_GPU_WRITES_GUARDED` / `VICTORY_INPLACE_MARKED_*` — VirtualProtect guards; `watch::notify_written` copy-back only for marked ranges.

**Already present?** **No.**

**Adaptation:** **BLOCKED** — `watch.rs` / landing path are `#[cfg(windows)]`. Native GPU writes are zero-copy into pool mappings; no guard storm / copy-back of that shape (same as steals4).

**Moved the frame?** **BLOCKED.**

---

## 3. Sibling `pr924` — DEFER_RECORD

**What:** Title list calls written down; translated at Close on a pool.

**Already present?** **No.** Native records `Cmd`s at the COM call.

**Adaptation:** **BLOCKED** — Wine-only (~1250-line `list/defer.rs`); not a one-commit native port (steals2/4).

**Moved the frame?** **BLOCKED.**

---

## 4. Our `pr/536` + `pr/359` + `pr/595` + `pr/301` + `pr/100`

### `pr/536` mesh-limit + queue reuse

**Already present?** **Yes (CONFIRMED).** Ancestor `3fd3e034`.

### `pr/359` one host texture per range

**Already present?** **Yes (CONFIRMED).** Ancestor `69d0038a`.

### `pr/595` adaptive sync

**Already present?** **Partial.** Sync width landed as `VICTORY_SYNC_THREADS=1` (steals1). Scanner stash **not** present / not cheap → left BLOCKED.

### `pr/301` submission list snapshots

**Already present?** **Yes (CONFIRMED).** `TitleList::segments(&Title)`.

### `pr/100` list upload arena — **ported**

**What:** Carve `allocate_upload` from 64 MiB pools in [4 GiB, 2^40), one pool-table registration per pool; retire until GPU past queues. Fixes BVH builder GPU reads of upload memory (issue #15) and stops per-block pool-table churn.

**Already present?** **No** on integ/v3 tip (macOS still used heap `Vec` above 2^40).

**Adaptation:** `VICTORY_UPLOAD_ARENA=1` (off by default). `native::arena`, `Title::retire` / `release_boxed_before`, docs switch. Tests: 6/6 `arena::tests::*` ok.

**Offline (CONFIRMED) — does not move host_ms** (path not on remirror/follow kernels):

| capture | off | on | notes |
|---|---:|---:|---|
| host-synth-follow `host` | 231.012 | 231.342 | flat; IN_BAND |
| world-522 `host` | 213.964 | 212.552 | flat; IN_BAND |
| host-stress-large remirror | 0.256 | 0.208 | hash identical |
| world-host-141833 remirror | 2241.309 (next off) | 2283.225 (on) | hash identical `3888ef15…`; noise |

Paste:

```
BEFORE next off world-host remirror=2241.309 hash=3888ef15… mirrors=10476334 table_scan=406707
AFTER  UPLOAD_ARENA=1 remirror=2283.225 hash=3888ef15… mirrors=10476334 table_scan=406707

BEFORE synth host=231.012  AFTER=231.342  (flat)
BEFORE w522  host=213.964  AFTER=212.552  (flat)
```

**Moved the frame?** **No on offline host_ms (CONFIRMED).** Expect a **game-run** win on BVH/upload pool churn and correctness (GPU-reachable uploads), not on remirror/follow. Picture: **ASSUMED** (no present path change; hash-stable remirror).

---

## 5. Hydra (`refs/hydra`)

| piece | status |
|---|---|
| `VICTORY_FLIGHT_DEDUP` | already on tip (steals3 `72893a17`) |
| `VICTORY_PENDING_FAST` | already on tip (Wine shadow; native flat) |
| `VICTORY_GPU_RO_SKIP` | **BLOCKED** — needs Xbox XMem GPU-RO bits (steals3) |

Offline world-band move for flight/pending: **ASSUMED unlikely** (load-time / Wine); not re-banded here.

---

## Extra: `VICTORY_SLOT_GROUP` on remirror dialect

Already landed (steals1). Offline remirror of **captured** spans does not apply the execute-time window union:

```
BASE   remirror=2172.381 table_scan=406707 hash=3888ef15…
SLOT_GROUP=1 remirror=2231.133 table_scan=406707 hash=3888ef15…  (flat / noise)
```

Live game band for SLOT_GROUP remains the steals1 win (prep −59%, table_scan −90%).

---

## Which moved offline `host_ms`?

| steal | offline host_ms | notes |
|---|---|---|
| pr910 zero-copy | n/a | already present |
| pr921/922 | BLOCKED | Wine |
| pr924 | BLOCKED | Wine |
| pr/536, 359, 301 | n/a | already present |
| pr/595 width | already present | stash BLOCKED |
| **pr/100 UPLOAD_ARENA** | **flat (CONFIRMED)** | not on remirror/follow path |
| Hydra flight/pending/RO | already / BLOCKED | |
| SLOT_GROUP on remirror capture | flat | execute-time steal; dialect N/A |

No new steal moved offline `host_ms` this pass. The only new code is `VICTORY_UPLOAD_ARENA` (correctness + pool-table stability for list uploads), measured flat on the harness as expected.

## Honesty

- World-522 absolute prep is a stand-in without census `host.jsonl`; use `world-host-141833` for remirror and `host-synth-follow` for follow/sync envelope.
- Picture hash not re-run this pass (**ASSUMED**); remirror `mirrored_hash` unchanged under arena.
- `hold_submit` untouched; no game run taken (lock was free; harness is the point for host-compute).
