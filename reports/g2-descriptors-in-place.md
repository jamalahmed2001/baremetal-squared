# G2 — descriptors in place (delete the per-frame CPU mirror)

Date: 2026-12-01  
Branch: `perf/g2-arm30`  
Worktree: `upstream/wt-g2`  
**Do not push.**

## Layout facts (CONFIRMED)

| | Title heap slot | Metal twin entry |
|---|---|---|
| Stride | **32 B** views (`descriptor.rs` `increment`) | **24 B** `IRDescriptorTableEntry` (`gfx.rs` `ENTRY`) |
| Payload | `[VIEW_TAG, index, generation]` (12 B host tag) | `[gpuVA, textureViewID, metadata]` |

Title records are **software tags** into the host `View` table, not Xbox/IR GPU descriptors. MSC binds `Heap.buf` at slots 0/1 and indexes 24 B entries. Binding title memory at `NativeHeap.start` as the argument buffer is **BLOCKED** by stride + payload mismatch. `VICTORY_METAL_PHYSICAL_HEAPS` wraps XMem physical sections only — not descriptor heaps.

BareMetal **#740** (raw publish at write into idle Tier 2 heaps) and **#741** (prepare payloads outside the lock) are on this path; #740 is the write-once twin publish, not true GPU-reads-title-bytes.

World band baseline (tracers ON sample `next-005003`, draws 3000–6000, n=784) used only for class sizing — prove numbers below need tracers OFF:

| metric | median |
|---|---:|
| mirrors | 83 320 |
| mirror_quick / miss_uncacheable | 51 826 |
| mirror_buffer | 38 718 |
| device_mirrors | 18 383 |
| table_scan | 8 307 |
| remirror ms | 28.1 |
| wall / lock_held | 275.8 / 153.3 |
| draws / gpu | 4 457 / 31.2 |

## Class 1 — `VICTORY_RAW_HEAP_PUBLISH` (write-once + skip remirror)

**What:** Publish Metal twin words at Create*View (existing `glue::mirror`) and on heap-internal memcpy (copy twin entries + stamps). When `=1`, `remirror_tables` is a no-op; leftover store marks publish once under TITLE before encode. `=check` keeps ordered remirror and compares twin-copy words.

**Commit:** `dbf7dacf`

| | before (next-005003 / phy1 world) | after |
|---|---:|---:|
| mirrors | 83 320 / 102 983 | load frames: ≈`device_mirrors` only (e.g. 44); **world band pending** |
| remirror ms | 28.1 / 106.8 | **0.0** on load frames (early return) |
| table_scan | 8 307 / 11 057 | **0** on load frames |
| lock_held | 153.3 / 222 | world pending |
| wall | 275.8 / 326.9 | world pending |
| draws | 4 457 / 4 485 | max draws this prove: **11** (load) |
| gpu | 31.2 / 31.5 | world pending |
| picture | RENDERING | not judged (draws&lt;3000 = LOAD) |
| check-mode agreement | — | not run this session |

**Offline:** `cargo test -p victory-gpu --lib raw_publish` — 2 passed.  
`file target-g2-arm64/release/victory` → Mach-O arm64.

**In-game (partial):** log `upstream/runs/g2-raw-20261201-173027/victory.log` — RAW flag logged On; `table_scan=0` / `remirror=0.0` while presents run. Process received SIGTERM at ~85 s (exit 143) still at draws=11; no world band. Later `wt-archp2` held the game lock.

**Verdict:** remirror skip **CONFIRMED** on load frames. World-band ~5× wall/lock_held and picture RENDERING **BLOCKED** (no world sample this session).

## What this is not

- Not GPU reading title tag bytes as IR descriptors (layout BLOCKED).
- Not deleting Create*View / mark publish CPU work for slots the title actually rewrote (~device_mirrors + leftover marks). The win is deleting the bound-table **scan** (`table_scan` / `table_entries_skipped`) and remirror revisits; memcpy of already-published slots becomes twin-entry copy instead of re-resolve.

## Switches

- `VICTORY_RAW_HEAP_PUBLISH=1` — skip remirror; twin-copy + mark publish.  
- `VICTORY_RAW_HEAP_PUBLISH=check` — ordered remirror + twin-copy word compare.  
- Default off. Documented in `docs/native-host.md`.
