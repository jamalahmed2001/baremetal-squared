# STEAL-2 — remote work on our terms + FSR3 DISPLAY lever

Date: 2026-12-01  
Worktree: `upstream/wt-steal2` branch `perf/steal2-packet`  
Tip: `38cc4de854efce5c` + local #721 port  
Binary: `target-steal2-arm64/aarch64-apple-darwin/release/victory`  
`file`: Mach-O 64-bit executable **arm64**  
sha16: `0ef35222e6d887ca`  
DIDNT-WORK: `upstream/wt-consol2/reports/DIDNT-WORK.md` (no OFFLOCK_PREP / TABLE_REUSE / LIST_FAST / upload arena / 4-way IC / TITLE yield / #457 / per-worker APPLY / SLOT_GROUP default).  
No pushes.

Band: draws **3000–12000**, wall&lt;2000, n≥250, tracers off, picture rendering.  
Scorer: `reports/score-world-band.py` (median **and** p90 **and** max).

---

## 1. BareMetalVI #721 — coalesce timer pumps (`hold_fence`)

| | |
|---|---|
| Class | timer / TITLE contention (`hold_fence` waits while timer pumps under the lock) |
| Source | `83cb48fa` (BareMetalVI #721) |
| Our changes | `crates/victory-gpu/src/native/timer_coalesce.rs` (new); `glue.rs` ~703–718 `refresh` + ~816/882/930 `submit` handoff; `title.rs` ~339/411 `timer_pump_handoff`, ~573–575 `timer_should_pump`, ~680 `pumped`; `mod.rs:53`; docs `VICTORY_TIMER_COALESCE_PUMP` |
| Switch | `VICTORY_TIMER_COALESCE_PUMP=1` (default **off**) |
| Not ported | BM `TIMER_COMPLETION_WAKE` / `set_completion_wake` — our Metal host has no completion-wake path |
| Unit tests | `an_imminent_submit_only_defers_one_timer_pump`, `a_clear_stuck_scan_also_limits_the_next_check`, `pump_handoff_defers_only_once` — **ok** |

### Gate (world band)

Queued behind gfx2 `timeout 900` (PID 25588). A/B same binary:

| Arm | coalesce | run dir | n | hold_fence med/p90/max | wall med | verdict |
|---|---|---|---|---|---|---|
| before | 0 | *(pending)* | | | | |
| after | 1 | *(pending)* | | | | |

Status: **PENDING** world A/B (`/tmp/steal2-gate-queue.log`). Fill when `steal2-before-*` / `steal2-after-*` scores land.

---

## 2. Sibling #1021 — heap-slot-table

| | |
|---|---|
| Class | heap/descriptor slot lookup (mirror term) |
| Source | sibling `d7276b7` / PR #1021 (`slot_table.rs` pages by index) |
| What it replaces | Windows `bindless::Inner::slots: HashMap<u32, Seen>` at `crates/victory-gpu/src/bindless.rs:53` (`#[cfg(windows)]` only — `lib.rs:19–20`) |
| Our native mirror | **Already paged:** `crates/victory-gpu/src/native/entries.rs:8–16` (`Entries` + `descriptor::paged::Paged`), default on via dense entries |
| Port? | **No** — does not apply to the macOS native host binary; Windows-only module |
| Gate mirrors/frame / table_scan / prep | **N/A** (no code change on arm64 path) |

Status: **CONFIRMED** already present as `native/entries.rs` (ASSUMED sibling HashMap win does not move our `table_scan`/`prep`).

---

## 3. Sibling #1022 — view-copy-cache

| | |
|---|---|
| Class | per-thread `for_view` cache |
| Source | sibling `8c4072d` / PR #1022 |
| What it replaces | Windows `shadow::for_view` at `crates/victory-gpu/src/shadow.rs` (`#[cfg(windows)]` — `lib.rs:68–69`) |
| Port? | **No** — shadow path is Windows/Wine; native host does not call it |
| Gate | **N/A** |

Status: **CONFIRMED** does-not-apply on native host.

---

## 4. Sibling #1025 / #1026 — UAV clear formats / writable alias

| | |
|---|---|
| Class | gfx refusal / D3D12 correctness |
| Source | #1025 `b2611ad^2` (`victory-d3d12/src/exec.rs`); #1026 `1407de0^2` (`victory-d3d12/src/alias.rs`, …) |
| Our tree | **No `victory-d3d12` crate** — macOS host is Metal native |
| Port? | **No** — cannot fix a Metal refusal class from a missing Windows D3D12 module |
| On-screen class | none recovered (not ported) |

Status: **BLOCKED** (wrong host API surface).

---

## 5. Sibling #1023 mimalloc / #1028 present-without-xcode

Listed in the steal header; not in the Do list. Not ported this turn.

---

## 6. FSR 3 frame generation — DISPLAY lever (labelled)

Source: hydra `48413c9` (mount FSR3 FG swap chain + F1 1X↔2X); related `50a01f2` (count **real** 3D world frames for PSO boot).

### What it needs
1. A **DX12 swap-chain mount** through FidelityFX’s frame-interpolation swap chain (`amd_fidelityfx_framegeneration_dx12.dll` + loader).
2. An **interpolated frame** between two title renders (depth + motion vectors from the last upscale).
3. A **live toggle** (hydra: F1; env `VICTORY_FSR_FRAMEGEN=1`).

### Can it run in our host?
**No — not as hydra shipped it, and not as a live DISPLAY lever today.** Exact blockers:

1. Hydra `48413c9` mounts **Windows DX12 + HWND** FidelityFX FG (`crates/victory-gpu/src/streamline/fsr.rs` → `amd_fidelityfx_*_dx12.dll`). Our process is **Metal**; that swap-chain path cannot load. Our tree has **no** `streamline/` module.
2. Our MetalFX HLE serves **`MTLFXTemporalScaler` only** (`crates/victory-metal/src/metalfx.rs`, `victory-hle/.../fidelityfx/macos.rs:175` — “only the upscaler is served”; non-upscale effects refused).
3. Apple’s SDK / `objc2-metal-fx` **do** expose `MTLFXFrameInterpolator`, but this tree does **not** enable the feature, create a scaler, present an interpolated frame, or wire a 1X↔2X toggle — so there is still no DISPLAY mount to measure.

### Numbers (labelled)
| Metric | Value | Label |
|---|---|---|
| REAL simulation fps | — | **BLOCKED** (FG not running) |
| PRESENTED fps | — | **BLOCKED** (do not report presented as real) |

Status: **BLOCKED** as a DISPLAY lever on this host. (If a future MetalFX interpolator mount lands, measure **both** real sim fps and presented fps separately — hydra `50a01f2`’s real-world-frame counter is the pattern.)

---

## 7. BareMetalVI #751 / #755 — frame-interval reporting

| | |
|---|---|
| Class | gate reporting |
| Source | #751 `424f1cff` interval unions on frame lines; #755 `940cd169` live A/B summary |
| Adopted here | `reports/score-world-band.py`: every key prints **med / p90 / max**; band filter **3000–12000** (not 3000–6000) |
| Not ported | full `frame_time/intervals.rs` CPU/GPU union clocks into `victory-metal` (large; optional follow-up) |

Status: **CONFIRMED** for gate percentiles; union-clock fields remain **ASSUMED** out of scope for this steal.

---

## Summary

| Steal | Action | Gate | Verdict |
|---|---|---|---|
| #721 timer coalesce | Ported (`VICTORY_TIMER_COALESCE_PUMP`) | hold_fence world A/B | **PENDING** |
| #1021 heap-slot | Already `native/entries.rs` | mirrors/table_scan/prep | **CONFIRMED** N/A-port |
| #1022 view-copy | Windows shadow only | — | **CONFIRMED** N/A |
| #1025/#1026 | No d3d12 crate | — | **BLOCKED** |
| FSR3 FG | Evaluate only | real vs presented | **BLOCKED** |
| #751/#755 | Score med/p90/max | scorer | **CONFIRMED** |

## What's next
- Fill #721 before/after rows from `upstream/runs/steal2-*` when the queued lockf A/B finishes.
- Optional: port BM interval-union clocks if a later track needs `cpu_union`/`gpu_union` on the frame line.
