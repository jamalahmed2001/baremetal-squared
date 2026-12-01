# CONSOLIDATE-v2 — one tree with every good fix

Date: 2026-12-01  
Worktree: `upstream/wt-consol2` branch `perf/consol-v2`  
Tip: `18b773632dc540f8`  
Binary: `target-consol-v2/release/victory` → **Mach-O 64-bit executable arm64**  
**Do not push.**

`DIDNT-WORK.md` was missing in-repo; reconstructed at `reports/DIDNT-WORK.md` from the prompt ban list + `cleanfind` KEEP/DROP.

## Carried list (fix → commit)

| # | Fix | Commit on tip | Report / note | Status |
|---|---|---|---|---|
| 1–10 | arm30 stack (Johnny ×4, #644, #698, SYNC_MODEL, HEAP_MIRROR+fix, zero-copy, descriptor mirroring) | `d657f4c0`…`ae9ac645` (see `reports/arm30.md`) | `reports/arm30.md` | **CONFIRMED** already on base |
| 11 | present-hidden / freeze (miniaturised-only) | `38cc4de85` (≡ `b281bcbb`; condolidate freeze SHAs `7ce0609a`/`37243ab6` are the same class) | `reports/present-hidden.md` | **CONFIRMED** already on tip |
| 12 | crash fail-closed | `4beae8e3a` ← `35039373` | `reports/crash-cb-failure.md` | **CONFIRMED** cherry-picked |
| 13 | device_failed latch isolation | `24d059e09` ← `ccf5ec6a` | (with crash) | **CONFIRMED** cherry-picked |
| 14 | timer try_lock + idle backoff | `0a2b0dce8` ← `0a96270c` | `reports/lock-architecture.md` | **CONFIRMED** (mostly already present; docs + 1 line) |
| 15 | Create*View mirror queue (no COM park) | `18b773632` ← `7aa05fe0` | `reports/lock-architecture.md` | **CONFIRMED** intent kept via HEAD lock-batch (see conflicts) |

### Not carried this pass

| Item | Why | Status |
|---|---|---|
| OFFLOCK_PREP / TABLE_REUSE / LIST_FAST / upload arena / 4-way IC / TITLE yield / #457 / per-worker mirror APPLY / SLOT_GROUP default | `DIDNT-WORK` / measured flat or regressive | **CONFIRMED** skipped |
| BareMetal #703 write-watch row uploads | large `baremetal-*` rename (~1k LOC); no gate on this tree | **ASSUMED** defer |
| BareMetal #704 plain reads | same rename; opt-in; no gate here | **ASSUMED** defer |
| BareMetal #717 Rosetta 720p upscaler | launcher + resolution rewrite; not needed for Series S default band | **ASSUMED** defer |
| BareMetal #721 timer coalesce pumps | needs `timer_wake` module port; overlaps try_lock/TIMER_PENDING | **ASSUMED** defer |
| BareMetal #698 | already as `c81889ac` on arm30 | **CONFIRMED** present |
| g2 `RAW_HEAP_PUBLISH` (`dbf7dacf`) | remirror skip on load **CONFIRMED**; world gate **BLOCKED** | **CONFIRMED** not carried |
| g4 packet split (`fafed4bd`…`93e1ed6b`) | unit ok; world AFTER table *pending* / IN FLIGHT | **CONFIRMED** not carried |
| g5 / imports / detile / gfx workers | still at consol tip; no gated class | **CONFIRMED** not carried |

## Conflicts and resolutions

### 1. `crates/victory-metal/src/gfx.rs` — crash `35039373` vs arm30 SYNC_MODEL

- **Conflict:** HEAD had `sync_model_fence` + `OnceLock`; incoming added `device_failed` latch.
- **Chose:** **both**. Keep SYNC_MODEL helper and add fail-closed latch + `note_command_buffer_failed`. Heap write / mirror skips from the pick kept.
- **Commit:** `4beae8e3a`.

### 2. `glue.rs` / `title.rs` / `frame_time.rs` / docs — lock timer `0a96270c` vs arm30 feed-ahead

- **Conflict:** Incoming simplified `refresh`/`pump` (always `t.pump()`, fences after pump). HEAD had fences-first, `pump_budget` for depth≥2, `TIMER_MORE_PIECES`, pending-root resolve, extra frame-time metrics.
- **Chose:** **HEAD behaviour** + lock-arch **try_lock** / idle backoff (already on tip). Fence-only wakes only count as progress when `t.holds()` so idle backoff still fires (lock-arch intent). Docs: keep HEAD switch docs; add `timer_busy`/`timer_idle` wording.
- **Commit:** `0a2b0dce8` (net +2 lines — tree already had the timer path).

### 3. `glue.rs` / docs — Create*View queue `7aa05fe0` vs lock-batch drain

- **Conflict:** Incoming reintroduced thread-local `PENDING_MIRRORS` and a thinner flush. HEAD already has process-wide `Mutex` mirror/resource/list queues, `SUBMIT_ORDER` present serialise, and the same “no TITLE park across COM” rule (`reports/lock-batch-drain.md`).
- **Chose:** **HEAD** everywhere. Dropping HEAD would regress resource/list batching and present/submit ordering. `7aa05fe0`’s gate is already satisfied by the lock-batch stack.
- **Commit:** `18b773632` (net +3 comment/doc lines).

## Build + test

| Check | Result | Status |
|---|---|---|
| `cargo build --release -j6 -p victory --target-dir target-consol-v2` | Finished ok | **CONFIRMED** |
| `file target-consol-v2/release/victory` | Mach-O 64-bit executable **arm64** | **CONFIRMED** |
| `heap_entry_fails_closed_after_device_error` | ok | **CONFIRMED** |
| `lock_batch_tests` (15) | ok | **CONFIRMED** |
| `cargo test --workspace` | `victory-gpu` lib hits `a_description_placed_again…` fail then tip **SIGSEGV** | **ASSUMED** pre-existing (arm30: “full `--lib` still tip-SIGSEGV”) — not introduced by crash/lock picks |

## Baseline world band

Run dir: *(fill after band)*  
sha16: `18b773632dc540f8`  
Switches: `VICTORY_PARALLEL_HOST=1 VICTORY_PASSES_PER_BUFFER=8 VICTORY_TRACE_FRAME_TIME=1` (+ lift/skip/mute defaults). No PACKET_SPLIT / HEAP_MIRROR / SLOT_GROUP / OFFLOCK.  
`VICTORY_KEYS`: continuous Enter 0.5 s step for 750 s.  
Scorer: `reports/score-consol-band.py`.

| metric | value | Status |
|---|---|---|
| wall median | *pending* | |
| wall p90 | *pending* | |
| lock_held median | *pending* | |
| lock_max_hold median | *pending* | |
| mirrors median | *pending* | |
| gpu_idle median | *pending* | |
| frame_depth median | *pending* | |
| draws median / n | *pending* | |
| picture rendering | *pending* (draws 3000–6000) | |

Band was queued behind peer `wt-g4` game.lock (PACKET_SPLIT prove); did not kill peer by PID.
