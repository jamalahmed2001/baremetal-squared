# LOCKSPLIT: BareMetalVI #454–458 + #625 → victory

Date: 2026-11-30  
Branch: `perf/locksplit` (from `integ/v3` @ `c52a1174`)  
Worktree: `upstream/wt-locksplit`  
Reference: `refs/baremetal` PR heads `pr454`…`pr458`, `pr625`

## Commits (dependency order)

BareMetalVI stacks 454→455→456→457; the inventory listed Present/LOCK_SPLIT first, but those need host-thread scaffolding, so commits follow the stack:

| | hash | class | switch |
|---|---|---|---|
| 1 | `b40144a5` | #454 one descriptor census a frame | `VICTORY_NATIVE_CENSUS_ONCE` |
| 2 | `ad9a789b` | #455 submissions on one host thread | `VICTORY_NATIVE_HOST_THREAD` |
| 3 | `edbcb787` | #456 PresentX posted in order | `VICTORY_NATIVE_HOST_PRESENT` |
| 4 | `9fd16477` | #457 record without TITLE, replay at submit | `VICTORY_NATIVE_LOCK_SPLIT` |
| 5 | `fa9d49a8` | #625 GPU idle split + #458 docs | `VICTORY_TRACE_GPU_IDLE` |

All switches off by default. `baremetal*` → `victory*`.

## Per class

### #456 `VICTORY_NATIVE_HOST_PRESENT`
Ported unique delta of BareMetalVI #456 onto `glue_host` / `present`: with host thread on, PresentX posts in order (at most one in flight) instead of draining first.

### #457 `VICTORY_NATIVE_LOCK_SPLIT` (the 8×)
Ported `glue_split.rs`, `TitleList::{split,ops,Op,is_pristine}`, replay hooks in `with_title_kind` / `with_run_list` / `with_plain_list`, deferred capture on RTV/DSV/UAV clears, targets, draw/dispatch, roots, copies, waits, reset. Host-thread path copies ops without TITLE when every list is split. Adapted off BareMetalVI’s `list_local::build_segments` → Victory `TitleList::segments`.

### #454 `VICTORY_NATIVE_CENSUS_ONCE`
`census.rs` + Title field; offlock `keep_named_keys` path takes the census once per frame (`n mod s`).

### #455 `VICTORY_NATIVE_HOST_THREAD`
`glue_host.rs`: post submit / queue signal / wait; drain before present, queue release, `CopyPageMappingsBatchX`. `submit` → `submit_from` so posted jobs reuse the same path (including census_once).

### #458 `VICTORY_NATIVE_TEXTURE_UNLOCK_UPLOAD`
**ALREADY LANDED** on `integ/v3` as the unconditional offlock path (`sync_apply_bookkeep` + `PendingUploads::run_offlock` + `BLOCK_TITLE_PUMP`). Documented in `docs/native-host.md`; no gated reintroduction (would regress locked uploads when off).

### #625 `VICTORY_TRACE_GPU_IDLE`
Appended to the `frame time:` line: `gpu_busy`, `idle_starved`, `idle_sched`, `sched_lat`, `in_flight_max`, `held_value` / `held_fence` / `held_action`, `event_wait`, `origin_wait`. Commit stamps use `CACurrentMediaTime`. Unit test `idle_gaps_are_split_into_waiting_for_the_cpu_and_the_gpus_own` passes.

## TITLE wait / lock_held / world band

### Before (quoted baselines — CONFIRMED as prior evidence, not re-run this session)

From the task brief (this tree’s diagnostic shape + BareMetalVI #625):

```
our frame:      wall 254 = host 162 (under ONE TITLE lock, 252 call sites) + parked 92 ; GPU idle 228/254
BareMetalVI #625 (M5 Pro): wall 268 | gpu_busy 117 | idle_starved 125 | lock_held 215
  "94-96% of the GPU idle is the GPU waiting for the HOST to commit"
BareMetalVI #457: "cut TITLE wait from ~1,311 to 161 ms a frame on a busy street scene"  <- 8×
```

From `reports/lock-architecture.md` (pre-change world medians): lock_held 222.2, lock_wait 1175.7, wall 300.4.

### After (this port)

| | status | notes |
|---|---|---|
| Unit / build | **CONFIRMED** | `cargo build --release -p victory` (native, `target-locksplit`); census (2), host_thread order (1), idle_split (1) tests pass |
| TITLE wait 8× | **ASSUMED** | BareMetalVI #457 measured 1311→161 ms; port mirrors their switch-gated code paths |
| World band wall / `idle_starved` | **BLOCKED** | Game lock held by `wt-ambient` (`gtimeout`/`victory` pid 54944/54945). Early native launch without `VICTORY_LIFT_DIR` failed: `Error: VICTORY_LIFT_DIR names the folder…` (log `upstream/runs/locksplit-on-20261130-234819/victory.log`) |
| Present pixel-identical / timeout CB | **BLOCKED** | Needs paired A/B once the game lock is free |
| Offline `host_ms` for #457 | **BLOCKED** | Same |

### Suggested prove env (off → on)

```bash
export VICTORY_LIFT_DIR=/Users/jamalahmed/Desktop/Projects/gta6-as-compat/lift-arm64
GAME=/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game/drop-in
BIN=target-locksplit/release/victory   # native arm64 from this worktree
# meter
VICTORY_TRACE_FRAME_TIME=1 VICTORY_TRACE_GPU_IDLE=1
# stack
VICTORY_NATIVE_HOST_THREAD=1 VICTORY_NATIVE_HOST_PRESENT=1 \
VICTORY_NATIVE_LOCK_SPLIT=1 VICTORY_NATIVE_CENSUS_ONCE=1
/usr/bin/lockf -k /tmp/victory-game.lock timeout 150 nice "$BIN" run --execute --headless \
  --console series-s --unimplemented zero "$GAME/game_scarlett_master.exe"
```

Bar when green: `lock_wait` / TITLE wait down (~8×), world `wall` down, `gpu_idle` / `idle_starved` down, present pixel-identical, counts unchanged, no new `kIOGPUCommandBufferCallbackErrorTimeout`.

## Build

```bash
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
nice cargo build --release -p victory -j6 --target-dir target-locksplit
```

Native arm64 (not `--target x86_64-apple-darwin`), as required.
