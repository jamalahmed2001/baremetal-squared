# LOCKSPLIT-FIX: GPU hang under the lock-split port

Date: 2026-12-01  
Branch: `perf/locksplit-fix` (worktree `upstream/wt-lsfix`)  
Binary: native arm64 `target-locksplit/release/victory`

## Bisect (which switch times out / breaks the world)

Harness: `victory-manual.env` + `VICTORY_PASSES_PER_BUFFER=8` + `VICTORY_TRACE_FRAME_TIME=1` +
`VICTORY_TRACE_GPU_IDLE=1`, headless, `lockf` on `game.lock`, ~300 s each leg.
All other lock-split stack switches forced `0` unless named.

| leg | switches | world (`draws` 3000–6000) | timeouts (`kIOGPU…Timeout`) | verdict |
|---|---|---|---:|---|
| OFF | all 0 | **yes** (max draws_frame 7124, world_frames 4) | 22 ambient | **CONFIRMED** healthy base |
| census | `CENSUS_ONCE=1` | **yes** (max 8063) | 16 | **CONFIRMED** not the hang |
| host-thread | `HOST_THREAD=1` | **yes** (max 7331; still in band at kill) | 20 | **CONFIRMED** not the hang |
| host-present | `HOST_THREAD=1` + `HOST_PRESENT=1` | **yes** (max 7795; still in band) | 16 | **CONFIRMED** not the hang |
| lock-split | `LOCK_SPLIT=1` | **no** — one spike 7292 then stuck at `draws=3` | 2 (then stall) | **CONFIRMED** failing switch |

Logs (outside repo): `upstream/runs/lsfix-bisect-{off,census,hostthread,hostpresent,locksplit}-*`.

**CONFIRMED:** `VICTORY_NATIVE_LOCK_SPLIT` is the bisect hit. The other three switches reach the world alone.

## Cause (file:line)

Under `LOCK_SPLIT`, submit replays only `list.ops` (`glue_split.rs` `replay` /
`lists_segments`). Several COM entry points still mutated the **live** `MetalList` via
`with_list` / `with_plain_list`, so those commands were counted then **dropped from the CB**:

| missing deferral | site (pre-fix) | effect |
|---|---|---|
| `CopyTextureRegion` | `glue.rs` `copy_texture_region` | texture copies land on live list → dropped at submit |
| `CopyResource` | `glue.rs` `copy_texture_resource` | same |
| `SetDescriptorHeaps` | `glue.rs` `set_heaps` | heap binds dropped from replay |
| `ExecuteIndirect` | `glue.rs` `execute_indirect` | indirect work dropped |

Before fix (LOCK_SPLIT alone): `recorded=2_104_982 encoded=374_257` with
`copies_recorded` ticking while the CB lacked those copies — classic write→lost-at-replay.

Second class (HOST_THREAD + mixed split/direct lists): `glue_host.rs` `post_submit` used
`copy_segments`, which snapshots live segments and **ignores** split `ops`. BareMetalVI uses
`lists_segments` here.

**ASSUMED residual:** BareMetalVI also routes macOS `ResourceBarrier` into `glue::barrier` →
`Cmd::Barrier`. This tree’s `list.rs` `barrier` is Windows-only (macOS no-op) and has no
`Cmd::Barrier`. That gap is not required to explain the recorded/encoded collapse, but may
explain the post-world guest stall after the deferral fix.

## Fix (commits)

1. `acaae163` — `native: defer texture copies, heaps and indirect under LOCK_SPLIT`  
   Adds `split::deferred` to the four entry points above (BareMetalVI #457 parity).
2. `b95d8415` — `native: host-thread submit replays mixed split lists`  
   `post_submit` non-`all_ops` path → `split::lists_segments` (drops unused `copy_segments`).

## After-fix proves

### LOCK_SPLIT alone (`lsfix-prove-locksplit-*`)

- **CONFIRMED:** `recorded ≈ encoded` (e.g. 51844 / 51483) — deferral gap closed.
- **CONFIRMED:** brief world (6 frames with draws≥3000, span ~40 s).
- **CONFIRMED:** then frame log stops (~3 min of WASAPI-only); not the original 15 min
  `draws≤12` + timeout storm, but still not a sustained world.

### Full B stack ON (`CENSUS_ONCE` + `HOST_THREAD` + `HOST_PRESENT` + `LOCK_SPLIT`)

Log: `upstream/runs/lsfix-prove-B-20261201-004611/victory.log`

```
world_band_n=8 (draws 3000–6000, wall<2000)
  wall_med         287.9
  lock_held_med    157.8
  lock_wait_med    584.5
  idle_starved_med 223.9
  gpu_busy_med      10.1
  draws_med       3943.0
timeouts=16  stopped_the_GPU=0
last recorded/encoded/no_pipeline = 9561/9561/0
```

- **CONFIRMED:** world loads (`draws` 3000–6000); no new timeout storm / `stopped the GPU`
  vs OFF’s ambient timeouts.
- **CONFIRMED:** present/counts path no longer shows the huge recorded-vs-encoded gap.
- **BLOCKED:** sustained STEADY band — process stops emitting `frame time:` ~20 s after first
  world (same shape as LOCK_SPLIT-alone prove). Cannot claim the 8× `lock_wait` win yet.
- Against quoted baseline (`lock_wait 396`, `lock_held 162`): this short band has
  `lock_wait 584.5` / `lock_held 157.8` — **not** an 8× cut; treat as noise until the hang is gone.

## Status / switches

| switch | default | after this work |
|---|---|---|
| `VICTORY_NATIVE_CENSUS_ONCE` | off | safe alone (**CONFIRMED**) |
| `VICTORY_NATIVE_HOST_THREAD` | off | safe alone (**CONFIRMED**) |
| `VICTORY_NATIVE_HOST_PRESENT` | off | safe with host-thread (**CONFIRMED**) |
| `VICTORY_NATIVE_LOCK_SPLIT` | off | **leave OFF** — deferral hole fixed, but sustained world still hangs (**BLOCKED**) |

Next (not in this PR): port BareMetalVI macOS `ResourceBarrier` → `Cmd::Barrier` (or prove a
different residual), then re-run B for `lock_wait` / `idle_starved` vs baseline.

## Build

```bash
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
nice cargo build --release -p victory -j6 --target-dir target-locksplit
```
