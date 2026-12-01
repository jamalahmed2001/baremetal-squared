# LOCKSPLIT-FIX2: macOS `Cmd::Barrier` under LOCK_SPLIT

Date: 2026-12-01  
Branch: `perf/locksplit-fix2` (worktree `upstream/wt-lsfix2`)  
Binary: native arm64 `target-locksplit/release/victory`  
Prior: `reports/locksplit-fix.md` (deferral gap closed; sustained world BLOCKED)

## Port (BareMetalVI pr457)

**CONFIRMED** missing piece was macOS `ResourceBarrier` / enhanced `barrier_groups` / pipeline
`sync` as a list no-op (`crates/victory-gpu/src/list.rs`), with no `Cmd::Barrier`.

Ported:

| piece | where |
|---|---|
| `Cmd::Barrier` + `NativeList::barrier` / barrier-aware `is_empty` | `native/list.rs` |
| `glue::barrier` with `split::deferred` so LOCK_SPLIT replay keeps it | `native/glue.rs` |
| macOS COM `barrier` / `barrier_groups` / `sync` → `glue::barrier` | `list.rs` |
| `barrier_before` on `Dispatch` / `RenderPass` | `victory-backend` |
| host pending_barrier → `barrier_before` (list boundaries too) | `native/host.rs` |
| compute `memoryBarrier` + no ICB/gate coalesce across barrier | `victory-metal` `gfx.rs` |

Unit: `barriers_and_syncs_mark_the_native_list_while_discard_and_split_begin_do_not` **ok**.

Commit: `c5a4d6e8` `native: record macOS ResourceBarrier as Cmd::Barrier under LOCK_SPLIT`.

## Prove (B stack ON)

Harness: `victory-manual.env` + `VICTORY_PASSES_PER_BUFFER=8` + `VICTORY_TRACE_FRAME_TIME=1` +
`VICTORY_TRACE_GPU_IDLE=1` + `CENSUS_ONCE` + `HOST_THREAD` + `HOST_PRESENT` + `LOCK_SPLIT`,
headless, `lockf` `/tmp/victory-game.lock`, Spotlight indexing off.

| run | log | world band | end |
|---|---|---|---|
| B1 | `upstream/runs/lsfix2-prove-B-20261201-010909` | n=2 then guest `0xc0000005` @ `+0x4e9b4bf` (Breakpad) | crash ~3 min |
| B2 | `upstream/runs/lsfix2-prove-B2-20261201-011430` | **n=44** (draws 3000–6000), span ~73 s | then `frame time:` stops; WASAPI-only (same stall shape as fix1) |

### B2 band (while frames lasted)

```
world_band_n=44 (draws 3000–6000, wall<2000)
  wall_med         255.5
  lock_held_med    138.1
  lock_wait_med    342.6
  idle_starved_med 198.8
  gpu_busy_med       9.7
  draws_med       4781.5
timeouts=30  stopped_the_GPU=0
last recorded/encoded/no_pipeline = 50771/50378/8105
```

Vs fix1 B (`n=8`, ~14 s world, then stall): barrier port **lengthened** the brief world
(`n=8` → `n=44`) but did **not** hold a STEADY band (`n>250` required).

- **CONFIRMED:** port + unit test; LOCK_SPLIT still records≈encodes aside from `no_pipeline` drops.
- **CONFIRMED:** ambient `kIOGPU…Timeout` count stays in the OFF/B ballpark; no `stopped the GPU`.
- **BLOCKED:** sustained world (`n>250`, no hang/crash) — leave `VICTORY_NATIVE_LOCK_SPLIT` **OFF**.
- **BLOCKED:** present pixel-identical A/B (needs a sustained pair).
- **BLOCKED:** 8× `lock_wait` claim. On this short band, `lock_wait` 342.6 vs baseline **396** is
  noise / not an 8× cut; `lock_held` 138.1 vs **162**. Do not pad it.

## Is the residual still “the barrier”?

**ASSUMED partial, not sufficient.** Deferred COM sites now match BareMetalVI pr457 (including
`glue::barrier`). No further missing `split::deferred` of the copy/heaps/indirect class was found.

What remains incomplete vs BareMetalVI (not a dropped COM op, but unused ordering):

- `RenderPass.barrier_before` is set in `host.rs` but **never read** in
  `crates/victory-metal/src/gfx.rs` `submit_passes` (~2432–2465). BareMetalVI uses it for
  pass-boundary `Ordering::barrier` under `FENCE_ON_BARRIER`. Our serial pass fence may hide
  that on the default path; it is still the next concrete gap if the stall is GPU ordering.

If the hang is not ordering: after world entry `no_pipeline` climbs (8105 on B2) while
`frame time:` then stops — guest may be waiting on GPU-side results from put-off / refused
pipelines under split replay burst. That is **ASSUMED**, not pinned to one COM site.

## Status / switches

| switch | after this work |
|---|---|
| `VICTORY_NATIVE_CENSUS_ONCE` | safe alone (prior) |
| `VICTORY_NATIVE_HOST_THREAD` | safe alone (prior) |
| `VICTORY_NATIVE_HOST_PRESENT` | safe with host-thread (prior) |
| `VICTORY_NATIVE_LOCK_SPLIT` | **leave OFF** — barrier ported; sustained world still hangs |

## Build

```bash
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
nice cargo build --release -p victory -j6 --target-dir target-locksplit
```
