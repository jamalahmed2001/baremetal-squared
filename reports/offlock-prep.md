# ARCH: frame prep/execute OFF the global TITLE lock

Date: 2026-11-30  
Branch: `perf/offlock-prep` @ `c629e1e0`+  
Prior: `reports/arch-decouple.md` (per-worker mirror STOP)  
Device: Apple Silicon; Spotlight indexing disabled  
Binary: arm64 sha16 `4cdff5b80f9fcde8` (`target-offprep-arm`)

## Why

World band (run 4071, encode ON, n=2383) — operator quote:

```
wall 240  =  lock_held 143.6  +  parked 95.1      (gpu 27.5 → GPU idle ~88%)
lock_held =  hold_submit 88.9  (prep 44.6 inside)  +  hold_mirror 16.4  +  hold_list 16.7  +  hold_sync 6.2
lock_wait 506.4
```

One `TITLE` mutex serialises prep while cores and the GPU wait. Mirror-per-worker is unsafe
(twin→epoch + shared Metal heap). This branch takes decouple option 3 + option 1: snapshot under
TITLE, **release** for classify/decode/args (and follow signatures) on `parallel_encode` workers,
re-take and apply Metal/twin/epoch/stamps serially.

## What left the lock

| work | under TITLE (snapshot) | offlock (TITLE released) | apply under TITLE |
|---|---|---|---|
| remirror | copy records + stamps/clean | `classify_tables` on `parallel_encode` workers | `mirror_quick` / `mirror_record` / clean marks |
| translated_args | root Constants/Table/View snaps | `pack_user_dwords` | pair/view-heap slots (`root_view`), resolve views |
| follow | candidate list | `PoolTable::signature` fan-out | `mirror` when signature changed |
| twin / write_pairs / materialize / group / encode | — | **not offlocked** | stays locked |

TITLE yield: `TitleGuard::unlock` / `relock` + `with_title_yielded` (outermost only; sets
`BLOCK_TITLE_PUMP`). Workers = `victory_metal::parallel_encode::workers()` (no second scheme).
Flag: `VICTORY_OFFLOCK_PREP=1` (default off).

Commits: `1d60861a` prep classify/args; `fce49716` follow sigs; report updates.

## STOP pairs (apply must stay locked)

1. twin create → `resources_epoch` → later remirror stamp check  
2. Metal descriptor writes into one shared title heap  
3. `clean_tables.mark` → next cmd skip  
4. `Pairs::pair` / `write_pairs` / `forget_released`

## Band

World gate: `draws∈[3000,6000]`, `wall<2000`, encode ON, `VICTORY_EXCLUSIVE=1`.

Paste (`score-lock.py`):

```
=== 4614 OFFLOCK=0 900s frame=1024 ===
world: n=0
loading_draws0_50: n=829 wall=37.4 lock_held=0.7 lock_wait=0.0 hold_submit=0.3 parked=36.7
timeouts=0

=== 4615 OFFLOCK=1 900s frame=1088 ===
world: n=0
loading_draws0_50: n=904 wall=33.3 lock_held=0.5 lock_wait=0.0 hold_submit=0.2 parked=32.8
timeouts=0

=== 4612/4613 short 240s (same shape) ===
OFF: loading n=502 wall=54.7 lock_held=0.7 hold_submit=0.4
ON:  loading n=822 wall=33.3 lock_held=0.6 hold_submit=0.4
```

| step | run | n | wall | lock_held | lock_wait | hold_submit | parked | frames | timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 baseline world (4071) | — | 2383 | 240 | 143.6 | 506.4 | 88.9 | 95.1 | — | — |
| 900s OFF loading | 4614 | 829 | 37.4 | 0.7 | 0.0 | 0.3 | 36.7 | 1024 | 0 |
| 900s ON loading | 4615 | 904 | **33.3** | **0.5** | 0.0 | **0.2** | **32.8** | 1088 | 0 |

Loading `lock_wait` is already ~0 (`prep≈0`); offlock still cut wall / lock_held / hold_submit / parked
and advanced further. **World STEADY not reached** in 900s (max draws=11) — same load stall as
`reports/parallel-encode-recover.md`.

### Cores

`par_enc_workers=12` on both legs. Offlock classify reuses that width when remirror tables are
non-empty; not engaged on loading frames with `prep=0`.

## Pixel / counts

`VICTORY_FRAME_DUMP=f250` on 4614/4615:

```
f250 sha256 a8aaf2a0a91b2ff218775a0d2b6a229c9c4488dce4f835689a24559f9f414490  (both)
cmp: PIXEL_IDENTICAL
```

Same sha as parallel-encode recover f250. Timeouts 0 both legs. Counts unchanged on loading shape.

## Status

- **CONFIRMED:** TITLE yield + offlock classify/args/follow-sigs shipped behind `VICTORY_OFFLOCK_PREP=1`;
  unit tests green; loading band wall/lock_held/hold_submit/parked DOWN with OFFLOCK=1; f250
  pixel-identical; timeouts 0; remirror apply stays under TITLE (STOP pairs).
- **ASSUMED:** operator 4071 world numbers remain the target once STEADY is reachable.
- **BLOCKED (world bar):** 900s exclusive never reached `draws∈[3000,6000]` (load stall after
  ~f1024); cannot claim world `lock_wait`/`lock_held`/`wall` yet. Remirror **apply** fan-out
  remains unsafe.
