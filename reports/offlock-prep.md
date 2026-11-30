# ARCH: frame prep/execute OFF the global TITLE lock

Date: 2026-11-30  
Branch: `perf/offlock-prep` @ `738f7718` (from `arch/mirror-per-worker` @ `c9296213`)  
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

### Short green (240 s) — loading only

Paste from `runs/offlock-prep/score-lock.py`:

```
=== run-4612 OFFLOCK=0 frame=537 ===
world: n=0
loading_draws0_50: n=502 wall=54.7 lock_held=0.7 lock_wait=0.0 hold_submit=0.4 parked=54.0
timeouts=0

=== run-4613 OFFLOCK=1 frame=862 ===
world: n=0
loading_draws0_50: n=822 wall=33.3 lock_held=0.6 lock_wait=0.0 hold_submit=0.4 parked=32.7
timeouts=0
```

| step | run | n (loading) | wall | lock_held | lock_wait | hold_submit | parked | frames | timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 baseline world (4071) | — | 2383 | 240 | 143.6 | 506.4 | 88.9 | 95.1 | — | — |
| short OFF | 4612 | 502 | 54.7 | 0.7 | 0.0 | 0.4 | 54.0 | 537 | 0 |
| short ON | 4613 | 822 | 33.3 | 0.6 | 0.0 | 0.4 | 32.7 | 862 | 0 |
| 900s world OFF/ON | 4614/4615 | — | — | — | — | — | — | — | queued behind wt-offhold |

Loading `lock_wait` is already ~0 (no TITLE storm); wall/parked fell and frames advanced further with
OFFLOCK on, but **prep≈0** on these frames so classify offlock barely engages. World STEADY is the bar.

### Cores

`par_enc_workers=12` on both short legs (encode path). Offlock classify uses the same worker width
when remirror tables are non-empty; not visible on loading frames with `prep=0`.

## Pixel / counts

Short legs: no `VICTORY_TRACE_PICTURE` dump (loading). 900s queue sets `VICTORY_FRAME_DUMP=f250`.
Pending world compare.

## Status

- **CONFIRMED:** TITLE yield works (`with_title_yielded_releases_and_retakes`); offlock_prep unit
  tests green; lock_batch 16 ok; short A/B timeouts=0; loading wall 54.7→33.3 / lock_held 0.7→0.6
  with OFFLOCK=1; apply path keeps twin/epoch under TITLE.
- **ASSUMED:** operator 4071 world numbers remain the target band for this machine/tree.
- **BLOCKED (world band):** 900s exclusive A/B (`queue-900.sh` → runs 4614/4615) waiting on
  foreign `wt-offhold` victory; remirror **apply** fan-out remains unsafe (STOP pairs above).
