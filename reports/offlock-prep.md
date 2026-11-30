# ARCH: frame prep/execute OFF the global TITLE lock

Date: 2026-11-30  
Branch: `perf/offlock-prep` (from `arch/mirror-per-worker` @ `c9296213`)  
Prior: `reports/arch-decouple.md` (per-worker mirror STOP)  
Device: Apple Silicon; Spotlight indexing disabled

## Why

World band (run 4071, encode ON, n=2383) — operator quote:

```
wall 240  =  lock_held 143.6  +  parked 95.1      (gpu 27.5 → GPU idle ~88%)
lock_held =  hold_submit 88.9  (prep 44.6 inside)  +  hold_mirror 16.4  +  hold_list 16.7  +  hold_sync 6.2
lock_wait 506.4
```

One `TITLE` mutex serialises prep while 15 cores and the GPU wait. Mirror-per-worker is unsafe
(twin→epoch + shared Metal heap). This branch takes decouple option 3 + option 1: snapshot under
TITLE, **release** for classify/decode/args (and follow signatures) on `parallel_encode` workers,
re-take and apply Metal/twin/epoch/stamps serially.

## What left the lock

| work | under TITLE | offlock (TITLE released) | apply under TITLE |
|---|---|---|---|
| remirror | copy records + stamps/clean | `classify_tables` on `parallel_encode` workers | `mirror_quick` / `mirror_record` / clean marks (epoch abort → exact) |
| translated_args | snapshot root Constants/Table/View | `pack_user_dwords` | pair/view-heap slots (`root_view`), resolve views |
| follow | candidate list + heap Rcs | `PoolTable::signature` fan-out | `mirror` when signature changed |
| twin / write_pairs / materialize / group / encode | — | **not offlocked** | stays locked (write→read across cmds) |

TITLE yield: `TitleGuard::unlock` / `relock` + `with_title_yielded` (outermost hold only).
Sets `BLOCK_TITLE_PUMP` for the yield window. Reuses `victory_metal::parallel_encode::workers()`
(no second worker scheme). Flag: `VICTORY_OFFLOCK_PREP=1` (default off).

## STOP pairs (apply must stay locked)

1. twin create → `resources_epoch` → later remirror stamp check  
2. Metal descriptor writes into one shared title heap  
3. `clean_tables.mark` → next cmd skip  
4. `Pairs::pair` / `write_pairs` / `forget_released`

## Band (per step)

World gate: `draws∈[3000,6000]`, `wall<2000`, encode ON, `VICTORY_EXCLUSIVE=1`.

| step | n | wall | lock_held | lock_wait | hold_submit | parked (wall−lock) | cores | note |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 0 baseline (4071) | 2383 | 240 | 143.6 | 506.4 | 88.9 | 95.1 | encode only | ASSUMED operator quote |
| 1 offlock prep | — | — | — | — | — | — | — | pending exclusive measure |
| 2 offlock follow sigs | — | — | — | — | — | — | — | pending exclusive measure |

Pixel / timeouts: pending (`VICTORY_TRACE_PICTURE` + `victory replay-host` / timeout grep).

## Status

- **CONFIRMED:** TITLE yield unlock/relock works (`with_title_yielded_releases_and_retakes`); classify/pack unit tests green; remirror apply + twin/epoch stay under TITLE; workers = `parallel_encode::workers`.
- **ASSUMED:** baseline 4071 numbers still the world band for this machine/tree.
- **BLOCKED (measure):** exclusive world band — foreign `victory` (wt-parenc) held the game at implement time; fill table when `game.lock` free. Remirror **apply** fan-out remains BLOCKED (same STOP pairs as arch-decouple).
