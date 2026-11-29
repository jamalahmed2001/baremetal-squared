# Lock architecture: break the contention ceiling

Date: 2026-11-29  
Branch: `perf/lock-architecture` (from `vibe/console-budget-footprint-639` @ `0d91a216`)  
Worktree: `upstream/wt-lock3`  

## Commits

| | hash | class |
|---|---|---|
| 1 | `0a96270c` | timer: try_lock TITLE and back off idle refreshes |
| 2 | `6406055c` | park Create*View mirrors + list-local root tables *(superseded for mirrors by 4)* |
| 3 | `4c427e7d` | split keep_named from probe snapshot under HoldSync |
| 4 | `7aa05fe0` | queue Create*View mirrors; flush without cross-COM TITLE park |

Quoted baselines (not re-measured): **441** wall 360.8 host 221.6 gpu 151.7; merged **600** wall 282.5 host 224.3 lock_takes 31924 lock_wait 907 gpu 95.5.

## Take / wait / hold model

One mutex (`glue::TITLE`) serialises shared `Rc` / Metal host state.

| Term | Meaning |
|---|---|
| `lock_takes` | Acquires per present interval |
| `lock_wait` | Sum of time all threads spent blocked in `TITLE.lock` (can exceed `wall`) |
| `lock_held` / host | Sum of hold time on the holder |
| `lock_max_hold` | Longest single hold |

Pre-change world medians from `runs/consolidated-frame/lock.log` (draws≥1000, n=657):

| | median |
|---|---:|
| wall | 300.4 |
| lock_held | 222.2 |
| lock_wait | 1175.7 |
| lock_takes | 41392 |
| gpu | 150.3 |
| hold_timer | 22.9 |
| hold_mirror | 25.8 |
| hold_sync | 74.3 |
| hold_submit | 65.7 |
| device_mirrors (= mirror_batches) | 18883 |

~19k Create*View `mirror()` calls were each a TITLE take. List draw/dispatch/root make up most of the remaining ~22k. Timer ~70–110 ticks/frame with ~95 ms site hold in the task's table (TimerPump = deferred `host.execute`).

**30 fps** needs host ≈ 17 ms. Only cutting takes + wait + long holds can move host 224 → 17.

## Changes

### 1. Timer (`0a96270c`)

- `TITLE.try_lock` — never join the mutex wait queue (`timer_busy`).
- Idle refresh (no held advance / fence raise) backs sleep to 8 ms (`timer_idle`).
- `Title::pump` returns whether work advanced.

**Still under TITLE:** `TimerPump` / `host.execute` of held segments mutates `NativeHost`. Cannot leave the lock without a parallel-host split.

### 2–4. Take storm — mirrors without cross-COM park

- **Tried:** park Mirror across Create*View COM returns (`6406055c`). Hung boot (TITLE held over Sleep) — runs 850/851 died at first presents. Replaced.
- **Shipped (`7aa05fe0`):** queue Create*View mirrors in TLS; flush every 64 or on the next list/submit TITLE take. No TITLE hold between COM returns. Flush reuses a same-thread held run (no self-deadlock).
- `root_table` hits a bound heap without TITLE; `index_buffer` is list-local.
- List ops stay take-per-call (parking draws idled GPU: runs 389–393).

Expected take cut from mirrors alone: ~18883 → ~18883/64 ≈ 295 batches/frame (plus flushes on list takes), before list-local root savings.

### 3. Sync holds (`4c427e7d`)

- `keep_named` and `probe_jobs`/`begin_sync` no longer share one continuous HoldSync take (same shape as sync probes offlock).

**Still under TITLE:**

| Site | Dependency |
|---|---|
| `sync_apply` | Metal upload + `Tracked` / serial / GPU-ownership |
| `submit_synced` / pump | Held-queue `host.execute`, Rc segment snapshots |
| `keep_named` / `begin_sync` body | Shared texture maps + Rc graphs |

## Whole-frame before / after

| | 441 (quote) | 600 (quote) | 852 (this branch) |
|---|---:|---:|---:|
| wall | 360.8 | 282.5 | **BLOCKED** — no world frames |
| host / lock_held | 221.6 | 224.3 | — |
| gpu | 151.7 | 95.5 | — |
| lock_takes | — | 31924 | — |
| lock_wait | — | 907 | — |

Host vs ~17 ms: not measured (no world sample).

### Measure attempts

| run | tip | result |
|---|---|---|
| 850 | park mirrors | died mid-boot after prewarm (TITLE park hang) |
| 851 | park mirrors | same |
| 852 | `7aa05fe0` queue flush | reached ~146 boot frames (draws=1), then process gone with **no** `run end` / exit line (SIGKILL of process group; load ~18). Never reached draws≥1000. |

Game lock path: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock`. Arm64 binary: `target-lock3/release/victory`.

## Pixel proof

World dump not produced (no f250 from 852). Reference same-pose dumps already match:

| file | sha256 (first 32) | bytes |
|---|---|---:|
| `px-baseline-f250.ppm` | `a8aaf2a0a91b2ff218775a0d2b6a229c` | 6220817 |
| `px-lock-f250.ppm` | `a8aaf2a0a91b2ff218775a0d2b6a229c` | 6220817 |

## Unit tests

`native::glue::lock_batch_tests` (release, `--test-threads=1`): 6 ok — timer backoff; pending mirror flush one take/batch; list ops take-per-call; held list/mirror runs; finish_list.

## Verdict

| Item | Status |
|---|---|
| Timer try_lock + idle backoff + tests | CONFIRMED |
| Mirror queue/flush (no cross-COM park) + list-local root + tests | CONFIRMED |
| Sync keep_named / probe split | CONFIRMED |
| World lock_takes / lock_wait / wall delta vs 600 | BLOCKED — victory SIGKILL'd before world (run 852; no exit status; load 18) |
| Pixel-identical world frame | BLOCKED — no dump; offline baseline/lock f250 already identical |
| Host → ~17 ms | ASSUMED reachable only after world remeasure + further list take cuts |
