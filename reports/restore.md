# Restore by replay — remirror regressions

Date: 2026-11-30  
Branch: `fix/restore-by-replay`  
Base (good): `4a9559a4`  
Capture: `captures/world-522`  
Band: draws 3000–6000, `wall < 5000`  
Game env: `VICTORY_PASSES_PER_BUFFER=8` (via `arm-capture.sh`)

## Measured facts (given; not re-derived)

| tree | remirror | mirror_batches | table_entries_skipped |
|---|---:|---:|---:|
| good `4a9559a4` run 1030 | 27 | 10,086 | 521,228 |
| `perf/wall` tip | 284 | 8,099 | 564,050 |
| `integ/consolidated` | 2785 | 890 | 173,111 |

## Method

1. Offline `victory-metal --replay` for present-hash integrity (BGRA reload). Remirror counters are **not** exercised by GPU/memory replay of world-522 (no host remirror path / no `host.jsonl`).
2. Game proves for remirror / batches / skipped (shared `game.lock`, 900 s).
3. Re-apply wall merges one at a time from `4a9559a4`; name the flip for regression (a). Then integ merges for (b).

## Offline present-hash

| step | commit | present | status |
|---|---|---|---|
| base | `4a9559a4` | 320/320 | **CONFIRMED** |
| gpu-33 union | `15ac4f93` | 320/320 | **CONFIRMED** |

## Per-step game table (band medians)

| step | commit | run | remirror | batches | skipped | wall | status |
|---|---|---|---:|---:|---:|---:|---|
| base | `4a9559a4` | 3101 | 36.55 | 10100.5 | 575684.5 | 343.2 | **CONFIRMED** good regime (load vs 1030's 27/267) |
| gpu-33 | `15ac4f93` | 3102 | — | — | — | — | pending |
| wave64-ops | `fc5cb565` | — | — | — | — | — | pending |
| prep-ahead-2 | `6ac32141` | — | — | — | — | — | pending |
| host-translation | `9a0f2eb0` | — | — | — | — | — | pending |
| wall tip | `5af3a6ca` | — | — | — | — | — | pending |

Notes: run 3100 with `VICTORY_CHANGE_PROPORTIONAL=1` hung on `hold_sync` (~4 s) before world — aborted. Baseline uses PASSES_PER_BUFFER only.

## Regression (a) 27→284

**pending game bisect**

## Regression (b) 284→2785

**pending** — prime code suspect (not yet replay-named): `perf/descriptor-store-sites` / `76a781f2` full remirror when store-site marks empty (batcher/skip collapse).

## Restored tree

**pending**


## Session status (2026-11-30 ~09:24Z)

- **CONFIRMED** baseline `4a9559a4` run 3101: remirror **36.55**, batches **10100**, skipped **575685**, wall **343** (good regime; 1030 was 27/267 under quieter load).
- **CONFIRMED** offline present 320/320 at base and `15ac4f93`.
- **CONFIRMED** wall tip log next-002300: remirror **283.6** (regression a present at tip).
- **CONFIRMED** integ log next-002200 (`STORE_SITES=0`): remirror **~2107**, batches **~768**, skipped **~139k** — regression (b) batcher collapse is **not** the STORE_SITES flag alone.
- Run 3102 (`15ac4f93` gpu-33) launched then **preempted** after ~8 s by another agent's arch prove 2210. Bisect queue sniper armed.
- Game/GPU lock highly contended (2201 store-sites, 2210 arch, metal replays). Regression naming for (a)/(b) **BLOCKED** on exclusive game time.
