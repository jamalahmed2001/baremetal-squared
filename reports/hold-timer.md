# hold_timer cut

Date: 2026-11-29  
Branch: `perf/hold-timer` (from `vibe/console-budget-footprint-639` @ `0d91a216`)  
Commit: `e57d5702` timer try_lock + idle backoff

## Hold split (existing logs; not a new baseline)

Quoted before (task): run **441** host 221.6 gpu 151.7; merged run **600** wall 282.5 host 224.3
`hold_timer` 94.9 gpu 95.5. Per-callsite `timer refresh` n=69 wait=81.9 hold=95.1.

From nearby world frames in `runs/consolidated-frame/*.log` (wall 200–400, `hold_timer` 70–120):

| Sub-term | Median | Note |
|---|---:|---|
| `hold_timer` | ~77–95 ms | matches quote |
| `timer_pump` | ≈ `hold_timer` | **the cost** |
| `timer_fences` | ~0.1 ms | noise |
| `timer_ticks` | ~70–110 | 1 ms wake while pending |
| `timer_skipped` | variable | idle check already on |

So the 95 ms is **TimerPump**: deferred `Title::pump` → `host.execute` of held queue pieces once GPU/memory waits clear. Fence copy-back is not the term. Empty 1 ms polls and TITLE wait-queue contention (`wait≈82` on the timer site) sit on top of that real execute.

## Change (one class)

Smarter ticks only:

1. Timer uses `TITLE.try_lock` — if the title holds TITLE, count `timer_busy` and retry after 1 ms (never block in the mutex wait queue).
2. When a refresh takes TITLE but advances no held work and no fence value, count `timer_idle` and double the sleep up to **8 ms**.
3. `Title::pump` returns whether the held FIFOs advanced (for that backoff).

Unit tests: `timer_backoff_doubles_until_eight_ms`, `timer_obligations_survive_holds_and_unsignalled_fences`, `hold::tests` (incl. `advanced`).

## After (run 710)

_Pending game measure under `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock`._

## Dependency if the bar does not move

Most of `timer_pump` is **host.execute under TITLE** for held segments/signals. That mutates `NativeHost` (prep, mirrors, encode) and must hold TITLE; it cannot move outside the lock without a larger parallel-host split. Further cuts are cheaper execute / less deferral onto the timer, not fence polling.
