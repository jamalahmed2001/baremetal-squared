# Host thread holds (#642 + #643 step 1)

Date: 2026-11-28  
Branch: `perf/host-thread-holds` (from `vibe/console-budget-footprint-639`)  
Commits: `ccdab2ee` (pipeline-hold diagnostic), `25e612b5` (Sleep hold)

## What landed

1. **#643 diagnostic** — `VICTORY_TRACE_PIPELINE_HOLD=1` (off by default). Each
   `create_*_pipeline_within` on the title thread sets `held()` and, when tracing,
   accumulates sum / max / count by kind (compute, render, mesh). Logged about once
   a second as `pipeline hold: t=<s> compute sum_ms=.. max_ms=.. count=.. …`.
2. **#642 Sleep hold** — `Sleep(ms >= VICTORY_SLEEP_HOLD)` (default 100; `=0`
   disables) sleeps in 20 ms steps and does not consume the requested time while
   `held()`. Unit tests on the step accounting.

## Measure (Rosetta, series-s, 120 s)

Log: `runs/20261128-220204-dOhIRI/victory.log`  
Commit under test: `25e612b5`  
Env: `runs/victory-manual.env` + `VICTORY_TRACE_PIPELINE_HOLD=1`  
Game folder: full package (exe + title DLLs + archives), not the stub `bin/` tree.  
Ended by `--seconds 120` (exit 143). Last frame 3099; overall ~27 fps; 37 first binds;
prewarm 16384 shaders. No `int3` / unhandled exception in this run (setup already
done; Enter scripted; hang watchdog off as usual for native runs).

### Pipeline-hold totals at end of run (`t=116.6s`)

| Kind    | sum_ms | max_ms | count |
|---------|-------:|-------:|------:|
| compute |  411.6 |  163.2 |     8 |
| render  |  769.8 |  295.6 |    10 |
| mesh    |  379.9 |  244.5 |     2 |
| **all** | **1561.3** | **295.6** | **20** |

Title-thread hold from Metal `create_*_pipeline_within` is about **1.6 s** over two
minutes of wall, with a worst single wait of **~296 ms**. That is the wait for a
`pipeline-compile` worker plus finish work, not the 23k d3d12 `0x1c8` creates (those
hand out pipeline objects; Metal builds happen later at first use, already offloaded
with a frame budget).

### Did the title watchdog / stall move?

**Not shown to move** on this path:

- The classic **18 s `int3`** (engagement-screen capture overflow) is driven by
  `Sleep(33)` + a 100 ms semaphore wait per iteration. `Sleep(33)` is below the
  hold threshold, so #642 does not change that loop; this run never hit that
  assert (input already clears the engagement wait).
- The **30 s hang watchdog** is already switched off for native runs
  (`VICTORY_NO_HANG_WATCHDOG`).
- Metal pipeline holds (~1.6 s sum) are well under a 30 s budget on this load
  sample; they are not the stall that kills the title here. The world still
  stalls later on memory (known; out of scope).

Standin handles + a background compile queue (#643 step 2) are **not justified
from these numbers alone**: max ~300 ms is noticeable, but the sum is small and
the existing `within` / frame-budget path already keeps most builds off the title
thread. Revisit if a colder cache or a world-entry storm shows much larger sums.

## Tests

- `victory-metal` / `victory-hle` sleep-hold unit tests: green.
- `victory-hle` + `victory-gpu` suite: one pre-existing failure on parent and this
  branch alike (`revived_covered_placed_copy_is_re_covered_and_evicted`); not from
  these commits.

## Verdict

| Item | Status |
|------|--------|
| Pipeline-hold diagnostic numbers | CONFIRMED (table above) |
| Sleep hold + unit test | CONFIRMED (landed; default on at 100 ms) |
| Title watchdog / 18 s stall moved | ASSUMED no — Sleep(33) path unchanged; no int3 in this run to compare |
| Standins (#643 step 2) next | ASSUMED not yet — sum ~1.6 s / max ~0.3 s on this load sample |
