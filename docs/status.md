# Status (numbers only)

The macOS host is arm64 only: Rosetta support was removed, and the lifted arm64 build is the only way to run on a Mac. `tools/macos/lift-all.sh` lifts the title's x86-64 code to arm64 ahead of time. `run-native.sh` runs it on the first run, and the launcher's Build runs it too. A lift takes about 40 minutes, once per game build. It holds code made from the game, so it stays outside the repository and is never shared. The Rosetta-host rows that used to be here (2.5 and 4.7 fps, commit 76c23fa63) are removed: they measure a host that no longer exists.

Rows come from `tools/macos/bench.sh --rows`, which reads `tools/macos/run-summary.sh` output for each run log. The fps columns count only from the start of the world: the first draw-count report (one per 64 frames) whose draw count grew by at least 1000 since the previous report. Median and p10 fps are taken from the run summary's frame-rate rows from that report on, and seconds to world is the time of that report since the first log line. A run that never gets there shows `no world`. Scene, run length, machine and date are written with each table when it is published.

## Current state

No measured table is published yet, so there are no fps figures here. The reference baseline on the README command (arm64 lifted build, headless, speed and water defaults on) comes from #2: https://github.com/BareMetalVI/BareMetalVI-stable/issues/2. The `bench.sh` midnight fix landed in #134. The hand-measured house figure for `main` (82.5 ms per frame on an M5 Max) is in the README Speed section; it is not a `bench.sh` row. Until the baseline lands there is no `spread:` line either; it will be printed under the table by `bench.sh`, and a speed claim in a pull request compares against it (CONTRIBUTING, Evidence).
