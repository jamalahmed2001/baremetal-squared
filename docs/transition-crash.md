# Transition crash at frames ~1600..2000 (forensics) • 2026-12-29

Evidence only. No game run in this pass. No GPU edits.
Source run: `upstream/runs/p1-daylight/run.log` (last frame **1622**, `peak_footprint_mb=18675`),
registers also in `/tmp/crash-evidence.txt`. Lift map:
`BAREMETAL_LIFT_DIR=…/bmvi-lift-m3-720p-marks-20261227` (`game_scarlett_master/table.c`).
`.pdata` / lift lookup: `Image::function_at` / `Image::lifted_name` in `baremetal-recomp`
(same binary search as the loader's `RtlLookupFunctionEntry`).

## Mapping table

`image+RVA` is relative to the title image base (`0x140000000` in the log's absolute PCs).
Every fault PC below is an exact lift / `.pdata` function **start**.

| Fault RVA | Lifted name | `.pdata` extent | Guest role (from disassembly + run log) | Callers / notes |
|---|---|---|---|---|
| `+0x1d7580` | `f_1d7580` | `0x1d7580..0x1d75de` | Walks a pointer table: `rcx` = base of qword slots, `dx` = count, `r8` forwarded. Loop: `rax = [rcx+8*i]; rax = [rax]; rcx = [rax+0xc98]+8; call f_4f42210`. | Many direct callers across units. **Primary fault** (ThreadId 95 and 97). |
| `+0x55e56d0` | `f_55e56d0` | `0x55e56d0..0x55e579a` | Breakpad / WER report helper. Prologue then CRT stdio via IAT (`_fseeki64`, `fgetpos`, `fsetpos` at `0x6794400` / `438` / `460`). Matches title lines `BacktraceBreakpad:…` and `WER - Saving t:\…crash.log`. Known secondary PC family with `+0x55e56f8` in older notes. | **Fatal / unhandled** on ThreadId(46). Not the first fault. |
| `+0x53e4d70` | `f_53e4d70` | `0x53e4d70..0x53e4e13` | Nested table walk over `rcx` (index in `edx`): load slot at `rcx+8*edx+0x50`, then walk child lists and call `f_53e4e20` / `f_4ec8110`. | ThreadId(96), **after** host began fatal GPU drain. |
| `+0x291cee0` | `f_291cee0` | `0x291cee0..0x291cf5a` | Iterates `dword [rcx+0x24]` entries through `[rcx+0x28]`, looks up objects (`f_53bba60` / `f_1fb5110`), writes indices into the buffer in `rdx`. | ThreadId(98), during shutdown cascade. |
| `+0x4e9b530` | `f_4e9b530` | `0x4e9b530..0x4e9b614` | Early check of a process-wide byte (rip-relative near XMem hooks), then uses `rcx`/`edx`. | ThreadId(99), during shutdown cascade. |

Related (not a fault in this run, but named by older watchdog notes): `+0x23cf683` sits inside `f_23cf620` (intentional `mov [0], imm32` kill path).

## Crash order (p1-daylight)

1. Frame **1622** band: remirror / first-bind / `hw_rt` TLAS feed already active; pending fences held for seconds.
2. **t=19:14:50.116** — ThreadId(**95**) and ThreadId(**97**) first-chance `0xc0000005` at `image+0x1d7580` with **identical** `rax/rcx/rdx/r8` (`rcx = info[1] = 0x6d4000115fe95676`). Only `rsp` / `r10` differ (two stacks, same bad table base).
3. Title Breakpad wakes (`BacktraceBreakpad:…`, upload parameters, `memory.load_percent=25`).
4. ThreadId(**46**) faults at `image+0x55e56d0` (`info=[0,0]`); WER writes `t:\…crash.log`; host `stopping on a fatal fault` and drains GPU.
5. ThreadId 96 / 98 / 99 fault at `+0x53e4d70` / `+0x291cee0` / `+0x4e9b530` while residency has already stopped — **cascade**, not independent roots.
6. Unhandled exception printed for `+0x55e56d0` on ThreadId(46); `peak_footprint_mb=18675`.

## Classification

**Working class: (a)-leaning guest bad pointer, provenance unproven — fail closed, no fix in this pass.**

| Option | Verdict | Evidence |
|---|---|---|
| **(a) port bug feeding bad data** | Plausible, not proven | `f_1d7580` never validates `rcx`; both workers enter with the same non-canonical qword (`0x6d40_0011_5fe9_5676`) as the table base — the same *kind* of tagged/garbage word seen in pool-link UAF forensics (`image+0x4dac5bf`, #339). No HLE return value is on the stack in this log. |
| **(b) port-side race** | Weak as the sole cause | Two guest ThreadIds fault in the same microsecond with **byte-identical** argument registers. That is shared corrupted state, not two independent races. A race could still have *produced* the shared word earlier; this dump does not show the writer. |
| **(c) guest under under-provided resource** | Ruled out as OOM | Breakpad reports `memory.load_percent=25`; footprint ~18.7 GB is below the prior BLAS-leak OOM signature (~31 GB, Game Physical ~98%). The compile/remirror stall is the *timing window*, not a proven allocator null deref. |

So: the **root guest PC** is `f_1d7580` consuming a garbage pointer table; `f_55e56d0` is the reporter; later RVAs are teardown. Whether the garbage word was written by a port path or by guest UAF under the stall needs the recipe below. No speculative production change.

## Operator trace recipe (frames 1500..1700)

Re-run the same bench scene under the game lock. Do **not** attach a debugger. Keep GPU switches as in `p1-daylight` `run_meta.txt` unless isolating one variable.

```bash
export BAREMETAL_FAULT_STACK=1
# rcx at the primary fault is the bad table base; also peek the caller's likely locals once the
# fault-stack chain names return RVAs (replace the example RVAs after the first hit):
export BAREMETAL_PEEK=1d7580,1d759d
# Optional: first-chance call chain + [rcx] dump is included when PEEK is set.
# Headless example (path and seconds as the bench already uses):
# /usr/bin/lockf -k /tmp/baremetal-game.lock nice tools/macos/run-native.sh \
#   --headless --seconds 150 <game folder>
```

At the first `fault` / `fault stack` lines around frames **1500..1700**, dump from the log (and keep outside the repo):

1. **Guest registers** on ThreadId pair that hit `+0x1d7580` (confirm `rcx == info[1]` again).
2. **`fault stack` `chain=`** and `stack=` — the return RVAs above `f_1d7580` (map each with `Image::function_at` / lift `table.c`).
3. **`address=` / `host=` / `hle=`** on that line — whether the bad qword is unmapped, a released `VirtualAlloc`/`XMem` region, or still titled memory.
4. **Port per-thread state** already in the frame-time line: `lock_held`, `remirror_ms`, `prep_remirror`, pending fence WARN lines, `hw_rt` totals, `peak_footprint_mb`.
5. If Breakpad writes `t:\…crash.log` again, copy it out of the run data dir with the host log (title memory stats settle OOM vs pointer corruption).

Pass criteria for the next investigation: one named **writer** of the qword that becomes `rcx` (guest store site or HLE/API that returned it), or a clear HLE region release covering that address. Until then, do not ship a behavioural fix.

Companion Shape B / CreateThread audit: [`thread-crash.md`](thread-crash.md). Prefer `BAREMETAL_TRACE_THREAD_RACE=1` (`raceaudit create-thread` / `start-thread` / `pool-*` lines) over a full `TRACE_IMPORTS` dump when pairing worker args at this band.

## Lookup commands (offline)

```bash
# From a built baremetal-recomp, or via Image::function_at in tests:
# cargo run -p baremetal-recomp -- tables <pe> 0x1d7580
# Lift table (this run's lift dir):
# rg '0x1d7580' "$BAREMETAL_LIFT_DIR/game_scarlett_master/table.c"
```
