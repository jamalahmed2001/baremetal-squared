# Shape B thread-context crash at `image+0x8eee0` (forensics) • 2026-12-29

Evidence only. No game run in this pass. No GPU edits. No speculative production change.
Companion to [`transition-crash.md`](transition-crash.md) (Shape A at `+0x1d7580`).

Source run: `upstream/runs/p1-peek/run.log` (first binds at frame **1601**, fault band,
`peak_footprint_mb=15094`), registers also in `/tmp/crash-evidence2.txt`.
Lift map: `BAREMETAL_LIFT_DIR=…/bmvi-lift-m3-720p-marks-20261227`
(`game_scarlett_master/tu_00000.c` body of `f_8eee0`, `table.c` entry).
`.pdata`: `0x8eee0..0x8fe2c` (PE exception directory; matches lift labels through `L_14008fe25`).

## Mapping: `f_8eee0`

x86 at entry (PE `.text`, confirmed against the lift):

```text
push r15..rbx
sub  rsp, 0x118
vmovaps [rsp+…], xmm8/7/6
mov  rax, qword ptr [rdx+0x20]   ; FIRST memory read
mov  rdi, rcx                    ; dest object
mov  rbx, rdx                    ; src / descriptor
mov  r14d, r8d                   ; dword mode / count (fault: 0x14)
```

| Item | Fact |
|---|---|
| ABI | `f_8eee0(rcx=dest, rdx=src, r8d=mode, r9 saved)`. Not a 1-arg `CreateThread` start. |
| First load | **`[rdx+0x20]`**, then dword `[rdx+0x90]`, word `[rdx+0x92]`, bytes around `rdx+0x94..`. Writes status bytes into **`rcx+0x121..`**. |
| `r8=0x14` | A **parameter value** (20), not the first-load offset. |
| Role | Multi-arg transfer / apply of descriptor state into a dest object. Direct callers include `f_2eac80`, `f_3adf90`, `f_500770`, `f_4eea9a0` (dispatch compares a slot’s function pointer against `f_8eee0` / `f_792d0` / `f_4eeaa70` — job/vtable style). |
| Not | TLS init, COM vtable slot at entry, or a raw thread proc: a thread entry only receives `rcx=param` (`call_thread_entry` → `rt_call_guest` with `n=1`). |

## Crash order (p1-peek, Shape B)

1. Frame **~1601** band (boat bench, peek envs).
2. **t=19:39:41.903** — ThreadId(**49**) and ThreadId(**53**) first-chance `0xc0000005` at
   `image+0x8eee0` with **identical** `rax/rcx/rdx/r8` (`0 / 0 / 0 / 0x14`). Only `rsp` / `r10` differ.
3. Peek call chains: `image+ [8eee0, fffffffec0000001]` and `[8eee0, 7ff01fec0000000]` —
   **non-canonical garbage returns**, not a clean nested caller and not `rt_call_guest`’s zero return slot.
4. ThreadId(**46**) then faults at `image+0x55e56d0` (Breakpad/WER reporter; `[rcx]` starts with a
   self-pointer qword then zeros) — same reporter family as Shape A.
5. `peak_footprint_mb=15094` (15–19 GB class; not the ~31 GB BLAS-leak OOM).

Logged GPRs are **function-granularity** (last spill; see recompiler fault notes). With rip at the
function entry and `rdx` logged as 0, the first guest load is `[rdx+0x20]`; the AV address
`info[1]=0x9280_0000_bfe8_0018` does **not** equal `0x20`, so either the spill under-reports `rdx`
or the fault is not that first load. Do not treat the spill alone as the faulting VA.

## Port guest-thread path (end to end)

| Step | Where | What happens to “context” |
|---|---|---|
| 1 | HLE `CreateThread` / UCRT `_beginthreadex` / `_beginthread` | `start` and `param` taken as values; stored on `ThreadObject` and **moved by value** into the spawn closure. |
| 2 | `native::spawn_title_thread_with` → platform `thread::spawn` | New host thread; optional QoS; `on_start` (suspend gate + tid/port register). |
| 3 | `notify_threads(DLL_THREAD_ATTACH)` | Per-image TLS callbacks / `DllMain` on **this** thread. |
| 4 | `call_thread_entry(start, param)` → `rt_call_guest(start, [param])` | `Cpu` is `memset` to 0; only `rcx=param` is set (`n=1`). `rdx`/`r8`/`r9` stay 0 unless the guest later sets them. Fake return slot is **0**. |
| 5 | TEB | `teb::current()` → `ThreadTeb::new`: `alloc_zeroed` TEB, fresh TLS blocks, fresh guest stack. `thread_local` — **not** a reusable pool shared across threads. |

Win32 threadpool (`CreateThreadpoolWork` / `SubmitThreadpoolWork`) is a separate path: host
`win32-pool` threads invoke `call_win64(callback, [INSTANCE, context, object])`. That ABI is
`(instance, context, work)` and does not match Shape B’s `(0, 0, 0x14)` at `f_8eee0`.

### Can two threads get the same / NULL context from the port?

| Hypothesis | Verdict | Why |
|---|---|---|
| Port zeroes / shares the `CreateThread` `param` slot across two spawns | **Not proven; path contradicts** | `param` is `usize` by value in the closure; each spawn has its own copy. |
| Two threads share one TEB / TLS block | **Ruled out on this path** | TEB is `thread_local` + `alloc_zeroed` per first use; TLS templates are copied, not aliased. |
| Shape B is a raw `CreateThread` entry at `f_8eee0` with `param=NULL` | **Ruled out** | That yields `rcx=0` and **`r8=0`** (memset). Observed **`r8=0x14`** requires a guest (or spill) that set the third integer arg. Call chain is also not the zero return slot. |
| Two pool workers dispatched the same broken guest call `f_8eee0(0,0,0x14)` | **Plausible, unproven** | Pair-identical regs + garbage returns match shared corrupted job/state, not two independent port races at spawn. Writer of the null dest/src (or of the garbage return) is not in this log. |

## Classification

**Working class: guest call into `f_8eee0` with null dest/src and `r8d=0x14`, provenance unproven — fail closed, no production fix in this pass.**

Shape A (`f_1d7580` + garbage table base) and Shape B (`f_8eee0` + null args) both show a
**deterministic pair** of workers with byte-identical argument registers at the scene-transition
band. That still points at shared bad guest state (or one writer, two consumers), not at a proven
HLE spawn race. A third boat-window run with `BAREMETAL_TRACE_IMPORTS=1` (timing perturbation)
completed 6556 frames with faults 0 — race-shaped, writer still unnamed.

### HLE audit (raceaudit, no game run)

| Path | Finding |
|---|---|
| `CreateThread` / `_beginthreadex` | `start`/`param` copied by value into `ThreadObject` and the spawn closure before `thread::spawn`; suspend gate then `call_thread_entry(start, [param])`. No half-published HLE structure between creator and worker. |
| Shape B callers `f_2eac80` / `f_3adf90` / `f_500770` | Guest descriptor transfer into `f_8eee0(dest,src,mode)`; not a `CreateThread` entry (`r8=0x14` would be 0 on a fresh thread Cpu). Writer of null dest/src is guest (or a dispatcher slot), not visible in HLE. |
| Win32 threadpool | `CreateThreadpoolWork` stores `callback`/`context` once; submit/invoke read the same fields. ABI is `(instance, context, work)` — not Shape B’s `(0,0,0x14)`. |

**Instrument (no behavioural change):** `BAREMETAL_TRACE_THREAD_RACE` (unset/`0` = zero cost). Lines:

- `raceaudit create-thread creator=… start=… param=… flags=… stack=…`
- `raceaudit start-thread tid=… start=… param=…` (after the suspend gate)
- `raceaudit pool-create|pool-submit|pool-invoke … callback=… context=… object=…`

Pair create↔start and pool-create↔pool-invoke on the same `param`/`context`/`object` to name a writer when the next untraced pair faults.

## Operator trace recipe (frames 1500..1700)

Re-run the same bench under the game lock. Do **not** attach a debugger. Keep GPU switches as in
`p1-peek` `run_meta.txt` unless isolating one variable.

```bash
export BAREMETAL_FAULT_STACK=1
# First load is [rdx+0x20]; also peek the Mode dword use and a nearby caller site once named:
export BAREMETAL_PEEK=8eee0,8ef0e,8ef12,8ef18
# Create/start and pool writer/reader pairs (prefer over TRACE_IMPORTS for this race):
export BAREMETAL_TRACE_THREAD_RACE=1
# Optional (noisy; also perturbs timing):
# export BAREMETAL_TRACE_IMPORTS=1
export BAREMETAL_TRACE_HANDLES=1
# /usr/bin/lockf -k /tmp/baremetal-game.lock nice tools/macos/run-native.sh \
#   --headless --seconds 150 <game folder>
```

At the first `fault` / `call chain` lines around frames **1500..1700**, keep outside the repo:

1. **Pair identity** — confirm ThreadId pair at `+0x8eee0` still shares `rax/rcx/rdx/r8` and only differs in `rsp`/`r10`.
2. **`fault stack` `chain=`** — return RVAs above `f_8eee0` (map with `Image::function_at` / lift `table.c`). Replace garbage-only chains with a named caller if `FAULT_STACK` recovers one.
3. **`raceaudit create-thread` / `start-thread`** in the window: flag null or duplicated `param` across two creates, or create↔start mismatch on `start`/`param`.
4. **`raceaudit pool-*`** — if a faulting tid ran a pool invoke, match `pool-create` (writer) to `pool-invoke` (reader) on `object`/`context`.
5. **First use after create** — for each new tid, the first guest fault or first peeked call into `f_8eee0`: dump `rcx`/`rdx`/`r8` and `[rdx]` / `[rdx+0x20]` if `rdx` is canonical.
6. **Job/dispatch side** — if a chain names `f_4eea9a0` (or sibling dispatchers), dump the slot that held the function pointer and the object that supplied `rcx`/`rdx` before the call.
7. **`address=` / `host=` / `hle=`** on the fault line for `info[1]`, and `peak_footprint_mb`.

Pass criteria for a behavioural fix: one named **writer** of the null/`0x14` call (guest store or HLE return), or a demonstrated port path that delivers the same `param`/context to two threads. Until then, do not ship a spawn-path change.

## Lookup commands (offline)

```bash
# pdata / name:
# cargo run -p baremetal-recomp -- tables <pe> 0x8eee0
# Lift body:
# rg -n 'void f_8eee0' "$BAREMETAL_LIFT_DIR/game_scarlett_master/tu_00000.c"
# Callers (direct):
# rg 'f_8eee0\(c\)' "$BAREMETAL_LIFT_DIR/game_scarlett_master"/tu_*.c
```
