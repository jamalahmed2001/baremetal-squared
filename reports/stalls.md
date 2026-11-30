# Title wait stalls (import `WaitForSingleObject`)

Date: 2026-11-30  
Branch: `fix/title-wait-stalls`  
Worktree: `upstream/wt-stalls`  
Commits: `d87b797a` (kind counter), `607a68f8` (create-seq), plus got|to / signals (pending)  
Binary (4028): `target-stalls-arm/.../victory-stalls` sha16=`9268da4977da3f62`

## Symptom (CONFIRMED, 4016)

First 2000 `frame time` lines:

| metric | value |
|---|---|
| frames >60 ms | **50 (2.5%)** |
| worst wall | **2808 ms** |
| hitch `import` median / max | **7017 / 128309 ms** |
| hitch `import_max` median / max | **223 / 2808 ms** |
| hitch guest / gpu / lock_held med | **89 / 1.1 / 21 ms** |
| hitch `present` / `drawable` | **0** |
| hitch `fence_polls` | **0** on 49/50 |

Hottest import: `KERNEL32.dll!WaitForSingleObject`. GPU idle while blocked → same shape as later `kIOGPUCommandBufferCallbackErrorTimeout`.

## Counter (CONFIRMED)

`VICTORY_TRACE_FRAME_TIME=1` emits:

- `frame waits:` — `kind/timeout/{got|to}` for every finished `WaitForSingleObject` (`fence_event` = `SetEventOnCompletion` waiter).
- `frame long waits:` — waits ≥50 ms named by create-seq (`kind#seqN[/got|/to]`).

`VICTORY_TRACE_HANDLES=1` logs `handle … seq=N (kind) made at …` (arm64 guest chain empty).  
`VICTORY_TRACE_SIGNALS=1` logs `SetEvent` / `ReleaseSemaphore` with seq + host thread name (lighter than full handle flood).

## Hitch kind (CONFIRMED, 4025 / 4028)

On hitch frames (`wall>60`):

| bucket | role |
|---|---|
| **`event/tinf/got`** | **dominant** — INFINITE waits that eventually signal |
| **`sem/t101_1k/to`**, **`sem/t1k_plus/to`** | title 1 s-class timeout polls (often empty) |
| `sem/t1/to` | 1 ms semaphore polls (background CPU) |
| **`fence_event/*`** | **absent** on hitch lines |

Ruled out: present/drawable, TITLE multi-second `lock_held`, polled `Event::wait` (Condvar park), fence completed-value cell path.

## Named handles (CONFIRMED, 4028 + TRACE_HANDLES)

Create burst at boot (~T+1.5 s), same millisecond:

| seq | kind | role on hitch |
|---|---|---|
| **287–294** | event | pool-adjacent; long INFINITE `got` |
| **295–302** | thread | workers created with those events |
| **303–307** | event | **worst first hitch** (~2.7–3.1 s `got`) |
| **308+** | thread | more workers |
| **675** | sem `initial=0 max=32767` | appears on many hitches with **max≈1005 ms** |
| **970–977** | sem + thread pairs | later pool; short timeout polls |

**sem#seq675:** ledger stayed at `released 1, taken 1` for ~3 minutes then `2/2` — successful takes are rare. The hundreds of `long waits` lines are almost all **timeouts** (title `WaitForSingleObject(sem, ~1000)` retry), not late INFINITE signals. Still burns import time on hitch frames.

**event#seq303–307:** INFINITE `got` after seconds — true late `SetEvent` from the worker side (create sits next to `CreateThread` handles).

4028 hitch wait ms (all hitch frames, aggregated): `event/tinf/got` ≫ sem timeout buckets.

## Quiet intro rate (4028, CAUTION)

240 s headless, `VICTORY_PASSES_PER_BUFFER=8`, DONE rc=143 (TERM).

| | 4016 first 2000 | 4028 first 2000 | 4028 all 3615 |
|---|---|---|---|
| >60 ms | **50 (2.5%)** | 10 (0.50%) | 139 (3.85%) |
| hitch `import_max` med/max | **223 / 2808** | 315 / 4516 | 393 / 10165 |

**Do not treat 4028 as a rate win:** `VICTORY_TRACE_HANDLES=1` flooded create/ledger lines (I/O), and later walls hit 10 s. Use 4028 for **attribution only**. Clean rate prove = TRACE_FRAME_TIME only (no TRACE_HANDLES).

## Working hypothesis (ASSUMED)

Title thread-pool completion **events** (seq 303–307 / 287–294) are `SetEvent`’d late because the workers that should signal them are themselves stuck in short semaphore polls / CondVar sleeps / other guest work — not because our Event Condvar fails to wake. Secondary cost: near-idle work semaphores polled at ~1 s (`sem#seq675`).

Next prove: `VICTORY_TRACE_SIGNALS=1` on a short run to name the host thread that `SetEvent`s 303–307; clean 240 s rate without handle flood; then one fix that does not drop work.

**Pool fix (commit `d17b5dee`, ASSUMED for hitch bar):** `SubmitThreadpoolWork` no longer spawn-per-job; immediate work uses a bounded host pool (4–16 workers). Hitch imports never named Threadpool APIs (title uses its own `CreateThread` + events), so this may not move `import_max` — clean rate prove 4030 pending. Still correct Windows-shaped behaviour.

## Measure table

| | before (4016) | 4028 (handles, attribution) | after fix |
|---|---|---|---|
| intro >60 ms / frames | **50 / 2000 (2.5%)** | 10 / 2000 (noisy) | pending |
| hitch `import_max` med/max | **223 / 2808** | 315 / 4516 | pending |
| hitch `frame waits:` top | (none) | **`event/tinf/got`** | |
| named create-seq | — | **303–307 event + threads** | |
| IOGPU CB timeout | same bug shape | intro only; 102 IOGPU log hits (not scored as world) | pending |

## Verdict

| item | status |
|---|---|
| Hitch = host-import wait, not GPU/present | **CONFIRMED** |
| Wait kind = event/sem, not fence_event | **CONFIRMED** |
| Create-seq of worst events = boot thread-pool burst | **CONFIRMED** (4028) |
| sem#seq675 = ~1 s timeout poll, rarely signalled | **CONFIRMED** (ledger + max≈1005) |
| Signaler thread / why workers late | **BLOCKED** → TRACE_SIGNALS |
| Fix + hitch rate / import_max down | pending |
| IOGPU timeout gone on world | pending |

## 4030 clean rate (pool fix, no handle flood)

GO load1=11.31 (busy machine). sha16=`5856068f4cb837cb`. DONE 240 s.

| | 4016 first 2000 | **4030 first 2000** | 4030 all 2535 |
|---|---|---|---|
| >60 ms | 50 (2.5%) | **20 (1.0%)** | 146 (5.8%) |
| hitch `import_max` med/max | 223 / 2808 | **119 / 2840** | 190 / 18503 |

Same hitch shape: `event#seq303–307/got`, `sem#seq675/to`, `sem#seq970/to`, plus **`sleep#seq1000/got`** (title `Sleep(1000)`). Pool fix did **not** remove late event signals; first-2000 rate lower under load noise — **ASSUMED** not the hitch cause (Threadpool absent from hitch imports). Overall rate worse (machine load / phase).

got|to counter: **CONFIRMED** working.

## Signaler (CONFIRMED, 4031 TRACE_SIGNALS)

90 s run. `SetEvent` on hitch events is **guest** code:

| seq | SetEvent count | host_thread |
|---|---|---|
| 303 | 42694 | `title-thread` (most), `title-main` |
| 304–307 | thousands each | `title-thread` |
| 675 ReleaseSemaphore | **2** in 90 s | `title-thread` |

Not host fence / DStorage / `tp-work-*`. Late `event#seq303–307/got` means title workers pause for seconds between pulses (they still pulse ~500/s average — long waits are gaps). `sem#seq675` almost never released.

## Runs

- 4016 baseline: `Native-Victory-arm64-recomp/runs/next-004016.log`
- 4025/4026: killed mid-run (foreign `pkill` / shell SIGHUP)
- 4027: partial ~131 frames (SIGHUP); first create-seq hitch sample
- 4028: full 240 s with TRACE_HANDLES — attribution; not rate
