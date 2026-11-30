# Title wait stalls (import `WaitForSingleObject`)

Date: 2026-11-30  
Branch: `fix/title-wait-stalls`  
Worktree: `upstream/wt-stalls`

## Symptom (CONFIRMED, 4016)

| metric | first 2000 frames |
|---|---|
| frames >60 ms | **50 (2.5%)** |
| worst wall | **2808 ms** |
| hitch `import_max` med/max | **223 / 2808 ms** |
| hitch guest / gpu / lock_held med | **89 / 1.1 / 21 ms** |
| hitch `present` / `drawable` / `fence_polls` | **0** |

Title blocks in HLE `WaitForSingleObject`; GPU starves → same shape as `kIOGPUCommandBufferCallbackErrorTimeout`.

## Counters (CONFIRMED)

| switch | what |
|---|---|
| `VICTORY_TRACE_FRAME_TIME=1` | `frame waits:` `kind/timeout/got\|to`; `frame long waits:` `kind#seqN/got\|to` (≥50 ms); `sleep#seq<ms>` for `Sleep` ≥50 |
| `VICTORY_TRACE_HANDLES=1` | create seq/kind (+ event manual/initial). **Floods** — attribution only, not rate |
| `VICTORY_TRACE_SIGNALS=1` | each `SetEvent`/`ReleaseSemaphore` + host thread name. **Very chatty** |

Commits: `d87b797a` kind, `607a68f8` create-seq, `08b342bb` got\|to + signals, `d17b5dee` bounded Tp pool, `15811436` one HANDLES lookup per wait.

## Hitch cause (CONFIRMED)

1. **Not** fence `SetEventOnCompletion`, present/drawable, or multi-second TITLE hold.
2. **Dominant:** `event/tinf/got` on boot thread-pool completion events.
3. **Create burst** (4028 handles): threads + **events seq 287–294 and 303–307** in the same millisecond; worst hitch waits are **`event#seq303–307/got`** (~1.3–2.7 s).
4. **Secondary:** `sem#seq675/to` and `sem#seq970/to` (~1 s / ~60 ms title timeout polls); **`sleep#seq1000/got`** (`Sleep(1000)`).
5. **Signaler (4031):** `SetEvent` on 303–307 is **`title-thread` / `title-main`** (guest), not host fence/IO/`tp-work-*`. Seq 303 alone: ~47k SetEvents in 90 s — long waits are **gaps** while those title threads are elsewhere (Sleep / sem poll / guest work).
6. **sem#seq675:** only **2** `ReleaseSemaphore` in 90 s — near-idle work sem polled at 1 s.

## Fixes tried

| change | hitch bar | verdict |
|---|---|---|
| Bounded `SubmitThreadpoolWork` pool (`d17b5dee`) | 4030 first2000: 20/2000 (1.0%), `import_max` med 119 — Threadpool **absent** from hitch imports; overall 5.8% hitches; same event/sem shape | **ASSUMED not the hitch cause** (still correct Windows-shaped pool) |
| One HANDLES lookup per wait (`15811436`) | 4032 first2000: **56/2000 (2.8%)**, `import_max` med 177 — no win vs 4016 | **CONFIRMED not sufficient** |

## Measure table

| | 4016 | 4030 (pool, clean) | 4032 (waitlock, clean) |
|---|---|---|---|
| >60 ms / 2000 | **50 (2.5%)** | 20 (1.0%)* | **56 (2.8%)** |
| hitch `import_max` med/max | **223 / 2808** | 119 / 2840 | 177 / 9501 |
| top hitch wait | (none) | `event/tinf/got` | `event/tinf/got` |
| IOGPU lines (intro) | — | 96 | **0** |

\*4030/4032 ran with load1≈11; not a quiet baseline. Do not treat 4030 as a win.

## Verdict

| item | status |
|---|---|
| Hitch = host-import wait | **CONFIRMED** |
| Kind = event/sem INFINITE + 1 s polls, not fence_event | **CONFIRMED** |
| Named create-seq = boot pool events 303–307 | **CONFIRMED** |
| Signaler = title-thread/title-main | **CONFIRMED** |
| Why those threads pause for seconds | **BLOCKED** (need guest-side / producer RCA; not HLE Event Condvar lost-wake) |
| Hitch rate / import_max down on quiet intro | **BLOCKED** (no quiet prove that beats 4016) |
| World IOGPU timeout gone | **BLOCKED** (intro only; 4032 IOGPU=0) |

## Runs

- 4016 baseline: `.../next-004016.log`
- 4028 TRACE_HANDLES attribution: `.../next-004028.log`
- 4030 pool clean: `.../next-004030.log`
- 4031 TRACE_SIGNALS: `.../next-004031.log` (39 MB)
- 4032 waitlock clean: `.../next-004032.log`
