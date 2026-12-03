# Crash read — early world exits (`next-00500*`)

**CONFIRMED.** Read-only. Sources: `Native-Victory-arm64-recomp/runs/next-005001.log`, `next-005002.log`, `next-005003.log`, `next-005005.log` (no `next-005004.log` on disk). Frame numbers from `frame=` on pipeline binds / fence `now Some(N)`. No Rust `panic` / `SIGABRT` on any of the four.

## Verdict

**Several causes (three first-bad signatures), not one.** Terminal exit is always the title’s BacktraceBreakpad — never a host Rust abort. Two of the three first-bad signatures are **ours** (Metal GPU PageFault / GPU Timeout). The remaining one is a title guest AV that Breakpad then reports. GPU Timeout and title Breakpad both happen on the **plain baseline** (no `VICTORY_HEAP_MIRROR`, no `VICTORY_METAL_PHYSICAL_HEAPS`). `HEAP_MIRROR` appears only on `005002`, which is the PageFault death — not the Timeout family. All four runs used `VICTORY_KEYS=…Enter…` and `frame_depth=1`.

“3 of 4 died early”: `005001` / `005002` / `005005` die in the world band at frames **2312 / 2660 / 2586**. `005003` is the longer one: first GPU Timeout at **2928**, then limps with world frames to Breakpad at **3648**.

Exact process `rc=3`/`rc=5` is **ASSUMED** (no `next-score-00500*.txt` beside these logs); the death marker in-log is Breakpad after the first-bad line below.

## Table

| run | frame (first bad) | last good line | first bad line | cause | ours / theirs |
|---|---:|---|---|---|---|
| `next-005001` | **2312** | `frame time: wall=522.0 … draws=4917 … passes_compute=115 passes_render=128 passes_blit=89 submits=19 frame_depth=1` | `seh::dispatch: first-chance exception code=0xc0000005 at=0x149c3c998` → immediate `title: BacktraceBreakpad` | Title ACCESS_VIOLATION → Breakpad. No Metal Timeout/PageFault. Baseline. | **theirs** (title SEH + Breakpad). Host did not panic. |
| `next-005002` | **2660** | last `frame time` before fault (`wall=891.7 …`); pipeline binds at `frame=2660` | `metal: command buffer failed … kIOGPUCommandBufferCallbackErrorPageFault` | Metal GPU **PageFault**, then ~99s later title `0x80000003` → Breakpad (`GPU Loc Sig=7333478d`). **`VICTORY_HEAP_MIRROR` ON**. | **ours** (PageFault) → **theirs** (Breakpad/BP) |
| `next-005003` | **2928** | `frame time: wall=840.7 … draws=5347 … passes_compute=112 passes_render=122 passes_blit=96 submits=21 cbs=68 frame_depth=1` | `metal: command buffer failed … kIOGPUCommandBufferCallbackErrorTimeout` | Metal **GPU Timeout** → SubmissionsIgnored cascade → title `0x80000003` → Breakpad at frame **3648**. Baseline. | **ours** (Timeout) → **theirs** (Breakpad/BP) |
| `next-005005` | **2586** | last world `frame time` before stall: `wall=756.9 … draws=4734 … passes_compute=107 passes_render=131 passes_blit=88 submits=27 cbs=83 frame_depth=1` (poisoned `draws=0` rows appear after) | `metal: command buffer failed … kIOGPUCommandBufferCallbackErrorTimeout` | Metal **GPU Timeout** → multi-queue fence stall → title `0x80000003` → Breakpad. Baseline. | **ours** (Timeout) → **theirs** (Breakpad/BP) |

## Named early exits (frame + first bad + cause)

1. **`005001` @ 2312** — `first-chance exception code=0xc0000005` — title AV → Breakpad. Baseline.
2. **`005002` @ 2660** — `kIOGPUCommandBufferCallbackErrorPageFault` — host GPU address fault (HEAP_MIRROR on) → later Breakpad BP.
3. **`005005` @ 2586** — `kIOGPUCommandBufferCallbackErrorTimeout` — host GPU timeout → Breakpad BP.
4. **`005003` @ 2928** (not “early” relative to the other three; still a crash) — same Timeout family → Breakpad BP at 3648.

## GPU-timeout family — fence / queue / passes

### `next-005005` (early; frame ≈ 2586–2593)

- Pending just before first Timeout: **five producer fences still held (not submitted)** on queues `0x8ca579a40` (action #8637), `0x8ca579ad0` (#8653, **~381–390 held**), `0x8ca579aa0` (#8631), `0x8ca579a10` (#8636), `0x8ca5799e0` (#8630); fence values stuck one step behind GPU (`signal N`, `GPU at N-1` / larger gap on the fat queue).
- Wait objects pinned at `now Some(2593)`.
- Last healthy world frame counters: `submits=27`, `passes_compute=107`, `passes_render=131`, `passes_blit=88`, `draws=4734`, `cbs=83`, `frame_depth=1`, `fence_waits=0`.

### `next-005003` (Timeout @ 2928)

- Pending immediately before first Timeout: `queue 0x83eadb6f0: 4 held … now Some(2930)`.
- After Timeout, cascade shows producer queues with actions **still held (not submitted)** and one queue with **177 held**; then `kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`.
- Last healthy world frame counters: `submits=21`, `passes_compute=112`, `passes_render=122`, `passes_blit=96`, `draws=5347`, `cbs=68`, `frame_depth=1`.

Pass mix in flight is ordinary world work (compute + render + blit together), depth 1 — not a feed-depth experiment.

## Breakpad family — host vs title, signal

| run | SEH / signal | Host Rust panic? | Who |
|---|---|---|---|
| `005001` | `0xc0000005` ACCESS_VIOLATION at guest `0x149c3c998` | no | Title fault; Breakpad is the title’s reporter (`title: BacktraceBreakpad`) |
| `005002` / `005003` / `005005` | `0x80000003` STATUS_BREAKPOINT at `0x1471b6308` (same site) | no | Title intentional BP / watchdog path after GPU poison; Breakpad upload (`GPU Loc Sig` present on these three) |

Not our abort. Host only logs SEH + the title’s Breakpad INFO lines.

## Switch correlation

| switch | on which runs? | correlates with death? |
|---|---|---|
| `VICTORY_HEAP_MIRROR` | **only `005002`** | That run’s first bad is **PageFault**, not Timeout. Timeout/`005001` AV happen with mirror **off**. |
| `VICTORY_METAL_PHYSICAL_HEAPS` | **none** of the four | Not involved. |
| `VICTORY_KEYS` Enter spam | **all four** (from `victory-manual.env`) | Present on every early death; does not distinguish survivors. |
| `frame_depth` | **1** on every last good frame | Not a depth>1 failure mode. |

**CONFIRMED:** early death is **not** unique to HEAP_MIRROR / PHYSICAL_HEAPS — baseline dies too (`005001` AV, `005003`/`005005` Timeout).

## Corroboration (wt run)

`wt-archp2/runs/archp2-c1-before-172048/victory.log`: same **GPU Timeout** family at fence `now Some(2465)` with multi-queue “held / not submitted”, then SubmissionsIgnored; log continues past Timeout without Breakpad in the captured tail (window hide/show). Same host GPU stall shape as `005003`/`005005`.

## Confidence

- **CONFIRMED:** three distinct first-bad causes; Timeout/PageFault are ours; Breakpad/BP/AV terminal path is the title’s; baseline dies without PHYSICAL_HEAPS; HEAP_MIRROR only on the PageFault run.
- **ASSUMED:** numeric process `rc=3`/`rc=5` for these four (score sidecars absent).
- **BLOCKED:** none for this read.
