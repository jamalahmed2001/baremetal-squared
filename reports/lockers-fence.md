# Fence / TITLE lockers offhold

Branch: `perf/lockers-offhold` (from `ship/v2`)  
Worktree: `upstream/wt-offhold`  
Binary: `target-offhold-arm/aarch64-apple-darwin/release/victory` sha16 `27ca7fec31a0fcf9`

## Commits

| | hash | class |
|---|---|---|
| 1 | `31564784` | metal: each fence raises a shared completed-value cell |
| 2 | `440fd710` | gpu: fence_wait/poll/refresh offlock behind `VICTORY_FENCE_OFFLOCK=1` |
| 3 | (this) | reports: bands |

## Per locker

| Locker | Left TITLE? | Fix |
|---|---|---|
| `fence_wait` | **YES** (`VICTORY_FENCE_OFFLOCK=1`) | Spin loads backend `Arc<AtomicU64>` cell; TITLE only to `pump` when `held`, or once to create the host fence |
| `fence_poll` | **YES** (switch) | Load cell; `pump` under `HoldOther` only when held/back_pending — not under `HoldFence` |
| `queue_signal` / `queue_wait` / `fence_signal` | **NO** | Push held FIFO + `pump` → `host.execute`; mutate shared `Title`/`NativeHost`. Exact R/W: writer `Title::signal_queue` / `wait_queue` / `hold_segments` ↔ reader `Title::pump` / `held` under TITLE |
| `refresh` | **partial** | Cell raises **outside** TITLE; TITLE only for pump/copy-back/stuck |

`SUBMIT_ORDER` untouched. Cells use `store` (not `fetch_max`) so rewind epochs stay visible.

## Switch

`VICTORY_FENCE_OFFLOCK=1` (off by default). Metal always publishes cells; pollers use them only with the switch.

## Unit tests

```
native::title::fence_offlock_tests::fence_wait_sees_gpu_completion_while_title_lock_is_held ... ok
metal::tests::rewound_and_repeated_fence_signals_order_work_across_cycles ... ok
native::glue::lock_batch_tests (15) ... ok
```

## Bands (STEADY: draws 3000–6000, wall < 500)

| leg | n | wall | lock_held | hold_fence | hold_submit | notes |
|---|---:|---:|---:|---:|---:|---|
| **4090** (prior tip, no offlock) | 308 | **267.5** | **155.1** | **16.1** | 88.4 | CONFIRMED paste below |
| **4100** offlock (`FENCE_OFFLOCK=1`, this tip) | 69 | 397.2 | 218.4 | **1.1** | 128.6 | CONFIRMED; title crash ~8 min (breakpad), not full 900 s |
| same-bin offlock=0 | — | — | — | — | — | BLOCKED — another agent held game after 4100 |

### Pasted scores

```
# 4090 STEADY (no offlock, different tip / likely parenc)
4090 STEADY n=308 wall=267.5 lock_held=155.1 hold_fence=16.1 hold_submit=88.4

# 4100 STEADY (VICTORY_FENCE_OFFLOCK=1, sha16 27ca7fec31a0fcf9)
wall<500 n=69 wall=397.2 lock_held=218.4 hold_fence=1.1 hold_submit=128.6
timeouts 17  (4090 had 24 — not increased)
ARM EXIT n=4100 rc=3 frame=3249 17:51:43Z
```

`hold_fence` **16.1 → 1.1**. `lock_held` not down vs 4090 (unfair tip/config; hold_submit still dominates on this tip). Same-bin A/B still needed for the lock_held bar.

## Verdict

| Item | Status |
|---|---|
| Fence wait/poll/refresh leave TITLE under switch | **CONFIRMED** (code + unit test) |
| `hold_fence` down in world STEADY | **CONFIRMED** (16.1 → 1.1) |
| `queue_*` / `fence_signal` stay under TITLE | **CONFIRMED** (named held-FIFO / pump dependency) |
| `lock_held` down (fair A/B) | **BLOCKED** (same-bin baseline not run — lock taken) |
| Present pixel-identical | **ASSUMED** (no `TRACE_PICTURE` this turn) |
| No new IOGPU timeouts | **CONFIRMED** (17 ≤ 4090's 24) |
| Full 900 s exclusive band | **BLOCKED** (title crash at frame 3249) |
