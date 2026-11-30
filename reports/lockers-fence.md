# Fence / TITLE lockers offhold

Branch: `perf/lockers-offhold` (from `ship/v2`)  
Worktree: `upstream/wt-offhold`

## Commits

| | hash | class |
|---|---|---|
| 1 | `31564784` | metal: each fence raises a shared completed-value cell |
| 2 | `440fd710` | gpu: fence_wait/poll/refresh offlock behind `VICTORY_FENCE_OFFLOCK=1` |

## Per locker

| Locker | Left TITLE? | Fix |
|---|---|---|
| `fence_wait` | **YES** (with switch) | Spin loads backend `Arc<AtomicU64>` cell; TITLE only to `pump` when `held`, or once to create the host fence |
| `fence_poll` | **YES** (with switch) | Load cell; `pump` under `HoldOther` only when held/back_pending — not under `HoldFence` |
| `queue_signal` / `queue_wait` / `fence_signal` | **NO** | Push held FIFO + `pump` → `host.execute`; mutate shared `Title`/`NativeHost`. Exact R/W: writer `Title::signal_queue`/`wait_queue`/`hold_segments` ↔ reader `Title::pump` / `held` under TITLE |
| `refresh` | **partial** | With switch: cell raises run **outside** TITLE; TITLE only for pump/copy-back/stuck |

`SUBMIT_ORDER` untouched.

## Switch

`VICTORY_FENCE_OFFLOCK=1` (off by default). Cells always published by Metal; pollers use them only when the switch is on.

## Unit tests

```
native::title::fence_offlock_tests::fence_wait_sees_gpu_completion_while_title_lock_is_held ... ok
metal::tests::rewound_and_repeated_fence_signals_order_work_across_cycles ... ok
native::glue::lock_batch_tests (15) ... ok
```

## Bands

Game lock held by another agent (parenc run) at implement time — measure queued.

| leg | wall | lock_held | hold_fence | hold_submit | residual | notes |
|---|---:|---:|---:|---:|---:|---|
| baseline (quoted task) | ~267 | ~155 | 25.6 | 93 | — | ASSUMED quote |
| offlock world | — | — | — | — | — | BLOCKED pending band |

## Verdict

- **CONFIRMED:** cells + offlock code; unit test proves wait without TITLE; queue_* stay under TITLE (named dependency).
- **ASSUMED:** world `hold_fence` / `lock_held` drop with switch on; present pixel-identical.
- **BLOCKED:** world band numbers — waiting for game.lock / exclusive slot.
