# PoolObject lifetime (host_posix threadpool) • 2026-12-29

Evidence-backed audit for the scene-transition crash shapes (`docs/transition-crash.md`,
`docs/thread-crash.md`, `/tmp/race-evidence.txt`). No game run in this pass.

## Raw-pointer handoffs

| Step | Site | Handoff |
|---|---|---|
| Create | `new_pool_object` | `Arc::into_raw` → guest `PTP_WORK` / `PTP_TIMER` |
| Submit work | `SubmitThreadpoolWork` → `pool_arc` → `submit_work` | `Arc::clone` into `WORK_POOL` deque `(Arc<PoolObject>, ticket)` |
| Invoke work | `WorkPool::work` → `run_queued` → `invoke` | Worker holds the queue's `Arc` for the call; reads `callback` / `context` |
| Cancel wait | `wait_idle(cancel=true)` | Bumps `cancel_generation`, zeroes `queued`; **does not** remove deque entries |
| Close work | `CloseThreadpoolWork` → `close_handle` | Marks `closed`, `wait_idle(false)`, `Arc::decrement_strong_count` (create handle only) |
| Timer arm | `SetThreadpoolTimer` → `submit_timer` | Timer thread owns `Arc::clone`; retires on `timer_generation` |
| Close timer | `CloseThreadpoolTimer` → `close_handle(..., cancel=true)` | Bumps timer generation, cancel-wait, then drops create handle |

## Bug found

1. **Cancel vs queue:** `wait_idle(true)` can return while `WORK_POOL` still holds the object (old tickets fail `take_queued` later). Touching `self` on that drain path requires the allocation to still be live.
2. **Close never freed:** prior `CloseThreadpoolWork` only `wait_idle`'d and leaked the `Box::into_raw` allocation (`'static` lie). Windows Close releases the app handle; outstanding callbacks keep the object alive — the Arc model.
3. **Latent UAF:** `Box::from_raw` on Close after cancel-wait frees while the deque still holds `&PoolObject` → wild `callback`/`context` on the next worker pop — the memory-corruption signature on pool threads.

## Fix

`PoolObject` is `Arc`-owned (same pattern as `XTaskQueue` handles). Queue and timer threads hold clones; Close drops only the create ref after idle; submit/set after Close is fail-closed via `closed`.

## Tests

- `poollife_close_drops_create_ref_while_cancelled_queue_arc_keeps_alive`
- `poollife_submit_after_close_is_fail_closed`
