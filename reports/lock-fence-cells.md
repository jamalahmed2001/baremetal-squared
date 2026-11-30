# Fence completed values leave the title lock

## Mechanism

The native host has one mutex (`glue::TITLE`). Every draw, dispatch, present, fence wait and
texture sync took it via `with_title`. Two pollers held it just to read a fence's completed value:

- `glue::fence_wait` (1 ms), via `Title::try_wait` → `fence_value` → `backend.completed`
- `glue::start_timer`'s `refresh` loop (1 ms for the process life), which pumped and raised the
  title's in-memory fence copies from `Title::completed`

Uncontended mutex cost is ~20 ns; `VICTORY_TRACE_PERF` measured ~45.7 µs per acquire under the
pollers (`lock_us_each`), with `lock_n` in the millions per world frame. The pollers were the
contention; recording queued behind them.

## Change

Each Metal fence carries an `Arc<AtomicU64>` completed-value cell. The backend raises it
(`fetch_max`) when:

- a command buffer's completion handler runs (`Owed::publish_cells`)
- recovery pays a failed buffer on the CPU
- `ComputeBackend::signal` / `completed` / `wait` touch the fence

`ComputeBackend::fence_completed_cell` exposes the cell. The title remembers it in
`fence_cells` (keyed by the title fence object address) when the backend fence is first made.

Pollers then:

- **`fence_wait` / `fence_poll`**: load the cell without the title lock. Take the lock only to
  `pump()` when `fence_cells::held` (queues hold work), or — for `fence_poll` — when
  `back_pending` so texture copy-back still happens before the title sees the value. Recheck the
  cell after pump and after each 1 ms sleep so a completion between check and sleep is not missed.
- **`refresh`**: if held or backs pending, take the lock and `pump` first; then raise title fence
  memory from the cells without needing the values from under the lock. Skips keys that are not
  heap object pointers (`< 0x1000` or not 8-byte aligned) so unit tests' small integer fence keys
  are never cast to `This`.

`pump` and `submit` still need the lock (held queues, actions, texture sync). Unchanged.

### Where `copy_back` went

`copy_back` used to run inside `fence_value` / `completed`, so every lock-holding poll pulled
texture state with it. It now runs at the end of `Title::pump` (and therefore from refresh /
`fence_poll` when they pump for held work or pending backs). Lock-free cell loads never copy
textures; the title still sees GPU writes in memory before refresh raises the matching fence
value (refresh pumps before raising when `back_pending`).

Values never go backwards: cells use `fetch_max` / `raise` only lifts title memory.

## Tests

- Existing fence scheduling tests in `title.rs` / `native/tests.rs` still pass.
- New: `fence_wait_sees_gpu_completion_while_title_lock_is_held` — GPU signals a fence, another
  thread holds `glue::TITLE` for 250 ms, and `fence_wait` must still observe the completion (the
  value lives on the cell, not behind the mutex).

## What `lock_n` / `lock_us_each` should do

With pollers off the lock except when `held` (and refresh/stuck diagnostics):

- **`lock_n`**: should drop sharply on frames that were dominated by fence polling (previously
  ~1.5M–3.8M acquisitions). Waits that find the cell already at the target take no lock; idle
  refresh takes none.
- **`lock_us_each`**: should fall toward uncontended cost when the remaining holders are record /
  submit / genuine pumps, not 1 ms spin loops. Absolute `lock_ms` should no longer exceed the
  frame.

Instrument path unchanged: `perf::lock_wait` around `glue::lock()`.
