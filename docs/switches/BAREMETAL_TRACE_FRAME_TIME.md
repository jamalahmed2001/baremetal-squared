# `BAREMETAL_TRACE_FRAME_TIME`

Log a `frame time:` line at every present with where the host's wall time went.

## Default

Off.

## Values

- `1`: the frame line. Its fields are described in `docs/native-host-diagnostics.md` (search
  `BAREMETAL_TRACE_FRAME_TIME=1`).
- `2`: the frame line plus the GPU idle split below.

## GPU idle split (`=2`)

Appended to each `frame time:` line: where the GPU's idle time goes. Over the command buffers
completed in the interval (not the presentation buffer), sorted by GPU start:

- `gpu_busy`: the union of their GPU intervals (unlike `gpu`, overlaps count once).
- `idle_starved`: the part of each gap in that union before the next buffer was committed. The GPU
  waited for the host CPU.
- `idle_sched`: the rest of the gap. The buffer was committed but started later: event waits such
  as the queue order event, scheduling.
- `sched_lat`: commit to GPU start, summed. `in_flight_max`: the most buffers committed and not yet
  completed at once.
- `held_value`, `held_fence`, `held_action`: how long queue heads stayed held on the CPU before
  going on: on a memory value, on a fence Wait, and on a Signal or present not queued yet (a present
  waiting for its drawable).
- `event_wait`: for the title's fence events set in the interval, the time from
  `SetEventOnCompletion` to the set, whether or not the title blocked on them.
- `origin_wait`: the frame thread's sleeps to the next origin tick (`frame::wait`).

Commit times are `CACurrentMediaTime`, the clock of `GPUStartTime`. Off (`1` or unset): one
atomic load per command buffer and per pump. Test:
`frame_time::tests::idle_gaps_are_split_into_waiting_for_the_cpu_and_the_gpus_own`.

## Title-thread CPU (`=1` or `=2`)

Also appended: `title_cpu` / `title_cpu_max` / `title_cpu_tid` / `title_threads` from
`thread_info(THREAD_BASIC_INFO)` on TEB-bearing threads, `title_run` / `title_block` as the hottest
thread's CPU share of wall, and `title_lock_wait` / `title_event_wait` / `title_fence_wait` /
`title_timer_wait` for how that wall was blocked.

## Origin

Frame time breakdown: #23. Idle split: roadmap item B1.2 (#745).
