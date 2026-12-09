# `BAREMETAL_PRESENT_PACING`

Leave the switch unset for immediate Metal presents. It affects window presentation only.

- `gpu` uses the interval between consecutive present blits finishing on the GPU.
  It smooths the interval, bounds it to 4.2–250 ms, and passes it to Metal as the minimum time to show the previous drawable.
  The first two completions supply the initial interval.
  A slow run latches a large `paced_delay` and can ping-pong CPU against GPU; prefer `overlap` for live play.
- `complete` holds the next present until the preceding blit completes (one blit in flight).
  The queue pump retries. If Metal has not reported completion after one second, the pump releases the hold.
- `overlap` allows two present blits in flight so the CPU can feed the next frame while the GPU finishes the previous, without filling CAMetalLayer's three-drawable pool. A third present waits until one completes.

With `BAREMETAL_TRACE_FRAME_TIME=1`, the frame line reports `present_gpu_gap` in milliseconds from submission to GPU completion.
Divide it by `present_gpu_samples` when multiple completions land between reports.
`paced_delay` gives the minimum display time requested by `gpu`.
`present_completion_wait` gives time spent deferring presents in `complete` and `overlap`.
