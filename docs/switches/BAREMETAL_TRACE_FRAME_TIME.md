# `BAREMETAL_TRACE_FRAME_TIME`

Log a `frame time:` line at every present with where the host's wall time went.

## Default

Off.

## Values

- `1`: the frame line. Its fields are described in `docs/native-host-diagnostics.md` (search
  `BAREMETAL_TRACE_FRAME_TIME=1`).
- `2`: the frame line plus the GPU idle split below.

With either value, every 64 presents a `dropped or zeroed work so far` line also gives run totals
of work the host drops or replaces with zeros (#17): `depth_rect_clears` (rectangle depth clears,
dropped), `zero_texture_reads` (texture reads that skipped an upload on the zeroed-texture guess),
`shaders_refused` (all shader refusals) and `unimplemented_zero` (unimplemented import calls that
returned 0). `tools/macos/run-summary.sh` reads it.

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

## Baseline counters (#2)

Fields of the frame line (`1` and `2`):

- `copy_back`: copying GPU-written textures back into title memory (reading the title's copy,
  the GPU readback, both whole-texture hashes and the write), timed around the call.
  `copy_back_bytes`: bytes written back. The copy-back runs inside the `timer_fences` and
  `hold_fence` scopes: adding `copy_back` to them counts that time twice.

Lines logged once:

- `load time:` before the title starts: `read_ms` (reading the executable and its DLLs), `hash_ms`
  (hashing the executable), `sections_ms` (copying sections into the images), `imports_ms`
  (binding the imports) and `total_ms` (from the start of the load to this line).
- `dstorage totals:` at exit: `plain_bytes` copied by uncompressed requests, `packed_bytes` read
  and `decoded_bytes` written by compressed ones (zlib, BCPack or both), `read_cpu_ms` reading
  sources, `decode_cpu_ms` decompressing into destinations. Both are summed over the request
  workers, which run at once: CPU time, not wall time.
- `run totals:` at exit: `peak_footprint_mb`, the largest physical footprint the process had (the
  kernel's lifetime maximum, not a sample).

Off, these read no clock: the frame-line ones are `frame_time` timers, the others
`baremetal_core::trace_counters::Totals`.

## Locked recording (#16)

While on, the log also names the switches that send list recording through the title lock
(`glue::FAST_RECORDING_OFF`) each time that set changes: `list-local recording: switches taking
the locked path switches=[...]`, so a breakdown says which path it measured. Test:
`list_local::tests::a_new_set_of_locked_switches_is_logged_once`.

## Origin

Frame time breakdown: #23. Idle split: roadmap item B1.2 (#745). Baseline counters: #2.
