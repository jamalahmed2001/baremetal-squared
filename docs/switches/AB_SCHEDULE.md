Set `BAREMETAL_AB_SCHEDULE='PLAIN_READS=0;60s'` to trace an A/B session.
Phase A uses the listed values. Phase B inverts them. Phases alternate at
successful presents until exit. Use whole seconds greater than 5. Separate
assignments with commas. The `BAREMETAL_` prefix is optional in each assignment.

To start in a scene, set `BAREMETAL_AB_SCHEDULE='@/absolute/path/to/schedule'`.
Start with the file absent. When the scene is ready, atomically rename a file
containing `PLAIN_READS=0;60s` to that path. The next poll arms it within one
second of presenting. The schedule loads once. Keep the scene and camera fixed.

Live switches are `BAREMETAL_PROBE_ONCE_A_FRAME`, `BAREMETAL_PLAIN_READS`, and
`BAREMETAL_TEXTURE_HELPERS`. Started helpers wait idle while off.

`BAREMETAL_TEXTURE_WRITE_WATCH` is launch-only because texture baselines persist.
`DESCRIPTOR_BATCH_SYNC`, `AMBIENT_LIST_LOCAL`, `TIMER_COALESCE_PUMP`, and
`TIMER_FRAME_PUMP` are launch-only on their candidate branches. They affect heap
creation, command recording, and timer handoffs, respectively.

Run `tools/macos/run-summary.sh <log>` for wall time, median frame time, p5 FPS,
and median CPU terms by phase. The report excludes the first five seconds of
each phase. CPU terms can overlap. GPU completions count when callbacks run.
