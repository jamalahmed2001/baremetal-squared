# `BAREMETAL_CUT_ALL`

Ceiling probe: skip every draw, dispatch, copy, clear, ambient and upscale cmd before
prep/remirror/encode so host render cost is ~0. The title keeps running; picture is black.

Use with `BAREMETAL_GPU_NULL=1` (or leave null unset: CUT_ALL forces null-1 while active)
so fence/event signals complete on the CPU. An earlier `GPU_NULL=3` run hung because that
value is invalid and leaves null off.

`BAREMETAL_CUT_ALL_FROM` / `BAREMETAL_CUT_ALL_FOR` delay the window until the world is up
(s341). `frame_time` lines carry `cut_all=0/1` so probe windows can be separated.

## Default

Unset / `0`: off.

## Values

`1`: drop all host render/copy cmds before prep while the FROM/FOR window is open;
submissions still raise waits/signals (CPU-completed under null 1). `frame_time`
wall/lock_held still print.
