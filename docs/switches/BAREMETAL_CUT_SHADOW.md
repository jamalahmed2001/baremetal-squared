# `BAREMETAL_CUT_SHADOW`

Skip depth-only D16 shadow draws and clears before prep/remirror (s337).

## Default

Unset / `0` / `off`: off.

## Values

- `1` / `all`: every depth-only D16 draw or clear.
- `far`: only cascades whose longest edge is ≤ 1024 texels (keeps near 1536² maps).

Skipped work never reaches `prep`, so its descriptor mirrors are not done. `frame_time` counts
`cut_cmds` / `cut_draws`.
