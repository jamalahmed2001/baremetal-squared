# `BAREMETAL_CUT_SMALL_DRAWS`

Skip tiny decoration draws before prep/remirror (s337).

## Default

Unset: off.

## Values

`<N>`: skip a draw when its per-instance index/vertex count is under N, its total shaded
primitives are under N, or its viewport area is under N. Large primitives into multi-MRT /
scene-depth colour targets are kept.
