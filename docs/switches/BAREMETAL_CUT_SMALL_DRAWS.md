# `BAREMETAL_CUT_SMALL_DRAWS`

Skip tiny decoration draws before prep/remirror (s337/s339).

## Default

Unset: off.

## Values

`<N>`: skip a draw when its per-instance index/vertex count is under N, or its total shaded
primitives are under N (including high-instance decoration into the G-buffer). A viewport area
under N alone also cuts, except large meshes into multi-MRT / scene-depth colour targets
(those are kept when only the viewport was tiny).
