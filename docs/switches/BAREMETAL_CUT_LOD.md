# `BAREMETAL_CUT_LOD`

Bias every texture SRV minLOD clamp toward coarser mips (s337).

## Default

Unset / `0`: off.

## Values

`<mips>`: add this many mips to `minLODClamp` on each mirrored texture entry. Does not skip
draws; cheaper sampling only.
