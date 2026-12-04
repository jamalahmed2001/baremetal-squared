# `BAREMETAL_CUT_ALL_FROM`

World frame count (same counter as `BAREMETAL_HIST`) before `BAREMETAL_CUT_ALL`
becomes active. Until then the host renders normally so the title can finish loading.

## Default

`0` (active from the first frame, same as the old ceiling probe).

## Values

Non-negative integer frame token. Example: `3500` with `CUT_ALL_FOR=1500` probes
frames 3500..4999 then returns to normal.
