# `BAREMETAL_CUT_ALL_FOR`

How many world frames `BAREMETAL_CUT_ALL` stays on after `CUT_ALL_FROM`. Unset or
`0` keeps it on for the rest of the run. On each on/off edge, outstanding GPU
fences are completed on the CPU so the title does not hang.

## Default

Unset (stays on once the FROM frame is reached).
