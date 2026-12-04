# `BAREMETAL_HIST`

Print a per-shader draw/dispatch histogram once at `BAREMETAL_HIST_FRAME` (default 3000) and
every 1000 frames after, via tracing target `baremetal_hist` at WARN (lands in `baremetal.log`).

## Default

Unset / `0`: off.

## Values

`1`: top 40 hashes by per-frame count and by estimated host cost (`count ×` declared table
entries), with kind (draw/compute), render-target shape for draws, and root-table slot count.
