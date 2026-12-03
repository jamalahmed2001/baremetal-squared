# BAREMETAL_TEXDROP_PROBE

Diagnostic only (default off). After a successful non-blank upload of a static
CPU-written texture (not RT/depth/UAV, not GPU-written), marks wholly-owned
interior guest pages `NO_ACCESS`. The first access restores read-write and is
logged with kind (read/write), thread class (title / scan / prepare / probe /
host), and texture class (`static_bc` / `static_other`). Host soft-reads
(`mach_vm_read_overwrite`) are counted the same way and restore before the
read, so behaviour stays unchanged. Totals print every 30 s. Never use on a
measured fps run.
