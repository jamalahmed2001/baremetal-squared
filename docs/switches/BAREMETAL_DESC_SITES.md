# `BAREMETAL_DESC_SITES`

**Off by default.** `1` makes the title's own descriptor-record copies
announce their writes at record time, so the host stops discovering them
by rescanning every bound descriptor table at submission time (#536).
`check` keeps every rescan and counts what the announces would have
missed. Any other value (and unset) leaves the path as it is.

On the arm64 host the instrument is compiled in by the lift, so the
switch must be set when `tools/macos/lift-all.sh` runs, with the same
value as the runs (as for `BAREMETAL_UPSCALER`): a lift made without it
stays uninstrumented, and a run's switch cannot turn it on after the
fact. Under Rosetta the switch is read at run time, as always.

## What it instruments

The title copies descriptor records into its shader-visible heaps with
plain stores — `memcpy`/`memmove`/`memset` bulk plus inline
vector-swap tails — so no device call tells the host what changed; the
safety net `remirror_tables` re-reads and compares the records of every
bound table at every submission. With the switch on, the instrumented
record-copying stores of the known build's descriptor manager and
table-swap helper (the descriptor-site map of #280, verified against the
build's bytes first; a build whose bytes differ keeps the whole feature
off) perform the store and bump the write generation of the 4 KiB heap
chunk it landed in (`baremetal_core::desc_writes`). How the note reaches
the store depends on the host:

- Under Rosetta, the loader rewrites each mapped store with a jump to a
  stub that performs the store and bumps the generation.
- On arm64, `examples/lift_input` byte-verifies the site map and writes
  it (`<out.exe>.desc-sites`) for `lift-split --desc-sites`: the lifter
  emits a call to the runtime's note hook (`rt_desc_note`) right after
  each lifted store, so the recompiled code carries the instrument — the
  mapped image's bytes are never executed. No bytes are patched, so the
  map keeps the image's own x86 RVAs. The arm64 host installs the hook
  (and refuses a lift that was made without the map, leaving the whole
  feature off).

The three bulk-copy imports of `VCRUNTIME140.dll` resolve to host
wrappers that copy and announce the range, on both hosts. Device-side
writes (`Create*View`, `CopyDescriptors`) keep their own invalidations.

## What the mirroring does with it

The scan itself is unchanged. What the announces add is proof: a scan
takes the write generations of its table's span *before* it reads any
record, and its clean mark now survives submissions while those
generations hold. A rescan is what the path without the switch always
does, so the mirroring is equivalent — an announce never changes what a
scan would find, only whether one needs to run. Writes are announced
bytes first, generation second, so a write whose bump a scan read too
early (or a write racing the scan) is caught by the next submission;
a false announce costs a rescan and nothing else.

A clean mark also does not outlive `RESCAN_EVERY` (256) submissions, so
even a write path the site map missed is picked up within that bound.

## `check`

`BAREMETAL_DESC_SITES=check` never skips a scan. It logs one line a
submission with:

- `missed`: entries the scan found changed although no write announced
  itself since the last scan of that table. **This is the site map's
  completeness count and must be 0** — a non-zero value means a title
  write path the instrumentation does not cover, and `1` would miss it.
- `skipped`: tables whose generations held — the rescans `1` would have
  skipped (the expected win).
- `announced`: chunks of the scanned tables that writes reached since
  their last scan.

Run a world session with `check` before trusting `1`; the same run set
before and after, compared with `tools/macos/run-summary.sh --compare`,
is the frame-time evidence for the switch (issue #536's acceptance).

## Where

- `crates/baremetal-core/src/desc_writes.rs`: the write generations and
  the lock-free range table the stubs read.
- `crates/baremetal-loader/src/native/descriptor_sites.rs`: the store
  stubs and the bulk-copy wrappers.
- `crates/baremetal-game/src/lib.rs`: the per-build site map.
- `crates/baremetal-gpu/src/native/desc_sites.rs` and `table_clean.rs`:
  the mirroring side.

Credit: the descriptor-site approach is Project Neptune's (idea only, no
code), as recorded on #280.
