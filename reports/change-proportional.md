# Change-proportional host work (descriptors + textures)

## Measured problem (owned TRACE; not re-derived here)

One world frame is ~420–520 ms of **host CPU** under the `TITLE` lock (~79 % of the frame).
Two terms dominate and scale with what is **bound**, not with what **changed**:

| Term | Cost | Why it is not change-proportional today |
|---|---|---|
| Texture sync | ~200 ms/frame (`hold_sync` ~85 + `sync_prepare` ~100 + `sync_probe` ~35); ~110 MiB re-read / hashed / detiled | Under Rosetta, `victory_gpu::watch::fault_tracking()` is **false** (issue #1). Copies take their memory whole every time. |
| Descriptor remirror | ~532k table entries checked, ~82k records remirrored / frame (`VICTORY_TRACE_FRAME_TIME=1`: `mirrors`, `table_entries_skipped`, `remirror`, `device_mirrors`) | The title rewrites ~40k descriptor records / frame with plain stores (#43); no device call reports them, so `remirror_tables` re-reads bound spans. |

`clean_tables` already skips a second scan of the same table span inside one submission. It does **not** carry dirtiness across submissions, so every new submission pays the full bound span again.

## Mechanism under evaluation

A **write watch** that makes pages read-only and, on the first write fault, marks the page dirty and opens it: `crates/victory-platform/src/watch.rs`. That path already runs under Rosetta as the `VICTORY_TRACE_DESCRIPTORS=sites` diagnostic (`descriptor_trace.rs` + loader `seh/signal.rs` → `on_write_fault`). Page size is the process page (`victory_platform::mem::page_size`): **4 KiB under Rosetta (x86-64)**, 16 KiB on native arm64.

## What to watch

### Descriptor heap record pages (prototype: ship gated)

- **Ranges:** each live heap's title record bytes `[start, start + count * step)` from `NativeHost::heap_ranges` (same ranges `sites` already arms).
- **Page size:** OS page (4 KiB under Rosetta). Resource/CBV records are 32-byte steps → ~128 records / 4 KiB page.
- **When to arm:** at the end of `ExecuteCommandLists` / `glue` submit, after the host has finished reading records for that submission (same moment `sites` re-closes pages). Empty `watch(&[])` when the switch is off.
- **When to re-arm:** every submission boundary. A faulted page stays writable until the next arm, so dirtiness is **first write per page per interval** — the same limit the sites diagnostic already documents.
- **Capacity:** `victory_platform::watch::RANGES` is 64. A title with more heaps drops the tail; the prototype treats unwatched heaps as fully dirty (full scan), never as clean.

### Texture pool ranges the frame binds (design only under Rosetta)

- **Ranges:** each bound sampled / uploaded texture's title staging range (the bytes `textures::prepare` would read), page-aligned.
- **Do not arm these under Rosetta** without `VICTORY_PATCH_MASKED` covering every masked / extract / `vcvtps2ph` store that can touch them (see issue #1 below). The residual straddling risk on texture pools is the same class that forced `fault_tracking` off.
- **Alternatives if the watch stays off:** page-sample probes (already partially present) and ring / generation differentials; offline numbers below show the ceiling a perfect dirty set would save.

## Mapping a faulted address back

| Kind | Fault address → unit | Host lookup |
|---|---|---|
| Descriptor | `page = addr & !(page_size - 1)` | Heap via `heap_at(addr)` → `(heap, index)`; every record whose `[handle, handle+step)` overlaps `page` is dirty. Remirror only those indices in the bound span (still compare bytes / stamps as today). |
| Texture | `page` as above | Texture key whose staging `[base, base+len)` covers `page` (pool id + offset from the existing watch / placement tables). Prepare / read only dirty pages of dirty keys. |

Host (device) writes into a watched descriptor page open it and mark it dirty; a later remirror of that page is a cheap stamp match if the device path already mirrored. Preferable later: open or clear dirtiness around known host writes so device traffic does not inflate the dirty set.

## Correctness

**Must still do (unchanged when the switch is off; still required when on):**

1. Mirror any bound record whose **bytes**, **pool generation**, or **resource epoch** no longer match the last successful stamp (`mirror_current` / `stamp_current`).
2. Mirror any bound record never successfully mirrored (pending / empty → real view).
3. Honour mapping / resource / span dependency changes (`clean_tables` deps): a pool remap or resource registration invalidates even “clean” pages.
4. Device `Create*View` / `CopyDescriptors` paths that already call `mirror` keep doing so.
5. First interval after enable (watch never armed): treat all bound pages as dirty (full scan). No silent skip without a prior arm.

**May skip when the switch is on and the watch was armed for the previous interval:**

1. Bound records whose page has **no** write fault since the last arm **and** already hold a current stamp against current deps — do not load or compare those bytes.
2. (Textures, only with a safe dirty source) staging pages with no fault / no dirty mark — do not read / hash / detile them.

**Not claimed:** catching every store inside an already-opened page before the next arm. That matches today's `clean_tables` gap inside a submission and the sites diagnostic's “first store per page per submission” limit. Cross-submission plain stores are what the ~40k/frame number counts; those fault while pages are still RO.

## Issue #1: why `victory_gpu::watch` is off, and whether `victory_platform::watch` avoids it

**Why the block-guard tracker is off under Rosetta** (`crates/victory-gpu/src/watch.rs`, `docs/macos.md`):

Rosetta cannot resume an AVX2 masked store (`vpmaskmovd` and kin) that faults **after writing its first lanes**. That happens when the store **starts in writable memory and ends in a protected page**. Repro under CrossOver Wine: SSE/AVX `vmovups` and a masked store wholly inside a protected page survive; the writable→protected straddle hangs with `unexpectedly need to EmulateForward on a synchronous exception`. The title has ~1130 such stores. Hence `fault_tracking()` defaults false on Darwin/Wine; copies take memory whole.

**Does `victory_platform::watch` avoid that?**

- **Same primitive:** `mprotect` read-only → fault → open page. It does **not** remove the straddle hang class.
- **Why the sites diagnostic still runs:** it watches **descriptor heap** pages. #43's writers are overwhelmingly plain stores / memcpy into 32-byte records, not the texture-fill `vpmaskmovd` loops that motivated turning the block tracker off. A masked store **wholly inside** a still-protected page is safe (opens, retries). The sites path has been used under Rosetta for that reason.
- **Residual risk (real):** after the **first** fault opens page *P*, page *P* is writable and *P+page_size* may still be RO until the next arm. A later masked store that straddles *P* → *P+page_size* is exactly issue #1. Mitigations, none perfect alone:
  1. Keep the whole feature behind `VICTORY_CHANGE_PROPORTIONAL` (**off by default**).
  2. Prefer it together with `VICTORY_PATCH_MASKED=all` (or an RVA list), which rewrites masked / extract / `vcvtps2ph` stores to plain `mov`s Rosetta can resume.
  3. On fault, optionally open the **next** page too (narrows but does not eliminate straddles from *P-1* after *P* was opened earlier).
  4. Never arm **texture** pools on this path under Rosetta without (2).

**Verdict for this tree:**

| Surface | Ship write-watch dirty skip? | Reason |
|---|---|---|
| Descriptor heaps | Yes, flag-gated prototype | Plain-store dominant; sites path already proven under Rosetta; residual straddle documented; default off. |
| Texture pools | **No** (not in this prototype) | Same hang class as `fault_tracking`; cannot argue correctness without universal masked-store patching. Measure the savings model offline; prefer page-sample / ring differential until PATCH_MASKED is trusted in-game. |

## Flag

`VICTORY_CHANGE_PROPORTIONAL=1` — off unless set. When on (macOS):

1. Extends the platform write watch with a **dirty-page** set (fault address → page base), still signal-safe.
2. Arms heap ranges at submit (alongside or instead of relying on `sites` alone).
3. `remirror_tables` checks / mirrors only records on dirty pages (plus never-mirrored / dep-invalid), and still full-scans heaps that were not in the armed range set.

Default path unchanged: one env read, then today's remirror.

## Offline measurement (no game run)

A unit test drives a fake resource heap (N records, OS page size) and a set of texture byte ranges. With a dirty-page set of *D* pages out of the pages covering the bound span:

- **Records mirrored / checked** fall from “all bound” to “only records overlapping dirty pages”.
- **Texture bytes read** fall from sum of bound sizes to `D * page_size` (capped per range).

Numbers from `cargo test -p victory-gpu --lib change_proportional_offline_measurement -- --ignored --nocapture` (4 KiB page model; no game run):

| Surface | All bound | Dirty-only | Ratio |
|---|---|---|---|
| Descriptor records checked | 532 000 | 40 064 | ~7.5% |
| Descriptor record bytes read | 6 384 000 | 480 768 | ~7.5% |
| Descriptor mirrors | 40 000 | 40 000 | (unchanged count; work is the checks) |
| Texture bytes read | 115 343 360 (~110 MiB) | 11 534 336 | 10% (illustrative 1/10 pages dirty) |

Unit tests (always on): `descriptor_work_falls_from_all_bound_to_dirty_pages` (256 → 128 checked on one dirty page of two) and `texture_bytes_fall_from_all_bound_to_dirty_pages` (192 KiB → 8 KiB).

These are the ceiling for a correct dirty oracle — what write-watch on descriptors approximates, and what a texture dirty oracle (watch-with-PATCH_MASKED, or page-sample/ring differential) would need to approach.

### Page-sample / ring-differential alternative (textures)

If texture write-watch stays unsafe:

- **Page-sample:** keep probing a few pages per hot texture (today's probe path); only whole-read when a sample mismatches. Saves most of the ~110 MiB when few textures actually change; misses sparse edits outside samples (already a probe trade).
- **Ring / generation differential:** if the title's allocator or a host-side placement generation bumps only on reuse, skip textures whose generation is unchanged since last upload. Saves work with no faults; wrong if the title mutates in place without a generation bump (the common streaming case that needs a real dirty oracle).

A perfect dirty set on textures that change ~1/N of bound pages saves ~(1 − 1/N) of read+hash+detile. The offline test prints that ratio for the injected *D*.

## Prototype shape (code)

1. `victory_platform::watch`: record dirty page bases in `on_write_fault`; `dirty_pages` / `clear_dirty` for the host; sites behaviour unchanged.
2. `victory-gpu` `change_proportional` module: env gate; pure `descriptor_work` / `texture_work` helpers for tests; remirror consults dirty pages when armed.
3. `glue` submit: `watch(&heap_ranges)` when the flag is on (same place as `sites`).
4. No game run required to verify the gate or the work math.
