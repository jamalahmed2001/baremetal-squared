# ARCH: mirror per-worker state (prep decouple)

Date: 2026-11-30  
Branch: `arch/mirror-per-worker` (base `arch/pass-prep-split` @ `b64f6a1c`)  
Prior: `reports/arch-prep-split.md` (step 1 STOP)  
Device: Apple Silicon; Spotlight off (`mds_stores` not running)

## Why

Encode fan-out (`VICTORY_PARALLEL_ENCODE`) cut only ~4 % of `hold_submit`. The bulk of
`lock_held` is follow / prep / group / resident on one core. Step 1 showed prep mutates
shared host `RefCell`s across passes. Hypothesis for step 2: the **mirror's own scratch**
can be per-worker so pass prep can reuse the encode discipline (workers + ordered commit).

## Cross-pass state (from `arch-prep-split` + this pass)

### Can be per-worker (scratch / local builders)

| state | file:line | note |
|---|---|---|
| remirror classify buffer (`quick`) | was `host.rs:165` `RefCell`; now stack in `remirror_tables` (~3464) | **split this commit** — allocation reuse only; not semantic |
| `heap_ranges: Vec<HeapRange>` | `host.rs:5743`, indices in `Prep` (`5472`, `5526`) | per-piece locals + ordered concat (same as encode pieces) |
| `NativeHeap::used` | `list.rs:167`; filled `host.rs:3363–3369` | diagnostics (`VICTORY_TRACE_HEAP_SET` only) |
| `mirror_misses` / `cache_working` | `host.rs:180–182` | miss counters; optional |
| `mirror_cache` | `host.rs:183` | optional retention; per-worker caches are correct (colder) |

### Must stay frame-global (real write → later read)

| write | where | later read that must see it | why not per-worker |
|---|---|---|---|
| depth twin create + `resources_changed` | `twin_plane` `host.rs:924–945` → `resources_epoch` `2246–2254`; call from `mirror_record` `2887` | later remirror of SRV/UAV of same depth: `stamp_current` / epoch check in remirror (`3507`, `3260`, `3373`) | Pass A UAV remirror creates twin and bumps epoch; pass B's colour read must remirror onto the twin plane. Private worker state that never merges epoch → B keeps the depth texture. |
| `backend.write_buffer` / `write_texture` into `heap.heap` | `mirror_quick` `2676`, `mirror_record` `2767+`, `write_pairs` `3846` | encode of **any** later pass that binds the same shader-visible heap | World frames reuse one title heap across hundreds of passes (`arch-prep-split.md`). Concurrent remirrors of overlapping indices race Metal argument-buffer memory — not a `RefCell` issue. |
| `clean_tables.mark` / `persistent_tables.mark` | remirror end `3306–3307`, `3563–3565` | next `prep`'s `clean_tables.contains` (`3127`, `3375`) | Soft for correctness if remirror is idempotent; hard for "skip work". Two workers both remirroring the same span without a shared mark thrash the Metal heap. |
| `mirrored` / `pending_mirror` / `title_views` / `images` / twin_* / `typed_pending` | `NativeHeap` `list.rs:146–176`; mutated throughout `mirror_*` | next remirror stamp skip; `follow_title_pages` (`title_views`); twin bookkeeping | **Not scratch.** Durable host view of the heap. Per-worker copies need an ordered merge that re-applies Metal writes serially — i.e. snapshot/apply, not independent remirror. |
| `NativeHeap::records` (`Records` cell) | `list.rs:179`; `records_readable` `2578–2593` | same heap's later remirror in this `prep_scope` | Cache of kernel readability; concurrent writers race; cheap to re-query but not independent of shared heap. |
| `forget_released` | `host.rs:1435–1467`; every `prep` `5474` | `buffers` / `aliases` / `held_pools` used by resolve / mirror | Drains shared release lists once per pool generation. Concurrent drains race. Must run once serially before workers (encode already keeps heap-set flush serial). |
| `write_pairs` + `heap.pairs` | `3827–3850`; from `memory_args` / prep | shaders reading pair views; later `write_pairs` extends from `have` | Mutates reserved Metal entries + `Cell` watermark on the shared heap. |
| `materialize_typed_buffers` | `3576+`; from `prep` `5504` | typed buffer map / heap entries | May insert into shared `buffers` / promote `typed_pending`. |
| `note_written` → `gpu_written` | after kept dispatch `5872–5873`; `2972–2997` | `glue.rs` post-submit `take_gpu_written` (~935); twin/unordered path | Mergeable as a set **after** all preps if remirror does not read it mid-execute; still shared mutation during fan-out. |
| `twins` / `unordered` / `depths` | `host.rs:265+`, filled in `mirror_record` / `twin_plane` | `twin_copies_before` `5979` after all preps | Built during remirror; consumed after the prep loop. Concurrent twin insert races; order of first UAV vs later SRV remirror is the epoch row above. |

### Hypothesis check: "title_views / used / record scratch"

| field | scratch? |
|---|---|
| `title_views` | **No** — `follow_title_pages` and remirror follow signatures (`list.rs:168–173`) |
| `used` | Yes (diag only) |
| `records` | Cache, not durable picture state, but shared per heap |

Making `title_views` / stamps per-worker without a serial apply does not make prep self-contained.

## What we changed

**Class 1 — remirror classify buffer:** removed `NativeHost::quick` `RefCell`; `remirror_tables` builds a local `Vec` for the classify→apply loop. One class, no flag (behaviour identical; only allocation site).

**Not shipped:** prep fan-out / `VICTORY_PARALLEL_PREP`. Reusing `parallel_encode`'s workers+ordered-commit on whole `prep` would race the frame-global rows above. No second scheme invented.

## Band

| step | n | wall | lock_held | hold_submit | hold_fence | prep | residual (wall−lock) | note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 baseline (operator A/B, encode ON) | 2383 | 240 | 144 | 89 | — | — | ≈96 | quoted in `arch-prep-split` |
| 1 prep-per-pass (prior) | — | — | — | — | — | — | — | no code |
| 2 mirror scratch local | — | — | — | — | — | — | — | **no fan-out; no band** (would match step 0) |

No `kIOGPUCommandBufferCallbackErrorTimeout` comparison (no game run — fan-out not live). Pixel / counters: N/A.

## Did prep parallelise?

**No.** Scratch that was only a classify buffer is local; the remirror path still mutates frame-global twin/epoch, shared Metal descriptor memory, clean-table marks, and heap stamps. Encode-style worker prep remains unsafe.

## Status

- **CONFIRMED:** `quick` was host-shared scratch and is now per-call; `title_views` / `mirrored` / `pending_mirror` are durable, not scratch; twin create bumps `resources_epoch` mid-remirror (`host.rs:935–941` → `2246–2254`) and later remirror reads that epoch; world remirrors share one Metal heap across passes; no prep fan-out shipped.
- **ASSUMED:** operator A/B numbers remain the world band for this machine/tree.
- **BLOCKED:** per-worker mirror state sufficient for pass-prep fan-out. Hard deps:
  1. twin write (pass A remirror) → epoch/stamp read (pass B remirror of same depth);
  2. Metal descriptor writes into one shared `heap.heap` from overlapping remirrors.

Next design pick (same menu as `arch-prep-split`, sharpened):

1. **Remirror-serial, args-parallel** — one serial remirror of unique bound tables under TITLE; workers only build `translated_args` / resolves against an immutable snapshot. Still need serial `write_pairs` / `forget_released` / typed materialize or fold them into the serial remirror pass.
2. **Snapshot / apply** — extend `PARALLEL_HOST`: classify (and optionally decode) on workers; **apply** mirrors + twin/epoch + Metal writes in title order on the caller.
3. **Offlock prep** — snapshot under TITLE, drop lock for CPU work, re-take to apply + encode (generation checks).
