# GPU offload plan: move Apple Silicon CPU tax onto the idle GPU

**Scope:** read-only design study from the current tree. No production edits, no game runs, no builds.
**Companion:** [`cpu-perf-roadmap.md`](cpu-perf-roadmap.md) (CPU walls and Wave issues); this note maps those walls onto **Apple-native GPU mechanisms** that already exist in `baremetal-metal` / `baremetal-gpu` or are the next honest step.

## 1. Empirical shape of the problem

Clean measurements (M3 Max class): `gpu_union` **2.1–2.3 ms** while `cpu_union` runs **6–142 ms**. The Apple GPU (~14–18 TFLOPS) is idle for most of the frame. The heavy per-frame CPU work is the emulation tax the console pays in silicon:

| Cost | Typical ms / frame | What the host is doing | Primary symbols |
|---|---:|---|---|
| `scan` | (folded into remirror / note_written / scanner) | Guest-memory write detection: **81k–148k** descriptor / texture entries compared per frame | `NativeHost::remirror_tables`, `append_table_written` / `scan_written`, `textures::scan_round`, `HeapPageWatch` |
| `remirror` | **21–40** | Copy guest writes into Metal resources (descriptor mirrors + texture upload/detile) | `NativeHost::remirror_tables_with_batch`, `mirror` / `mirror_quick`, texture sync `prepare`/`sync_apply` |
| `execute` | **40–75** | Translate ~4,500–5,100 guest draws into Metal encoding | `NativeHost::execute`, `submit_passes`, `parallel_submit`, `mtl4` encoders |
| `prep` | **27–53** | Bind / state preparation per draw & dispatch | `Metric::Prep*`, `check.sync_tables`, `root_args`, `memory_args`, `bind_root_*` |
| serialization | **~23** “neither CPU nor GPU” | Wall not covered by `cpu_union`∨`gpu_union` | `unaccounted_union`, `cb_stall=*`, flight / event machinery in `gfx.rs` |

Frame-line proof: `BAREMETAL_TRACE_FRAME_TIME=1` (and `=2` for idle split). Union fields come from `crates/baremetal-metal/src/frame_time.rs` (`cpu_union`, `gpu_union`, `unaccounted_union`, `cb_stall`).

**Known failure mode for this feature class:** a verified-but-inert API. `BAREMETAL_MARKS` (`ViewHeapMarks` in `note_written.rs`, lift stub in `baremetal-recomp/src/marks.rs`) is unit-tested and can shadow-verify, but default `MarksMode::Off` keeps the full CPU scan; the Marks lift is off unless `BAREMETAL_MARKS_LIFT=1` rebuilds it. Texture readiness (`sample_ready` / `sample_mip_content` in `textures.rs`) is the same shape: tested models that do not help magenta terrain until every live bind path actually calls them before draw.

---

## 2. `scan` / `remirror`: can dirty detection move GPU-side?

### 2.1 What currently forces host scanning

Three distinct host paths detect “guest bytes changed”; none of them are GPU compute today.

**A. Descriptor-table remirror (the 81k–148k entry scan).**  
`NativeHost::remirror_tables` (`host.rs`) re-reads every bound `Root::Table` span at every draw/dispatch because the title copies shader-visible records with **plain stores** that no D3D12 call reports (comment on `remirror_tables`; #43 / #15). Flow:

1. `clean_tables.is_clean` / `gaps` may skip a wholly clean span (`table_clean.rs`).
2. Otherwise the host loads records (`records_readable` → plain loads or kernel reads) and classifies / mirrors changed entries (`mirror_quick` / general `mirror`).
3. `Metric::Remirror` / `Remirrors` wrap the whole check, including nested mirrors.

**B. Marks-assisted write notes (built, mostly unused).**  
`note_written::ViewHeapMarks` + `marks_submission` can replace a full range scan with Marks dirty slots **only** under `BAREMETAL_MARKS=active` after `MARKS_SKIP_AGREE_N` (16) agreeing shadow verifies. Default is `MarksMode::Off` → `MarksSubmission::ScanOnly`. The recompiler Marks lift (`baremetal_recomp::marks`, `baremetal_marks_note`) is a separate opt-in; without it the host Marks bitmap stays empty and fail-closed keeps the scan. This is the textbook inert-API failure mode.

**C. Page-fault / mprotect watches (CPU OS, not GPU).**  
`HeapPageWatch` (`table_clean.rs`) arms cold interior pages `PROT_READ`, records clean deps, and on fault enters exponential cooldown with `PROT_READ|PROT_WRITE`. That avoids rescanning static descriptor pages but still:

- requires host `mprotect` / fault delivery (`baremetal_platform::watch::HeapPages`);
- cannot see GPU shader writes into those pages;
- falls back to full dirty spans when aliases, cooldowns, or overflows fire.

**D. Texture content scanner + write-watch.**  
Background thread `start_scanner` → `scan_round` (`textures.rs`) hashes watched title memory and marks dirty keys. `write_watch.rs` turns completed CPU/GPU copy hints into page baselines; comment at top of the module: *“Inline CPU stores and GPU shader writes still need the scanner.”* Rate-limited by `BAREMETAL_TEXTURE_SCAN_MBPS` (default 300). This path is why magenta terrain appears: frames sample heap textures whose **content is not present for the live pool generation**, and unread / unuploaded bytes read as magenta RGB (91,1,71) (audit `docs/audit-20261228/evening/p420.jpg`).

### 2.2 Apple-native mechanisms vs each path

| Mechanism | Fits which cost? | Already in tree? | Verdict |
|---|---|---|---|
| **GPU compute hash / diff over guest spans** | Texture dirty detect (D); optional descriptor content hash | No dedicated diff kernel; CPU `content_hash` + scanner | Plausible: dispatch over shared pool `MTLBuffer`, write a dirty bitmap the host consumes. Still needs a CPU consumer to schedule uploads. |
| **MTL4 argument-table-driven reads** | Prep bind traffic, not dirty detect | Yes: `bm_mtl4_new_argument_table`, `bind_root` / `bind_root_cached`, `set_argument_table` / `renc_set_argument_table` in `mtl4.rs` | Helps **execute/prep**, not scan. Tables already cache unchanged root bytes per encoder. |
| **Sparse textures / tile residency** | Large streamed terrain residency | Residency sets exist (`MTLResidencySet`, sticky extra set in `mtl4.rs`); no `MTLTextureTypeSparse` / tile mapping API in tree | Plausible later for **working-set** control, not a substitute for “bytes changed” detection. Fail closed: sparse residency cannot invent missing mip content. |
| **Title’s own GPU-visible buffer model** | Remirror of buffer views; detile source | Yes: zero-copy pool wraps (`create_texture_over_memory`, shared `MTLBuffer` pools, `detile.rs` compute kernel reading pool → texture) | **Best existing lever for remirror of texel data**: GPU detile already reads title memory in place. Descriptor heaps still need CPU (or Marks) because records are CPU-stored into shader-visible heaps. |
| **Borrow Marks / page-watch more aggressively** | Descriptor scan (A/B/C) | Implemented, default off / CPU-side | Wire `BAREMETAL_MARKS=active` + Marks lift **before** inventing GPU diff for descriptors. Same counter surfaces (`note_written`, remirror entry counts). |

### 2.3 What cannot leave the host for scan/remirror

- **Classification of D3D12 descriptor records** into Metal views (format, resource identity, typed vs raw, twin depth views): CPU policy in `classify` / `mirror_*`.
- **Fail-closed readiness** decisions (`sample_mip_content`, `ensure_sample_ready_*`): must run on the submit path before encode, or magenta returns.
- **mprotect / fault semantics** for heaps the CPU still writes: the GPU cannot arm `PROT_READ` on guest pages.
- **Partial / unreadable mappings**: scanner and remirror both treat unreadable ranges as dirty/partial; a GPU kernel over a no-access page faults the command buffer.

---

## 3. `execute` / `prep`: what is already off the critical path?

### 3.1 Already offloaded or parallelised

| Lever | Where | What it removes from the critical path |
|---|---|---|
| **`parallel_submit`** | `crates/baremetal-metal/src/gfx/parallel_submit.rs` | Coordinator/worker multi-CB encoding (`WorkerShared`, `parallel_max_workers`, weight caps). Heap attach dedup (`HEAP_ATTACH_SKIPS`). |
| **`BAREMETAL_METAL_CONCURRENT_RUN`** | `mtl4.rs` (`metal_concurrent_run_applies`, `metal_concurrent_run_needs_barrier`) | WinMac-style Serial→Concurrent upgrade for long compute runs when independence is **proven**; unproven keeps the barrier (`CONCURRENT_RUN_UNPROVEN_KEPT`). Fail closed. |
| **Pass fusion / TBDR merge / store elide** | `parallel_submit` (`tbdr_merge_safe_enabled`, clear fold, dead clear-only), `store_elide.rs`, `COMPUTE_FUSION` in `compute_hazards.rs` | Fewer encoders and store traffic; adjacent clear+draw folds; cross-gap `DontCare` stores. Flag-off is a no-op. |
| **Async encode worker** | `gfx/async_encode.rs` | Moves `cb.commit()` / encode off `TITLE` onto a `QOS_CLASS_USER_INTERACTIVE` FIFO worker; Metal 4 path can enqueue with zero `Mtl4QueueInner` locks on TITLE. |
| **MTL4 argument tables + indirect draws** | `mtl4.rs` | Sticky per-queue `MTL4ArgumentTable`s (compute / vs-ms / object / fs / mesh dilate / present); `bind_root_cached` skips unchanged root+heap slots; indirect `renc_draw_*_indirect` / `enc_dispatch_threadgroups_indirect`. |
| **GPU compute detile** | `crates/baremetal-metal/src/detile.rs` | GFX10 thin-2D XOR detile from shared pool buffer → staging → blit into `MTLTexture` (precompiled from `Metal::new`). |

### 3.2 What remains single-threaded per draw

Inside `NativeHost::execute` → per-command prep (`host.rs` ~12800–13700) the following still run **serially on the submit / TITLE side** for each draw or dispatch:

1. **`PrepRemirror` / `check.sync_tables`** — remirror bound tables for that root binding.
2. **`PrepResolve`** — resolve title VAs / indirect args.
3. **`PrepRootArgs` / `PrepMemory` / `PrepViewAddr` / `PrepLocks` / `PrepPairs` / `PrepRanges`** — build argument buffers the Metal encoder will bind.
4. **Pass cutting / hazard planning inputs** — guest command stream is still walked in order to form `Pass::{Compute,Render,Blit}` lists before workers encode.

Metal encode of an already-built `Pass::Render` can be parallel across CBs, but **one draw’s bind state is still CPU-composed** before `renc_set_argument_table` + `renc_draw_*`. There is **no** `MTLIndirectCommandBuffer` / ICB usage in `baremetal-metal` today; MTL4 indirect draw/dispatch exists only for title-provided indirect buffers, not for host-prebaked command bundles.

### 3.3 Can MTL4 argument tables / ICD absorb more?

**Yes, incrementally; not a full execute offload.**

- **Already absorbing:** per-encoder `StageArgCache` + `bind_root_cached`; residency attached to the MTL4 queue once; batch flush / blit coalesce / hoist render gates (switches on `mtl4.rs`).
- **Next honest step:** grow the fraction of draws that only patch dirty argument-table slots (texture indices, root CB bytes) instead of rebuilding root blobs; keep fail-closed full rewrite when heap GPU addresses change (`mtl4_bind_root_clears_stale_argument_slots_between_dispatches` test pins the invariant).
- **Not available without new API surface:** encoding thousands of draws into an ICB on a worker and `executeCommandsInBuffer` — zero ICB code in tree; would be a new backend path with its own hazard and residency rules.

---

## 4. Serialization: the ~23 ms that is neither CPU nor GPU

### 4.1 Where the frame line puts it

`frame_time::FrameLine` prints `unaccounted_union` = wall not covered by the union of sampled CPU spans and GPU CB intervals (`intervals::unaccounted_ns`). Comment in `frame_time.rs`: *“Wall not covered by cpu∨gpu spans: the #1085 submit-path gap lands here.”*

#1085 also emits `cb_stall={wait|heap_walk|reprep|none}` with:

| Field | Meaning | Code |
|---|---|---|
| `cb_commit_gate_ms` | Residency / upload gate before commit | `Metric::CbCommitGate`, `UploadRoundWait` |
| `cb_commit_metal_ms` | Time inside Metal `commit()` while GPU still idle | `Metric::CbCommitMetal` |
| `cb_heap_walk_ms` | Coordinator heap-set walk / dirty residency commit | `Metric::CbHeapWalk`, `cb_heap_visits` |
| `order_wait` / fence / pace | Cross-queue and in-flight pacing | `Metric::OrderWait`, `FenceWait`, `PaceFrame` / `PaceSubmit` |

### 4.2 Flight machinery that creates round-trips

In `crates/baremetal-metal/src/gfx.rs`:

- **`FLIGHTS` mutex** (`flights()`): every commit registers a `Flight`; completion handlers and `work_done` walk it. `RECOVER_PAYING` serialises lost/drained flight payment on the CPU.
- **Shared-event waits** before commit: `mtl4.wait_event`, queue order events (`prior_order_seq`), inter-queue flush of OpenBatch signals when another queue awaits them.
- **`keep_until_done` / `let_go_of_done`**: CPU retains resources until `work_done(mark)` — correct for GPU lifetime, but adds host work when draining.
- **Async encode drain**: `async_encode::drain` can block TITLE waiting for the worker to flush an open batch CB (commented fail-closed path under `OFFLOCK_PREP`).

`BAREMETAL_TRACE_FRAME_TIME=2` further splits GPU idle into `idle_starved` (CPU late to commit) vs `idle_sched` (committed but waiting on events / scheduler) — use that to tell “serialization” from “true GPU work”.

### 4.3 What cannot be offloaded here

Event **ordering** itself is a GPU dependency; moving it to compute does not remove the wait. What *can* shrink `unaccounted_union` is fewer host-side gates (sticky residency already targeted in `cpu-perf-roadmap` W1-01), fewer cross-queue shared-event round-trips (MTL4 queue barriers where proven — tests in `mtl4.rs`), and not holding TITLE while waiting on encode workers.

---

## 5. Top 3 offload opportunities

Ranked by **(evidence of cost × plausibility × effort)**. Each names exact touch points and the counter that proves the win.

### #1 — Wire Marks + page-watch to kill descriptor `scan` (CPU path completion, GPU-adjacent)

| | |
|---|---|
| **Why first** | Remirror 21–40 ms is dominated by scanning 81k–148k records the title rewrote with plain stores. Marks + `HeapPageWatch` are **already implemented and tested**; default Off / inert lift is the known failure mode. |
| **Files / symbols** | `baremetal-gpu/src/native/note_written.rs` (`ViewHeapMarks`, `marks_submission`, `MARKS_SKIP_AGREE_N`); `host.rs` (`marks_active`, `take_marks_dirty_slots`, `shadow_verify_marks_*`, `remirror_tables_with_batch`); `table_clean.rs` (`HeapPageWatch`); `baremetal-recomp/src/marks.rs` (lift stub / `BAREMETAL_MARKS_LIFT`) |
| **Apple mechanism** | Not GPU compute — host-owned dirty bitmap fed by instrumented guest stores; page-watch uses OS faults. Unblocks later GPU work by removing CPU scan volume. |
| **Proof counter** | `remirror` ms ↓ and `mirrors` / table entry checks ↓ on `BAREMETAL_TRACE_FRAME_TIME=1`; with Marks active, `NoteWrittenFastHits` up and full-scan path rare; shadow mismatches must stay 0 (`MARKS SHADOW-VERIFY MISMATCH` must not fire). Fail closed: any mismatch restores full scan. |

### #2 — GPU compute detile + dirty bitmap for texture `remirror` (real GPU offload)

| | |
|---|---|
| **Why second** | Texture sync still burns CPU on hash + detile for changed pages; `detile.rs` already has an MSL kernel over shared pool buffers; scanner/write_watch still decide dirtiness on CPU. Magenta terrain is exactly “sampled bytes never made it into the live Metal texture.” |
| **Files / symbols** | `baremetal-metal/src/detile.rs` (`detile_2d`, `DetilePlan`); `textures.rs` / `write_watch.rs` / `scan_round`; upload path in `Title::sync_jobs` / `prepare` / `sync_apply`; optional new compute “hash/diff” kernel beside detile |
| **Apple mechanism** | Compute over `MTLStorageModeShared` pool `MTLBuffer` → private staging → blit to `MTLTexture`; optional GPU hash reduces CPU `content_hash` traffic. MTL4 argument tables only for binding the detile kernel. |
| **Proof counter** | `sync_prepare` / texture-sync line (`BAREMETAL_TRACE_TEXTURE_SYNC=1`): read/hash/detile CPU ms ↓ while `gpu_union` may rise slightly; `sample_ready` / `sample_mip_content` forced-mirror and upload-attached counts; visual: magenta (91,1,71) terrain samples gone without colour clamps. Unit: detile kernel tests already in `detile.rs`; dirty-bitmap tests must fail if CPU scanner is the only producer and is reverted. |

### #3 — Shrink execute/prep bind tax via MTL4 argument-table reuse + parallel encode (encode-side)

| | |
|---|---|
| **Why third** | `execute` 40–75 ms + `prep` 27–53 ms dwarf `gpu_union`. Parallel submit / async encode / CONCURRENT_RUN / TBDR merge already exist; remaining cost is per-draw CPU prep and conservative barriers. |
| **Files / symbols** | `mtl4.rs` (`bind_root_cached`, `StageArgCache`, argument tables, indirect draw/dispatch); `gfx/parallel_submit.rs`; `gfx/async_encode.rs`; `host.rs` prep timers (`PrepRemirror`, `PrepRootArgs`, …); `compute_hazards.rs` (exact / fusion elision) |
| **Apple mechanism** | MTL4 `MTL4ArgumentTable` patching; concurrent compute when proven; multi-CB workers; **not** ICB (absent). |
| **Proof counter** | `execute` / `prep` / `enc_render` / `enc_compute` ms; `CONCURRENT_RUN_UNPROVEN_KEPT` must not rise when eliding; `heap_attach_skips`; `unaccounted_union` / `cb_stall` for serialization side-effects. Parallel encode tests in `parallel_submit.rs` / `async_encode.rs`. |

---

## 6. Explicitly not offloadable (fail closed)

| Work | Why it stays on the host CPU |
|---|---|
| D3D12 → Metal **resource classification** and view creation | Policy + object identity; GPU cannot allocate `MTLTexture` views safely from raw guest stores alone |
| **Root-signature / binding** interpretation | Shader metadata and table spans are CPU program state |
| **TITLE lock orchestration**, list recording policy, timer pump | Process synchronisation, not data-parallel work |
| **Unproven hazard elision** | `metal_concurrent_run_needs_barrier` keeps barriers when independence is unproven — SPECKLE / decknoise classes of bugs |
| **Sample readiness / magenta fail-closed** | Skipping `ensure_sample_ready_*` or clamping colours hides defects; readiness APIs must be **called**, not merely tested |
| **Flight recovery / `work_done` bookkeeping** | CPU must retain objects until GPU completion; GPU cannot drop host `Arc`s |
| **Recompiler / HLE / SEH** | Outside Metal entirely |

---

## 7. Suggested measurement recipe (no game run in this study)

When a later agent measures:

1. `BAREMETAL_TRACE_FRAME_TIME=2` — capture `cpu_union`, `gpu_union`, `unaccounted_union`, `cb_stall=*`, `remirror`, `execute`, `prep`.
2. `BAREMETAL_TRACE_TEXTURE_SYNC=1` — split remirror into probe / hash / detile / upload.
3. `BAREMETAL_TRACE_DESCRIPTORS=1` — which heaps dominate remirror entry checks.
4. Compare Marks Off vs `verify` vs `active` on the **same** warm window; require 0 shadow mismatches before trusting skip.
5. Never use per-scene hashes or colour clamps as success; success is transferable counters + absence of magenta sample-ready misses.

---

## 8. Relationship to `cpu-perf-roadmap.md`

| This offload item | Roadmap issue |
|---|---|
| Marks / clean tables / note_written | W1-04, W1-06, W2-01 |
| GPU detile + texture watch | W2-04 (and W1-08 NEON CPU fallback) |
| Parallel encode / async / CONCURRENT_RUN | W3-02, W3-03, W1-01 residency |
| `unaccounted_union` / flight waits | W2-02 unlocked submit, W1-03 timer handoff |

This document does not open issues or change defaults; it records where the idle GPU can absorb work **from the code as it exists**, and what must stay CPU-side under fail-closed rules.
