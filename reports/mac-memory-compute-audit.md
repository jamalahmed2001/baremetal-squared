# Mac memory and compute audit

Branch: `perf/mac-memory-audit` (from `vibe/console-budget-footprint-639`)  
Constraint: pixel-identical frames (`VICTORY_SHOTS`); full textures (no `DROP_TOP_MIP`).  
Numbers only: ms, MB/GB, counts, hashes of host state — no game bytes.

## Measured shape to explain (given; run 376 world medians)

| Side | Term | Value |
|---|---|---:|
| CPU | wall / lock_held / execute | 374 / 278 / 132 ms |
| CPU | prep (remirror 37 + mirror 23) | 59 ms |
| CPU | sync (sync_prepare + hold_sync) | 147 ms |
| CPU | follow / backend / hold_submit | 48 / 15 / 97 ms |
| CPU | mirrors / table_entries_skipped / cmds | 105 080 / 732 399 / ~10 200 |
| GPU | gpu / fat compute | 165 ms / 58 ms over 22 cmds |
| MEM | IOAccelerator / untagged VM_ALLOCATE | ~3.8 GB / ~6.5 GB (~100k regions) |
| MEM | host texture copies / distinct / budget | ~4.0 GB / ~2.4 GB / 7776 MiB Series S |

---

## Ranked by predicted / measured ms saved

| Rank | Lever | Predicted cut | Status on this tip | Picture risk |
|---:|---|---:|---|---|
| 1 | Stitch/title pool VM coalesce (#639) | wall / lock thrash from ~80–100k regions; expect untagged regions → run count | **Code landed** (`89825d74`…`ae69f2c7`); world remeasure below | None (alias bytes unchanged) |
| 2 | Texture sync change-only (L2) | most of **147 ms** when dirty ≪ bound | **Flag off** — store-hook ~3 ns but incomplete instrumentation glitched frames | High without dual-gate + SHOTS |
| 3 | Persistent / dirty descriptor remirror (L3) | remirror share of **~37 ms** prep (offline checks 532k → ~40k) | **Flag off** (`VICTORY_PERSISTENT_DESC`); same dirty oracle | High (same miss class as L2) |
| 4 | Follow-changed (L1) | **~60–120 ms** of follow/execute | Already on tip as `VICTORY_FOLLOW_CHANGED` (default on) | Low if fail-open on overflow |
| 5 | Fat PER-BYTE compute | **0 ms host**; GPU 58 ms is title bandwidth | **No win** without changing work the title asked for | N/A |
| 6 | Dirty-range O(log) check | ≪1 ms when L2/L3 on | **Landed here** (same semantics) | None |
| 7 | Frame-time span/sync counters | 0 ms (diagnostics) | **Landed here** | None |

---

## 1. Title memory → GPU memory

### Allocated / copied today

| Kind | Mechanism | Copy? |
|---|---|---|
| Pool buffers | `wrap_title_memory` / NoCopy Shared over pool `base` | No |
| Gapless mapped title VA spans | Prefer `wrap_title_memory` (`pieces=0`) | No |
| Multi-run / gapped spans | `Stitch` = `mach_vm_allocate` + `mach_vm_remap` SHARE per coalesced pool run, then NoCopy | No byte copy; VA aliases |
| Sampled textures | Independent Shared `MTLTexture`; CPU detile + `replaceRegion` | **Yes** — every changed texture |
| RT / depth / GPU-written | Host texture is GPU-owned | No title→host fill |
| Descriptor heaps | Fresh Shared `MTLBuffer` of 24-byte IR entries | Metadata mirror only |

`Tracked.host_bytes` / budget (`VICTORY_METAL_TEXTURE_BUDGET_MB=4348` world) bound IOAccelerator. Distinct title staging ≪ copies when many placed views overlap one pool origin (`identical_copy` / covered give-up already share some).

### Mac-optimal form

Unified memory, **one owner**: wrap each pool once; buffers bind pool+offset; spans prefer title wrap else few coalesced remaps; **one** `MTLTexture` per distinct physical range; detile via compute reading the wrapped pool (future) instead of CPU staging round-trips. GFX10 swizzle ≠ Metal — sampled textures still need a detile somewhere.

### Is every copy necessary?

- **Necessary:** sampled tiled → Metal linear/host layout.
- **Not byte-necessary:** duplicate host textures over the same pool origin/layout (partially fixed); per-page Stitch remaps (fixed by coalesce); gapless title VA that still Stitched (fixed by wrap prefer).

### Measured win

| | |
|---|---|
| Offline | Unit: 4 pages / 2 runs → 2 pieces; 64-page contiguous Stitch → ≤2 VM regions; gapless wrap → `pieces=0` |
| World | **Remeasure** of untagged region count after coalesce: see §5 / harness section |

---

## 2. Texture work (`sync_prepare` + `hold_sync` ≈ 147 ms)

### Re-done every frame

`Job::read` always **re-reads and re-hashes** full staging; only detile/upload gates on `last != hash`. Probes + `WHOLE_EVERY` still enqueue jobs for hot/blank/stable textures. Scanner can mark dirty from a later whole hash.

New counters (`VICTORY_TRACE_FRAME_TIME=1`): `sync_unchanged` / `sync_unchanged_bytes` vs `sync_changed` / `sync_changed_bytes` — quantify how much of the 147 ms is read+hash of textures that did not change.

### Mac-optimal form

Dirty oracle (store-hook, ~3 ns when armed) → sync only dirty / unloaded / unwatched keys; fail open on overflow. Prefer page-granular detile later.

### Why L2 glitched (do not repeat)

`VICTORY_CHANGE_PROPORTIONAL` + store-hook disables `mprotect`. A title store that never calls `rt_note_store*` leaves the page clean → `skip_clean_texture` → GPU keeps old texels. Miss classes: stale lifted `rt.h` inlines, incomplete mask/string/atomic hooks. **Rule:** a skip that changes a `VICTORY_SHOTS` frame is a bug. Dual-gate (dirty ∨ probe/scanner confirm) reduces but does not eliminate probe-invisible + hook-miss writes — keep flag **off** until SHOTS pass.

### Measured win

| | |
|---|---|
| This tip | **No default-path win** (L2 off). O(log) dirty-range helper only helps when the flag is on. |
| Predicted if L2 proven | Most of 147 ms when dirty ≪ bound (offline ceiling ~90% at 1/10 keys dirty) |

---

## 3. Descriptors (105k mirrors / 732k skipped / 5.8k draws)

### Allocated / copied / re-work

Mac cannot index title RDNA records. Each live slot → 24-byte IR entry in an `MTLBuffer`. Every kept draw/dispatch remirrors bound tables; `mirrors` counts actual rewrites (~title ring churn ~40–94k stores/frame + stamp invalidations — **not** 1:1 with draws). `table_entries_skipped` is intra-submit `clean_tables` (same span certified earlier in the execute) — resets every preparation.

### Mac-optimal form

Persistent host IR for the heap lifetime; update only pages the title wrote (`VICTORY_PERSISTENT_DESC` + store-hook). Offline: checks 532k → ~40k (~7.5%); mirror **count** stays ≈ write count.

### Measured win

| | |
|---|---|
| Default path | Stamp/`mirror_current` + `VICTORY_PREP_REUSE` (default on) already skip many no-ops |
| L3 | **Flag off** — same dirty-oracle risk as L2; do not enable without SHOTS |
| Predicted | ~30 ms prep if dirty remirror proven |

---

## 4. GPU memory traffic (fat PER-BYTE, 58 ms / 22 cmds)

### What they read

Large `groups=` compute with real heap SRV/UAV footprints (H2 / volume class). Offline `--cost` uses scratch/zero user-data → body ≈ no-op at the same group shape (~100× cheaper). In-game the same PSO streams real working-set bytes through converted views — bandwidth-bound; ICB coalesce targets the **bulk ~30 µs floor**, not these fat cmds.

### Mac-optimal form

Cannot invent bandwidth the title requests. Unified memory already removes host↔GPU copies for **buffers**. Next: name fat hashes + `groups=` + bound sizes (`VICTORY_TRACE_GPU_PASSES`); verify CBV/roots before shrinking work; do not expect Wave64-without-WaveSize64 or ICB to move the 58 ms term.

### Measured win

**No win** on this tip without changing the picture or the title's dispatch sizes.

---

## 5. Mach VM regions (~100k untagged)

### What creates them

Pre-coalesce: `Stitch` one `mach_vm_remap` **per 64 KiB title page** inside multi-run arena spans (`PoolTable::resolve` refuses non-adjacent mappings → Stitch path). ≈73 KB/region.

Also: title pool maps historically one `mach_vm_map` per page (HLE); now adjacent same-pool READ_WRITE extends one region.

### Share / coalesce (landed)

| Layer | Rule |
|---|---|
| Prefer wrap | Gapless + mapped title VA → `pieces=0` |
| Stitch | One remap per contiguous same-pool run (`coalesce_span_pieces`) |
| HLE maps | `extend_adjacent` one `mach_vm_map` |
| PoolTable | `mapped` joins pred/succ into runs |

### Safe split when the title changes one page

Split only the touched subrange (`Inner::cut` / HLE unmap-protect-decommit); leave neighbours as separate runs; rebuild affected Stitch when `covering` layout changes; retire old buffer until GPU done. No observer event for untouched sides.

### Measured win

| Phase | Before (372/373) | After coalesce (this tip) |
|---|---|---|
| World untagged VM_ALLOCATE | 6189–6361 MB / 80–87k regions | **see harness** |
| Expect | — | `pieces` ≈ run count; regions no longer scale with streamed title pages |

New counters: `span_wraps`, `span_stitches`, `span_pieces` under `VICTORY_TRACE_FRAME_TIME=1`.

---

## Harness notes

- Build: arm64 `cargo build --release -j6 -p victory` (no `--target`).
- Env: source `runs/victory-manual.env`; `VICTORY_METAL_TEXTURE_BUDGET_MB=4348`; `VICTORY_TRACE_FRAME_TIME=1`; `VICTORY_TRACE_MEMORY=10`; no `DROP_TOP_MIP`.
- Run: `/usr/bin/lockf -k /tmp/victory-game.lock` + headless `--seconds 330` (5.5 min).
- Compare: world medians for wall/sync/prep/mirrors; `vmmap` untagged region count; new span/sync counters.

## Commits on this branch (audit delta)

1. `gpu: frame-time counters for span wraps and sync unchanged` — diagnostics only.
2. `gpu: O(log) dirty-page range check` — same skip semantics when L2/L3 flags on.
3. This report.

Prior #639 coalesce commits are ancestors of `vibe/console-budget-footprint-639` and are prerequisites, not re-done here.
