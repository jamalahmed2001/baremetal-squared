# Blocky / dark sampled textures • code audit (read-only) • 2026-12-29

Scope: every host path that can make a **sampled** texture resolve to wrong, coarse, or dark content. No builds, no game runs. Companion visual classes: magenta terrain RGB≈(91,1,71) (`docs/audit-20261228/evening/p420.jpg`, `p786.jpg`); blocky/dark deck and road (`p61.jpg`, `p640.jpg` — no `magenta_band` in the checker). Related notes: [`audit-remaining-visuals.md`](audit-remaining-visuals.md), [`gpu-offload-plan.md`](gpu-offload-plan.md), [`outfit-notes.md`](outfit-notes.md).

**Known failure mode:** a verified-but-inert readiness API. `sample_mip_content` / `sample_entry_ready` are unit-tested; magenta returns whenever a live bind samples before those checks force upload/mirror for the **live** pool generation. `BAREMETAL_SAMPLE_READY` (on unless `0`) wires heap readiness; mip-content follow-up still only runs on `Title::keep_named`, and only for base mip 0.

Transferable fixes only: no hardcoded hashes, no per-scene values, no colour clamps.

---

## Path table

| # | Path | Symbol / file | Can produce observed blocky / dark? | Confirm | Refute |
|---|---|---|---|---|---|
| 1 | Drop top mips on large sampled 2D | `drop_top_mip_levels`, `dropped_levels` (`textures.rs`); presets/`gate.sh` set `BAREMETAL_TEXTURE_DROP_TOP_MIP=1` | **Yes — blocky/coarse.** Host omits title mip 0 (side ≥1024) or 0+1 (`=2`, side ≥4096). Implicit LOD samples the next kept level; explicit LOD and texel fetches see the smaller texture. | Run with `DROP_TOP_MIP` unset vs `=1` on same shoreline/road capture; `PASSTEX` / flow lines show `dropped=N`; close deck/road looks sharper when unset. | Defect unchanged with `DROP_TOP_MIP` unset; or only magenta (91,1,71) with no coarseness. |
| 2 | Trim unmapped leading fine mips | `unmapped_leading_mips`, `upgrade_trimmed_textures` (`textures.rs`); `host_min_lod` + `BAREMETAL_TEXTURE_TRIMMED_LOD` (`descriptors.rs`) | **Yes — blocky until upgrade.** Streamed terrain maps coarse pages first; host creates without fine levels. `TRIMMED_LOD` (on unless `0`) shifts MinLOD when the SRV’s first title mip was trimmed; `=0` keeps the original clamp (wrong blur). | Trace `upgrade_trimmed_textures` / pool-gen bumps while fine pages map; before/after present of same road with trim active. | Defect on textures with all mips mapped from creation; or `TRIMMED_LOD=0` worsens and `=1` does not affect the shot. |
| 3 | Heap sample readiness / pending mirror | `NativeHeap::sample_entry_ready`, `pending_mirror` (`list.rs`); `Title::ensure_sample_entry_ready` / `ensure_sample_ready_lists` (`textures.rs`); `NativeHost::ensure_sample_entry_ready` / `ensure_sample_ready_span` (`host.rs`); `BAREMETAL_SAMPLE_READY` | **Yes — magenta and dark.** Pending mirror for gen ≤ live → Alias; shown but unmirrored → Upload. Empty/unuploaded host texels read as magenta (91,1,71) or black. Remirror calls host span only (no mip follow-up). | Log `sample-entry-ready: not-ready samples forced before draw`; `forced_mirror` / `upload_attached` rise on magenta frames; `BAREMETAL_SAMPLE_READY=0` worsens magenta. | Magenta with readiness on and counters stuck at 0 on shoreline gameplay; present PNG after wiring still has magenta clusters. |
| 4 | Per-mip content readiness (live pool gen) | `sample_mip_content`, `sample_mip_content_of`, `ensure_sample_mip_content` (`textures.rs`); `Tracked::uploaded_mips` | **Yes — magenta / dark / sticky coarse.** Fail-closed Upload when mip bit clear; Alias when `pool_alias_gen != live`; Dependency for GPU producers. **Gap:** `ensure_sample_mip_content` hardcodes `MIP = 0` only; remirror path never calls it (only `keep_named` → `ensure_sample_ready_lists`). | `sample-mip-content: not-ready mips…` with `upload`/`alias`; `uploaded_mips` clear on terrain keys while draw samples; Alias when `refresh_pool_aliases` lags. | Counters fire and magenta gone on fresh boat/yard PNG; or defect only on non-zero explicit LOD with mip 0 already uploaded. |
| 5 | Scanner rate limit / late dirty detect | `start_scanner` → `scan_round`, `scan_rate`, `scan_pace` (`textures.rs`); `BAREMETAL_TEXTURE_SCAN_MBPS` (default **300**); `write_watch` baselines | **Yes — stale, dark, or magenta.** Non-hot writes wait one full scan of watched bytes ÷ rate. Unread/unuploaded bytes → magenta; old bytes → wrong/dark. | `BAREMETAL_TRACE_STALE` / scanner round ms; `SCAN_MBPS=0` clears lagging deck/road; `texture scanner` lines show long rounds vs watched GiB. | Defect identical at `SCAN_MBPS=0` with probes catching the same keys every submission. |
| 6 | Probe budgets leave streamed textures cold | `PROBE_BUDGET` (2 ms), `MIN_SYNC_HOT` (32), `WHOLE_BUDGET` (8 MiB), glyph budgets (`textures.rs`); `BAREMETAL_PROBE_PER_FRAME` | **Yes — delayed fine content → coarse/stale look.** Hot/blank probes rotate; under budget a streamed mip rewrite waits for scanner. | `BAREMETAL_TRACE_TEXTURE_SYNC=1`: high hot count, low probes/submission; raising budget or `PROBE_PER_FRAME` timing correlates with sharper road. | Whole-read / sync lines show the textured keys uploaded every frame while the shot stays blocky. |
| 7 | CPU / GPU detile format and tiling mode | CPU: `detile_changed`, `build_detile_plan`, `to_host`, `Layout::detile` (`textures.rs` + `baremetal-formats`); GPU: `detile_2d`, XOR modes S_X/D_X/Z_X (`baremetal-metal/src/detile.rs`); skip via `dropped_levels` | **Yes — blocky scramble or dark.** Wrong swizzle/XOR or refused `addressable` layout leaves zeros / tiled noise. GPU plan returns `None` → CPU NEON; B4G4R4A4 rotate (format 115). Thick/linear/unsupported fall off GPU path. | Host dump vs title memory after detile (unit already compares GPU vs CPU); visual tile-sized blocks that do **not** sharpen when `DROP_TOP_MIP` is off. | GPU/CPU detile tests green for that swizzle; PASSTEX content matches title after upload. |
| 8 | Subresource sync / write-watch partial upload | `BAREMETAL_TEXTURE_SUBRESOURCE_SYNC` (`textures/subresource.rs`); `BAREMETAL_TEXTURE_WRITE_WATCH` | **Possible — patchy dark/stale.** Only changed mips/slices hash+upload; missed dirty rows stay previous/zero until scanner. | Switch off (`SUBRESOURCE_SYNC=0`) or write-watch `check` overlap; patchy road clears when whole-texture sync runs. | Defect unchanged with both off / whole sync. |
| 9 | Host texture byte budget eviction | `BAREMETAL_METAL_TEXTURE_BUDGET_MB`; `Title::keep_to_budget`, `budget.lru` (`textures.rs`); optional `BAREMETAL_COLD_HEAP_EVICT` | **Yes — dark / null / placeholder.** Evicted SRV → null or unrealized sample until re-upload. `TEXTURE_KEEP_PLACED_SRV` (off) can leave a gap when replacement is not ready. | `host texture copies:` line under `TRACE_TEXTURE_SYNC`; budget set in run; dark regions coincide with eviction / rematerialize. | Budget unset and `live` under limit while dark/blocky remains. |
| 10 | GPU copy into dropped/trimmed host mip | `full_levels`, glue copy paths; `DROP_TOP_MIP` interaction ([`outfit-notes.md`](outfit-notes.md)) | **Yes — dark (black face / black material).** Copy names title level 0 the host lacks → skipped; host keeps zeros or prior garment. | Default log “GPU copy names a level the host texture was made without”; `full_levels` remake then correct. | Only world albedo (no GPU bake copy) shows the defect. |
| 11 | Magenta diagnostic fill (not gameplay heap) | `BAREMETAL_MAGENTA` (`textures.rs` create path) | **No for terrain heap samples.** Fills **new render targets**, not streamed SRV heap content. | — | Magenta terrain with switch unset (audit evening shots). |

---

## Ranked top 2 (by evidence)

### 1. Coarse host mips: `BAREMETAL_TEXTURE_DROP_TOP_MIP` (+ unmapped leading trim)

**Why first for “blocky”:** Best-picture preset and `tools/macos/gate.sh` force `BAREMETAL_TEXTURE_DROP_TOP_MIP=1`. Docs state close-up sampling becomes blurrier/coarser on every sampled 2D ≥1024. Audit `p61.jpg` / `p640.jpg` show deck/road high-frequency blockiness **without** magenta bands — matches intentional mip drop, not empty magenta texels. `unmapped_leading_mips` adds the same look while streaming maps coarse pages first.

**Minimal transferable fix direction:** Treat drop/trim as a memory knob that must keep **sampling LOD honest**: when levels are omitted, always map title LOD → host LOD (`host_level` / `host_min_lod` / `TEXTURE_TRIMMED_LOD` on) and prefer upgrading trimmed textures as soon as fine pages map (`upgrade_trimmed_textures`), not colour clamps or per-texture allowlists. If picture quality is the goal on machines that can hold the set, default `DROP_TOP_MIP` off (or gate only on measured host pressure), transferable to every large sampled texture.

**Capture that confirms:** Same gameplay beat (deck `p61`-class, road `p640`-class) with `BAREMETAL_TEXTURE_DROP_TOP_MIP` unset vs `=1`, plus one `PASSTEX`/`dropped=` line for a large albedo. Blockiness tracks the switch → confirmed. Unchanged with unset → look elsewhere (paths 3–5).

### 2. Content not ready for live pool generation (scanner + inert/partial readiness)

**Why second (and #1 for magenta):** Mission defect: frames sample heap textures whose content is not present for the live pool generation → bytes read as magenta (91,1,71) (`p420.jpg`). Scanner default 300 MiB/s delays dirty → upload. `sample_entry_ready` is wired on remirror + `keep_named`, but **`ensure_sample_mip_content` only runs from `Title::ensure_sample_entry_ready`, only for mip 0**, while remirror’s `ensure_sample_ready_span` never consults `uploaded_mips` / alias gen. Same inert-API shape as Marks: tests green, draw still samples incomplete content.

**Minimal transferable fix direction:** Fail closed on every sampled bind before encode: call `sample_mip_content_of` for the **requested** mip (not only 0) on the same indices as `ensure_sample_ready_span` / bindless heap walks; on Upload/Alias queue `unloaded` + remirror so the commit’s upload round completes first. Keep scanner/probes as discovery only — readiness must not depend on `SCAN_MBPS`. No clamps, no hash lists.

**Capture that confirms:** Shoreline/yard gameplay present after wiring (not letterboxed white). Expect 0 near-magenta clusters and rising `sample-mip-content` upload/alias counters on a warm load; A/B `BAREMETAL_SAMPLE_READY=0` restores magenta. `TRACE_TEXTURE_SYNC` + `TRACE_STALE` show uploads attached before the draw that previously sampled empty.

---

## Switches quick reference

| Switch | Default | Role in wrong/coarse/dark samples |
|---|---|---|
| `BAREMETAL_TEXTURE_DROP_TOP_MIP` | unset (off); **on in best-picture / gate** | Coarse host levels for large sampled 2D |
| `BAREMETAL_TEXTURE_TRIMMED_LOD` | on unless `0` | Adjusts MinLOD after trim; `0` keeps wrong clamp |
| `BAREMETAL_SAMPLE_READY` | on unless `0` | Heap (and Title mip-0) readiness before sync |
| `BAREMETAL_TEXTURE_SCAN_MBPS` | 300 | Caps scanner; raises stale window |
| `BAREMETAL_TEXTURE_SUBRESOURCE_SYNC` | on unless `0` | Partial mip/slice upload |
| `BAREMETAL_TEXTURE_WRITE_WATCH` | `1` | Dirty rows from completed writes; else scanner |
| `BAREMETAL_METAL_TEXTURE_BUDGET_MB` | unset (off) | LRU eviction → missing/dark samples |
| `BAREMETAL_TEXTURE_KEEP_PLACED_SRV` | off | Gap until replacement ready when on |
| `BAREMETAL_PROBE_PER_FRAME` | off | Shares probe budget per present |
| `BAREMETAL_MAGENTA` | off | RT diagnostic only — not terrain heap |

---

## Evidence already on disk (no new run)

| Artifact | What it shows |
|---|---|
| `evening/p420.jpg`, `p786.jpg` | Magenta terrain bands (91,1,71) — path 3/4/5 class |
| `evening/p61.jpg`, `p640.jpg` | Deck/road blocky HF; no magenta_band — path 1/2 class |
| `p1-boat-postready` / `p1-intro-healON3` presents | Post-ready but ~90% white letterbox — **not** a terrain proof |
| Code: `ensure_sample_mip_content` `const MIP: u32 = 0` | Mip model incomplete for non-base samples |
| Code: remirror → `ensure_sample_ready_span` only | Heap Alias/Upload without `uploaded_mips` / alias-gen check |

---

## Out of scope / do not “fix”

- Colour clamping or rewriting magenta/dark texels in shaders or present.
- Per-texture hash allowlists or scene-specific LOD overrides.
- Running the game or touching the GPU from this audit worker.
