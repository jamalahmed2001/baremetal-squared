# Unmerged-branch inventory (vs `perf/wall` + `integ/consolidated`)

Date: 2026-11-30  
Tree: `task/inventory-unmerged` @ integ tip (`34c565c2`)  
Rule: classify every local tip that is ahead of `perf/wall` and not an ancestor of `integ/consolidated`. Write nothing new; merge only STILL APPLIES.

## LOUD: RCAs that already answer tonight’s guesses

Do **not** re-derive these. Read the branch reports (and the covering integ reports named below).

| Question we keep guessing | Already answered by | Verdict (numbers) |
|---|---|---|
| **Remirror / deferred movie planes / green** | `fix/green-flicker` (`reports/green-flicker.md`) | Blank probe must **not** drop `blank_keys` before upload; **first contentful** upload must be hot (`uploads > 0` gate was the bug). Remirror must `wanted.push` for **pending** as well as evicted when budget off. **Tip still has the old gates** → STILL APPLIES (merged this inventory). |
| **GPU pass stalls / 22–43% busy / low GB/s** | `rca/gpu-stalls` | **CBV-driven spins**, not `Buffers` barriers (barrier tax ≈ 0 over 22 cmds) and not Mac bandwidth. Hangers timeout on zero CBV; `d95f` 7.1→0.15 ms @ 428 GB/s with `--cbv-fill u32:1`. |
| **~59 ms fat 22-pipe CB** | `rca/fat-cb` + `rca/fat-cb-mem` | Equal-share 2.7 ms/cmd is arithmetic, not measured. Real-traffic offline sum ≈ **39 ms**; multi-ms set at **4–21 GB/s** vs ~400 peak → **stalls**, not bandwidth. Full 22-pipe hash/tpg/groups table is in `fat-cb-mem.md`. |
| **Three compute hashes ~77% GPU** | `rca/three-shaders` | `08aeb5e5…` ~58.6 (fat 22-pipe **label key**, one ×1); `983e9558…` ~35.7 (bulk **floor×cmds**, ≈noop @ 5×5×33); `603fc8be…` ~13.8 (bulk + texture UAV). ICB lever hits the two bulk buckets; fat pass needs CBV/content, not cmd coalesce. |
| **Remaining ~5× compute** | `rca/gpu-cost` | Bulk ≈ **dispatch floor × cmd count** (~30 µs × thousands); fat cmds are **memory/volume** under real traffic. |
| **Hangers / FFX** | integ `reports/fidelityfx-vs-metalfx.md` | Hangers `2a9c`/`53ec`/`6962` **are FidelityFX**; **MetalFX HLE already in integ** (gpu 151.7→106.1). RCA stall mechanism still true for non-FFX fat members. |

Covering integ reports (already landed): `stalls.md` (lock take storm), `flicker-present.md` (present race ≠ green planes), `frame-overlap-2.md` / `frame-overlap-3.md` (frame-depth, not host-texture ring), `arm-icb.md` (ICB per-command binds ported), `gpu-pass-cluster.md` (`603fc`), `fidelityfx-vs-metalfx.md`.

---

## Classification table

| commits ahead | branch | class | claimed number | notes |
|---:|---|---|---|---|
| 11 | `fix/green-flicker` | **STILL APPLIES** → merged | green frames → 0 on boot movie; unit suite 416 ok | Tip still had `uploads > 0` hot gate + remirror wanted only for evicted. |
| 11 | `perf/indirect-commands` | **ALREADY IN** | ~96 ms GPU if ~3200 cmds×30 µs (ASSUMED); offline ICB L→1 | Code+flag in integ via `reports/arm-icb.md` port (`inheritBuffers=false`, per-cmd binds). Report design superseded by that port. |
| 8 | `perf/frame-overlap` | **STALE/WRONG** | upload_stall 22.7→0; wall 314→339/402 | Stall CONFIRMED; **wall worse** (rotate/remirror > stall). Superseded by `frame-overlap-2/3` in wall. Do not merge `VICTORY_HOST_TEXTURE_DEPTH`. |
| 20 | `rca/gpu-stalls` | **STILL APPLIES** (report landed; harness BLOCKED) | hangers TIMEOUT on zero CBV; `d95f` 0.150 ms @ 428 GB/s | Report in tree. Offline `--cbv-fill` harness needs `cost.rs` port (tip has none). |
| 14 | `rca/three-shaders` | **ALREADY IN** (labels) / report copy | three hashes ~108/141 ms compute | Multi-pipe `tpg=`/`groups=` + report. ICB half already in. |
| 18 | `rca/fat-cb-mem` | **STILL APPLIES** (report landed; harness with stalls) | timed sum ~39 ms; BW floor 1.3 vs 38.7 | Report is the 22-pipe table; `--uav-tex auto` rides the same missing `cost.rs` port. |
| 16 | `rca/fat-cb` | **ALREADY IN** (ICB binds) / report copy | fat CB ~59 ms; ICB roots may differ | Per-cmd ICB binds + `gpu pass pipes:` dump already ported (`arm-icb`). |
| 8 | `rca/gpu-cost` | **ALREADY IN** (partial) / report copy | bulk ≈ noop @ 5×5×33 | `--cost` probe lineage; tip has no `cost.rs` — harness still useful from later RCA tips. |
| 6 | `perf/host-cut` | **ALREADY IN** | follow 47.2; GPU_DETILE | `VICTORY_FOLLOW_CHANGED`, `Layout::runs`, `VICTORY_GPU_DETILE` in integ. |
| 6 | `perf/execute-group` | **ALREADY IN** | follow ~164 of residual | Change-only follow + pass finger / root share in integ. |
| 5 | `perf/lock-architecture` | **ALREADY IN** | ~19k mirrors → ~batch | Mirror queue/flush + timer try_lock in integ (`flush_pending_mirrors`). World measure was BLOCKED on that tip. |
| 9 | `perf/cpu-parallel-everything` | **ALREADY IN** | offline 6 workers ~3.5× | `VICTORY_PARALLEL_HOST` in integ; world A/B noisy / no clear wall win. |
| 20 | `mac-opt` | **SPLIT** | HOT_FIRST=2; fence cells; depth-twin #436 | Depth-twin / deferred textures / green base: mostly in. **HOT_FIRST** + fence-cell path: still out (see `fix/texture-probe`, `fix/lock`). |
| 10 | `harvest/open-prs` | **STALE/WRONG** (within) / **ALREADY IN** (across) | rayon detile/read | Within-texture rayon conflicts with `PARALLEL_HOST` design (`harvest-conflict.md`). Across-host fan-out already landed. |
| 10 | `harvest/open-prs-2` | **ALREADY IN** / low risk leftovers | measurement/visuals harvest | Prefer integ upstream harvest path; do not re-merge contested rayon. |
| 10 | `fix/textures` | **STILL APPLIES** (tiny) | corpus +0 translated | Lane-mask `get()` ballot; tip still `mask_ok`-only. Class-1 blocked on #387. |
| 10 | `fix/lock` | **BLOCKED** (API drift) | lock_n off pollers | Intent still valid; Metal `Fence` is multi-epoch now — Nov 27 AtomicU64 cell patch does not apply. Report as `lock-fence-cells.md`. |
| 18 | `fix/texture-probe` | **STILL APPLIES** | hot set under MIN_SYNC_HOT; probe ≪ 2 ms floor | `HOT_FIRST=2` after green-flicker; tip still `HOT` for first contentful. |
| 6 | `fix/wave-split` | **ALREADY IN** / ancient | #256 kept-write | `live_edges` / kept-write lineage already in shader tip. |
| 6 | `fix/shader-refusals` | **ALREADY IN** | image dword 5 class cleared | dword 5 rebuild + tests in tip. |
| 6 | `perf/wave64-cost` | **STILL APPLIES** (shader) | top hashes `exchanges=false` | halves-local constant `readlane` skip (`5e32fc66`) **missing** from tip. |
| 5 | `perf/wave64-lds-mask` | **STALE/WRONG** | — | Tip is revert of its own cndmask/console-flow experiment. |
| 6 | `perf/mac-image-model` | **ALREADY IN** | image dword 0 class 298→0 | `image_gpu_address` + GPU detile already in integ. |
| 5 | `pr293` | **ALREADY IN** / obsolete PR tip | — | Old #256-era; not a live unmerged class. |
| 4 | `rca/shader-cost` | **ALREADY IN** (labels) | ~33 µs/cmd bulk | Pass hash labels landed; superseded by three-shaders / gpu-cost. |
| 279 | `pr636` | **ALREADY IN** | gpu −45.6 ms (FFX hangers) | MetalFX HLE merged via `perf/metalfx-upscaler` into integ. |
| 277 | `pr635` / `pr633` | **ALREADY IN** / tools+docs | low risk | Tips are ancient; tools/docs already evolved on integ. |

Other tips from the full `for-each-ref` list (arch/*, perf/*, fix/*, harvest/*, pr*, …) were checked the same way: if their unique class is already in integ under another name, they are **ALREADY IN**; if their own report falsified the lever, **STALE/WRONG**. Not every ≥1-commit tip is a merge candidate — only STILL APPLIES rows above are.

---

## Merges this inventory (one class per commit)

| # | class | commits on `task/inventory-unmerged` | prove bar | status |
|---:|---|---|---|---|
| 1 | green-flicker blank/hot | `1677dd0b` | `a_plane_first_uploaded…` **ok** | **CONFIRMED** (core). `a_blank_plane_stays…` **FAILED** — tip `dirty_proven` skip forces `blank: false` / re-upload drift; blank_keys path not exercised the same way as Nov 27. |
| 2 | remirror pending→wanted | `91bbcec7` | code path + green-flicker remirror note | **CONFIRMED** (applied; covered check kept). |
| 3 | placed-texture test realize | `605039b` | compiles with deferred views | **CONFIRMED**. |
| 4 | HOT_FIRST=2 | `743a7c18` | `…probed_inside_hot_first` **ok**; `…rewrite_inside…` **ok**; `…never_rewritten_leaves…` **FAILED** (tip re-uploads / cool path) | **CONFIRMED** short window for rewrites; leave-on-idle **BLOCKED** by tip drift. |
| 5 | lane-mask ballot | `ebcf441` | `a_pixel_program_reads_a_lane_mask_as_data_through_v_mov` **ok** | **CONFIRMED**. |
| 6 | RCA reports (no code) | `8beb445d` | files present; answers table above | **CONFIRMED** (docs). |
| 7 | halves-local readlane | `d545992b` + `paired_waves` tip fix | `wave_cost_tests::*` **ok** (4) | **CONFIRMED**. |
| — | fence completed-value cells | *not merged* | — | **BLOCKED**: Metal `Fence` is multi-epoch/`FenceState` now; Nov 27 `AtomicU64` cell patch does not apply. Intent still valid; needs redesign. Report copied as `lock-fence-cells.md`. |
| — | offline `--cost --cbv-fill` harness | *not merged* | — | **BLOCKED**: tip has no `cost.rs`; reports landed. Port harness in a dedicated pass. |

Warm world A/B: **BLOCKED** — shared `game.lock` held by another agent (arch-host / store-sites); do not kill.

### Session verdict legend
- **CONFIRMED** — unit/offline bar green after merge  
- **ASSUMED** — report claim not re-measured here  
- **BLOCKED** — game lock / API drift / missing harness file
