# Aliasing / TAA / temporal history • audit (read-only) • 2026-12-29

Evidence only. No production edits. No builds. No game runs.
Sources: `crates/baremetal-loader/src/resolution.rs`, `crates/baremetal-gpu/src/native/{metalfx,host,textures,textures/write_watch,table_clean,root_words,selective_isa}.rs`, and the already-documented temporal cases in `docs/native-host-rendering.md` / `docs/native-host-shaders.md`.
Defects under audit: **aliasing** and **flickering shadows**. Related magenta-terrain note (heap sample readiness) is out of scope here except where the same remirror/generation machinery can also leave a temporal history a generation late.

## 1. What anti-aliasing / upscaling the title uses, and how the port patches it

The title does not ship a separate MSAA path as the primary edge filter. It renders below output size and temporally upscales:

| Kind | Picker return | Chain | Default scale |
|---|---|---|---|
| Title's own **TAAU** | `6` | Pre-pass `193dfd6c2b0480dd` → temporal upscale `c77856cbc8c1e306` (colour / depth / motion / dual history UAVs); resolve sibling documented as Performance TAA `77e145c1726c0912` | Scale at object `+0x90`, written `2/3` (`0x3f2aaaab`) at title `+0x28f1e78` |
| **FidelityFX** (FSR) | `7` | ~20-pass chain headed by `a5c970cce63a623f` (colour/depth/motion) → output `39ef10815cb825a0`; constants root CBV 3 (jitter `+0x18`, reset `+0x48`) | Series X multiplies by 1.0; Series S by 2/3 |
| Series default | Picker at `+0x7e93f0` | Returns `6` unless Series-S flag path selects `7` | Render size = output × scale via upscaler `+0x50` method |

Boot resolution patches live in `baremetal-loader::resolution` (`Requested::groups` → `apply_requested`). Each site is compared byte-for-byte first and left alone on mismatch (another build).

| Switch | Site / symbol | What it does |
|---|---|---|
| `BAREMETAL_OUTPUT=<w>x<h>` | `OUTPUT` @ `+0x224352b` (`output_code`) | Forces settings size (`+0x204/+0x208`) through the screen-size setter; everything that reads settings (device params, render size) sees it |
| same, when not 3840×2160 | `POOL_CHECK` @ `+0x247af25` (`pool_check_code`) | Replaces `jbe`+`int3` leftover-pool check with `jmp` (4K-sized 64 MB back-buffer pool otherwise traps at 1080p) |
| `BAREMETAL_RENDER_SCALE=<0.5..1.0>` | `OWN_SCALE` @ `+0x28f1e78` (`own_scale_code`) | Replaces the title's own upscaler `mov dword [rcx+90h], 2/3` constant (FidelityFX scale is **not** patched here; `BAREMETAL_FFX_SCALE` was deliberately left out — jitter phase count collapsed at 0.5) |
| `BAREMETAL_UPSCALER=<kind>` | `PICKER` @ `+0x7e93f0` (`picker_code`) | `mov eax, kind ; ret` — `6` / `7`; `9`/`9-check` map to picker `7`; `6-mfx`/`6-mfx-probe` map to picker `6` |

GPU-side influence (no title-byte patch; runs after the title's upscaler work):

| Mechanism | Symbol / switch | Influence |
|---|---|---|
| MetalFX replace / check | `metalfx::{mode,on,replaces}` via `BAREMETAL_UPSCALER=9\|9-check\|6-mfx\|6-mfx-check` | Reads title jitter/reset (or TAAU CBV words 12–13, cut 46, frame 47); replaces or compares the upscaler output |
| Capture-only | `BAREMETAL_PRESENT_INTERPOLATION=on\|check` with picker unset/`6`/`7` | Captures depth, motion, jitter, cut without replacing the chain |
| Root-constant width | `root_words::view_words` / `BYTES=256` | Extends the diagnostic root dump past the old 32-byte head so FidelityFX reset at `+0x48` is visible |
| Selective ISA denylist | `selective_isa::EXCLUDED_SHADERS` | Keeps TAAU (incl. prepass), motion-vector temporal reprojection, and RT/temporal siblings off the selective path |
| Remirror / sample-ready | `NativeHost::remirror_tables`, `ensure_sample_ready_span` | Table stamps, pool generation, and (when wired) sample-ready gates affect what TAA/denoiser binds see |

Lifted arm64 note (from `docs/recompiler.md`): without baking the same switches into the lift, the title can take the Series-S FidelityFX path even when Rosetta/`BAREMETAL_UPSCALER=6` expected TAAU — doubling internal work and changing which history/jitter contract is live.

## 2. Temporal angle: history textures through mirror / write-watch / remirror

TAAU and RTGI / screen-probe shadow denoisers keep **history textures the GPU writes** (UAV ping-pong, accumulation counters, material-class rejection). Those surfaces must stay GPU-owned across frames. The port's CPU mirror paths are built for title-RAM textures; history is the opposite contract.

### Flow (symbols)

| Stage | Symbol | What happens to a history UAV |
|---|---|---|
| Mark GPU-owned | `Title::gpu_written` / `gpu_owned_by_barrier` | Sets `Tracked.gpu_written`; clears hot/blank; releases scanner watch; host texture is the GPU's from then on |
| Pre-write first upload | `Title::load_before_gpu_writes` | Uploads still-unloaded UAV targets **before** the GPU write (avoids title zeros overwriting a filled history on the next sync) |
| Note which keys are written | `NativeHost::note_written` → `unordered_key` | Scans bound unordered-access views so `gpu_written` is applied to the right keys (memoized under `note_written_fast`) |
| Write-watch / scanner | `write_watch::{Audit,TextureState,GpuWrites}` | **Skips** `gpu_written` / `written_kind` textures (`Audit` overlap loop; probe eligibility). `GpuWrites::capture` only records `Copy` / `Fill` / `CopyTextureToBuffer` — **not** shader UAV stores — so history relies on the `gpu_written` flag, not write-watch hints |
| Descriptor remirror | `NativeHost::remirror_tables` / `remirror_cause` | Re-reads shader-visible heap records when stamps/deps move (`pool_gen`, `resources_epoch`, `spans_replaced`); clean tables skip via `CleanTables` |
| Budgeted remirror | `table_clean::RemirrorBudget` (default **1024** dirty entries/frame; `BAREMETAL_REMIRROR_BUDGET=0` disables) | Caps dirty remirrors; unfinished gaps stay dirty and resume next frame → a bind can remain on a **previous generation's** descriptor for one or more presents |
| Covered ping-pong | `CoveredHistory::{placed_over,exempt,record}` | Detects A↔B reverse displacements (temporal double-buffer). Wrong clear under `BAREMETAL_COVERED_CLEAR` nulls one live history while the other is sampled |
| Placed alias share | `Title::alias_placed` / `alias_placed_late` / `TextureInfo::shows_placed` | History often written as R32_UINT UAV and sampled as a differently-tiled / different-format view at the same address; a non-shared copy is filled only from title RAM (zeros) |
| CPU reclaim | `Title::cpu_wrote_texture` | Can clear `gpu_written` after Map/Unmap and re-arm watch — if fired on a live history, the scanner uploads title RAM over GPU content |

### How this yields aliasing and flickering shadows

| Failure mode | Mechanism | Visible effect |
|---|---|---|
| History nulled (covered clear / unshared placed view) | `CoveredHistory` or `alias_placed` leaves SRV on empty copy | TAA / screen-probe temporal resolve (`CS_ScreenProbes_TemporalResolve` / `sr_denoising` class) resets accumulation → **edge crawl (aliasing)** and **grainy / flickering indirect shadows** (already proven for stencil-class + R9G9B9E5 share bugs in `docs/native-host-rendering.md`) |
| History a generation late | `RemirrorBudget` defers dirty table slots; or `clean_tables` hit with stale stamp while pool/resources moved | Denoiser/TAA samples previous frame's wrong resource identity or null → one-frame lag, shimmer on motion |
| CPU overwrite of GPU history | Lost `gpu_written`, or `load_before_gpu_writes` missed, then sync/remirror uploads title zeros | Hard reset every N frames → flicker; edges never stabilize |
| Write-watch false path | Overflow restores scanning for covered textures (`write_watch` overflow path); GPU-written should still skip, but a wrongly cleared `gpu_written` re-enters probe/upload | Same as CPU overwrite |
| Jitter / cut mismatch | MetalFX or wrong upscaler kind vs lift; reset flag unread (old 32-byte root dump) | Temporal filter mis-aligned → persistent aliasing even with correct history pixels |

Double-buffering is first-class: `CoveredHistory::ping_pong` counts A→B→A pairs. Temporal history **must** keep both sides live; treating one as "covered stale" is the documented failure that blacked materials and zeroed bounce light.

## 3. Top 2 suspects

| Rank | Exact symbols | Why (transferable) | Minimal fix direction | Confirming capture (frame + nudge) |
|---|---|---|---|---|
| **1** | `CoveredHistory::placed_over` + covered-clear path on `Title` (`BAREMETAL_COVERED_CLEAR`); `Title::alias_placed` / `alias_placed_late` | Ping-pong history pairs and UAV/SRV format-split views are how TAAU and RTGI denoisers store prior frames. Clearing or non-sharing one side nulls history without a per-shader special case — same class already fixed once for screen-probe temporal resolve and material albedo | Fail closed: never clear a covered copy while either key is named by a live table as UAV or history SRV; ensure `shows_placed` share covers temporal history views regardless of tile mode/format (no colour clamp, no per-scene thresholds) | Still camera, two presents: `BAREMETAL_TRACE_PASSES=<dir>,<skip>,2` + `BAREMETAL_TRACE_PASSES_DUMP_EACH=1`. Dump the dual history UAVs / temporal-resolve targets. Nudge camera one pixel (or one input frame). **Confirm if:** history luma/accumulation collapses on the nudge frame while colour input is stable, or one of the two history textures is null/`mir=none` while its pair is live. A/B with `BAREMETAL_COVERED_CLEAR=0` should stop the flicker if this is the cause |
| **2** | `table_clean::RemirrorBudget` + `NativeHost::remirror_tables` (stamp/`pool_gen` path); gate with `Title::gpu_written` staying set through `write_watch` | Default 1024 dirty remirrors/frame during draw ramp leaves descriptor updates unfinished across presents — temporal passes then sample a **generation-late** or stale heap entry. Separately, any path that drops `gpu_written` lets write-watch/scanner treat history as CPU texture and upload zeros over the GPU surface | Prefer: history / `gpu_written` slots bypass remirror budget (always drain); keep `gpu_written` sticky across barrier/Map unless the title truly CPU-rewrites. Optional A/B: `BAREMETAL_REMIRROR_BUDGET=0` | Same still+nudge window with `BAREMETAL_TRACE_PASSES_KEY` / `:mir=stale` notes and `BAREMETAL_TRACE_DESCRIPTORS`. **Confirm if:** the temporal pass's `rd`/`wr` entries show `mir=stale` or remirror-budget skips on the flicker frame, and `BAREMETAL_REMIRROR_BUDGET=0` removes the one-frame shimmer while covered-clear A/B does not |

### Not ranked (ruled secondary for this pair of defects)

- Magenta terrain from inert `sample_mip_content_of` (heap pool generation) — separate defect; shares remirror/generation vocabulary but is content-readiness, not temporal history.
- Selective-ISA denylist / MetalFX replace — can change sharpness, but do not by themselves explain history flicker when picker/`gpu_written` are correct.
- Jitter sign in `metalfx` TAAU words — documented as pass-through; only suspect if MetalFX modes are on.

## Verdict

Aliasing and flickering shadows are the same temporal-history class: **GPU-written ping-pong surfaces that the port's covered-clear / remirror / CPU-mirror machinery can null, delay, or overwrite**. Rank-1 is ownership of the double-buffered history views; rank-2 is generation-late descriptor remirror under budget plus sticky `gpu_written`. Both are transferable (no hardcoded hashes in the fix; captures may name binds for diagnosis only).
