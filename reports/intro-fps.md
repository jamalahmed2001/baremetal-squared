# Why the intro is not a solid 30 fps

**Date:** 2026-11-27  
**Worktree:** `upstream/wt-intro` (`fix/intro-fps`)  
**Mode:** log + code analysis only (no game run)  
**Logs:** `runs/next-000303.log` … `runs/next-000306.log`  
**Honest rate:** count of `frame targets present=` lines / wall span (not `perf … fps=`, which is the title frame clock).

---

## Verdict

Two different dips, depending on whether the shader cache is cold or warm:

1. **Cold cache (`next-000303`)** — present rate falls to **~7 fps at frames 1856–2048**. The single largest measured term is **shader translation** (`translate_ms` ≈ 30–36 s per 64-frame window; 987 miss translations / 75.1 s of translate CPU inside a 25.4 s wall span). GPU record/present are tiny.
2. **Warm cache (`next-000304` / `305`, and mostly `306`)** — that same 1856–2048 window is **~30 fps**. The intro still dips earlier: a **~6.7 fps cliff** over one 64-frame window that contains a single **~6.8 s** stall starting at `XMemVirtualAlloc … len=0x6feb0000` (1790.7 MiB), with `heap_set_mb` jumping ~3374→7527, then a **sustained ~10–15 fps** stretch whose cost is **not** in `gpu_ms` / `record_us_each` / `present_ms` / `translate_ms`.

`texture sync in the last 1.0 s` never appears in these logs, and this tree’s `textures.rs` does not emit that line — movie-plane upload cost on `sync_dirty` (called from `submit`) is therefore **unmeasured** here.

---

## 1. Present-rate curves (frames 128–2240)

Gap-based rate for each 64-present window: `(63) / (t_end − t_start)`.

### `next-000303` (cold: `cache_hits=0`, heavy `translate_ms`)

| Window | Present fps | Wall | Notes |
| ---: | ---: | ---: | --- |
| 128→1664 | **~29.5** | ~2.13 s each | solid 30 |
| 1024→1088 | 23.08 | 2.73 s | early soft dip |
| 1088→1152 | 14.05 | 4.48 s | early dip |
| **1664→1728** | **4.19** | **15.05 s** | cliff (alloc + translate flood) |
| 1728→1792 | 14.67 | 4.30 s | |
| **1792→2048** | **7.0–7.6** | 8.3–9.0 s each | **task’s 7–8 fps band** |
| 2048→2240 | 9.6→21.4 | recovering | |
| **1856→2048** (192 gaps) | **7.56** | **25.40 s** | |

Per-second presents (sec from first present), below 28:

| Sec range | Presents/s | Frames |
| --- | --- | --- |
| 37–42 | 7–25 (mean 15.2) | 1080–1170 |
| 61–62 | 5–12 | 1711–1727 |
| **74–125 (52 s)** | **3–26 (mean 9.9)** | **1728–2240** |

### `next-000304` (warm: `translate_ms=0`, `cache_hits≈21563`)

| Window | Present fps | Wall | Notes |
| ---: | ---: | ---: | --- |
| 128→704 | ~29.5 | ~2.13 s | solid |
| 704→768 | 13.80 | 4.56 s | soft |
| **1088→1152** | **6.65** | **9.47 s** | cliff |
| 1216→1664 | **10–15** | 3–6 s | sustained |
| **1856→2240** | **~29.5** | ~2.13 s | **solid 30** |

`next-000305` matches 304: cliff **6.65 fps** at 1088→1152; **1856→2048 = 29.5 fps**.

### `next-000306` (warm, newer)

Cliff moved later: **1344→1408 = 6.67 fps** (9.44 s); sustained ~10–16 fps through ~1856; **1856→2048 recovers to 20–29.5 fps** (not the cold 7 fps).

---

## 2. What the dip is made of

### A. Cold 1856–2048 (`next-000303`) — largest term: **translate**

Perf lines whose recorded counts sit in this stretch:

| Time (Z) | clock_fps | gpu_ms | record_us_each | present_ms / n | **translate_ms / n** | hits/miss |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 14:06:07 | 7.70 | 4.8 | 7.2 | 73.9 / 64 | **36379 / 3436** | 0 / 13013 |
| 14:06:16 | 7.41 | 37.1 | 51.9 | 66.8 / 64 | **30058 / 3671** | 0 / 16684 |
| 14:06:23 | 8.26 | 19.0 | 48.9 | 41.2 / 64 | **30885 / 833** | 0 / 17517 |
| 14:06:32 | 7.10 | 20.2 | 65.5 | 28.8 / 64 | **33987 / 1572** | 0 / 19088 |

Implied per present if serialised: `present≈0.5–1.2 ms`, `gpu≈0.3 ms`, `record≈50 µs`, **`translate≈470–570 ms/frame` of aggregate translate CPU** (parallel across prewarm threads, but enough miss work still keeps present rate at ~7).

During the same wall span: **987** `native shader translation … hit=false` lines, **sum ms=75053 (75.1 s)** vs wall **25.4 s**.

Present targets in-window: mostly `fmt 28/29/19` at 3840×2160 + 1920×1080 clear/draw sets; **2** present pointers flipping every frame (double-buffer). Not a storm of new present targets.

`slow wait` / `slow command buffer`: **0** in this window on 303.  
`texture sync in the last …`: **0** lines in any of the four logs.

**Largest named term: `translate_ms` ≈ 30–36 × 10³ ms per 64-frame perf line.**

### B. Warm cliff (~6.7 fps) — largest term: **one multi-second stall**, not GPU

| Run | Window | Present fps | Longest gap | Start of gap |
| --- | --- | ---: | ---: | --- |
| 304 | 1088→1152 | 6.65 | **6.795 s** (f1138→1139) | `XMemVirtualAlloc … len=0x6feb0000` (1790.7 MiB) |
| 305 | 1088→1152 | 6.65 | same pattern | same |
| 306 | 1344→1408 | 6.67 | **6.796 s** (f1397→1398) | same alloc |
| 303 | 1664→1728 | 4.19 | **11.975 s** (f1727→1728) | same alloc **+ 720 shader translations** |

Perf at the warm cliff (`304` rec=1150): `clock=6.76`, **`gpu_ms=28.9`**, **`record_us_each=6.2`**, **`present_ms=14.6/64`**, **`translate_ms=0`**. All metered host/GPU paths are ≪ 1 ms/frame. The 9.5 s window is almost entirely that one quiet stall (WASAPI heartbeats only), then presents resume.

`heap_set_mb` across the cliff: **3374/3377 → 7527** (then 9310 at the next 64). Residency mode on every run: `mode="a set per heap"` (`VICTORY_METAL_RESIDENCY_SETS` unset).

### C. Warm sustained ~12 fps (e.g. 304 f1216–1664)

Inter-present gaps: mean **73.6 ms**, p50 **81.8 ms**, p90 **105 ms**, max **180 ms** (no second multi-second hole).  
Metered terms still tiny (`gpu_ms` tens of ms **per 64 frames**, `record_us_each≈7`, `present_ms/n≈0.3`, `translate=0`) → **~70+ ms/frame unaccounted** by the perf line.  
Draws/present mean **7**; still the same two present pointers.  
No texture-sync secondaries to split probes/reads/hashes/uploads.

---

## 3. Cause (one hypothesis at a time)

### H1 — Boot-movie R8 planes re-uploaded every frame  
**Not proven from these logs.** Present targets in the dip are `fmt 28/29/19` colour/depth-sized surfaces, not `fmt 61` (R8_UNORM) planes. Plane cost would show up inside `sync_dirty` on `submit`, which is **not** folded into `record_*` / `present_*` / `translate_*` / `gpu_ms`, and the `texture sync in the last 1.0 s` diagnostic is **absent** from both the logs and this tree’s `textures.rs`. Code comments in `textures.rs` still name whole-plane reads at ~15 ms/submission historically — plausible for the warm sustained dip, but unmeasured here.

### H2 — Shader translation on the cold intro (`303` @ 1856–2048)  
**Confirmed.** Cross-run: warm caches (`304`/`305`) hold **~29.5 present fps** over 1856–2048 with `translate_ms=0`; cold `303` holds **7.56 fps** with `translate_ms` dominating every perf line. Same present-target shape, so the difference is translation/cache, not the movie present path.

### H3 — Texture sync / `prepare` on the submit critical path  
`Title::submit` calls `sync_dirty()` before pumping held work (`title.rs`). That path can block the title thread and is invisible to the perf counters above. **Cannot confirm magnitude** without a sync timing line (not in these runs).

### H4 — Present path  
**Falsified as the dip.** `present_ms/n` stays ~0.2–1.2 ms while present rate is 7–15 fps.

### H5 — Heap residency growth as the multi-second cliff  
**Correlated, not isolated.** Every cliff coincides with `heap_set_mb` ~3.3→7.5 GiB **and** the 1790.7 MiB `XMemVirtualAlloc`. On warm runs the gap log is almost empty after the alloc returns — title-side work and/or unlogged residency attach could both own the 6.8 s. Prior offline note (`reports/scratch-2026-11-25/intro-not-30fps.md`) reported `VICTORY_METAL_RESIDENCY_SETS=0` removed an earlier heap-set cliff; these four runs all still use `mode="a set per heap"`, so that falsifier was **not** re-applied here.

**Primary cause of the task’s 7–8 fps @ 1856–2048:** cold shader translation (`303`).  
**Primary cause the intro is still not solid 30 even when warm:** the XMem/heap cliff plus a sustained ~70 ms/frame unaccounted stretch (suspect: submit-path texture sync and/or title CPU; not settled).

---

## 4. Fix or falsifier

### Fix already demonstrated for the 1856–2048 cold dip
Keep the native shader cache warm (or finish prewarm before that content binds).  
**Number it should move:** present rate over f1856→2048 from **7.56 → ~29.5** (already shown by `next-000304` / `305`), and `translate_ms` in those perf lines from **~30×10³ → 0**.

No additional code change is justified from these logs for that window.

### Falsifier for the warm cliff + sustained dip (one run, no game from this agent)

```bash
# Same as a warm 304-class launch, plus:
VICTORY_METAL_RESIDENCY_SETS=0
# and temporarily time sync_dirty (no existing VICTORY_* line for
# "texture sync in the last 1.0 s" in this tree — add a one-shot
# VICTORY_TEXTURE_SYNC=1 second-summary of probes/reads/hashes/uploads
# and host-lock ms if that diagnostic is reintroduced)
```

Score:

| Check | Expect if residency owns the cliff | Expect if title alloc/load owns it |
| --- | --- | --- |
| f1088→1152 (or 1344→1408) present fps | rises toward ~30; `heap_set_mb` stays 0 | **still ~6.7** with the same ~6.8 s gap after `XMemVirtualAlloc` |
| f1216→1664 mean gap | drops toward 33 ms | unchanged ~70–80 ms |
| new texture-sync line during sustained | uploads/lock ms ≈ gap−33 ms → sync is the sustained cause | uploads/lock ≪ 10 ms → look at title CPU / waits |

Until that run exists, **do not ship a speculative sync or residency code change** from this analysis.

---

## CONFIRMED / ASSUMED / BLOCKED

### CONFIRMED
- Honest present rate ≠ `perf … fps=` (clock free-runs at 33.3 ms). Evidence: `303` f1856→2048 clock_fps≈7.1–8.3 while present gap rate matches; warm runs show clock≈30 with present≈30.
  - Log: `perf frames=64 … fps=7.1027…` @ `14:06:32.902640Z` vs 64 presents over 9.019 s → 6.99 present fps.
- Cold `303` f1856→2048 present rate **7.56 fps** over **25.40 s**.
  - Presents `frame targets present=` from f1856 @ `14:06:07.5` through f2048 @ `14:06:32.9`.
- Dominant cold term is translation: `translate_ms=33987.4 translate_n=1572` (and neighbours 30–36k ms) with `gpu_ms≈20`, `record_us_each≈65`.
  - Log: `14:06:32.902640Z … victory_gpu::native::perf: perf frames=64 …`.
- Warm cache removes that dip: `304`/`305` f1856→2048 present **~29.5 fps**, `translate_ms=0`, `cache_hits≈21564`.
  - Log: `native draws so far frame=1856` … `frame=2048` with ~2.13 s / 64 presents.
- Warm cliff is one ~6.8 s hole after `XMemVirtualAlloc … len=0x6feb0000`, with metered GPU/host path ~0: `304` `21:16:10.447157Z` alloc, next present `21:16:17.215150Z`; perf `fps=6.76 gpu_ms=28.893 record_us_each=6.2 present_ms=14.6 translate_ms=0.0`.
- All four runs: `mode="a set per heap" memory_gb=36 switch="unset"`.

### ASSUMED
- Present ordinal ≈ title frame index used in `native draws so far frame=` (they track within ±2 across these intros).
- Aggregate `translate_ms` over-counts wall because prewarm threads run in parallel; it remains the right *largest* counter, not a literal single-thread stall time.

### BLOCKED
- Split of warm sustained ~70 ms/frame into probes / reads / hashes / uploads / host-lock: **no `texture sync in the last 1.0 s` lines** in any log, and no emitter for that string in this tree’s `textures.rs`.
- Whether `VICTORY_METAL_RESIDENCY_SETS=0` alone removes the 6.8 s cliff on this build (correlated with both alloc and `heap_set_mb` jump; not re-tested on these logs).
- Movie R8 plane re-upload cost during the intro: not visible as present targets; needs the sync timing run above.
