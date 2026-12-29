# Remaining visual defects • audit (read-only) • 2026-12-29

Evidence only. No production edits. Sources: `docs/audit-20261228/evening/` (outside this worktree under `gta6-as-compat/docs/`), `scripts/check_visual_corruption.py`, and `upstream/runs/picture/`. No `p1-*-newready/` dumps exist on disk; freshest post-ready tags are `p1-boat-postready`, `p1-intro-healON3`, `p1-stable-*`, `sv-1046-house` (empty or black).

## Four documented classes

| Class | Status | Cite |
|---|---|---|
| Magenta terrain | **(b) plausibly fixed pending a new capture** | Historic still present in `docs/audit-20261228/evening/p420.jpg` and `p786.jpg` (`check_visual_corruption.py`: `magenta_band` WARN; pixel scan finds RGB≈(91,1,71) clusters). Freshest post-wiring dumps `upstream/runs/picture/p1-boat-postready/present_1750.png` and `p1-intro-healON3/present_1750.png` have **0** purple tiles and **0** near-magenta samples, but both are ~90% white letterboxed frames — not shoreline/road terrain. No fresh boat/yard gameplay PNG after sample-ready wiring. |
| Deck / per-pixel speckle | **(c) no evidence either way** | Audit refs `p61.jpg` (deck) and `p640.jpg` (road) show high midtone HF luma jumps; no fresh deck/house present PNG (`p1-stable-house/` and `sv-1046-house/` empty). |
| Dark sky / foliage rectangles | **(c) no evidence either way** | No sky-tile cutouts in audit JPGs under the checker’s `dkCut`. Freshest contentful dump `p1-intro/present_1750.png` is a dark cinematic close-up (teal-black palette), not a proven sky/foliage tile failure. |
| Unrendered map wedges | **(c) no evidence either way** | Audit minimap crops from `p420.jpg` / `p61.jpg` are low-res and inconclusive; no fresh gameplay PNG shows a HUD minimap. |

**None of the four classes has (a) still-present evidence in a fresh post-merge PNG.**

## Next-most-suspicious artifact (fresh PNGs)

**Near-white crushed present frames** with cyan letterbox bloom:

- `upstream/runs/picture/p1-boat-postready/present_1750.png` — checker PASS, luma≈254.5, ~90% white samples
- `upstream/runs/picture/p1-intro-healON3/present_1750.png` — same pattern

Black/empty (6109-byte) captures: `p1-stable-boat/present_1750.png`, `p1-boat/present_*.png`, `p1-intro-healOFF{2,3}/present_1750.png`, `p1-load/present_1750.png`. Empty dirs: `p1-stable-house/`, `sv-1046-house/`.

The only other contentful fresh frame is `p1-intro/present_1750.png` (dark intro; checker PASS, `rbw=1`).

## Commit message (investigation deliverable; not committed)

```
audit: white present frames are the next visual defect; four classes lack fresh (a)

Evidence: p1-boat-postready/present_1750.png and p1-intro-healON3/present_1750.png
are ~90% white letterboxed presents (checker luma≈254); audit p420.jpg/p786.jpg still
show magenta historically but no post-wiring terrain capture exists. Magenta risk
remains code-side: textures::sample_mip_content / Title::sample_mip_content_of are
tested yet never called from draw/sync paths (only NativeHeap::sample_entry_ready →
host::ensure_sample_entry_ready / ensure_sample_ready_span is wired). Minimal fix:
gate sampled binds on sample_mip_content_of (fail closed on Upload/Alias/Dependency)
beside ensure_sample_entry_ready, then recapture shoreline gameplay — not colour clamp.
```

## Code note (why magenta may still recur)

- Wired: `NativeHeap::sample_entry_ready` (`list.rs`) → `Title::ensure_sample_entry_ready` / `ensure_sample_ready_lists` (`textures.rs`) → `NativeHost::ensure_sample_entry_ready` / `ensure_sample_ready_span` (`host.rs`), behind `BAREMETAL_SAMPLE_READY`.
- Still inert: `sample_mip_content` / `sample_mip_content_of` (`textures.rs`) — call sites are unit tests only. Alias-generation and per-mip upload readiness therefore do not fail-closed a draw. That matches the known “verified-but-inert API” failure mode for purple terrain when the live pool generation advances under a sampled heap entry.

## Checker commands run

```text
PASS  p1-boat-postready/present_1750.png  luma=254.5 rbw=0 purp=0 ngrn=0 dkCut=0
PASS  p1-intro/present_1750.png           luma= 43.7 rbw=1 purp=0 ngrn=0 dkCut=0
PASS  p1-intro-healON3/present_1750.png   luma=254.6 rbw=0 purp=0 ngrn=0 dkCut=0
PASS  evening/p420.jpg  ... [WARN magenta_band rows=8 run=8]
PASS  evening/p786.jpg  ... [WARN magenta_band rows=7 run=4]
PASS  evening/p640.jpg / evening/p61.jpg  (no magenta_band)
```
