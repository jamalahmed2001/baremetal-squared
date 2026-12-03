# ARCH-FIX — converter stride-32 + mirror delete + zero-lock submit

Date: 2026-12-01  
Branch: `perf/arch-fix` tip sha16 `32e52ce1e65acab6` (+ local test/docs)  
Worktree: `upstream/wt-archfix`  
**Do not push.**

## 0. Converter verdict (offline) — BLOCKED

Title resource descriptors are 32 bytes (`GetDescriptorHandleIncrementSize` → `[32, 16, 128, 128]`). Metal Shader Converter’s `IRDescriptorTableEntry` is fixed at **24 bytes** (`u64 gpuVA`, `u64 textureViewID`, `u64 metadata`). Host `ENTRY` in `victory-metal/src/gfx.rs` matches that.

**API:** `IRCompatibilityFlags` in `metal_irconverter.h` has bounds-check, LOD clamp, sampler bias, NaN/RTZ, etc. — **no heap/table stride flag**. `libmetalirconverter` exports no `*Stride*` / heap-entry-size setter. Runtime header typedef is exactly three `uint64_t`.

**GPU proof** (no game): `gfx::heap_stride_tests::converter_descriptor_table_stride_is_24_not_32`

```
cargo test -p victory-metal --lib heap_stride_tests::converter_descriptor_table_stride_is_24_not_32
# ok (0.22s)
```

Setup: `heap_rw` DXIL table rooted at heap index 5. Baseline SRV/UAV at +0/+24 → `dst[i]=src[i]*5+7`. Then paint UAV-dst words at **base+32** and a decoy UAV at **base+24**. Converted shader writes the **decoy** (+24), not dst (+32).

| claim | status |
|---|---|
| Emitted Metal reads descriptor tables at stride 24 | **CONFIRMED** |
| Converter can be asked for stride 32 | **BLOCKED** — no API; GPU reads +24 |
| Parts 1–2 (finished entry in title slot + NoCopy alias at *32) | **STOPPED** — dead without (0) |

## 1. Mirror delete — not built

Per brief: do not build finished-entry-in-slot / NoCopy heap / remirror delete on a failed (0). The 83k mirror stays. Nothing deleted this session.

| claim | status |
|---|---|
| Delete remirror / stamps / table scan / remirror | **BLOCKED** (depends on 0) |
| `mirrors` under ~2k / `table_entries_skipped` = 0 | **not measured** |

## 2. Zero-lock submit (own state) — BLOCKED

Intent: submit worker owns encode state; guest `lock_takes` / `guest_host` → ~0.

Prior art on this machine (do not re-land):

| attempt | result |
|---|---|
| G4 TITLE-free raw encode (`reports/g4-packet-split.md`) | boot GPU timeouts → **reverted**; ship path is piece TITLE + segment flush |
| `arch/mirror-per-worker` | **blocked** (`DIDNT-WORK.md`) |
| `VICTORY_SYNC_MODEL` async worker | worker still takes TITLE for `pump`; offline FLAT (`reports/portarm.md`) |

No new dual-`MetalTitle` / TITLE-free encode landed here — would repeat those failures without a design that owns Metal/heap residency off the shared mutex **and** stays alive through boot.

| claim | status |
|---|---|
| Guest `lock_takes` ~0 / `guest_host` < 10 ms | **BLOCKED** — no shippable own-state path this session |
| World band counts | **not measured** (no game run; converter stop) |

## 3. Packet split off default path — CONFIRMED

`packet::enabled()` is true only when `VICTORY_PACKET_SPLIT=1`. Unset → off. Run scripts under `tools/macos/` do not force it. Docs updated: leave unset; G4 review regression (executes 35→230, cbs 69→241, remirror 28→284 ms). Added to `reports/DIDNT-WORK.md`.

Stale doc claim that the worker encodes without TITLE was corrected: worker takes TITLE per piece.

| claim | status |
|---|---|
| Default path has PACKET_SPLIT off | **CONFIRMED** |
| Turning it on is a counted regression | **ASSUMED** from g4 review (not re-measured here) |

## Gate (world band draws 3000–12000)

| check | status |
|---|---|
| mirrors under ~2k, `table_entries_skipped` = 0 | **BLOCKED** (0) |
| guest `lock_takes` ~0, executes ≤35, cbs ≤70, `guest_host` < 10 ms | **BLOCKED** (2) |
| 10 min no hang; check mode vs old mirror 300 frames | **not run** |

## What changed on disk

- `crates/victory-metal/src/gfx.rs` — offline stride proof test
- `docs/native-host.md` — PACKET_SPLIT: off by default, piece-TITLE reality, DIDNT-WORK pointer
- `reports/DIDNT-WORK.md` — PACKET_SPLIT / TITLE-free / MSC stride-32 rows
- `reports/workers/arch-fix.md` — this file

## Honest summary

**The wall is real and the converter cannot clear it:** MSC always indexes 24-byte entries; title slots are 32. Aliasing title memory into the Metal descriptor heap and deleting the remirror is **dead** until Apple exposes a stride (or we abandon `createHandleFromHeap` / converter heap binding entirely — out of scope here). Zero-lock own-state and default-on packet split are separately blocked or already correctly left off.
