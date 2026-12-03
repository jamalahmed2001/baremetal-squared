# GPU pass: fatpipes (`39ef` / `a5c9` / `9306` / `6655` / `c26c`)

Date: 2026-11-29  
Branch: `perf/gpu-fatpipes` @ `02d7b9f4` (base tip `0d91a216`)  
Device: Apple M3 Max (arm64)  
Capture: `captures/world-522`  
Baselines quoted (not re-measured): run **441** gpu **151.7**; merged **600** gpu **95.5**; run **910** gpu **106.1**.

## 1. Hot instruction (profile)

GFX10 disasm of the five containers (`VICTORY_CONTAINER` + `disasm`):

| hash | insts | `v_dot4c` | `v_dot4` | lit×VGPR dots | notes |
|---|---:|---:|---:|---:|---|
| `39ef10815cb825a0` | 3485 | **944** | 128 | 936/944 | also `v_exp`×155 / `v_log`×126 |
| `a5c970cce63a623f` | 1166 | **776** | 72 | 768/776 | almost pure dots |
| `930673812f30c756` | 1447 | **895** | 81 | 767/895 | |
| `c26c45cd5d7c0381` | 3293 | **1984** | 128 | 1488/1984 | |
| `6655a3522e84f9d2` | 693 | 0 | 0 | — | `v_pk_fmac_f16`×48; **no** dots (120×68) |

**Expansion (named):** tip `0d91a216` already replaced DXIL `Dot4AddI8Packed` (~**N=40** MSC AIR ops/call, no CSE) with CSE'd `shl`/`ashr` + `mul`/`add` (~**16** ops/dot on VGPR×VGPR hangers).

Fatpipes body shape is **lit×VGPR** (≈86% of `v_dot4c` across the four): packed immediate × shared VGPR. Tip still emitted **4 shl/ashr per unique lit** (`Module::bin` does not fold), plus 4 mul + 4 add per dot.

| model (4 lit-dot shaders, 3959 lit dots) | ops | per lit-dot |
|---|---:|---:|
| Dot4Add (pre-tip) | 40 × K | **40** |
| tip CSE, no lit fold | ~47472 | **~12.0** |
| **this commit** (fold lit bytes + skip zero products) | ~31178 | **~7.9** |

Zero-byte rate in lit packs is only ~2.4% — skip is small; the win is dropping the 4 lit extracts.

**Prediction vs tip:** M/N ≈ **0.66** on the lit-dot ALU → ~34% cut of that body. Offline fat-other exclude was **~19 ms** (`gpu-after-metalfx`); ~4/5 of that is the four dot pipes → predict **~4–5 ms** offline pass cut if body-bound. Vs original Dot4Add: M/N ≈ **0.20**.

## 2. Re-lower (one class)

**Commit:** `02d7b9f4` — `shader: fold immediate pack bytes in v_dot4c products`

- `sext_i8_byte`: if pack is an i32 constant, emit `i32(sext byte)` (no shl/ashr).
- `dot4_add_i8`: skip mul/add when either byte is 0.
- Test: `console_tests::v_dot4c_folds_literal_pack_bytes` (+ existing `v_dot4c_emits_byte_products_not_dot4_add`).

Integer math remains the same wrapping products (bit-identical intent; Windows `valu_tests` cover edges).

## 3. Correctness

| check | result |
|---|---|
| Unit `v_dot4c_*` | **ok** (13 `console_tests` incl. new fold test) |
| First-binds corpus 4128 (`-j 4`) | **0 regressions**; ok 3733 / refused 395 unchanged; **10** output hashes changed (expected: the four fatpipes + FFX hangers / siblings that also hold const packs) |
| Present 320/320 | pending offline replay (queued on `game.lock`) |

Changed ok hashes: `08ae`, `39ef`, `53ec`, `6962`, `6d05`, `9306`, `a5c9`, `af1d`, `c26c`, `d95f`.

## 4. Offline `--gpu` / frame (measure)

Queued behind shared `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock` (holder: guest-cpu-701 / `victory`). Script: `/tmp/fatpipes-measure.sh` → `/tmp/fatpipes-offline/{before,after}-{full,ex}.txt` on `world-522` f3700, full vs `--exclude-pipe` the five hashes.

| | before (tip) | after (fold) | Δ |
|---|---:|---:|---:|
| full f3700 gpu_ms | *pending* | *pending* | |
| exclude fat five | *pending* | *pending* | |
| **pass (full−ex)** | *pending* | *pending* | predict −4…−5 ms |
| present | *pending* | *pending* | want 320/320 |

## 5. Whole-frame game (quoted baselines)

| | gpu | wall | notes |
|---|---:|---:|---|
| **441** (quoted) | **151.7** | 360.8 | pre-MetalFX |
| **600** (quoted) | **95.5** | — | merged |
| **910** (quoted) | **106.1** | 281.4 | MetalFX |
| this tip A/B | *pending* | *pending* | high run id after offline; lockf + binary-scoped kill only |

## Status

- **CONFIRMED:** fatpipes hot instr = `v_dot4c` (lit×VGPR); op model tip ~12 → fold ~7.9 (M/N 0.66 vs tip, 0.20 vs Dot4Add); commit + unit tests; corpus **0 regressions**.
- **ASSUMED:** offline pass ms tracks M/N (~4–5 ms); `6655` is a separate ISA/body (pk_f16) and will not move with this class.
- **BLOCKED:** offline `--gpu` A/B + present 320/320 + frame `gpu`/`wall` — waiting on shared `game.lock` / live `victory` (wt-guest run 701). Exact: `pgrep -x victory` = guest-cpu binary; measure script queued via `lockf`.
