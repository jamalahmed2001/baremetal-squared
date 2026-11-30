# Guessed pipeline write mask 0xe on RGB9E5Float

Branch: `fix/guessed-write-mask` (base `integ/consolidated` @ `87fb527b`)

| Commit | Change |
|---|---|
| `db9dd9d6` | clamp RGB9E5 colour write masks to All or None |
| `6ceac5f8` | demote SRC1 blend factors on multi-target pipelines (next Metal abort after the write-mask fix) |

## Evidence (run 2000)

Merged-tree world run died at frame 2375, rc=70:

```
writeMask(0xe) is not MTLColorWriteMaskAll or MTLColorWriteMaskNone or MTLColorWriteMaskUnspecialized
for render target 0; however, the pixelformat MTLPixelFormatRGB9E5Float ...
```

Just before: `no_pipeline` 0→37, `mesh` 0→41; guessed pipeline
`vertex b2a479c39ac73d8f pixel c4e0a581d4771bcc` with `color: [Rgb9e5Float]`.

## Source word

| Item | Value |
|---|---|
| Register | `CB_TARGET_MASK` |
| Location | 4 bytes before the eight `CB_BLEND<n>_CONTROL` (`Graphics::guess_from` `reg(0x4)` / `image[at - 1]`) |
| Target-0 nibble | `0x7` (RGB, no alpha) |
| Metal mapping | D3D bit0→R … bit3→A → Metal `R\|G\|B` = `0xe` |
| Illegal for | `MTLPixelFormatRGB9E5Float` (shared exponent: All / None / Unspecialized only) |

Docs: `docs/native-host.md` "Raster, depth, stencil and write mask from the register image".

## Fix

1. **Write mask.** Keep the guessed D3D mask from `CB_TARGET_MASK`. When building the Metal
   pipeline (`color_attachments`), `Format::metal_color_write_mask` clamps a non-zero partial
   mask to All (`0xf`) for `Rgb9e5Float` only; None stays None; other formats keep the real mask.
2. **Follow-on (same night).** After the clamp, run 2701 died at frame 2218 on
   `Source1Color` / dual-source with multiple colour targets (guessed `CB_BLEND` `f1010f01` on
   MRTs). `Blend::without_second_source` remaps `SRC1_*` → first-source factors when
   `color.len() > 1` or attachment index > 0; `needs_dual_source` stays false for multi-target.
   Separate commit; not a change to the write-mask word.

Unit tests: `rgb9e5_write_mask_clamps_partial_to_all`, `dual_source_factors_demote_to_first_source`.

## Verify

```bash
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
cargo test -p victory-backend --lib rgb9e5_write_mask
cargo test -p victory-backend --lib dual_source_factors
CARGO_TARGET_DIR=target-writemask nice -n 15 cargo build --release -j2 -p victory
# world (shared lock; 900 s TERM):
# run 2702 used PASSES_PER_BUFFER=8; binary sha 36e3048e1317a5f0
```

## Run past frame 2375

| Field | Value |
|---|---|
| run | **2702** (`next-002702.log`) |
| binary | `target-writemask/release/victory` sha `36e3048e1317a5f0` (both commits) |
| env | `VICTORY_PASSES_PER_BUFFER=8` (+ manual `VICTORY_GUESS_GRAPHICS=1`) |
| last frame | **2414** |
| writeMask(0xe) | **absent** |
| Dual-source MRT assert | **absent** (present on 2701 before demote) |
| rc | 143 (SIGTERM at 900 s; expected) |

Run 2701 (write-mask only): aborted frame 2218, dual-source MRT assertion, no writeMask(0xe).

## Status

- CONFIRMED: crash source is `CB_TARGET_MASK` → D3D `0x7` → Metal `0xe` on `RGB9E5Float`; clamp + unit test; dual-source demote needed to clear the next abort; run 2702 reaches frame 2414 with neither assertion.
- ASSUMED: clamping partial → All (not dropping the write) matches title intent for shared-exponent MRTs; demoting `SRC1_*` on multi-RT is Metal-legal but not pixel-proven against a paired before dump.
- BLOCKED: present pixel-identical A/B not taken (no paired dump this night); “counts unchanged” vs run 2000 not comparable (2000 died mid-frame; 2702 ran a full world window with much higher draw counts).
