# Guessed dual-source blend factors on render target 1+

Branch: `fix/dual-source-blend` (base `integ/consolidated` @ `76125e7e`)  
Commit: `6a777662` metal: demote SRC1 blend factors on multi-target pipelines

## Evidence (run 2100)

Integ with write-mask fix landed; died frame 2220, rc=70:

```
MTLRenderPipelineDescriptor color render target(1) is using a blend factor (MTLBlendFactorSource1Color)
  which is can only be used for render target 0
MTLRenderPipelineDescriptor color render target(1) is using a blend factor (MTLBlendFactorSource1Alpha)
  which is can only be used for render target 0
Dual source blending is used in combination with multiple render targets
```

`writeMask` count was 0 (RGB9E5 clamp already in).

## Source word

| Item | Value |
|---|---|
| Register | `CB_BLEND<n>_CONTROL` |
| Word | `f1010f01` (doc'd dual-source value) |
| Fields | `COLOR_DESTBLEND` hw 15 → D3D `Src1Color` (16); `ALPHA_DESTBLEND` hw 17 → D3D `Src1Alpha` (18) |
| Why illegal | Guessed independent blend copies the same word onto every MRT; Metal allows `Source1*` only on target 0 of a single colour attachment |

Docs: `docs/native-host.md` "Text drawn as boxes" / "Dual-source blending".

## Fix

- Keep guessed D3D blend records unchanged in `Graphics`.
- `Blend::without_second_source` remaps `Src1*` / `InvSrc1*` → matching first-source factors (blend stays on; RT0 single-target dual-source untouched).
- `color_attachments` (victory-metal): demote when `i > 0` or more than one colour target.
- `RenderPipelineDesc::needs_dual_source` requires `color.len() <= 1` so MSC is not told dual-source for MRTs.
- Unit test `resources_tests::dual_source_factors_demote_to_first_source` (fails if remap drops).

## Verify

```bash
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
cargo test -p victory-backend --lib dual_source_factors_demote
CARGO_TARGET_DIR=target-dualsource nice -n 15 cargo build --release -j6 -p victory
/Users/jamalahmed/Desktop/Projects/gta6-as-compat/T/opencode/arm-capture.sh 2705 \
  $PWD/target-dualsource/release/victory VICTORY_PASSES_PER_BUFFER=8
```

## Run past frame 2220

| Field | Value |
|---|---|
| sibling run | **2702** (`wt-writemask` binary `36e3048e1317a5f0` with the same demotion commit) |
| sibling result | **frame=2414**, rc=143 (900 s TERM), **zero** `Source1` / `Dual source blending` / `writeMask(0xe)` / `validateWithDevice` hits |
| own binary | `target-dualsource/release/victory` @ `6a777662` sha `d3a81eb5432a05be` |
| own run | 2705 queued behind fingerprint's lock (`perf/fingerprint-identity`) |
| unit tests | `victory-backend` lib: 13/13 ok including demote test; `victory-gpu` `dual_source` filters ok |

## Status

- CONFIRMED: illegal factors are `Src1Color`/`Src1Alpha` from `CB_BLEND` word `f1010f01` DESTBLEND fields; remap + single-attachment `needs_dual_source` gate; unit test; release binary built; sibling prove with the same demotion cleared frame 2220 and reached 2414 with no Metal blend assertion.
- ASSUMED: remapping SRC1→SRC on multi-target (rather than disabling blend) matches title intent when independent blend copied a dual-source word onto non-dual MRTs; present-pixel A/B not paired on this branch; own-tree 2705 will match sibling once the lock frees.
- BLOCKED: own arm-capture 2705 waiting on shared `game.lock` (fingerprint agent; do not kill). Short aborted launches 2703/2704 (frame ≤128, no assertion) were process-group kills before settle — not Metal regressions.
