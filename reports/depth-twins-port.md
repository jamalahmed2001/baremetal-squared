# Depth-twins port (#439 → arm64 lift tree)

## What #439 does

PR #439 (`fix/depth-twins-views-mips-sync`, `30511a9d` / harvested as `2facd62f` in `../wt-h2`) fixes four depth-twin causes behind `VICTORY_DEPTH_TWINS=1` leaving the world ~95% dark:

1. **SRV formats** — DXGI `21` / `46` and console `119` (via `pc_format` → 21) decode to `R32Float`; console `44` joins `D32FloatS8`.
2. **Mips / slices** — twins are `D2` or `D2Array` with every host mip and array layer; staging blits copy each `(slice, mip)`.
3. **Remirror** — first UAV (object or placed) collects alias heap entries (including bindless) and re-mirrors them onto the twin immediately.
4. **Render sync** — `TwinNewer::{Depth,Twin,Both}`: compute → twin; render that may sample → depth→twin once; depth target / depth clear → twin→depth as needed; stencil-only clear leaves the depth plane's side alone.

## How this tree differs from main / `wt-h2`

| Piece | main / `wt-h2` | this tree |
|---|---|---|
| Native `DepthTwin` (#258) | present | **absent** before this port |
| `BlitOp` buffer↔texture | `CopyTextureToBuffer` / `CopyBufferToTexture` | buffer-only after `4cd9ceed` (prove snapshot) |
| `Format::is_depth` | present | absent (added) |
| `dropped` mip map / `CopyTexture` cmds | used by twin sizing / `twin_uses` | absent — twins use full `desc` mips; `twin_uses` covers Draw + Clear only |
| `textures.rs` | ~3.2k lines | ~900 lines (reduced native) |

Cherry-pick of `30511a9d` conflicts in `host.rs` / tests / docs for those structural reasons; behaviour was ported by hand.

## Which of the four causes this tree had

| Cause | Present before port? | Notes |
|---|---|---|
| 1 SRV formats | **yes** | `descriptors::format` returned `None` for 21/46/119 → mirror fell back to the raw depth texture |
| 2 Mips / slices | **no** | no `DepthTwin` at all |
| 3 Remirror | **no** | no `DepthTwin` |
| 4 Render sync | **no** | no `DepthTwin` |

Most effect without twins: Metal never sees compute-written depth (the #258 class). Cause 1 alone could not make a depth twin's view readable because there was no twin. The port therefore introduces DepthTwin in #439-complete form, after restoring the staging BlitOps it needs.

## What was ported

**Cause 1 — `descriptors.rs`**

- `41 | 21 | 46 => R32Float`, `19 | 20 | 44 | 45 => D32FloatS8`
- Test: `depth_stencil_shader_view_formats_decode_to_float_depth_plane`

**Prerequisite — `victory-backend` + `victory-metal`**

- `BlitOp::{CopyBufferToTexture, CopyTextureToBuffer}` (bound `ResourceBackend`)
- Metal `encode_blit` with `DepthFromDepthStencil` for `D32FloatS8`
- `Format::is_depth`

**Causes 2–4 — `host.rs` DepthTwin (#258+#439)**

- `depth_twin` at first unordered / placed UAV; full mip×slice `TwinRoute`s; alias remirror handles
- `twin_copies` / `twin_blits` / submit-time blit passes; `sample_twins` on render groups
- Tests: unordered-view twin + copy directions; multi-mip / array / placed remirror; draw tests compute-written depth; DXGI 119/21 SRV remirror + render-sampled sync
- `test_texture_array_at` helper (smallest local equivalent of main's)
- `docs/metal-backend.md` mapping line updated

Not ported (tree lacks the helper / path): `dropped`-mip twin sizing; `Cmd::CopyTexture*` in `twin_uses`. Closest behaviour pinned: full-desc mips/slices and Draw/Clear twin uses.

## Verify

```bash
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo test -p victory-gpu
```

Results on this branch (native arm64), pasted:

```
running 5 tests
test native::descriptors::tests::depth_stencil_shader_view_formats_decode_to_float_depth_plane ... ok
test native::tests::a_draw_tests_against_the_depth_compute_wrote_through_an_unordered_view ... ok
test native::tests::depth_plane_srvs_and_render_sampled_twins_read_compute_and_depth_writes ... ok
test native::tests::texture_tests::an_unordered_view_of_a_depth_texture_writes_a_colour_twin ... ok
test native::tests::texture_tests::multi_mip_array_and_placed_depth_twins_preserve_all_subresources_and_remirror_immediately ... ok
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 236 filtered out; finished in 0.11s
```

Full suite:

```
test result: FAILED. 239 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 9.03s
failures:
    pipeline::tests::streams_yield_their_shaders
```

Pre-existing on base `932a4c43` as well (ran alone on `Native-Victory-arm64-recomp`): same `streams_yield_their_shaders` failure. Not part of this change.

## What would falsify it

1. DXGI 21 / 46 / 119 SRV of a depth plane still mirrors as `format=None` / raw depth texture (no `R32Float` view).
2. First UAV of a multi-mip or 2D-array depth texture yields a twin with only mip 0 / one slice; high-mip or other-slice copies do not round-trip.
3. Bindless / placed SRV mirrored before the UAV still shows the depth texture after the twin is created (`is_mirrored` false or samples stale depth).
4. Render pass that samples a twin after a depth clear (no compute in between) reads the twin's older contents — `sample_twins` sync missing.
5. Draw that depth-tests against compute-written depth fails at every pixel (Metal still not seeing UAV writes) — twin or blit path broken.
6. World still ~95% dark with twins on — then darkness is not this class (or another path bypasses twins).
