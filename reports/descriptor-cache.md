# Descriptor-path host-lock cost (#437 → arm64 lift tree)

## Motivating number

A live host sample at ~2.6 fps (4,058 draws/frame) put ~10% of samples on title-lock
mutex waits under

```
glue::mirror → descriptor::record → descriptor::create_placed_srv / create_cbv
glue::root_table → list::state::graphics_table / compute_table
```

with `mirror` + `descriptor::record` + `create_placed_srv` + `create_cbv` + `root_table`
another ~4%. Every create path runs under `with_title`, so the lock is held for descriptor
work that is often unchanged. (The title's frame clock free-runs; use present rate and
draws/frame, not the perf line's fps, and measure past the ~150 s world load.)

## What #437 has that this tree lacked

| Piece | #437 (`pr437`) | this tree before port |
|---|---|---|
| Unchanged entries skipped | `host::mirror_current` on device writes **and** table scans; stamp compares record + pool gen + resource version | **partial**: `remirror_tables` already skips when `mirrored[index] == record` (or pending matches gen). Device-path `host::mirror` always rebuilds |
| Per-resource stamp versions | `resource_versions` + `MirrorStamp { record, memory, resources, epoch }` | **absent**: only global `resources_epoch`; `mirrored` stores bare `[u8; 12]` |
| Texture-view / texture-buffer-view cache | Metal `Texture.views` keyed by fitted `(format, type, mips, slices)`; `Buffer.views` for `texture_buffer` | **absent** for texture views (`create_texture_view` always called Metal). No typed-buffer / `write_typed_buffer` path here, so no texbuf cache to port |

`descriptor::Views` already dedupes by `View` content in both trees (same record index reused).
That does not skip `glue::mirror` / Metal view creation.

## What was ported

**Texture-view cache** (`crates/victory-metal/src/gfx.rs`), from #437's Metal backend:

- `Texture.views: HashMap<TextureViewKey, MTLTexture>` capped at 64; clear-and-refill past that
- `create_texture_view` looks up the fitted ranges before `newTextureView…`
- Test: `view_cache_tests::texture_views_are_cached_by_the_fitted_ranges` — same fitted
  ranges twice → same Metal object; distinct ranges/formats stay distinct

Not ported (out of scope / not applicable here): per-resource `MirrorStamp`, device-path
`mirror_current`, texture-buffer view cache (no typed-buffer path), mesh pipelines, view
address table, residency-set reconciliation, resolution/upscaler.

## What would falsify it

- After a world run past load, host samples still dominated by `create_texture_view` /
  `newTextureView…` under `glue::mirror` with `Texture.views` hits near zero (views keep
  changing fitted ranges every draw), **or**
- Present rate / draws/frame unchanged while the title lock wait share stays ~10% and the
  next sample still names Metal view creation rather than lock wait / remirror alone
  (then the missing device-path stamp skip / per-resource versions are the next piece).
