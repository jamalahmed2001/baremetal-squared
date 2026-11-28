# CPU port: list-only lock and cheaper descriptor mirroring

## What this tree lacked

1. **List-only lock.** Every list recording call took the global host lock
   (`with_list`), including calls that only write the list's own state
   (`SetPipelineState`, viewport, scissor, blend, stencil, index/vertex
   buffers, root constants/views, buffer copy, value write). Main's
   `fd9978a7` had already moved those to `with_list_at` (list lock alone).

2. **Eager texture realize on every view.** `glue::mirror` called
   `realize` for every shader/unordered/placed texture view. That is the
   create_placed_srv → record → mirror cost in a world sample
   (~2.5% + ~1%). `descriptor.rs`'s `record` / `create_cbv` /
   `create_placed_srv` bodies already matched main; the cost was the
   realize + remirror work behind them. Main deferred realize until a
   table named the resource and gated remirrors that could not complete
   yet (`pending_mirror` + `resources_epoch`).

Not ported (unrelated / needs budget machinery this tree lacks): depth-twin
format work, view-address table, resolution/upscaler, texture budget
`keep_named`, lazy `texture_buffer` promotion.

## What was ported

### Commit 1 — `with_list_at`

Same 12 call sites as main:

`set_pipeline`, `topology`, `viewports`, `scissors`, `blend_factor`,
`stencil_ref`, `index_buffer`, `vertex_buffers`, `root_constants`,
`root_view`, `copy_memory`, `write_value`.

Host lock still taken before the list lock everywhere else. Closures
passed to `with_list_at` must not reach for the host.

### Commit 2 — deferred realize + pending remirror

- `glue::mirror` leaves textures pending (`VICTORY_REALIZE_EAGER=1`
  restores the old path).
- `host::mirror` of an unrealized image pushes `wanted` and returns
  `Ok(false)`; unmapped buffers record `pending_mirror`.
- `sync_dirty` realizes `take_wanted()` before uploads.
- `register_*` / forget / release bump `resources_epoch`.
- `remirror_tables` skips an entry while its
  `(record, pool_gen, res_gen)` matches `pending_mirror`.

## Verify

```
cargo test -p victory-gpu
```

Full suite (native arm64): **245 passed; 1 failed; 1 ignored**.

The single failure is the known flake
`pipeline::tests::streams_yield_their_shaders` (fails under load / alone
intermittently; passes on retry). The other known flake
`multi_mip_array_and_placed_depth_twins_...` passes alone after the
test updates for deferred realize.

## What would falsify it

- World host-lock wait still ~11% of samples after commit 1 (list-only
  lock did not cut acquisitions on recording threads).
- `create_placed_srv` / `mirror` still dominate create-time CPU with
  `VICTORY_REALIZE_EAGER` unset, or textures a bound table names stay
  missing (wanted / remirror retry broken).
- Draws sample cleared / wrong entries after a view is created into a
  shader-visible heap and submitted in the same frame (sync must realize
  before remirror).
