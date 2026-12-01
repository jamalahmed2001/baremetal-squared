# ambient — BareMetalVI RT-off lighting + barriers

## Verdict
- **CONFIRMED:** Metal ambient lighting ported behind `VICTORY_AMBIENT` (off by default). Commit `e074924f`.
- **BLOCKED:** compute buffer barriers (`237124ff` / #526) — Victory has no concurrent-compute / `COMPUTE_BUFFER_BARRIERS` path (`06cc026a` / #413 missing); the default-on flip alone is a no-op.
- **ASSUMED:** table-indexed texture prep (`34754a79` / `ced65591`) is a follow-up on existing `VICTORY_BAKE_SOURCES`; deferred (zero-albedo props, not the RT-off interior black).
- **BLOCKED:** in-game interior LIT frame dump — headless prove stalled in world load after ~frame 2300 (title threads blocked in import waits); f2800 never reached. Early `f250` dump is fully black (boot/load).

## Ported (ambient)
BareMetal `9901a8a5` + selector defaults from `d890c75a` (kept **off by default** per task discipline; BareMetal defaults on when BVH is off):

| Piece | Path |
|---|---|
| Settings / hooks | `crates/victory-gpu/src/native/ambient.rs` |
| Metal kernels | `crates/victory-metal/src/gfx/ambient.rs`, `ambient_shader.rs` |
| Pass type | `victory-backend` `Pass::Ambient` + `AmbientStage` / `AmbientPass` |
| Record / submit | glue draw/dispatch hooks, `Cmd::Ambient`, host `Group::Ambient` |
| Docs | `docs/switches/VICTORY_AMBIENT*.md` |

Enable: `VICTORY_AMBIENT=1` (or `estimate`). Mode `1` applies measured selectors
`546300fd7f197dfe:5.22`, `2843d1ad7bad2a96:5.5`, `816c71f1835ba589` unless overridden.

### Unit / GPU tests (pasted)
```
running 4 tests
test native::ambient::tests::settings_reject_nonfinite_values ... ok
test native::ambient::tests::exact_selectors_take_precedence_over_names ... ok
test native::ambient::tests::selectors_require_a_full_hash_and_keep_binding_kind ... ok
test native::ambient::tests::settings_off_by_default_with_pass_selectors_when_enabled ... ok
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 756 filtered out

running 3 tests
test gfx::ambient::tests::ambient_constant_uses_first_sky_slice_and_supports_a_depth_attachment ... ok
test gfx::ambient::tests::ambient_constant_keep_is_a_floor_under_the_title_light ... ok
test gfx::ambient::tests::ambient_estimate_applies_floor_air_and_reflections_in_gpu_order ... ok
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 113 filtered out
```

Metal unit tests exercise the stand-in kernels (sky slice + depth attachment, keep-as-floor, estimate floor/air/reflect) on device.

## Barriers (#526)
BareMetal `237124ff` changes:
```diff
- std::env::var("BAREMETAL_COMPUTE_BUFFER_BARRIERS").as_deref() == Ok("1")
+ std::env::var("BAREMETAL_COMPUTE_BUFFER_BARRIERS").as_deref() != Ok("0")
```
That switch only applies when concurrent compute is on. Victory `encode_compute` opens a serial
`computeCommandEncoder()` and has no `BUFFER_BARRIERS` / `order_compute_buffers` logic.
**Not ported** — needs the #413 concurrent-compute feature class first.

## Table-indexed textures
BareMetal adds `TABLE_TEXTURE_INDICES` (requires `BAKE_SOURCES`); later defaults it on so deck
posts / fences / trunks regain albedo. Victory already has `VICTORY_BAKE_SOURCES` +
`textures/bake.rs`. The table-SRV index follow is a separate picture class; skipped here.

## Picture prove
Env: arm64 `target/release/victory`, `VICTORY_LIFT_DIR=lift-arm64`, series-s, drop-in game,
`VICTORY_FRAME_DUMP=f250` then `f2800`, lockf `game.lock`.

| Dump | Result |
|---|---|
| `dumps/ambient/off-f250.ppm` | **CONFIRMED** 1920×1080, mean_rgb **0.00**, nonzero **0.0%**, sha16 `a8aaf2a0a91b2ff2` (boot/load black; too early for probe resolve) |
| `off-f2800` / `on-f2800` | **BLOCKED** — log silent after 23:48:52Z (~frame 2303 / first-bind storm); sample shows title threads in import waits; gtimeout 900s not reaching dump. `kIOGPUCommandBufferCallbackErrorTimeout` count in off-f2800 log: **5** (early). |

Log: `runs/ambient/off-f2800.log` (commit `e074924f`, AMBIENT=0).

## Frame effect
Not measured in-game (prove stalled). Ambient Metal unit tests encode without timeout on device.
No barrier port → no host-cost delta from #526.

## Commits
1. `e074924f` — `gpu(native): port Metal ambient lighting for RT-off interiors`
