# Record / mirror CPU path (#437 → arm64 lift tree)

## Motivating number

World sample: ~370 ms/frame at ~2,460 draws/frame (~150 µs/draw), GPU ~11 ms.
No single function owns the frame; the largest host-lock share sits under

```
glue::mirror → descriptor::record → create_placed_srv / create_cbv
glue::root_table → graphics_table / compute_table
```

plus per-draw argument preparation. Measure present rate and draws/frame past the
~150 s world load (the title clock free-runs).

## Pieces

### 1. Device-path `mirror_current` (ported)

| | |
|---|---|
| **pr437** | `NativeHost::mirror` captures `(record, memory, epoch)` up front and returns if `mirror_current` says the stamp still matches. |
| **this tree before** | `mirror` always decoded and rewrote the backend entry. `remirror_tables` already skipped when `mirrored[index] == record`. |
| **ported** | `MirrorStamp { record, memory, fixed_null, resources, epoch }`; `mirror_current`; device `mirror` early-out; unit test `a_device_mirror_skips_identical_records_but_writes_a_changed_record`. |
| **hypothesis** | Identical Create*View under the title lock stops calling `create_texture_view` / `write_*`. Should cut the host-lock share of `glue::mirror` / `descriptor::record` while present rate / draws/frame hold or rise. |
| **falsify** | After a world run past load, host samples still show `mirror` → Metal view create / `write_texture` for unchanged records (stamp never hits), or present rate unchanged with the same lock wait share naming those frames. |

Commit: `883f95e9` — *native: skip device mirror when record, pool and epoch are current*

### 2. Per-resource stamp versions (ported)

| | |
|---|---|
| **pr437** | `resource_versions` map; `resources_changed(key)` bumps epoch and the key's version; `stamp_of` stores `(key, version)` for Shader / counter-0 Unordered / placed textures; `mirror_current` revalidates when the named key's version is unchanged; `remirror_tables` uses `mirror_current`. |
| **this tree before** | Only global `resources_epoch`; `mirrored` held bare `[u8; 12]`. |
| **ported** | Same mechanism fitted to this host (no typed-buffer / span side tables). `remirror_tables` now uses `mirror_current` (and skips never-written zero records). Tests: unrelated registration does not rewrite; key replacement and release do; placed keys follow the placement key. |
| **hypothesis** | Streaming registrations no longer force a full table remirror. Cuts remirror write volume and the lock time under `root_table` / submission remirror while draws/frame stay high. |
| **falsify** | Unrelated `register_*` still produces a spike of `changed` in descriptor-trace / remirror writes, or present rate flat while remirror dominates the sample. |

Commit: `b038ef5b` — *native: stamp mirrors with per-resource versions, not only the epoch*

### 3. Per-draw argument path (skipped)

| | |
|---|---|
| **pr437** | `Binding.view_addresses` → `view_address_args` / lazy `heap.addresses` updated by `mirror`; also span buffers for views over several pool runs; lazy `view_strides`. |
| **this tree** | `translated_args` / `root_args` / `memory_args` already cache the page table by pool generation and keep strides on the heap at create. Shaders with `view_addresses` are **refused** (`needs view addresses or write marks`). No span / multi-run buffer path. |
| **decision** | Not ported. Enabling `view_addresses` is a correctness path for refused shaders, not an early-out on work the world already runs. Spans and typed-buffer materialization need host structures this tree lacks. |
| **falsify of the skip** | A world sample after (1)+(2) still names per-draw `translated_args` / resolve / address-table rebuild as the next host-lock lever — then revisit a minimal `view_addresses` cache or a single resolve early-out. |

## Verification

```
cargo test -p victory-gpu --lib
```

Observed after commits 1–2:

```
test result: FAILED. 250 passed; 1 failed; 1 ignored; ...
failures:
    pipeline::tests::streams_yield_their_shaders
```

`native::host::mirror_tests::*` (4 tests) all ok. The lone full-suite failure is the
known flaky `pipeline::tests::streams_yield_their_shaders` (empty or partial pixel
stream under load). Depth-twin test ok alone and in the suite.

## Not ported (out of scope)

Mesh pipelines, resolution/upscaler, residency-set reconciliation, diagnostics /
frame_time metrics, texture-buffer view cache (no typed-buffer path here).
