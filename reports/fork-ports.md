# Fork graphics/shader ports (`port/fork-graphics`)

Base: `fix/intro-draw-queue`. Source: `fork/lit-world/base-3` (+ check of `fork/fix/shader-refusals`, `fork/fix/image-size-query-as-image`). Hand-ports only; no merge, no push, no PR.

Corpus: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/dumps/first-binds-corpus`  
Sweeps: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/dumps/corpus-sweeps/forkport-*.tsv`  
Bar: **0 regressions**. Baseline and final: `ok 3763 / refused 365` (4128 shaders).

Verdict key: **CONFIRMED** (ported + corpus + test), **ASSUMED** (already in tree / equivalent), **BLOCKED** (not done / needs human).

---

## Ported (one class per commit)

### 1. `b9b72f3f` → `d4692737` — SRV component mappings

**What:** Apply `ViewDesc::swizzle` / Shader4ComponentMapping when binding SRVs; dump BCPack chunks. Wrong channel order otherwise (swizzle: wrong colours).

**Defect:** Correctness only on intro/world picture (no verified green-glitch surface for swizzle alone). Without a channel dump of a known-swizzled view, we cannot claim a picture fix.

**Corpus:** `forkport-baseline.tsv` → `forkport-after-swizzle.tsv` — regressions 0; newly translated 0; output changed 0.

**Tests (arm64):** `native::descriptors::tests::a_texture_views_component_mapping_is_its_swizzle` — ok.

**Verdict: CONFIRMED**

```
REGRESSIONS ...: 0 (none)
test ...a_texture_views_component_mapping_is_its_swizzle ... ok
```

### 2. `4d5605ec` → `cc368b9d` — image dword-1 null from view addresses

**What:** A null test of an image's dword 1 from the view-address table distinguishes a real view from an empty heap entry (otherwise a view can read as empty).

**Defect:** Correctness only — empty-view mis-classify; not tied to a visible intro/world pixel without a targeted dump.

**Corpus:** `forkport-after-swizzle.tsv` → `forkport-after-dword1-null.tsv` — regressions 0; changes 0.

**Tests:** `heap_tests::a_null_test_of_view_addresses_tells_a_view_from_an_empty_entry`, `heap_tests::an_image_whose_width_bits_in_dword_1_are_0_is_no_null_descriptor` — ok.

**Verdict: CONFIRMED**

```
REGRESSIONS ...: 0 (none)
test ...a_null_test_of_view_addresses_tells_a_view_from_an_empty_entry ... ok
test ...an_image_whose_width_bits_in_dword_1_are_0_is_no_null_descriptor ... ok
```

### 3. `cb1e8b7e` → `2306ceb9` — spilled descriptor join (several paths)

**What:** A descriptor spilled to one VGPR lane on several paths is a join of the spilled ones (`spill_phi` / slot).

**Defect:** Correctness only — wrong uniform handle / refused translation class; no picture claim.

**Corpus:** `forkport-after-dword1-null.tsv` → `forkport-after-spill-join.tsv` — regressions 0; changes 0.

**Tests:** `emit::lower::tests::a_descriptor_spilled_on_two_paths_is_the_one_of_the_path_taken`, `emit::gfx_refusal_tests::a_pixel_program_reads_back_an_sgpr_spilled_on_two_paths` — ok.

**Note:** Sibling `7c527f85` (phi agrees when spills share one origin) already in tree as `75c5b97a` — not re-ported.

**Verdict: CONFIRMED**

```
REGRESSIONS ...: 0 (none)
test ...a_descriptor_spilled_on_two_paths_is_the_one_of_the_path_taken ... ok
```

### 4. `5d4b4822` → `eab23792` — `spill_of_missing`

**What:** A spilled dword the host has no value for leaves its lane unwritten when only its reload reads it (adapted for our rebuilt dword5 / view-address Missing).

**Defect:** Correctness only — refused-as-data / wrong lane data without a picture surface.

**Corpus:** `forkport-after-spill-join.tsv` → `forkport-after-spill-missing.tsv` — regressions 0; **output changed 2** (still ok):

```
output changed (ok before and after): 2 (compute 2)
compute_3214f4b182ea69c3 compute_822de016117fac5c
REGRESSIONS ...: 0 (none)
```

Fingerprints change is expected: Missing spill lanes no longer force a fabricated value into those two computes. Still translate.

**Tests:** `emit::lower::tests::a_descriptor_dword_with_no_host_value_spilled_and_restored_is_no_data_read` — ok. (Also spill worklist bound / seen-set so corpus does not hang.)

**Verdict: CONFIRMED** (changed outputs explained; 0 regressions)

### 5. `0353d0f4` → `4e99af06` — null resource clears heap entry

**What:** `CreateShaderResourceView` of resource 0 clears the heap entry so size queries read 0, not the previous texture.

**Defect:** Correctness only — stale size after a null SRV; no verified picture without a size-query dump.

**Corpus:** `forkport-after-spill-missing.tsv` → `forkport-after-null-clear.tsv` — regressions 0; changes 0.

**Tests:** `heap_tests::a_texture_entry_never_written_or_null_has_size_0` — ok.

**Verdict: CONFIRMED**

```
REGRESSIONS ...: 0 (none)
test ...a_texture_entry_never_written_or_null_has_size_0 ... ok
```

### 6. `689df8e1` → `129ef050` — `Options::pixel_reads` (halves left out for room)

**What:** Guessed VS/MS re-translated with `pixel_reads`: export the `HALF`s the pixel reads (and only the `TEXCOORD`s it reads / copies) when the mesh-size guess dropped those halves. Otherwise MSC refuses the pair (fragment inputs mismatch mesh outputs).

**Defect:** Correctness only for pipeline link — converter refusal, not a measured pixel of intro/world. Fixes real refused guessed pairs (fork cited hashes); we proved the mechanism on Metal with a hand-assembled 10-param mesh + attr9 f16 read.

**Corpus:** `forkport-after-null-clear.tsv` → `forkport-after-pixel-reads.tsv` — regressions 0; changes 0 (compute corpus; option is graphics-only).

**Tests:** `mesh_tests::halves_left_out_for_room_are_exported_for_the_pixel_program_that_reads_them` — ok (guess alone `MeshRefusal::ConversionFailed`; with `pixel_reads`, mesh pipe links and draws `[128;4]`).

**Verdict: CONFIRMED**

```
REGRESSIONS ...: 0 (none)
test ...halves_left_out_for_room_are_exported_for_the_pixel_program_that_reads_them ... ok
```

---

## Already in our tree (not re-ported)

| Fork | Ours | Notes |
|---|---|---|
| `7c527f85` spilled-descriptor phi one origin | `75c5b97a` | Same subject; ancestor of HEAD |
| `7f279f71` lane-mask merge under EXEC | `db6c3bd6` | Same subject; ancestor of HEAD |
| `f07d08ae` per-lane mask joins | ≈ `19788eed` (harvest #466) | Same intent; in tree |
| `d43ff0fa` heap buffer view follows title pages | `1d25f961` | Same subject; ancestor of HEAD |
| `3926ccf3` described pipelines get page table | `gfx_page_table()` default-on + `described_vertex_and_pixel_shaders_read_the_pool` | Behavior present; fork always passes `memory=true`, we gate with env `VICTORY_GFX_PAGE_TABLE` (default on). No extra commit. |
| `c0a78f8b` dword 5 from getDimensions (`fork/fix/shader-refusals`) | `2f360a69` | Same commit content / subject |
| `fork/fix/image-size-query-as-image` (#407) | overlaps `4321e6e5` / related view-address work | Skip; already covered |

**Verdict: ASSUMED** for the rows above (subject / behavior match; no hand-port needed).

---

## Ignored (per brief)

- Windows-only `safe_read` (`556974a7`)
- Merges, docs-only
- Diagnostics: `VICTORY_TRACE_ROOT_MEMORY` ×2, `VICTORY_SKIP_DRAWS`, Pass trace ×2 (not trivial / not clearly useful enough to port)

---

## Whole-tree corpus (baseline → after all ports)

```
== changes ... forkport-baseline.tsv → forkport-after-pixel-reads.tsv
   newly translated: 0 (none)
   output changed (ok before and after): 2 (compute 2)
   other reason now: 0 (none)
   only in one sweep: 0 (none)
   REGRESSIONS ...: 0 (none)
```

The two fingerprint changes are exactly the `spill_of_missing` pair (`compute_3214f4b182ea69c3`, `compute_822de016117fac5c`).

---

## Branch tip

```
129ef050 Guessed pipelines: ... Options::pixel_reads ...
4e99af06 native host: a view of no resource clears its heap entry
eab23792 shader: a spilled dword the host has no value for ...
2306ceb9 shader: a descriptor spilled to one VGPR lane on several paths ...
cc368b9d shader: a null test of an image's dword 1 ...
d4692737 gpu: apply shader-resource views' component mappings ...
```

No push. No PR.
