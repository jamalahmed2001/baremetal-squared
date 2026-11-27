# Texture / world-draw refusal translation (`fix/textures`)

Base: `mac-opt` (`88ac527e`). Corpus: `rca/refused-298` (6141 containers).
Harness: `REFUSALS=<dir> cargo run --release --example refusals -p victory-shader`.

## Baseline (this tree, before translator changes)

```
containers=6141 translated=3875 refused=2266
   723  a view address field the table gives as 0: a buffer's stride or swizzle
   309  a descriptor neither loaded nor built
   299  a lane mask read as data
   210  barycentrics read directly
    83  the first half of an interpolation
    76  a hardware SGPR input
    76  a view address field the table gives as 0: a buffer's record count or format
```

`cargo test -p victory-shader --lib`: **403 passed**, 3 ignored.

---

## Class 1 — whole buffer descriptor (stride / record count / format)

| | |
|---|---|
| **Site** | `NativeHost::address_words` (`victory-gpu/src/native/host.rs`); `Lower::view_addresses` `BUFFER` / `BUFFER_REST` (`victory-shader/src/emit/lower.rs`) |
| **Pattern** | Programs load a table/heap buffer V# as four dwords and read dword 1 bits 16–31 and/or dwords 2–3 (stride, `NUM_RECORDS`, type word) to size loops or rebuild a raw view (`and 0xc000ffff`, `or 0x30000000`). The table held only the base address. |
| **Fix** | **Not applied here.** Issue [#386](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/386) is claimed; open PR [#387](https://github.com/LakshanSivakumar/Native-Victory-macOS/pull/387) (CI green) already implements `descriptors::buffer_words` (address, stride, record count, nominal dword 3) and relaxes the translator mask to dword 1 bits 0–29 + dwords 2–3. |
| **Corpus A/B** | Not measured with a local change (would duplicate #387). |
| **Test** | On #387: `buffer_views_give_the_console_descriptor_words`, `a_buffer_descriptors_record_count_and_type_word_read_as_numbers_translate`. |

**Status: BLOCKED** — claimed work with an open PR. See QUESTION at end of agent turn.

---

## Class 2 — `a lane mask read as data` (~299)

| | |
|---|---|
| **Site** | `Lower::get` / `Lower::sop` (`LANE_MASK`); readers such as `v_mov_b32` of a tracked mask |
| **Pattern** | `sop` leaves mask destinations as `Val::Missing(LANE_MASK)`. `get` only balloted when `mask_ok` was set (mask ops / popcount). A plain `v_mov` of a mask kept the Missing and refused. |
| **Fix** | Ballot a tracked mask in `get` whenever `mask_data` is Console or Host, not only when `mask_ok`. `mask_dword` still refuses host-unsafe shapes (shifts, other-width saveexec, …). Mesh (`MaskData::None`) stays gated by `mask_ok`. |
| **Corpus A/B** | **translated 3875 → 3875 (+0).** The 299 class count is unchanged. Side effect: 13 joins moved from `…could not make` into `…data, on the host's lanes` (43→56), i.e. they get further and then hit the shape claimed by #444 / PR #448. |
| **Test** | `gfx_refusal_tests::a_pixel_program_reads_a_lane_mask_as_data_through_v_mov`. Updated expectation in `mask_tests::pixel_and_other_width_mask_number_negatives_stay_refused` (`s_bfm` on EXEC now names the shift). |

**Status: ASSUMED** for the synthetic pattern; **CONFIRMED +0** on the refused-298 corpus for newly translated containers. The remaining 299 need a further fix (many look like host-lane join / shift territory already claimed).

---

## Class 3+ — barycentrics / first half of an interpolation

| Class | Claim |
|---|---|
| barycentrics read directly (~210) | #406 / PR #409 |
| the first half of an interpolation (~83) | #455 |

**Status: BLOCKED** — claimed; not started.

---

## Harness

- `examples/refusals.rs` — corpus counter by reason (also `REFUSALS_VERBOSE=1`).
- `examples/disasm.rs` — `VICTORY_AT` / `VICTORY_WINDOW` around a refusal offset; container path via `native_programs`.
