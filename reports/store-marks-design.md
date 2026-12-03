# Store marks: write-driven descriptor remirror

Branch work: replace bound-table rescans with dirty slots from stores + resource reverse index.

## (a) Who can change a descriptor slot

| Writer | How the bytes change | `note_store`? |
|---|---|---|
| Lifted title stores (`sst*`, mask/string/atomic notes) | Plain stores into the adopted heap | Yes (arm store-hook slot → `note_store`) |
| HLE `memcpy` / `memmove` | Destination range | Yes (`ucrt/string.rs`) |
| Device `Create*View` / `CopyDescriptors` mirrors | Host `mirror` / backend write; record often already mirrored | No — entry is updated on the device path; remirror need not revisit |
| DirectStorage / other host writes into adopted heaps | Bypass lift and HLE | **No** — silent miss unless a fail-closed full scan runs |

`note_store` only covers the first two. Device mirrors are correct without marks. Un-noted host writes are an accepted gap (see fail-closed).

## (b) Invalidation without every-N full scan

Today `VICTORY_STORE_SITES_EVERY` (default 8) and “empty marks → full span” force a full scan so resource create/release is not missed: `clean_tables` / `stamp_current` key off a global `resources_epoch`, so any registration invalidates every table.

Replace that with a **per-resource reverse index** of mirrored slots whose `MirrorStamp.resources` names that key (maintained when a stamp is committed). On `resources_changed` / `forget_resource` / `release_resource` (and the same bump sites that already call `resources_changed`):

1. Bump epoch / versions as today.
2. For each live heap, mark those reverse-index slots dirty (`store_sites::mark_index`), same bitmaps `note_store` uses.
3. Remirror visits **only** marked runs. A bound table with no marks is **not visited** (no `table_scan`, no record loads).

Per-frame work ≈ slots written + slots whose named resource changed.

## (c) No-key stamps and pool generation

**No single resource key** (address-only buffers, samplers, constants, UAV+counter today): they are **not** on the reverse index. Under marks Use they remirror only when:

- `note_store` / `mark_index` dirties the slot (record rewrite), or
- a **pool-generation** or **spans** dependency forces a one-shot full scan.

While Use marks are active, `stamp_current` treats a no-key stamp as current when its pool generation still matches (resource epoch alone does not invalidate it). That matches “only visit marked slots”: an unmarked no-key slot is not rechecked for an unrelated texture registration.

**`memory.generation()` / `spans_made`:** any change since the last remirror requests a **one-shot full scan** for that submission (same fail-closed shape as overflow). Afterward marks resume. No periodic every-N scan.

## (d) Fail-closed → full scan (as today)

| Condition | Behaviour |
|---|---|
| `VICTORY_STORE_SITES=0` | Off: full remirror, no adopt |
| Unset / empty env | **Auto:** Use only if slot hook ready; else Off (today) |
| `=check` | Full remirror; marks still collected |
| `=1` / other | Use when ready |
| Hook missing / `SLOT_READY` false | No Use → full scan |
| Watch not armed / dirty overflowed | No Use → full scan |
| Heap not adopted (`MARKS.len == 0`) | No Use → full scan |
| Pool generation or spans changed | One-shot full scan, then Use again |

## Modes and metrics

- Opt out: `VICTORY_STORE_SITES=0`.
- Verify: `=check`.
- Default Auto → Use when `rt_store_hook_install_slot` installed and ready.
- Frame-time (off unless `VICTORY_TRACE_FRAME_TIME=1`): `store_marks_visited` (slot indices visited from marks), `store_marks_resource_epoch` (resource-epoch bumps this frame).

## Tests (offline)

`store_marks_*` in `mirror_tests.rs` plus `store_sites` unit tests:

- `note_store` remirrors only the told slot; an untouched slot is not visited
- resource release remirrors exactly the slots whose stamp names that key
- slot-not-ready, opt-out (`=0`), and `request_full_scan` each fall back to a full span
- seeded equivalence: marks path vs full scan produce the same host heap entries

Equivalence does **not** cover: DirectStorage / other host writes without `note_store`, UAV-counter secondary resource keys, concurrent title stores during remirror, or mid-submission plain stores after `clean_tables` marked a table.
