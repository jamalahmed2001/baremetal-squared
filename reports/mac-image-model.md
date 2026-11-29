# Mac-shaped image model: host gpuAddress for dword 0, GPU detile

Branch `perf/mac-image-model` from `vibe/console-budget-footprint-639` (`c634b25b`).
Prerequisites cherry-picked: dword 5 (`ca0cd4eb`), dwords 6–7 (`294db7ba`), spill-mask (`fcef24ce`).

## 1. Image dword 0 — host `gpuAddress`

### Before

| Path | Dword 0 |
|---|---|
| `descriptor::texture_words` / `image_words` | always `0` |
| `NativeHost::address_words` | returned those size fields unchanged |
| Translator `view_addresses` IMAGE[0] held mask | `0` → refuse if seen |
| Translator `descriptor_data` | `Missing("…an image's base address (dword 0)")` |

Comment in tree: host has no title GPU VA to rebuild there (vis104 / refusals-2).

### After (`ef599c99`, gated `ad0ee7e2`)

| Path | Dword 0 |
|---|---|
| `NativeHost::image_gpu_address` | `resolve(title)` → pool wrap → `backend.gpu_address` |
| `address_words` | dword 0 = `gpu as u32`; dword 1 bits 0–15 = high half; width bits 30–31 kept |
| `view_addresses` IMAGE[0] | held `!0`; IMAGE[1] held `0xC000_FFFF` |
| `descriptor_data` | loads dword 0 (and OR address-high into dword 1) from the view-address table **only when the load covers dword 0 or 1** |

Unmapped / unresolved images stay 0. Loads through a nonempty address see the **console tiled** layout in the wrapped pool — not Metal linear texels. Address fix and GPU detile are one picture for those recovered draws.

### Corpus (refused-299, 6141 containers)

Same-tree A/B: tip before dword0 (`fcef24ce`) vs after (`ad0ee7e2`), and vs prior `after-spill-mask.tsv`:

| | spill-mask TSV | after dword0 |
|---|---:|---:|
| `an image's base address (dword 0)` | **298** | **0** |
| Same-tree regressions (7 containers that looked like regs vs spill-mask TSV) | — | **0** (already refused on `fcef24ce`) |

297 computes advance image dword 0 → `a buffer's dword 1 (address high bits, stride, swizzle)` (next wall). Net newly translated vs spill-mask TSV includes unrelated baseline drift; the dword-0 class itself is cleared.

Unit tests: `image_descriptor_dwords_5_to_7_read_as_data` (dword 0 mov), `view_address_fields_the_table_gives_as_0_are_refused`, `image_gpu_address_fills_view_address_dword_0`.

## 2. GPU detile

**Status: not landed in this tip.** Design (audit / `docs/metal-backend.md`): wrap pool once; one `MTLTexture` per distinct physical range (`Tracked.pool_origin`); compute (or run-list blit) reads the wrapped `MTLBuffer` and writes linear texels — CPU never stages the ~219 MB/frame.

Today: `textures::prepare` still CPU `Layout::detile` + `upload_texture`/`replaceRegion`. `sync_prepare` + `hold_sync` still own that bill.

Next commit shape: `Layout` run list → Metal compute copy from pool buffer → texture; skip CPU texel memcpy in `prepare` when the path is armed; measure `sync_prepare`/`hold_sync` and GPU ms.

## 3. Whole-frame / pixel proof

**Pending game lock** (another `victory` held `game.lock` during this session). Planned:

- Harness `…/T/opencode/arm-fast.sh <n> target-macimg-arm/release/victory` budget 4348, >150 world frames
- Frame-index dump (`VICTORY_FRAME_DUMP`) vs tip before dword0
- Report draws with/without recovered computes (restoring draws adds GPU work)

Binary ready: `target-macimg-arm/release/victory` arm64 sha `ac0ce0e940e72896…` (post `ad0ee7e2`).

## Commits

| Commit | Class |
|---|---|
| `ca0cd4eb` / `294db7ba` / `fcef24ce` | prerequisites (dword 5–7, spill-mask) |
| `ef599c99` | image dword 0 = host gpuAddress |
| `ad0ee7e2` | only load address when the program reads it |

## Verdict

- **CONFIRMED** — image dword 0 refusal class 298 → 0 on refused-299; same-tree regressions 0; unit tests green; dword 0 is host `gpuAddress` of wrapped backing; tiled loads still see console layout.
- **ASSUMED** — world draw drop for this class tracks the corpus clear (~78 draws in next-000421 after vis104); picture identity for already-correct frames holds because those draws were already refused.
- **BLOCKED** — GPU detile not in tree yet (CPU path unchanged); whole-frame ms / pixel A/B waiting on game lock (`victory` pid held lock).
