# S2 — finished Metal entries at create time (inplace title slots)

Date: 2026-12-01  
Branch: `perf/inplace-desc`  
Worktree: `upstream/wt-inplace`  
**Do not push. Do not run the game from this report alone without `game.lock`.**

## What was built

`VICTORY_INPLACE_ENTRIES` (off by default):

| Mode | Behaviour |
|---|---|
| unset / other | classic 12-byte `[VIEW_TAG, index, generation]` slots; remirror unchanged |
| `=1` | after a successful plain-buffer `mirror_quick`, write finished Metal `[gpuVA, 0, size]` (24 B) + 8-byte tag into the 32 B title slot; remirror applies those slots with a keep-table strided write (no view-table decode) |
| `=check` | old remirror still runs; after each mirrored slot, compare title inplace words to Metal twin; on mismatch log + count + **keep the old Metal result** (fail closed) |

Files (uncommitted):

- `crates/victory-gpu/src/native/inplace_entries.rs` (new; pack/unpack, mode, strided helpers, counters, unit tests)
- `crates/victory-gpu/src/native/host.rs` — publish after `Quick::Buffer`, remirror apply/check, keep table cleared on pool-table generation bump
- `crates/victory-gpu/src/descriptor.rs` — `slot_record` so `view` / `with_view` still resolve when the slot holds inplace layout
- `crates/victory-gpu/src/native/mirror_cache.rs` + Recording/Capture backends — `Descriptor: Clone` + `descriptor_with_words`
- `crates/victory-metal/src/gfx.rs` — `Descriptor::with_words`
- `crates/victory-metal/src/frame_time.rs` — `inplace_fallback`, `inplace_strided`
- `docs/native-host.md` — switch documented

Diff size: **+251 / −17** on tracked files plus **279** lines new module ≈ **530** lines total (task asked to stop near ~500; left as-is — core path only, no extra kinds).

Binary (CONFIRMED):

```
target-inplace/release/victory
Mach-O 64-bit executable arm64
sha16=1a81c2c66b916649
```

Built with: `nice cargo build --release -p victory -j4 --target-dir target-inplace` after `pgrep -x victory` was empty.

## (a) Every reader of the 12-byte tag (file:line)

Writers / parsers of title-slot `[VIEW_TAG, index, generation]` (or the 12-byte record derived from a slot):

| Site | Role |
|---|---|
| `descriptor.rs:609` | **writer** — Create*View `record()` stores classic 12 B first |
| `descriptor.rs:648-655` | `slot_record` — macOS + inplace on: reconstruct classic 12 B from trailing tag; else read first 12 B |
| `descriptor.rs:668-673` | `views_current` — Windows host sync; compares `tag == VIEW_TAG` |
| `descriptor.rs:679-683` | `view(handle)` via `slot_record` |
| `descriptor.rs:689-693` | `with_view` via `slot_record` |
| `descriptor.rs:717-721` | `ViewRecords::get` — parses 12 B record words |
| `descriptor/host.rs:666-667` | Windows `sync_slots` reads `[u32; 3]` per slot |
| `descriptor/host.rs:710-713` | Windows `HostHeap::mirror` reads `[tag, i, generation]` |
| `descriptor/host.rs:752` | Windows re-read of the same three words |
| `native/host.rs:592-597` | `record_at` — inplace-aware via `record_from_slot` |
| `native/host.rs:606-612` | `record_loaded` — same |
| Callers of `record_at` / `record_loaded` / `view` / `with_view` / `view_record` | remirror, glue `mirror_plan`, draws, batch sync, tests — all go through the helpers above |

**Layout when published:** bytes `0..24` = Metal entry; bytes `24..32` = `(index:u32, generation:u32)`. Classic `VIEW_TAG` at offset 0 means “not inplace”. Readers listed above either go through `slot_record` / `record_at` (updated) or are Windows-only (`descriptor/host.rs`) and never see macOS inplace publishes.

## (b) Entry kinds whose 24 bytes are NOT known at Create*View / plain create-time

| Kind | Why unknown at create | This change |
|---|---|---|
| Typed buffer / `texbuf_made` | `textureViewID` from lazy `write_typed_buffer` | **old path**; `words[1] != 0` → `inplace_fallback` (`host.rs` publish) |
| Texture / image / `view_made` | Metal texture view ID made at mirror | **old path** (only `Quick::Buffer` publishes) |
| Spans / multi-mapping buffers | `resolve_pool_followed` returns `None` → general path | **old path** |
| Pool re-wrap / address change (`miss_stale` class) | Metal `gpuVA` in the title slot goes stale when mappings move | keep table **cleared** on `memory.generation()` bump → remirror falls back (`inplace_fallback`) until republish |
| Samplers (16 B stride) | different heap stride | out of scope |
| Placed textures / object SRV-UAV needing realize | need TITLE realize before words exist | **old path** |
| Empty / foreign / dead records | no Metal entry | **old path** |

**Started with plain buffer views only** (`mirror_quick` / `Quick::Buffer`: constants and raw buffer SRV/UAV in one pool mapping) — the ~61% `mirror_quick` / `miss_uncacheable` class from g2 sizing.

## Offline proof (CONFIRMED)

```
nice cargo test -p victory-gpu --lib inplace -- --nocapture
# arm64 host, no --target

running 6 tests
test native::inplace_entries::tests::check_detects_corrupted_entry ... ok
test native::inplace_entries::tests::title_memcpy_keeps_valid_entry ... ok
test native::inplace_entries::tests::classic_tag_is_not_inplace ... ok
test native::inplace_entries::tests::slot_round_trip ... ok
test native::inplace_entries::tests::strided_copy_matches_packed_entries ... ok
test native::host::mirror_tests::inplace_strided_apply_equals_mirror_words ... ok
test result: ok. 6 passed; 0 failed
```

Covers: slot round-trip; title memcpy of a slot keeps a valid entry; strided 32→24 equals packed entries / mirrored words; corrupted entry disagrees (check signal).

Game was **not** run (task).

## Env line for a world run

Use the consol-all template (`upstream/runs/consol-all-20261201-203210/{env,run}.sh`) **unchanged keys**, add one switch, and lock:

```bash
export VICTORY_INPLACE_ENTRIES=check   # or =1 after check agrees
# then the rest of env.sh (VICTORY_KEYS comma-list kept as-is), and:
/usr/bin/lockf -k /Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock \
  timeout 150 nice tools/macos/run-native.sh --headless --seconds N <game folder>
```

Binary to use: `upstream/wt-inplace/target-inplace/release/victory` (`sha16=1a81c2c66b916649`).

Judge only after a **settled** band (draws 3000–12000 for ≥3 minutes). Proof numbers for On: `inplace_strided` high, `inplace_fallback` explained, mirrors/remirror drop vs baseline; for check: `inplace entries check` with `differences=0` for hundreds of frames.

## Notes

- g2 report lived at `upstream/wt-g2/reports/g2-descriptors-in-place.md` (not in this worktree); S2 is the finished-entry-in-slot design, not `VICTORY_RAW_HEAP_PUBLISH`.
- Residency for strided apply uses a keep table keyed by `(view_index, generation)` captured at publish (title memcpy preserves the tag → same keep). Missing keep → `inplace_fallback` + old mirror.
