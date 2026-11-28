# Harvest upstream PR #428 (host texture-copy memory)

Branch: `mem/tex-oom-428` (from `arm/fixes`)  
Upstream: `4ce427f9` then `aa8f3a17` (PR #428)

## Commits

| Commit | Message |
|---|---|
| `d64ed7c4` | gpu: evict covered placed textures under budget and trim unmapped mips |
| `501d18c5` | gpu: track host texture bytes, deduplicate pool aliases, and evict cold heap copies |
| `c0134b1b` | gpu: complete Tracked host_bytes fields in unit fixtures |
| `1765cc9f` | gpu: give up covered copies before the texture budget |

The last two are arm-harvest follow-ups (fixture fields the cherry-pick left incomplete; sync order so `covered_evicted` is recorded before `keep_to_budget`).

## Conflict resolutions (`4ce427f9`)

Strategy: keep arm-host structure; layer PR memory logic on top. No arm feature reverted.

### `glue.rs`

- **Resolution:** keep arm (`ours`). Arm already maps title mips through `Title::copy_level` / `dropped_count` (handles `full_levels` and runtime dropped/trimmed counts). PR’s `host_mip(dropped, mip)` was for the older call sites; not needed. `trace_encoder_copy` kept.

### `title.rs`

- Kept arm: `FlowSnap`, `DescriptorBackend` bound, `full`, `heap_read`, `alias_copies`, `covered: HashMap<usize, usize>` (displacing key), `covered_queue`, `covered_clear`, `covered_history`, `shared: Vec<…>`, `reread_placed`, `stale`, etc.
- Added PR: `placed_pools` / `placed_chunks` / `placed_pool_reach`, `covered_epoch: HashMap<usize, u64>`, `covered_evicted`, `trimmed` / `trimmed_pool_gen`, `gpu_epoch` / `retired_epoch` / `queue_fences` / `pending_epochs`, and epoch fence signalling in `pump`.

### `textures.rs`

| Area | Resolution |
|---|---|
| `host_desc` | Keep `host_desc_without`; add PR `host_desc_with` (clamp to ≥1 mip); `host_desc` → `host_desc_with` |
| `Tracked` | Add PR `dropped`; keep arm `ContentHash` / other fields |
| `realize` | Arm `full` / register_depth / attachable / remirror / `share_late`; PR `unmapped_leading_mips`, trim bookkeeping, pool tracking, `covered_evicted` revive |
| `texture_released` | Arm share/alias/full cleanup **and** PR `trimmed` / `untrack_placed_pools` / `covered_epoch` |
| `texture_placed` / `give_up_overlapped` | Arm covered-clear / history / `placed_again` **and** PR physical `pool_ranges` overlap + epoch stamp |
| `give_up_covered` | Arm round-robin `COVERED_CHECKS`, `heap_read_lately`, covered-clear/`cover_texture` **and** PR epoch retirement + budget eviction of shown copies (`evict_texture` + `covered_evicted`). Under budget, shown covered copies wait for epoch (do not clear early) |
| `begin_sync` | Arm phases (`trim_heap_reads`, `stale_audit`, lock timing) + `upgrade_trimmed_textures`; order later fixed so `give_up_covered` precedes `keep_to_budget` |
| `jobs` | Prefer `t.dropped` (PR) over `host.dropped_count` so trimmed mips skip correctly |
| Auto-merged clean | `host.rs` (`upgrade_texture`), `memory.rs` (`pool_ranges`, `any_mapped`), `docs/native-host.md` |

### `texture_tests.rs`

- Kept all arm tests.
- Appended PR tests: heap-shown covered eviction after GPU retire; VA-alias pool overlap; revived covered re-cover; unmapped leading mip trim. Pool-overlap assertion also accepts `is_covered` (arm covered-clear path) as well as `is_evicted`.

## Conflict resolutions (`aa8f3a17`)

### `title.rs`

- Kept arm covered/clear/history/full/heap_read/alias_copies.
- Added PR `at_pool: HashMap<(usize, u64), Vec<usize>>`.

### `textures.rs`

- Kept arm depth/attachable registration and `VICTORY_PLACED_SHARE` identical-copy comment.
- Took PR `host_bytes` live accounting, `at_pool` indexing, `identical_copy(..., pool_origin)`, cold heap eviction under budget. Did **not** take PR’s nested `static SERIAL` (arm already has module-level `SERIAL`).

## Host-texture-bytes accounting (what the PR adds)

1. **`host_texture_bytes(desc)`** — approximate Metal allocation for a host `TextureDesc` (format block size × mip × slice). Used when leading mips are dropped/trimmed; otherwise `Budget.live` still uses title `info.size`.
2. **`Tracked.host_bytes` / `pool_origin` / `last_named_epoch`** — per-copy Metal size, single-chunk physical origin, and last-named GPU epoch.
3. **`Title::at_pool`** — identical sampled textures at distinct VAs over the same physical pool start share one host texture (dedup).
4. **`keep_to_budget`** — charges `host_bytes`; after unshown evictions, also evicts **cold heap-shown** copies with `last_named_epoch < retired_epoch`.

## What it should save

Measured problem this harvest targets (counts only):

- ~6476 MiB host texture copies vs ~2376 MiB distinct title texture memory (≈ **4.1 GiB extra** pinned).
- 0 MiB evictable while heap entries pin every covered copy.
- Causes addressed: covered copies waiting on `texture_in_use`; VA-only overlap missing pool aliases; re-realized covered copies staying resident; ~2184 partially streamed textures allocating Metal storage for unmapped leading mips.

Expected effect with `VICTORY_METAL_TEXTURE_BUDGET_MB` (and the new eviction/trim/dedup paths): host texture residency should track closer to distinct title texture memory (~2.4 GiB class) instead of the ~6.5 GiB duplicate/pin set — reclaiming on the order of **several GiB** of Metal texture memory so change-signal layers and the world can stay under IOGPU OOM. Exact post-harvest footprint is for the coordinator / `memfootprint` worker (game not run here).

## Tests

```text
cargo test -p victory-gpu -p victory-metal -p victory-backend -j6
# victory-gpu:  617 passed; 0 failed; 15 ignored
# victory-metal: 76 passed; 0 failed; 1 ignored
# victory-backend (+deps): all ok (EXIT 0)
```

PR bar tests (all ok):

- `covered_placed_copy_shown_by_heap_is_evicted_over_budget_after_gpu_retires`
- `a_placed_copy_covered_at_another_va_in_same_pool_is_evicted`
- `revived_covered_placed_copy_is_re_covered_and_evicted`
- `unmapped_leading_mips_are_trimmed_until_mapped`
- (from `aa8f3a17`, auto-merged) `identical_textures_across_va_aliases_share_one_host_texture`, `cold_retired_heap_shown_texture_is_evicted_under_budget_and_realized_again`

Game was **not** run (per task).
