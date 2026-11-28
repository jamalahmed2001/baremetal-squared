# Rosetta world texture hashing (~24% of frame)

## TRACE reading

Live `VICTORY_TRACE_TEXTURE_SYNC=1` was not taken here (orchestrator owns the GPU and game
files). The tree's own published world TRACE (`docs/native-host.md`, "Texture sync without the
host's lock") for one second of world:

- 45 batches, 1,670 textures, 840 MiB
- of those: 290 first-time, **680 unchanged**, 780 partly unreadable
- under the lock: hot probes 28 ms, blank probes 81 ms, uploads 94 ms
- off it: prepare 0.41 s wall; on reader threads **read 0.5 s, hash 0.44 s, detile 0.24 s**

A Rosetta world sample (~2.4 fps) attributed **~24% of all samples** to BLAKE3
(`compress_subtree_wide` / `hash_many`) on the whole-buffer path in `textures::prepare`, not
the sampled probe.

## Dominant term

**Re-reads of `dirty` textures that hash unchanged**, paid in whole-buffer BLAKE3.

Evidence: unchanged (680) outnumbers first-time (290); hash thread-time ≈ read; the Rosetta
sample lands on whole-buffer compress, not probes. Hot probes and uploads are smaller under the
lock. The scanner uses the same whole hash off-submission. `Watch::seen` already skips
re-reporting what a submission just uploaded (test
`a_texture_just_uploaded_is_not_read_again_until_it_changes`); the remaining cost is BLAKE3 on
textures that still enter `prepare` (periodic whole checks, probe-dirty, partial re-reads).

Under Rosetta, BLAKE3's AVX2 path is emulated (~0.45 GB/s; see `texture.rs` Wine-path comment).
Fault tracking stays off (issue #1).

## Fix

Replace BLAKE3 with a scalar 128-bit non-crypto fingerprint (`ContentHash` /
`ContentHasher`) for texture **change detection** only (`Tracked::last`, `Watch::seen`,
probes, scanner, `prepare`). Shader/DXIL cache keys and `placed_key` keep BLAKE3.

No new dependencies. Streaming `update` matches a single whole-buffer hash (scanner chunks).

## What would falsify it

- A post-fix Rosetta TRACE where `hash` ms is still the largest off-lock term and a sample still
  shows `compress_subtree_wide` as the top symbol (hash swap did not take effect, or another
  BLAKE3 caller dominates).
- Unchanged count collapses but hash ms does not (read or detile was the real cost; hash was
  only correlated).
- Correctness fail: a changed texture not uploaded, or a just-uploaded texture re-read before
  the next write (`a_texture_just_uploaded_is_not_read_again_until_it_changes` / probe tests).
