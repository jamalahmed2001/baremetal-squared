# Green flicker on the boot movie

## Baseline (clean tree at `88ac527e`, previous attempt stashed)

```
cargo test -p victory-gpu
# test result: FAILED. 412 passed; 2 failed; 6 ignored
# failures:
#   native::tests::texture_tests::a_placed_texture_goes_when_replaced_and_with_its_pool
#   native::tests::texture_tests::a_placed_texture_view_makes_and_fills_its_texture
```

Those two failures are pre-existing on `mac-opt` after `8188baa3` (deferred host
textures): placed views leave the texture pending, but the tests still asserted
`host.knows` at view-write time. They are not caused by the blank/hot fix.

## Mechanism

The intro draws one YCbCr frame per present into a 3840×2160 sRGB target, sampling three
`R8_UNORM` planes (Y 3840×2160, U/V 1920×1080), three sets in turn. Zero planes convert to solid
green `(0, 193, 0)`.

Title memory for those planes is brought into host textures by `native/textures.rs`:

1. First upload of all zeros → `Tracked::blank`, key on `Title::blank_keys`.
2. Each submission probes blank keys (`probe_nonzero`, middle 256 B) and hot keys (8 sampled
   pages). A change queues a whole read (`sync_jobs` → `prepare` → `sync_apply`).
3. After non-zero content uploads, the plane is hot for `HOT` (600) submissions so whole rewrites
   are seen without waiting for the background scanner.

## Evidence for the failure mode

Unit evidence (fails on the clean tree, passes with the fix):

1. **`a_plane_first_uploaded_with_content_is_hot_for_the_next_rewrite`**
   Content is in title memory before `realize`. First upload is non-blank; without the fix
   `hot_keys` stays empty (`sync_apply` required `t.uploads > 0` before incrementing), so the
   next whole rewrite is not re-read at the next submission.
2. **`a_blank_plane_stays_probed_until_content_uploads`**
   After a blank upload and a write, `sync_jobs_within(None)` (probe only) must leave the key on
   `blank_keys`. Without the fix, `probe_round` cleared `blank` and removed the key as soon as
   `probe_nonzero` saw a write — before `sync_apply` confirmed a non-blank upload.

Deferred realization (`8188baa3`) makes (1) the common path for movie planes: they are often
bound only after the decoder has written. With the texture budget off, `names_wanted` also skips
`keep_named`, so a pending plane only reaches the host when remirror asks for it (`wanted`).

## Instrumentation

`VICTORY_TRACE_TEXTURE_PROBE=1` logs each hot/blank probe and each upload:

```
texture probe blank key=… fmt=… WxH size=… blank=… written=…
texture probe hot   key=… fmt=… WxH size=… hot_until=… blank=… skipped=… sampled_sees_writes=… changed=…
texture sync        key=… fmt=… WxH size=… uploads=… blank=… hot_until=… skipped=…
```

Movie planes: `fmt=28` (`R8_UNORM`), `3840x2160` (Y) and `1920x1080` (U/V). Off by default; no
behaviour change when unset.

## Fix

- Blank probe only queues the dirty read; `sync_apply` removes from `blank_keys` and sets hot
  when non-zero content actually uploads.
- Any non-blank upload of a sampled texture is hot (`HOT` submissions), including the first.
- Remirror of a missing image resource always pushes it to `wanted` (pending as well as evicted).
- Placed-texture tests updated for deferred realization (realize after the view leaves it pending).

## What would falsify this

- `VICTORY_COUNT_GREEN=1` still counts green frames through the movie after this change.
- `VICTORY_TRACE_TEXTURE_PROBE=1` shows plane keys with `changed=1` / `written=1` every frame but
  `uploads` not advancing (probe hits, upload path broken elsewhere).
- Green with `hot_until` fresh and uploads advancing every frame (wrong draw/present path, not
  texture sync).

## After fix

```
cargo test -p victory-gpu
# test result: ok. 416 passed; 0 failed; 6 ignored; 0 measured; 0 filtered out; finished in 9.58s
```
