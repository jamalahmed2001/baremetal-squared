# present-hidden: visible window marked hidden, presents stop

Branch: `fix/present-hidden` (from `integ/v3` @ `512130ef`). Worktree: `upstream/wt-present`.

## Reproduction (CONFIRMED)

Windowed `--execute --console series-s` on the unfixed tree (wt-feed arm prove `next-004780`, same host, same day). AppKit cleared `NSWindowOcclusionStateVisible` while the window was still on screen; the event loop marked presents hidden and the display froze.

Exact line from that run (matches the live report at 21:25:28):

```
2026-11-30T21:25:28.753854Z  INFO victory_metal::present: present: the window's visibility changed hidden=true
```

In the same log, `hidden=true` toggled **26** times; **12** stretches lasted ≥ 1 s (longest **173.3 s**). During those stretches the skip path counts presents without drawing, so the title bar can show `no frame in 1.0 s` once PresentX stalls on a mid-acquire drawable, and the last drawn frame stays on screen.

```
hidden 2026-11-30T21:25:28.753854 .. visible 2026-11-30T21:25:46.311310 (17.6s)
hidden 2026-11-30T21:27:26.006355 .. visible 2026-11-30T21:30:19.328996 (173.3s)
```

Cause site (unfixed):

```rust
victory_gpu::set_window_hidden(minimized.as_bool() || occlusion & 2 == 0);
```

## State-machine bug (CONFIRMED)

`#333` taught us not to wait on `nextDrawable` when the window cannot be seen. The event loop treated “occlusion Visible bit clear” as that case. AppKit’s `NSWindowOcclusionState` only defines `Visible = 1 << 1`; a clear bit is **also** what you get before first show and on some focus / Space changes for a window the user can still see. So a visible window was marked `HIDDEN`, `try_present` skipped drawables, and (when a drawable request was already in flight) the title’s held present waited on an acquisition that did not complete → frozen display, audio still running.

## Fix

1. **`presents_hidden(minimized, occlusion)`** — returns `minimized` only. Occlusion is ignored for hiding. Unit test: `window::tests::presents_hidden_only_when_miniaturised`.
2. **`try_present` when `HIDDEN`** — always count as shown; if a drawable was already requested, drain it when it arrives but **do not** wait on an empty channel (closes the mid-acquire `#333` hang). Test: `a_hidden_window_does_not_wait_on_a_pending_drawable` (plus existing `a_hidden_window_presents_without_a_drawable`).

Genuinely miniaturised windows still skip drawables (`#333` kept). Wholly covered but non-miniaturised windows may ask for drawables again; that is preferred over false freezes.

## After verify (CONFIRMED)

Windowed fixed x86_64 binary (`target-present-fix/.../victory`, sha `de1d4fdd94d1a17b`), `--execute --console series-s`, focus away/back via Finder then TextEdit (`/tmp/present-hidden-after/victory.log`).

```
# AFTER focus away Finder 22:16:05Z
frame presented ... frame=256
# AFTER focus back 22:16:12Z
frame presented ... frame=512
# AFTER focus away TextEdit 22:16:20Z
# AFTER focus back2 22:16:26Z
frame presented ... frame=1024
# AFTER post-focus frames=11 hidden_true=0 wasapi=40 22:16:38Z
```

Counts for the run: `hidden=true` **0**, `hidden=false` **0**, `frame presented` **11** (power-of-two log lines through frame 1024), WASAPI **45**. No `present: the window's visibility changed` lines (focus alone no longer toggles HIDDEN).

## Tests

```
cargo test -p victory --target-dir target-present-fix presents_hidden_only_when_miniaturised
# ok

cargo test -p victory-metal --target-dir target-present-fix -- a_hidden_window
# a_hidden_window_presents_without_a_drawable ... ok
# a_hidden_window_does_not_wait_on_a_pending_drawable ... ok
```

## Verdict

| Claim | Status |
|---|---|
| Visible window + `occlusion & 2 == 0` → `hidden=true` freezes display | **CONFIRMED** (feed log `next-004780`, line at 21:25:28) |
| Fix = hide only on miniaturise; do not wait when hidden mid-acquire | **CONFIRMED** (code + unit tests) |
| Focus away/back keeps presenting on fixed binary | **CONFIRMED** (after log: frames 256→512→1024, `hidden_true=0`) |
| Audio unaffected across focus cycles | **CONFIRMED** (WASAPI 45 lines through the run) |
| Miniaturise still takes `#333` skip path | **ASSUMED** (unit tests; live miniaturise blocked by Accessibility on this host) |
| Other presents pixel-identical / no new test failures | **ASSUMED** (present path unchanged when not hidden; unit tests green) |
