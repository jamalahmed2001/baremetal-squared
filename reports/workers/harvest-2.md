# HARVEST-2 + FOLD — `perf/best`

Updated: 2026-12-01. Worktree `upstream/wt-best`, branch `perf/best`.
No game run. No pushes. Local commits only.

## Tip

| | |
|---|---|
| tip | `3dfa3849bf7ece397613b1e209c5e2667f2c324b` |
| sha16 | `3dfa3849bf7ece39` |
| base before harvest | `4f139695d` (consol-all + steal3-driver merge) |

```
5e835878b reports: harvest-2 fold table, packet-split default, build/test
2deb99955 hle: restore closing braces on tests preceding #718 inserts
592c89645 gpu: close johnny_pure_read test brace after #612 note
c7faedc14 frame_time: test submission prep timers stay zero with tracing off (#644)
0d9af7716 gpu(native): name title barriers in the pass trace (#612)
1d17dc188 gpu: remove sampler-decoding dead-code exemptions (#737)
be7c111e8 hle, loader: store GameInput, XG and ACP method tables in AtomicPtr (#718)
30582a30f launcher: prefer Series X only with ≥32 GiB and ≥14 GPU cores (#769)
f3fe66bb3 gpu(native): prune idle unreferenced span buffers (#768)
645a21431 gpu: keep packet-split off by default (known executes/cbs regression)
```

## Packet-split default

**CONFIRMED** `enabled()` already required `VICTORY_PACKET_SPLIT=1` (unset = off).
Commit `645a21431`:

- Documented measured regression: executes 35→230, cbs 69→241, remirror 28→284 ms; `frame_depth=2` is a counter only (TITLE still per piece).
- Stopped implying `VICTORY_FEED_FLUSH_SEGMENTS` under PACKET_SPLIT (that default multiplied executes/cbs). Flag kept for experiments.

Judge by executes/cbs, never by frame_depth.

## Per-item table

| PR | What it does | Applies? | Replaces (ours) | Known-good? | Ported? |
|---|---|---|---|---|---|
| #768 | Prune idle unreferenced span buffers past `IDLE_SPANS=64`; drop stale mirror_cache span entries | YES — MEMORY | `host.rs` `refresh_spans` early-return (~1296) + end; Span insert in `span()`; `mirror_cache.rs` after `forget_cached_resource` | ASSUMED (unit test `idle_span_buffers_prune_…` ok; no world RAM number here) | YES `f3fe66bb3` |
| #769 | Prefer Series X only with ≥32 GiB **and** ≥14 Apple GPU cores | YES — shell launcher (no apps/baremetal `console.rs` / Swift) | `tools/macos/native-binary.sh:default_console` (RAM-only `<=24→S else X`); `run-native.sh`; `tests/console-default.sh` | ASSUMED (policy; cores via ioreg) | YES `30582a30f` |
| #718 | GameInput / XG / ACP method tables in `AtomicPtr` | YES | `gameinput.rs` / `xg.rs` / `audio.rs` first-word `vtable: &'static`; expose SAFETY in `title.rs` + `bridge.rs` | ASSUMED (lock-free; cross-thread store tests) | YES `be7c111e8` |
| #612 | Name title barriers in `VICTORY_TRACE_PASSES` as `kind=title-barrier` | YES — measurement only. macOS barriers still no-op (`kept=false`) | `list.rs` `barrier` / `barrier_groups`; `glue.rs` (added `pass_note_barrier`) | ASSUMED (measurement) | YES `0d9af7716` |
| #737 | Remove sampler-decoding `allow(dead_code)` | YES | `sampler.rs` `Fields` cfg_attr allow | ASSUMED (cleanup) | YES `1d17dc188` |
| #754 | Opt-in MSC converter target (GPU family + macOS) + check mode | PARTIAL conceptually; tip does not apply | would be `msc.rs` / `metal.rs` IRCompiler setup + cache keys; needs `switches/list.rs` we lack | ASSUMED upstream; unmeasured here | **NO** — reject-heavy drift; no half-port |
| #767 | Shorten `TRACE_ROOT_MEMORY` registry description | NO — no `victory-core` switches list / no that switch | n/a | n/a | **NO** |
| #644 | Test: submission prep timers read no clock with tracing off | YES — no `Drain` metric here | `frame_time.rs` tests | ASSUMED (test-only) | YES `c7faedc14` |
| #659 | typed buffer textures | **BLOCKED** | — | — | **NO** |

### Not ported

- **#754** — MSC target tip rejected most of `msc.rs`/`metal.rs`; no switches registry. Untouched.
- **#767** — nothing to replace (no TRACE_ROOT_MEMORY row).
- **#659** — blocked; not attempted.
- Nothing that clips or caches a copy was ported.

## Build / test

### Release binary (arm64)

```
$ file target-harvest2-bin/release/victory
target-harvest2-bin/release/victory: Mach-O 64-bit executable arm64
```

**CONFIRMED** arm64. Built with rustc 1.98.1, `nice cargo build --release -p victory -j4 --target-dir target-harvest2-bin` under `build.lock` after `pgrep -x victory` clear.

### `cargo test --workspace`

Command: `nice cargo test --workspace -j4 --target-dir target-harvest2 -- --test-threads=1` (under `build.lock`).

Harvest-added tests: **ok**
- `idle_span_buffers_prune_oldest_unreferenced_and_leave_mirror_cache`
- `the_pass_trace_describes_each_title_barrier_and_whether_it_is_kept`
- `submission_prep_timers_read_no_clock_and_stay_zero_with_tracing_off` (in victory-metal)

Pre-existing failures (**CONFIRMED** same three fail on pre-harvest tip `4f139695d` in isolated worktree):

| Test | Failure |
|---|---|
| `list::tests::native_dsv_clear_rejects_rectangles_and_unrepresented_views` | assert left=true right=false (dimension=3…) |
| `native::glue::flow_tests::placed_host_formats_keep_their_texel_interpretation` | DXGI 4: left=None right=Some(Rgba32Sint) |
| `native::host::mirror_tests::a_description_placed_again_over_other_bytes_is_read_again_at_once` | "the same bytes: nothing to read again" |

Full `victory-gpu --lib` then **SIGSEGV** after those failures (also seen on this tree before/after harvest; not introduced by ports). Other crates in the workspace run reported `test result: ok` before `victory-gpu` aborted the workspace run.

**Verdict:** harvest ports compile; arm64 binary ships; new unit tests green; workspace not fully green because of **pre-existing** `victory-gpu` failures/SIGSEGV on the fold base.
