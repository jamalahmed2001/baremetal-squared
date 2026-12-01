# S3: submit worker that never takes TITLE (no extra executes)

Date: 2026-12-01  
Branch: `perf/nolock-submit`  
Worktree: `upstream/wt-nolock`  
Game runs: none (task forbids)  
Change size: ~362 lines (tracked +195/−88 plus new `submit_owned.rs` 167) — under the ~500 stop line

## Part 1 — TITLE state on the submit path

Classes: **(i)** snapshot into `FramePacket` at record/handoff, **(ii)** worker-owned for the encode window (`ENCODING` exclusive), **(iii)** truly shared with guest/timer outside that window.

### `glue.rs` `submit` / piece pump

| State | file:line | R/W under TITLE | Who else writes | Class |
|---|---|---|---|---|
| Pending root → heap `Rc` resolve | `glue.rs` `resolve_pending_roots` / `submit` `resolve_lists` | R heap map, W list roots | Create*View / heap make | (i) after snapshot |
| List segments + waits | `glue.rs:834` `segments` → list snapshots | R list, clone under TITLE | recording threads | (i) |
| `DREW` / `gpu_written` | `submit` HoldSubmit | W texture dirty | Present / UAV path | (iii) before handoff |
| `ensure_queue` / `queues` | HoldSubmit / worker | W queue map | `CreateCommandQueue` | (ii) once live |
| `host.sync_heaps` at handoff | owned handoff HoldSubmit | W descriptor twin | Create*View / remirror | (i)/(ii) twin at handoff |
| `named` pin set | HoldSync `keep_named*` → worker `let_named_go` | W pin table | other submits | (i) in packet; release (ii) |
| `hold_segments` / `held` FIFO | HoldSubmit / worker | W held queues | timer pump, Signal/Wait | (ii) this packet; (iii) other queues |
| `pump` / `host.execute` | HoldSubmit or ENCODING | W host prep/remirror/encode | timer, other submits | (ii) under ENCODING |
| Watch arm ranges | after TITLE | R heap/texture ranges | — | (i) copied out |
| Pending mirror/list/resource flush | `glue.rs:2207` / `2251` / `2351` | W mirrors / list cmds | Create*View / draw COM | (ii) on worker; was unattributed |

### `sync_model.rs` worker

| State | file:line | Class |
|---|---|---|
| Pump generations `posted`/`done` | `sync_model.rs` ~29–65 | (ii) worker queue |
| `PENDING.named` | ~40–65, release under HoldSubmit | (i) then (ii) |
| `glue::sync_model_pump_once` → `pump_budget(Some(1))` | still TITLE today | (iii) until callers use submit-owned |

### `host.rs` `execute`

| State | file:line | Class |
|---|---|---|
| `submissions`, prep/encode caches | `host.rs:5992` `execute` | (ii) under ENCODING |
| `follow_title_pages` / pool dirty | same | (iii) memory table; exclusive in ENCODING window |
| `sync_heaps` / remirror tables | ~6047–6049 | (ii) in window; (iii) vs Create*View outside |
| Backend CB commit / fences / signals | end of `execute` | (ii) GPU objects; completion handlers async |
| `encode_replay_slots` | execute body | (ii) |

### Why ~96% of TITLE takes never reached `note_lock_site` — CONFIRMED

`lock_takes` counts every successful `TITLE.lock` / `try_lock` via `frame_time::lock_acquired`.

Site table only saw wrappers that called `note_lock_site` (`with_title_kind` / `with_run_title` / `with_held_run` / timer). LOCK_BATCH flush paths took TITLE with a bare `lock()` and **never** noted a site:

- `flush_pending_resources` → `HoldResource`
- `flush_pending_mirrors` → `HoldMirror`
- `flush_pending_list_ops` → `HoldList` (draw/dispatch batches of 64 — bulk of ~9–14k takes/frame)

Also, `with_title_kind` noted a site even on **nested reuse** (no new acquire), so attributed `n` did not match `lock_takes`. consol-all world median: `lock_takes≈9261`, sum of top-8 site `n≈518`.

### Tracker fix — CONFIRMED (code + unit test)

- Every real acquire (`lock` / `try_lock`) records site on `TitleGuard` drop via `SiteScope` TLS (callsite or named flush/timer labels).
- Nested reuse does not invent a site take.
- Frame line: `frame lock takes: attributed=N; …` so coverage is visible without trusting top-8 alone.
- Timer `try_lock` returns `None` while `packet::encoding()` so TITLE-free encode does not race the timer.

## Part 2 — `VICTORY_SUBMIT_OWNED`

| | |
|---|---|
| Off default | yes (`0` / unset) |
| `=1` | owned handoff + **TITLE-free** fat `pump` under ENCODING (`submit_owned_worker_run` at `glue.rs:1185`) |
| `=check` | same handoff + fat `pump` **under TITLE** (`submit_owned_worker_run_titled` at `glue.rs:1166`) |
| Not used | `VICTORY_PACKET_SPLIT`, `VICTORY_FEED_FLUSH_SEGMENTS`, frame-depth default change |

Moved to (i)/(ii): list snapshots, waits, named pins, heap_starts, hold+fat execute, mirror/resource flush on worker via `PACKET_TITLE` (no TITLE mutex in `=1`).

Target shape vs packet-split: one execute per submitted list group as today’s non-split path (executes ≤35, cbs ≤70) — not one piece per segment.

### Counters

- `submit_title_takes` / `submit_title_ms` (frame_time metrics) — TITLE acquires while `submit_owned::on_worker()`. Expect **0** on `=1`.

### What remains class (iii)

- Guest HoldSync before handoff (`keep_named`, probes, `sync_apply_bookkeep`, `gpu_written`).
- Fence completed-value maps / `waiting` observed by guest `Wait*` outside ENCODING.
- Timer fence refresh when not encoding.
- Cross-submit `held` queues and shared host maps once ENCODING drops.
- Create*View / draw COM still take TITLE on record threads (unchanged; now attributed).

## Offline proof — CONFIRMED

```
nice cargo test -p victory-metal --release -j4 --target-dir target-nolock --lib lock_site_wait -- --test-threads=1
# test result: ok. 1 passed

nice cargo test -p victory-gpu --release -j4 --target-dir target-nolock --lib lock_batch_tests -- --test-threads=1
# test result: ok. 15 passed

nice cargo test -p victory-gpu --release -j4 --target-dir target-nolock --lib submit_owned -- --test-threads=1
# test result: ok. 4 passed
#   check_mode_parses
#   handoff_orders_posts_fifo_without_loss
#   packet_not_freed_until_command_buffer_completes
#   title_counters_record_worker_takes
```

## Binary / env for a world run

- Binary: `target-nolock/x86_64-apple-darwin/release/victory`
- sha16: `05b1a9eeb37d7e11` — CONFIRMED (`shasum -a 256 … | cut -c1-16`)
- Env add (keep consol-all `VICTORY_KEYS`; do **not** set `VICTORY_PACKET_SPLIT`):

```
VICTORY_SUBMIT_OWNED=1
```

- Judge: in-band draws 3000–12000; target executes ≤35, cbs ≤70; `submit_title_takes=0`; `guest_host` not the packet-split regression (35→230 executes).
