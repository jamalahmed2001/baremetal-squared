# CRASH: segfault after Metal command-buffer failure — fail closed

Date: 2026-11-30  
Branch: `fix/crash-cb-failure` (from `integ/v3`)  
Worktree: `upstream/wt-crash`

## Sequence (CONFIRMED)

From `victory-2026-11-30-195550.ips` + `Native-Victory-arm64-recomp/runs/next-004705.log`
(binary UUID `48496702-c660-35fa-8f0c-9c91b37fa38c` = `wt-steals` release victory):

1. **19:49:25** — `metal: command buffer failed` with `code: 2` (GPU Timeout), then CPU recovery of fence/value writes.
2. Same second — more timeouts, then **`code: 4` SubmissionsIgnored** (`kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`).
3. Game keeps framing until **19:55:45** (log ends mid-frame-time).
4. **19:55:50** — `EXC_BAD_ACCESS` / SIGSEGV on `title-thread`, subtype `KERN_INVALID_ADDRESS` / “possible pointer authentication failure”.

Stack (IPS, demangled):

```
objc_msgSend (selector contents)
victory_metal::gfx::Metal::heap_entry          (+96: bl contents)
victory_gpu::native::host::NativeHost::mirror_record
NativeHost::mirror → glue::mirror_apply → flush_pending_mirrors
→ glue::mirror → mirror_ranges → descriptor::copy_simple
→ librt import_call → game f_4fd2b50
```

Disassembly of the crashing binary: PC is the return address after `heap.buf.contents()` (`objc_msgSend` with receiver = `Heap.buf`). FAR `0x468ff222086d78` is a wild isa load — the descriptor heap’s `MTLBuffer` is no longer a live object.

## Root cause (CONFIRMED)

**(a) failed CB / device error → wild Metal object on a later mirror**, not a straight descriptor-decode bug.

- File:line: `crates/victory-metal/src/gfx.rs` `heap_entry` — `heap.buf.contents()` (pre-guard call ~line 918; guarded return now at **line 963**).
- Timeout alone (`code: 2`) is recovered and the process kept mirroring for ~6 minutes; the poison that precedes the wild pointer is the **non-timeout** failure (`code: 4` SubmissionsIgnored / Internal / PageFault).
- `descriptor::copy_simple` → `mirror_ranges` is only the title path that reaches that `contents()` call.

## Guard (CONFIRMED)

1. `note_command_buffer_failed` (`gfx.rs:45`): on CB completion, non-timeout errors latch `DEVICE_FAILED` and log once (`VICTORY_TRACE_GPU_FAILS` → `tracing::warn!`, else `eprintln!`). Timeouts do **not** latch (world runs time out and must keep presenting).
2. `heap_entry` / `write_buffer` / `write_typed_buffer` / `write_texture` / `write_sampler`: return without Metal messaging when `device_failed()` (`gfx.rs:963`, `1700`, `1791`, `1883`, `1894`).
3. `NativeHost::mirror` (`host.rs:2600`): `Ok(false)` when `device_failed()`.

Unit test (fails without the early return — would clear/write the slot):

```
cargo test -p victory-metal --lib heap_entry_fails_closed --target aarch64-apple-darwin
# test gfx::heap_set_tests::heap_entry_fails_closed_after_device_error ... ok
```

## Prove run (CONFIRMED)

Binary: `runs/crash-cb-failure/victory` sha16 `ecb1f7cf27dfcb40` (snapshotted from wt-crash release).
`VICTORY_TRACE_GPU_FAILS=1`. Script: `runs/crash-cb-failure/run-prove.sh`. TERM at 120 s.

Paste from `runs/crash-cb-failure/launch.txt` + `run-summary.sh`:

```
ARM LAUNCH crash-cb bin=ecb1f7cf27dfcb40 21:31:45Z
ARM EXIT rc=143 frame=2264 21:33:46Z
IPS_AFTER=6 IPS_BEFORE=6
PROVE_DONE 21:33:47Z

== prove.log
lines 12463, log span 119.4s, last frame 2264
first_ts 2026-11-30T21:31:46.619737
last_ts  2026-11-30T21:33:46.056305
overall frames 1..2240: 20.9 fps
-- GPU errors
  none
-- how it ended
  ... stopping: waking and draining the GPU's queued work first signal=15
  ... stopped the GPU's work; exiting in_flight=0 left=0
  last frame reached: 2264
```

Newest IPS still `victory-2026-11-30-195550.ips` (pre-fix); no new report after the prove.

| Check | Status |
|---|---|
| No new `victory-*.ips` after the prove | **CONFIRMED** (6 → 6) |
| Survive past ~50 s (peer Metal timeout window) | **CONFIRMED** (119.4 s, frame 2264) |
| Clean exit (TERM), no panic/segfault | **CONFIRMED** |
| CB fail / SubmissionsIgnored on this prove | **ASSUMED** — not hit this run (GPU errors: none); unit test covers fail-closed path |
| Present pixel-identical / counts unchanged | **ASSUMED** for timeout-only path (fail-closed does not latch on code 2); after SubmissionsIgnored, survival over pixels |

## Unit tests (CONFIRMED)

```
cargo test -p victory-metal --lib heap_set_tests --target aarch64-apple-darwin
# 20 passed; 0 failed; 1 ignored (incl. heap_entry_fails_closed_after_device_error)
```

## Commits

| SHA | Class |
|---|---|
| `35039373` | metal: fail closed after non-timeout command-buffer errors |
| `587226fa` | reports: crash-cb-failure sequence, heap_entry cause, and fail-closed guard |
| `ccf5ec6a` | metal: isolate device_failed latch from parallel heap tests |

## Verdict

| Item | Tag |
|---|---|
| Crash sequence log + IPS | CONFIRMED |
| Cause = `heap_entry` `contents()` on wild `heap.buf` after non-timeout CB error | CONFIRMED |
| Fail-closed latch + unit test | CONFIRMED |
| In-game prove past ~50 s / no new IPS | CONFIRMED |
| In-game CB→latch path exercised | ASSUMED (not reproduced on prove; covered by unit test) |
