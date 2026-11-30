# ARCH: prep the frame's passes on the cores

Date: 2026-11-30  
Branch: `arch/pass-prep-split` (from `perf/parallel-encode-recover` @ `edf1ab04`)  
Device: Apple Silicon; Spotlight off (`mdutil` indexing disabled; `mds_stores` not running)

## Why

Same-machine A/B (quoted by operator; encode split already on this base):

| leg | n | wall | lock_held | hold_submit | gpu |
|---|---:|---:|---:|---:|---:|
| OFF (encode 1 core) | 199 | 267 | 155 | 93 | 29 |
| ON (encode ~12 cores) | 2383 | 240 | 144 | 89 | 28 |
| Δ | | −10% | −7% | −4% | |

Encode parallelisation works and stays under TITLE, but only moves ~4 % of `hold_submit`.
The recovered split table (`reports/parallel-encode-recover.md`) leaves on the caller:

```
serial: heap-set flush; ordered commit + piece/queue events + fence signals;
        TITLE follow / PREP / group / resident
```

Target: get **pass preparation** off one core so `lock_held` and the game's wait
(`wall − lock_held`) fall together. Bar: world band `wall` and `lock_held` down,
counts unchanged, present pixel-identical, no new timeouts.

## Step 1 — is the pass boundary self-contained?

### What a "pass" is here

In `NativeHost::execute` (`crates/victory-gpu/src/native/host.rs`), preparation runs
**per command**, then grouping builds Metal `Pass`es:

1. `follow_title_pages` (serial)
2. for each recorded `Cmd`: `prep` / remirror / root args → `Prep` (+ drop → `cut`)
3. `twin_copies_before` + group by `same`/`cut` → `Pass::{Compute,Render,Blit,…}`
4. `make_resident`
5. `backend.submit_passes` (Metal encode; already fannable via `VICTORY_PARALLEL_ENCODE`)

So the pass list exists only **after** prep. Fan-out "per pass" either needs a cheap
pre-group (kinds only, ignoring drops) or a two-phase reshape after drops.

### What is self-contained (CONFIRMED)

Each kept command carries its own root / PSO / heaps on the `Cmd`. `prep` builds a
`Prep` (root args, resolved buffers, heap ranges) from that command plus host maps — it
does **not** read a previous pass's `Prep` / `RootArgs`. Consecutive same-kind commands
may hit `VICTORY_PREP_REUSE` via `last_kept`, which is effectively within one group.

That is the sense in which "root state resolves at the pass boundary": pass B's draw does
not inherit pass A's prepared root args.

### What crosses the pass boundary (BLOCKED for worker prep)

Parallel encode works because workers encode already-built `Pass` objects into disjoint
`MTLCommandBuffer`s and only the caller commits in order. Prep is not like that: every
`prep` mutates shared host cells that later commands (other passes) read.

| shared state | where | why it blocks fan-out |
|---|---|---|
| `resources` / `resources_epoch` / `resource_versions` | `NativeHost` fields; bumped when remirror creates a depth twin | Concurrent remirrors of the same (or any) heap race the epoch; `try_remirror_parallel` already falls back to exact serial when the epoch moves mid-table |
| `clean_tables` / `persistent_tables` | marked after a full remirror of a table span | Pass A marking a table clean is what lets pass B skip it; two workers remirroring the same shader-visible heap both write stamps / marks |
| `mirror_cache` / `quick` / heap `mirrored` + `pending_mirror` | remirror apply path | `RefCell` — not `Sync`; concurrent `mirror_quick` / `mirror_record` |
| `forget_released` at the start of every `prep` | drains `released`, mutates `buffers` / `aliases` / `held_pools` | Global side effect per command, not per pass |
| `write_pairs` | writes pair views into the bound resource heap | Mutates shared Metal heap storage + `heap.pairs` |
| `materialize_typed_buffers` | may insert into `buffers` / resource maps | Shared host maps |
| `note_written` after a kept dispatch | extends `written` / `gpu_written` | Cross-pass UAV bookkeeping for later follow |
| `heap_ranges: Vec<HeapRange>` | append-only across the whole execute; indices stored in each `Prep` | Shared builder; fixable by per-piece locals + ordered concat, but not alone enough |

Evidence in code:

```5458:5504:crates/victory-gpu/src/native/host.rs
    fn prep(&self, cmd: &Cmd<B>, ranges: &mut Vec<HeapRange>) -> Result<Prep<B>, String> {
        let range_start = ranges.len();
        // ...
        self.forget_released();
        match cmd {
            Cmd::Dispatch { root, pso, heaps, .. } => {
                // ...
                self.remirror_tables(root, pso.binding.as_ref());
                self.materialize_typed_buffers(root, pso.binding.as_ref(), heaps.0.as_ref());
```

```200:208:crates/victory-gpu/src/native/host.rs
    resources: RefCell<HashMap<usize, Res<Rc<B::Texture>>>>,
    // ...
    resources_epoch: std::cell::Cell<u64>,
    resource_versions: RefCell<HashMap<usize, u64>>,
```

```3348:3354:crates/victory-gpu/src/native/host.rs
    fn remirror_tables(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        #[cfg(target_os = "macos")]
        let _remirror = Timer::counted(Metric::Remirror, Metric::Remirrors);
        if self.try_remirror_parallel(root, binding) {
            return;
        }
```

`try_remirror_parallel` (under `VICTORY_PARALLEL_HOST`) only parallelises **classify across
distinct heaps of one command**, then applies serially on the caller — it does not fan out
whole pass preps, and it aborts to exact serial when `resources_epoch` moves (depth twin).

World frames reuse the same shader-visible descriptor heaps across compute/render/blit
passes (hundreds of passes, one title heap). Disjoint-heap fan-out would not engage.

### Verdict on step 1

**BLOCKED.** The pass boundary is self-contained for *prepared outputs* (each `Cmd` → its
own `Prep`), but **not** for the host mutation prep performs (remirror / pairs / typed
buffers / release bookkeeping). Reusing `parallel_encode`'s worker-pieces + ordered-commit
pattern as-is would race `RefCell` host state. No prep fan-out was shipped.

## Step 2 — shorten TITLE hold

Not started. Step 1's STOP applies: without a safe prep split, shrinking the hold to
"fence signals + set flush + commit" still leaves follow+prep+group+resident as the bulk
inside `hold_submit` on one core.

## Band (per step)

| step | n | wall | lock_held | hold_submit | hold_fence | prep | residual | note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 baseline (operator A/B, encode ON) | 2383 | 240 | 144 | 89 | — | — | wall−lock≈96 | quoted |
| 1 prep-per-pass | — | — | — | — | — | — | — | **no code; no band** |
| 2 shorter TITLE hold | — | — | — | — | — | — | — | not started |

No `kIOGPUCommandBufferCallbackErrorTimeout` comparison (no run). Pixel / counts: N/A.

## Status

- **CONFIRMED:** encode split leaves follow/prep/group/resident serial under TITLE; `prep`
  always calls `remirror_tables` + shared host `RefCell`s; pass list is built after prep;
  `PARALLEL_HOST` remirror classify ≠ per-pass prep fan-out.
- **ASSUMED:** operator A/B numbers above are the world band for this machine/tree.
- **BLOCKED:** parallelising prep per pass with the encode discipline — shared remirror /
  resource-epoch / clean-table / pair / release state crosses pass boundaries. Need a
  different split (e.g. snapshot+classify under TITLE, pure root-arg build on workers,
  serial apply) before any band claim.

## Options if continuing

1. **Remirror-serial, args-parallel:** one serial pass over unique bound tables, then fan out
   `translated_args` / resolves per pass piece (workers see immutable snapshots). Wins only
   the non-remirror slice of `prep`.
2. **Snapshot / apply (arm-parallel style):** copy heap spans under TITLE, classify on
   workers, apply mirrors serially in title order — extend what `PARALLEL_HOST` already
   does, still not full prep wall≈prep/N.
3. **Offlock prep (step 2 emphasis):** snapshot under TITLE, drop the lock for CPU prep,
   re-take to apply + encode — larger hold cut, higher correctness bar (generation checks).
