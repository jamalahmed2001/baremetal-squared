# Refusal classes — prologue geometry drops

Branch `fix/refusal-classes` from `perf/wall` @ `5af3a6ca` (worktree `wt-refus`).
Corpus: `rca/refused-299` (6141 containers, outside the repo). Sweeps:
`rca/refusal-classes-sweeps/{before,after}.tsv`.

## Baseline (do not re-measure)

| Source | Number |
|---|---|
| Run 1200 / `next-001200` prologue | `no_pipeline=73886`, ~2 fps (wall 463–568 ms) |
| Same log, unique refused lines | 118 buffer dword 1; ~115 lane-mask join / mask-as-data |
| Run 1030 (wall) | wall 268 / host 158 / gpu 100 |

## Commits

| Commit | Class |
|---|---|
| `4321e6e5` | used buffer address/stride/type from view addresses |
| `ea803888` | wave64 region-reuse data at a divergent mask join |
| `b95c77da` | test fix: Missing-join fixture after dword 0 translates |

## Class A — descriptor address/format as data (buffer dwords)

### Evaluation: **FIXED** (used-buffer path)

`Lower::descriptor_data` already rebuilt image sizes and pulled image dword 0/1
from the view-address table when the load also used the view. For **buffers** it
only filled dword 2 (`getDimensions`) and left 0 / 1 / 3 as `Missing`
(`BUFFER_ADDRESS` / `BUFFER_DWORD1` / `BUFFER_FORMAT`) — the prologue's largest
class (118 unique in next-001200; 398 corpus).

Those words were already held for data-only loads (`view_addresses`, #387). The
gap was the used path. The use proves the view is a buffer, so dword 1's swizzle
bits are safe (identity in `buffer_words`); #407's "could be a texture" refusal
applies only to data-only four-dword loads.

True ROADMAP “bindless root-constant address → heap index” is a **different**
message (`a descriptor read only as data` / outside heaps). Not the 118-count
class; left alone.

Unit test: `descriptor_dwords_read_as_data_say_which` (now expects translate +
`view_addresses`). Host path: `the_host_refuses_a_descriptor_dword_read_as_data_naming_it`.

### Corpus

| Reason | before | after |
|--:|--:|--:|
| buffer dword 1 (addr high / stride / swizzle) | 398 | **0** |
| buffer base address (dword 0) | 45 | **0** |
| buffer dword 3 (format and type) | 35 | **0** |

Many former dword-1 computes advance to the next wall (other-width / register
joining mask+data / several-edges). That is expected; net unique refusals still fall.

## Class B — lane-mask join of an untracked mask

### Evaluation: **PARTIAL**

| Sub-message (next-001200) | n | Result |
|---|--:|---|
| data, at a join of several edges | 47 | wave64 region-reuse arm extended; **corpus several-edges barely moves** |
| data, on the host's lanes | 19–21 | **not fixed** — remaining shapes match #448 negatives |
| holding lanes elsewhere: other width | 30 | **not fixed** — needs a half-mask `mask_number` design |
| a value the translation could not make | 6 | −11 corpus; 4 newly translated |

The twin-lane / wide-ballot join was already fixed and is orthogonal. The
remaining “several edges” bulk is still mostly **not** the #466 region-reuse
shape (unit test green; corpus 169 → 174 after migrations from other reasons).
Host-lane and other-width stay refused by design until each has a proven narrow
fixture (see RCA in session log).

Unit test: `a_wave64_mask_register_reused_for_a_loaded_pair_is_no_mask_for_its_lanes`.

## Corpus compare (`before.tsv` → `after.tsv`)

| | |
|---|---|
| ok | 4730 → **4821** (**+91**) |
| refused | 1411 → 1320 |
| Newly translated | **91** (compute 14, pixel 44, vertex 33) |
| REGRESSIONS | **0** |
| Other reason now | 401 (mostly former buffer dword 1 → next wall) |
| Output changed | 4646 (view-address ops on already-ok paths) |

Newly translated by prior reason (top):

| n | was |
|--:|---|
| 39 | buffer base address (dword 0) |
| 26 | buffer dword 1 |
| 20 | buffer dword 3 |
| 4 | lane-mask join: value could not make |
| 2 | ds_append/ds_consume split wave |

## Prologue `no_pipeline`

**BLOCKED** — shared `game.lock` held for the whole session (`victory` pid on
`wt-fix/target-merged`). Quarantine: build-only; no game run. Quote baseline
`no_pipeline=73886` (run 1200). Expect a large cut in buffer-dword refused draws
once a prologue prove can run; several-edges / other-width will still drop some.

## MSC / conversion

IRError worker exit and `read worker out: No such file` — **not touched** (as
instructed).

## Verdict

- **CONFIRMED** — used-buffer dwords 0/1/3 from view addresses: corpus class
  cleared (398+45+35 → 0), **+91** newly translated, **0 regressions**;
  `emit::gfx_refusal_tests` 77 passed.
- **CONFIRMED** — wave64 region-reuse join unit test green; only a few corpus
  shaders leave related “could not make” / several-edges edges.
- **ASSUMED** — host `buffer_words` swizzle is identity; used-buffer dword 1 is
  safe to serve in full.
- **BLOCKED** — prologue `no_pipeline` / fps re-measure: `game.lock` busy
  (`pgrep -x victory` on another worktree). Exact: lock file
  `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/game.lock`.
