# Steals: prep-scale cuts (list slots + descriptor snapshots; then zero-copy)

Branch: `perf/steals` (from `integ/v3` @ `5ca92f3a`)  
Worktree: `upstream/wt-steals`  
Device: Apple Silicon; Spotlight indexing disabled  
Harness: `T/opencode/arm-capture.sh` + world medians draws∈[3000,6000], wall&lt;500  
Binary sha16: `1b925fed6a58b37c` (`target-steals/aarch64-apple-darwin/release/victory`)

## Quoted bottleneck (run 4700 on integ/v3)

Re-score `next-004700-1796066281-68538.log` (CONFIRMED, n=586):

```
wall=259.9 lock_held=151.6 execute=104.5 prep=45.7 remirror=27.1 gpu=29.1
table_scan=8059.5 mirrors=82588.0 follow_skip=861637.0 draws=4413.0
```

## Commits

| | hash | steal |
|---|---|---|
| 1 | `49caf3b5` | `VICTORY_SLOT_GROUP=1` — union remirror per heap once per submit |
| 2 | `cf953673` | `VICTORY_SYNC_THREADS=1` — prepare width = cores−2 (pr/595 slice) |

---

## 1. Sibling `pr918` / `9066112` — SLOT_GROUP

**What:** Sibling groups bindless slot lookups under one `Viewed.inner` take per heap before a barrier. Our cost is `Metric::TableScan` in `remirror_tables` (~8k/frame).

**Already present?** **No.**

**Adaptation:** `VICTORY_SLOT_GROUP=1` — before prep, union every draw/dispatch table span per heap, remirror merged ranges once, mark each original window clean. Off by default. Tests: `slot_group_union_marks_each_window_clean`, `merge_joins_overlap_and_adjacent`.

**Band (CONFIRMED)** — same binary, switch off vs on:

| | 4704 off (n=561) | 4705 on (n=1035) | Δ |
|---|---:|---:|---:|
| wall | 239.3 | 226.3 | **−5.4%** |
| lock_held | 142.1 | 129.8 | **−8.7%** |
| execute | 97.3 | 88.7 | −8.8% |
| prep | 48.3 | 19.6 | **−59.4%** |
| remirror | 27.3 | 24.4 | −10.6% |
| gpu | 30.9 | 28.4 | −8.1% |
| table_scan | 8345 | 866 | **−89.6%** |
| mirrors | 84997 | 83209 | −2.1% |
| follow_skip | 1.76M | 1.74M | −0.9% |
| draws | 4523 | 4418 | −2.3% |
| cmds | 9116 | 8804 | −3.4% |
| timeout lines | 12 | 7 | down |

World `slot group` line (on): ~17 heaps, ~14.5k windows → ~780 merged ranges / frame.

**Moved the frame?** **Yes (CONFIRMED)** — prep and table_scan collapse; wall/lock_held follow. Counts (draws/cmds/mirrors/follow_skip) within a few percent. Timeouts did not increase. Picture: **ASSUMED** (no `VICTORY_TRACE_PICTURE` / replay-host this pass; unit test covers clean-mark correctness).

Paste:

```
BEFORE 4704 tip SLOT_GROUP unset n=561
  wall=239.3 lock_held=142.1 execute=97.3 prep=48.3 remirror=27.3 gpu=30.9
  table_scan=8345.0 mirrors=84997.0 follow_skip=1760584.0 draws=4523.0 cmds=9116.0 timeouts=12

AFTER 4705 VICTORY_SLOT_GROUP=1 n=1035
  wall=226.3 lock_held=129.8 execute=88.7 prep=19.6 remirror=24.4 gpu=28.4
  table_scan=866.0 mirrors=83209.0 follow_skip=1744409.0 draws=4418.0 cmds=8804.0 timeouts=7
```

---

## 2. Our `pr/542` + `pr/301`

### `pr/301` — list snapshots under TITLE

**Already present?** **Yes (CONFIRMED).** `TitleList::segments(&Title)` + glue take/drop under `with_title`.

**Band:** n/a.

### `pr/542` — snapshot table records at record time

**Already present?** **No** (`Root::Table` still 2-tuple).

**Port:** **BLOCKED** this pass — ~50 match sites + remirror/`rolled_back`/`cmd_may_read_entry` on a 497-commit-divergent base. Needs its own branch.

---

## 3. Sibling `pr910` — MetalHost + zero-copy title memory

**Zero-copy title memory:** **Already present (CONFIRMED)** — `newBufferWithBytesNoCopy` over title pages (`victory-metal`; `reports/unified-memory.md`). Wine `MetalHost` scaffold N/A to this native recomp.

**Band:** n/a.

---

## 4. `pr/100` / `pr/595`

| piece | status |
|---|---|
| `pr/100` upload arena | **Not present**, not cheap → **BLOCKED** |
| `pr/595` scanner stash | **Not present**, not cheap → **BLOCKED** |
| `pr/595` sync width | **Landed** `VICTORY_SYNC_THREADS=1` (`cf953673`) |
| SYNC_THREADS band | **Not measured** (no dedicated A/B) — report as no measurable band this pass |

---

## Which moved the frame?

| steal | moved frame? |
|---|---|
| SLOT_GROUP | **Yes** — prep −59%, table_scan −90%, wall −5.4%, lock_held −8.7% |
| pr/301 | already present |
| pr/542 | not ported |
| pr910 zero-copy | already present |
| SYNC_THREADS | landed, **no band** |
| pr/100 / stash | not ported |
