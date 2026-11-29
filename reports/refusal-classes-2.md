# Refusal classes 2 — remaining lane-mask family

Branch `fix/refusal-classes-2` from `fix/refusal-classes` @ `83403718`
(worktree `wt-refus2`). Corpus: `rca/refused-299` (6141 containers). Baseline
sweep: `rca/refusal-classes-sweeps/after.tsv` (post buffer-dword / wave64
region-reuse).

## Question (from the handoff)

Are the remaining several-edges refusals the same shape as the wave64
region-reuse fix (`ea803888`), or a new one?

## Verdict: **new shape — cannot admit without breaking the model**

### Several-edges are not the wave64 region-reuse class

| Check | Result |
|---|---|
| Corpus several-edges count | **174**, all **compute** |
| Wave size (FSPX packet bit 4) | **174 wave32, 0 wave64** |
| EXEC ops in those programs | **only `_b32`** (0 with `_b64`) |
| `ea803888` target | wave64 `made_without_masks` arm |

So the leftover class is **orthogonal** to the twin-lane ballot fix and to
`ea803888`. The prior RCA that called next-001200’s 47 “wave64 leftover of
#466” does not match this corpus population (and the wave64 fix did not move
corpus several-edges: 169 → 174 from migrations).

### What the 174 actually are (instrumented sample of 20)

Temporary `VICTORY_TRACE_MASK_JOIN` on the DIVERGENT arm of
`fill_numeric_masks` (reverted; not committed):

| Pattern | n/20 | Meaning |
|---|--:|---|
| `made_without_masks=true`, `dominates_join=true`, def often `s_mul_i32` | 11 | Pure data from *before* the join; `#466` arm requires `!dominates_join` |
| `made_without_masks=false`, def `s_mov_b32` / phi | 9 | Mask-tainted copy (merge / XOR / spill), not pure data |
| `all_or_none` / folded imm | **0** | Not ±0/−1 constants |
| `no_mask_through_joins` / `no_mask_on_edge` / `unneeded` | **0 true** | Skip-lane clear proofs do not fire |
| `console_lanes=true`, `MaskData::Console`, `wave64=false` | 20/20 | Real compute path |

Disasm at refusal sites matches prologue-style peel/merge:
`s_andn2_b32 exec_lo, …` / `s_and_saveexec_b32` / OR of predication SGPRs,
not BVH `s_buffer_load` into a dead mask pair.

### Why softening `dominates_join` is unsafe

The `#466` arm admits *region-local* pure data (`!dominates_join`) under the
guess that the mask was dead where the compiler reused the register. Data that
**dominates** the join is the opposite: it was live before the region.

Console SALU is wave-wide: if any lane runs the region and writes a mask (or
the saved EXEC) into that SGPR, every lane sees that write. The CFG “skip edge
still carries the old number” is then a lie about the register’s value.
Existing negatives encode that:

- `a_mask_joined_with_a_reused_registers_data_lowers` (saved EXEC + data)
- `a_skip_edge_constant_is_not_the_bit_where_the_arm_keeps_the_skipping_lanes`
- `a_then_parts_constant_on_the_else_skip_edge_is_weighed_for_its_own_lanes`

Admitting `made_without_masks && dominates_join` would translate those.

Clean region compares (mask clear for skip lanes) already translate via
`no_mask_lane_through_joins` — that is not the corpus leftover. The leftover
is overlapping masks on the other edges (`no_mask_through_joins=false`).

## Other lane-mask classes (same session)

| Class | Corpus | Wave | Status |
|---|--:|---|---|
| other width | 282 | 21 w64 / 261 w32 | **Stay refused** — `mask_number` width gate; tests assert (`masks_holding_lanes_elsewhere_say_where_they_come_from`, `pixel_and_other_width_mask_number_negatives_stay_refused`). Needs a half-mask `mask_number` design, not a join tweak. Wave64 sites often surface at `v_readlane_b32` / `ds_write_*` reading a `_b32` saveexec mask. |
| host’s lanes | 51 | all w32 (30 vtx / 21 pix / 2 cs) | **Stay refused by design** — match #448 negatives (divergent jump arms, non ±0/−1, post-restore). |
| register joining mask+data | 92 | all w32 compute | Same family as several-edges, but `mask_number` on a mixed phi (often EXEC from a merge). No safe admit without the several-edges proof. |
| could not make | 33 | all w32 | `Val::Missing` on a join edge; often same peel/merge neighbourhood. |
| view address swizzle bits | 15 | pixel/vertex | Data-only `view_addresses` path; #407 ambiguity (4-dword load may be a texture). Used-buffer dwords already fixed in `4321e6e5`. |

## Commits this round

None for a translator admit — no class cleared the safety bar.

## Corpus / prologue

No new sweep (no code change that could move counts). Quote baseline
`after.tsv`: ok 4821, refused 1320, several-edges 174.

Prologue `no_pipeline` re-measure: not run (no admit to prove; lock not
needed).

## Final

- **CONFIRMED** — remaining several-edges are a **new wave32** shape
  (`made_without_masks` + `dominates_join`, overlapping other-edge masks), not
  the wave64 region-reuse class; sample RCA 20/20 as above; corpus wave32
  174/174.
- **CONFIRMED** — admitting that shape by dropping `dominates_join` breaks
  saved-EXEC + data negatives (existing unit tests).
- **ASSUMED** — real-run ~47 several-edges are the same wave32 dominates
  population (not re-dumped this session).
- **BLOCKED** — no safe admit for several-edges / other-width / host-lanes /
  register-joining without a new design (half-mask `mask_number`, or a
  console-accurate model of wave-wide SALU at mixed joins). Exact stop:
  `#466` arm’s `!dominates_join` gate + `mask_number` other-width gate +
  #448 host negatives.
