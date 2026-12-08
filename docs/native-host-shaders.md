# Native shader translation

Frozen notes from the [native host diary](native-host.md) and its [continuation](native-host-2.md).

## Constant operands of packed 16-bit instructions

`v_pk_fmac_f16` (VOP2, no `op_sel`) with a constant source was refused ("a constant operand of v_pk_fmac_f16"). It now reads the constant as the 32-bit value its two halves come from, as the VOP3P path (`packed_src`) already did: an inline float constant is its f16 in the low half and 0 in the high one, an integer inline constant its sign-extended 32 bits, a literal its own two halves. Source: LLVM's assembler, not AMD's ISA text, which does not say: `llvm-mc -mcpu=gfx1030` (LLVM 23) encodes `0x3c00` as the inline constant `1.0` but needs a literal for `0x3c003c00`, and `0xffffffff` as `-1` but `0xffff` as a literal. The Windows GPU test `packed_fmac_reads_constant_halves` checks the translation on the host, not the console's result.

## Root signatures without a host `d3d12.dll`

`D3D12SerializeRootSignature`, its versioned form and `D3D12CreateRootSignatureDeserializer` call the host's `d3d12.dll` when there is one (Windows). On macOS `baremetal-gpu/src/rootser.rs` does both in Rust: it writes `RTS0` blobs (versions 1.0 and 1.1) and reads them back, bare or as the `RTS0` part of a DXBC container, into an `ID3D12RootSignatureDeserializer` whose description lives as long as the object. A malformed blob (truncated, an offset or count outside the blob, more than 4096 parameters or 2048 static samplers, a version other than 1 or 2, a parameter type above 4) gives `E_INVALIDARG` and no object. The AMD FidelityFX upscaler deserializes its root signatures at the first world frame (29 calls in testers' logs, which used to fail with `E_NOTIMPL`).

Guess: a 1.1 blob is returned as the 1.0 description, its range and root descriptor flags dropped, which is believed to be what Microsoft's 1.0 deserializer does. The Windows test `we_read_the_hosts_blobs_as_it_does` has Microsoft's serializer write 1.0 and 1.1 blobs, compares Microsoft's reader and ours on them, and settles it. Microsoft's blobs are DXBC containers with an `RTS0` part, which ours reads by the same path; our serializer writes a bare `RTS0`, which only our reader is given. The container parse rules (header fields, declared total, part bounds, duplicate fourccs) are pinned by `dxbc::tests` in `baremetal-shader`.

Further forms are taken at a join of several edges (27 November; met in the title's compute passes around its HDR scene colour, 1280x720, and its shadow pass). The console compiler reuses mask registers for descriptors and constants on paths the lanes leave by, so a join often holds data on an edge whose lanes never read it. `Lower::unneeded_edges` finds those (join, edge) pairs as a greatest fixpoint, once per program: every instruction reading the join is an AND or NAND with EXEC (or an `s_orn2` by EXEC) in the join's block with no lane of the edge in that EXEC as the edge brings it (their bits of the result are 0, or 1, whatever the join holds), and every later join taking it is on an edge those lanes do not take from the block, or is in the set itself (a nested if's else part writes the register again before any read; a loop passes it round), propagated backward by a dependency worklist with memoized `(block, pred, succ)` reachability so deep SGPR phi chains in large pixel programs do not re-evaluate `bools.meet` quadratically (`io::PrimMaskUses` likewise indexes SSA uses once across entry SGPR checks). Such an edge brings any bit. A first version searched this recursively to a fixed depth, which went exponential (9 s to minutes a program, time that feeds the watchdog); the fixpoint takes well under a second. A join argument no mask tracks but the structure knows as a lane function without opaque or quad atoms (a constant moved before the edge, `s_cselect` of -1 and 0 by SCC, a loop join that resolved) is each lane's bit of that function, unless another edge of the join brings a mask that may differ from it in a lane of this edge (`Lower::mask_differs_on_edge`): the console wave runs every path some lane takes, so where that edge's block ran the register holds its mask for the skipping lanes too (a constant 5 or 0 on the skip edge of an if whose body copies the saved EXEC: those lanes read 1 on the console; a back edge, from a block the join dominates, is left out, as its block runs after those lanes have gone on). Where the skip edge brings a join made in its own block (an if's then part writes the register and this edge skips the else part), that join is an atom the structure knows nothing of, so where the atom alone does not show the two agree, each edge into that block is weighed for its own lanes: the then lanes against what the then part wrote, the others against what they brought, and lanes brought a value not known differ wherever there are any. Without this the check refused 104 pixel programs whose then part writes -1 and whose else part sets the bits of the lanes outside it (`s_orn2` by EXEC), which read 1 either way (`lower::tests::a_then_parts_constant_on_the_else_skip_edge_is_weighed_for_its_own_lanes`, with the refusal of 5 against the saved EXEC beside it). The every-lane-or-none fallback on the host's lanes also checks agreement in compute (`lower::tests::a_skip_edge_constant_of_no_lane_is_not_the_bit_either`). A recovered mask uses the same check when the structure knows its lane function and another edge merges a compare into a different old mask. The fallback for graphics retains its original behavior because the broader check refused previously valid pixel programs (a loop with a per-lane break whose mask is only ORed with EXEC at the counter's exit, as `pixel_0313649a` at 0x5b8, where the lanes that broke early are in no such EXEC), which the structure cannot prove without knowing a loop's passes. The first version lacked this check and translated that case wrongly, which the Windows-only `synthetic_tests::a_compare_mask_joined_with_data_on_the_skip_edge_is_0_there` caught in CI; `lower::tests::a_skip_edge_constant_is_not_the_bit_where_the_arm_keeps_the_skipping_lanes` is the same case on every host, inside a uniform loop's body besides. With these the HDR pass (`5f8b2e3b`), the small pass beside it, the two indirect passes and the shadow pass's wave32 program translate offline; the shadow pass's wave64 program stops at LDS in a split wave instead. A run on 27 November with the first rules had the HDR target go from 8 draws a frame and black to about 60 draws, lit over 0.2 to 0.4% of the image (max up to 5,800): still dim, as the G-buffer before it is mostly black and 240-odd forward draws into it are refused. The rules were found with an adviser's study of those programs. Tests (`baremetal-gpu`, Metal), in `split_wave_tests`: the positives `data_joined_into_a_mask_seen_only_anded_off_at_a_later_join_is_not_needed`, `data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed`, `a_mask_join_read_by_two_ands_with_execs_its_skipping_lanes_are_not_in_is_theirs_at_zero`, `a_mask_a_uniform_loop_carries_round_anded_off_is_not_needed`, `data_joined_with_a_mask_nanded_with_exec_is_set_for_lanes_outside_it`, `a_mask_selected_by_scc_is_scc_for_every_lane`, `a_mask_selected_by_scc_joined_with_data_nanded_with_exec_is_each_lanes_bit`, `a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them`, `a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes`, `a_mask_anded_with_an_exec_its_skipping_lanes_are_not_in_is_theirs_at_zero`; and negatives that must stay refused (reads by `s_or` or `s_xor` with EXEC, a select of an address by SCC).
The G-buffer's six 32-lane compute programs (`4359f972`, `d8ff071a`, `e456bd43`, `3a137e94`, `5e820fc2`, `c56c4093`; 27 November) stopped at the head of one waterfall loop over descriptors, at about 0x1e4, with the same refusal. Two things the structure did not know caused it. (1) A 32-lane program makes two masks at once with `s_mov_b64 s[10:11], 0` or `s_bfm_b64 s[10:11], 32, 32` (none, and every lane). These are now constants for each half (`const32`), and a 32-lane value that a lane-width operation does not make falls through to that check. (2) VCC holds a mask from before the loop, and the loop copies it to another SGPR and back inside an if. At the loop head, every edge brings either VCC, a copy of it, or a join of those. `Lanes::unchanged` (`structure.rs`) follows that web of joins and `s_mov` copies (at most 64 values), and when it ends in one value, the join is that value. This is plain SSA equality: `s_mov` ignores EXEC, so lanes need no reasoning. With both, all six translate offline. Over the 1,756 refused compute programs, 51 more translate (347 to 398) and none regress. Tests (`baremetal-gpu`, Metal), in `split_wave_tests`: `a_mask_a_32_lane_wave_starts_as_a_pairs_constant_holds_the_lanes_ored_in` (both constants), `a_mask_a_divergent_loop_copies_away_and_back_is_the_mask_it_entered_with`, and the negative `a_mask_a_divergent_loop_replaces_is_not_taken_as_the_one_it_entered_with`. In that negative, the copy back is of another mask: it stays refused, or runs right.

## Lane masks holding lanes elsewhere, read as data

A lane mask read as a number is the ballot of its lanes' bits where it is written; a mask that also holds lanes not running there (a complement, a copy made where EXEC is not known) is instead the scalar operation that writes it, applied to its operands' numbers (`Lower::mask_number`). Where that is not possible the refusal now says why: "a lane mask holding lanes elsewhere read as data: " then "in a mesh, hull or geometry program" (any stage but compute, pixel and vertex), "a program input", "not written by a scalar ALU instruction", "written by a scalar instruction of the other width" (a `_b32` operation in a wave64 program, such as `s_and_saveexec_b32`), "the EXEC a saveexec keeps, or a mask written with EXEC", "shifted on the host's lanes", "an operand no SGPR or constant gives" or "a scalar operation not modelled". The story-load log of issue #110 (Series S) has three compute programs refused with the old, single message; the next log says which of these they are. Of the forms tried by hand in a single-block wave64 compute program (`s_and_saveexec_b64`, `s_orn1_saveexec_b64`, `s_brev_b64`, `s_wqm_b64`, `s_cselect_b32`, `s_mov_b32` and `s_not_b32` of `vcc_lo`), only `s_and_saveexec_b32` reached this refusal when `EXEC` on entry covered every lane (`st.active` held the mask, and `s_wqm_b64` hit the `Atom::Quad => true` derivative shortcut); once written under a narrowed `EXEC` (`!st.active.contains(&lo)`), `s_*_saveexec`, `s_*_wrexec`, `s_brev_*`, and `s_wqm_*` entered `Lower::mask_number` and were refused.

`Lower::mask_number` now models those non-active compute forms (`MaskData::Console`, `#258`): `s_*_saveexec` (saved incoming `EXEC` in `sdst`, combined mask in `EXEC`), `s_*_wrexec` (including `andn1` and `orn1`), `s_bitset0`/`s_bitset1`, `s_bfm`, `s_brev`, `s_quadmask`, and `s_wqm` (`Lower::wqm_word`, also supported in `Lower::salu` on plain scalar data, with `Lower::mask_dword` routing `Atom::Quad`-bearing masks through `mask_number` so `s_wqm` read as data returns the quad-expanded mask rather than all-1s); pixel and vertex programs (`MaskData::Host`) continue to refuse them (`emit::mask_tests::wqm_bitset_bfm_brev_quadmask_and_saveexec_masks_lower_as_data`, `emit::mask_tests::pixel_and_other_width_mask_number_negatives_stay_refused`, `split_wave_tests::mask_number_bfm_brev_bitset_wqm_saveexec_and_wrexec_run_on_the_gpu`).

"A program input" was also what a loop's join gave, as the join has no defining instruction: a structurized loop keeps the lanes still looping in an SGPR beside EXEC (a copy of EXEC before the loop, `s_andn2_b64 s, s, exec` and its SCC for "does any lane loop on?" at the head, `s_andn2_wrexec_b64 s, s` at the back edge, which writes the same result to both). Where the structuriser could not prove that every lane arriving at the head has its bit set (an outer loop with lanes that broke out makes the arrivals unprovable), the head's SCC was a number of that join and was refused. That join is EXEC at the head: on every edge it takes EXEC's own incoming value (a copy, or the same `_wrexec` result), so it now counts as the head's EXEC mask and a ballot there gives it (`structure::Lanes::exec_copies_at_joins`). Found on the world's lighting compute `9e5a12054881a74d` (#258), the only writer of a 1280x720 R11G11B10 target the host otherwise never wrote; that program then stops at the next refusal, the lanes that broke out of a loop read back through copies ("a lane-mask join of an untracked mask: data whose high dword is not known"). Of 4,129 refused containers dumped at boot (27 November, Series S), the 15 refused as "a program input" are all such joins; only that compute one changes. Test: `mask_tests::a_loop_register_that_is_exec_on_every_edge_is_exec_at_the_head` (two nested loops of this shape; the inner loop's register was not the head's EXEC mask before).

That program's next refusal was a join, not the lanes that broke out: after a loop that an EXEC skip (`s_cbranch_execz`, `s_cmp_eq_u64 exec, 0` and `s_cbranch_scc1` once lockstep rewrites it) can jump over, an SGPR that holds the loop's mask on one edge and leftover data on the skip's (descriptor dwords, the high one with no value) is read only ANDed with EXEC. On the skip's edge that EXEC is the one the skip found empty, so the AND keeps no lane whatever the SGPR holds: the edge is not needed (`Lower::unneeded_edges` now knows that edge, where the lane algebra could not prove it), and a join that lockstep takes as a number no longer asks for that edge's dwords first. Measured offline (27 November) on the 4,129 refused containers of a boot run: with both changes 28 compute programs translate (`9e5a12054881a74d`, `2fcb1ef0e54c7df4`, an HDR writer, and `113a4779d954d6d2`, `a81f1b5bb0d7ba01`, `dd1d8e07445421e6` among them), 2 more stop at a later refusal, nothing else changes; Metal made the compute pipelines of 21 of the 28 (not run) and the host refused the other 7 as "needs view addresses or write marks". Test: `gfx_refusal_tests::a_join_read_only_with_exec_needs_nothing_from_an_exec_skip` (refused before as "data whose high dword is not known"). The rule also follows the value through one unconditional relay: a join that is not read in its own block but passed unchanged by a single jump into the next block's phi, and read there only ANDed with an EXEC that the skip found empty (a compute program, `d3ff71633430b06d`, was refused as "a lane-mask join of an untracked mask" for want of that). Only one hop and only reads in the relayed-to block count. Tests: `gfx_refusal_tests::a_join_relayed_by_a_jump_and_read_only_with_exec_needs_nothing_from_an_exec_skip` (refused before), the two that stay refused, `a_relay_block_that_rewrites_exec_still_needs_the_data` and `a_wave64_relay_skip_on_exec_lo_alone_does_not_make_an_edge_unneeded`, and on Metal `split_wave_tests::a_mask_relayed_by_a_jump_and_read_only_with_exec_is_its_lanes_in_lockstep`.

A boolean the console compiler carries in a lane mask is merged under an EXEC as `s_andn2_b64 t, old, exec` then `s_or_b64 d, t, vcc`, with `vcc` a `v_cmp` under that EXEC. Lanes outside that EXEC keep their bit of `old`, since a VALU compare writes 0 for lanes outside EXEC (ISA behaviour, not a guess). At a per-lane join, `Lower::mask_differs_on_edge` used to count such a merge on another edge as a mask that may differ from what the skip edge brings, so the join was refused. Now `Lower::merge_keeps_edge` leaves that edge out when `old`, followed through copies and through joins that the wave enters from the skip edge's block by one edge only, is the value the skip edge brings, and that value is not made again on the way. The skipping lanes are outside the merge's EXEC, so they read their bit of `old`. Found on the world G-buffer mesh program `b94321581f232286` (126 of 135 G-buffer mesh draws dropped without a pipeline in one traced world frame, about 43 a world frame in the 202 s windowed run), refused at 0x4b50 as "a lane-mask join of an untracked mask: a value the translation could not make". It was refused at its loop's mask `s[64:65]`, where `old` is `s[100:101]`: a copy of the mask where the if runs, and stale where a uniform branch skips the if. Corpus sweep (21,600 shaders, 28 November): 24 vertex/mesh programs newly translate, none changes, none regresses. Tests: `mask_tests::a_mask_merged_under_exec_keeps_the_old_bits_of_the_lanes_that_skip` (refused without the rule) and `a_merge_of_another_mask_is_no_merge_of_the_old_one` (the merge reads the loop's EXEC copy instead of the old mask, and stays refused).

SGPRs a mesh program reads before writing. A mesh program (the NGG stage, merged ES and GS) has eight system SGPRs, then user SGPRs from s8. Guess: the console allows no more than the PC part's 32 user SGPRs (`SPI_SHADER_USER_DATA_GS_0..31`), so s40 and up hold what the last wave left. The title's mesh programs then read these registers as zero, like the SGPRs above a compute program's initialized ones (`io::Io::initialized_sgprs` is 40 for `StageIo::Ms`). The world's mesh programs read them only on paths that an empty EXEC takes. For example, `3a0627643418e45d` exports `s49` and `s50` after an EXEC skip over the load that sets them, and the export's EXEC is then empty too. It was refused as "a hardware SGPR input", the largest graphics cause in the 202 s windowed run's world frames (about 48 draws a frame). Corpus sweep (28 November): 66 vertex/mesh programs newly translate (every vertex refusal of this kind), none changes, none regresses. The registers read as zero are s44 to s103. Test: `mask_tests::a_mesh_program_reads_sgprs_past_its_user_data_as_zero` (s49 reads zero; s39, which may be user data, stays refused).

## Buffer atomic subtraction

DXIL's `AtomicBinOp` has no subtraction, so `buffer_atomic_sub` was refused by name (3 compute
programs in a 12,020-shader corpus, Series S boot to the menus, 27 November). It is now an add of
the negated data (`0 - d`): modulo 2^32 the dword left is the same, and the value returned with
`glc` is the old one either way. Over that corpus the 3 translate and no other output changes.
`heap_tests::a_buffer_atomic_sub_leaves_the_difference_and_returns_the_old_value` (`baremetal-gpu`)
runs it on Metal, wrapping below zero (1 - 3). The 64-bit, image and global forms are not
covered: no title shader in the corpus uses them.

## Integer pairs packed to 16 bits

`v_cvt_pk_u16_u32` and `v_cvt_pk_i16_i32` pack two 32-bit integers into one dword: src0 in the
low half, src1 in the high one, each saturated to 16 bits (unsigned to 0..0xffff, signed to
-32768..32767). Mesa's ACO selects NIR's `pack_uint_2x16` and `pack_sint_2x16`, which clamp, to
them. They were refused by name: 9 pixel programs in a 26,849-shader corpus (Series S boot to the
story load, 27 November). `split_wave_tests::integer_pairs_pack_to_16_bits_with_saturation`
(`baremetal-gpu`) runs both on Metal across both limits.

## Clamped integer sums and differences

The VOP3 clamp bit on `v_add_nc_u32`, `v_sub_nc_u32` and `v_subrev_nc_u32` saturates the result
as an unsigned number. LLVM's AMDGPU backend selects `uaddsat` and `usubsat` to these with clamp:
a sum that wraps gives 0xffffffff, and a difference below zero gives 0 (`Lower::integer`,
`SATURATING`). It was refused for every integer operation as "integer output modifiers": 8
compute programs in a 12,020-shader corpus (Series S boot to the menus, 27 November), each a
`v_sub_nc_u32 ... clamp` whose result goes to LDS. Over that corpus the 8 translate and no other
output changes. `split_wave_tests::clamped_unsigned_sums_and_differences_saturate` (`baremetal-gpu`)
runs both on Metal.

Saturating `clamp` is also followed on `v_add_nc_i32`/`v_sub_nc_i32` (`saddsat`/`ssubsat`),
carry-out `v_add_co_u32`/`v_sub_co_u32`/`v_subrev_co_u32` and `v_*_co_ci_u32` (saturating the
32-bit destination while keeping the un-clamped carry/borrow mask), `v_mul_{u32_u24,i32_i24}`,
`v_mad_{u32_u24,i32_i24,u32_u16,i32_i16}`, `v_mad_{u64_u32,i64_i32}`, `v_sad_*`/`v_msad_u8`,
`v_cvt_pk_{u16_u32,i16_i32}`, 16-bit/packed `v_add_nc_u16`/`v_sub_nc_u16`/`v_subrev_nc_u16`/`v_mul_lo_u16`/`v_pk_{add,sub,mad}_{u16,i16}`/`v_pk_mul_lo_u16`,
and float-to-half packing `v_cvt_f16_f32`/`v_cvt_pkrtz_f16_f32`/`v_cvt_pknorm_{u16,i16}_f32`
(`#515`; `addr_tests::clamped_integer_carry_mad_sad_and_half_packs_saturate_on_the_gpu`). Clamp on
bitwise/shift operations and `omod` stay refused.

## A half kept by one `v_fma_mix` and replaced by the other

The title's pixel programs often pack two f16 results into a register that still holds an input
they are done with, a barycentric (`v0`/`v1`) or the first half of an interpolation.
`v_fma_mixlo_f16 v1, ...` writes the low half and keeps the high half, then
`v_fma_mixhi_f16 v1, ...` replaces it (or the two come in the other order), and `exp ... compr`
writes the pair. The kept half has no DXIL form. A `v_fma_mixlo_f16` already recorded such a value
as unknown, with the low half it made in `low16`, but `v_fma_mixhi_f16` refused it outright.

Now either one records the half it writes (`low16` or `high16`) when the half it keeps is unknown,
and the other one (or a 16-bit `write_half` operation) keeps that known half and makes the value
whole. Operations that read only the known 16-bit half (`v_fma_mix*` `op_sel_hi`, `v_pack_b32_f16`,
`v_pk_*`, 16-bit VALU and SDWA word/byte selects, half-shifts, half-masks, `v_bfi_b32`, `v_bfe_*`,
`v_perm_b32`, `a16`/`d16` image and LDS half accesses, unguarded `v_mov_b32`/`v_cndmask_b32` copies,
phis whose transitive readers only touch that half, and compressed exports within the signature's
`SV_Target` columns) take `low16` or `high16` directly (#455; tests:
`export_tests::compressed_exports_and_half_ops_follow_known_16bit_halves`,
`export_tests::half_only_phis_and_overwritten_movreld_loops_translate_while_other_half_reads_refuse`,
and `shader_tests::known_16bit_halves_draw_across_mix_pack_joins_and_odd_compressed_exports`).
Guess: because GFX10 `exp ... compr` enables register pairs (`en` 0x3 or 0xf), a guessed 1- or
3-channel colour target gets a 2- or 4-channel signature; when `v_fma_mixlo_f16` wrote only the low
half of the final pair, the trailing high half is padded with 0 (while a missing half anywhere else,
or in a non-guessed 4-channel signature, stays refused).

Over a 12,020-shader corpus (Series S boot to the menus, 27 November), 91 shaders now translate
(90 pixel, 1 vertex), and no other output changes. They were refused as:
- "barycentrics read directly": 69;
- "the first half of an interpolation": 18;
- "a lane mask holding lanes elsewhere read as data: not written by a scalar ALU instruction": 3;
- "a descriptor built around a table in the code": 1 (vertex).

Each of the 91 has `mix` pairs. `mesh_tests::a_half_kept_by_mixlo_and_replaced_by_mixhi_draws_without_the_barycentric`
(`baremetal-gpu`) draws the shape on Metal in both orders: a pixel program that interpolates with
`v0`/`v1` and then packs (1.0, 0.5) into `v1` draws (1.0, 0.5, 1.0, 1.0).

## Barycentrics read as data

A pixel program's barycentric input VGPRs (`i` and `j` of each enabled pair) were usable only
through `v_interp_*`. The host interpolates by itself, so a program that read them as data was
refused, "barycentrics read directly". Most of these are the register a `v_fma_mixlo_f16` keeps
the high half of before a `compr` export (see above): the console exports those bits, so the
host needs their value.

They now come from `SV_Barycentrics`. RDNA2 interpolates P0 + i·(P1 − P0) + j·(P2 − P0), so `i`
and `j` are the weights of the second and third vertices: channels y and z.
- **Element.** One element per interpolation mode the program reads (DXIL 2 to 7: perspective or
  linear; centre, centroid or sample; D3D allows two). Pull-model barycentrics (`SPI_PS_INPUT_ADDR`
  bit 3, `<I / W, J / W, 1 / W>`) divide perspective-centre `SV_Barycentrics.yz` and `1.0` by
  `SV_Position.w` (`W`, declaring `SV_Position` in `ISG1` when absent); `POS_W_FLOAT` (bit 11)
  likewise supplies `1.0 / SV_Position.w` (`1 / W`), matching the hardware value console shaders
  invert with `v_rcp_f32` (#557).
- **Flags.** ShaderFlags bit 22 and `SFI0` 0x20000 are set.
- **When.** Only in a second lowering pass, for a program the first pass refused for a barycentric
  read (`lower_graphics`; joins the first pass gave up on for that reason are retried). The
  programs that only interpolate keep their translation byte for byte and declare no
  `SV_Barycentrics`.

Apple's converter maps the element to `[[barycentric_coord]]`.
`mesh_tests::barycentrics_read_as_data_weigh_the_second_and_third_corners` (`baremetal-gpu`) checks
the values on Metal: over a triangle from (−1, −1) with corners (3, −1) and (−1, 3), a pixel
program exporting `v0` and `v1` reads `(x + 1) / 4` and `(y + 1) / 4` at each pixel centre, so the
weights are the RDNA2 ones in that vertex order.

Over a 26,849-shader corpus (Series S boot to the story load, 27 November), 339 pixel programs now
translate, and every one of them also converts with Apple's converter. No other output changes.
They were refused as:
- "barycentrics read directly": 278;
- "a descriptor read only as data": 44;
- "a lane mask holding lanes elsewhere read as data: not written by a scalar ALU instruction": 17.

The last two also read a barycentric, which an earlier pass met first. 7 more go on to another
refusal.

## LDS instructions addressed by M0

`ds_append`, `ds_consume`, `ds_read_addtid_b32` and `ds_write_addtid_b32` have no address
operand and were refused as "an LDS address" (three compute programs in the story-load log of
issue #123). They are now lowered as the RDNA2 ISA gives them (12.13, 10.4):
- `ds_append` (`ds_consume`): one atomic add (subtract) of the count of the lanes running at the
  LDS byte address M0 + offset, done by the first of them, and its old value returned to all of
  them. The ISA calls the address "M0.base"; for LDS, M0 is the byte address itself, as LLVM sets
  it (`AMDGPUDAGToDAGISel::SelectDSAppendConsume` copies the pointer to M0 unchanged).
- `ds_read_addtid_b32` (`ds_write_addtid_b32`): the dword at offset + M0[15:0] + 4 × the lane's id
  in the console's wave.
They make the program use the console's lanes (`console_lanes`). Where the host splits a console
wave (wave64 on 32-lane host waves) the halves meet at an exchange for one atomic per console
wave (`wide_append`); where some waves skip it, the schedule runs it (native-host-2.md, #2). As for other LDS accesses, addresses are taken as aligned and in bounds (the
ISA clamps append and consume by M0's size). The `ds_gws` group (GDS) stays refused, by name.
`addr_tests::lds_append_consume_and_addtid_follow_m0_on_the_gpu` (`baremetal-gpu`) runs them on
Metal, wave32 and wave64.

Guess: M0 that a compute program reads before writing it is LDS address 0. Three of the title's
compute programs append to a counter with `ds_append` at offset 0 or 4 and never set M0; one zeroes
LDS bytes 0 to 7 at address 0 and reads the counter back at 0 + 4, so the base must be 0. These
were refused as "a hardware SGPR input".

## Legacy multiply-adds on RDNA2 (#321)

VOP3 0x140 and VOP2 0x006 were named and lowered as GFX10.1's `v_mad_legacy_f32` and `v_mac_legacy_f32`: the legacy product (a zero factor gives +0 against anything), rounded, then the add. On GFX10.3, which is RDNA2, the same encodings are `v_fma_legacy_f32` and `v_fmac_legacy_f32`, one rounding: `llvm-mc -mcpu=gfx1030` assembles `v_fma_legacy_f32` to the bytes gfx1010 gives `v_mad_legacy_f32` and refuses the latter, and gfx1010 and gfx1013 do the opposite (`GFX10_3Insts` brings `FeatureFmaLegacy32Insts`). They are now lowered as DXIL's `fmad` of both factors made 0 where either is 0, which Metal fuses: `legacy_fma_tests` reads (1 + 2^-12)^2 - 1 as 0x3a000400, as `v_fma_f32` gives, where rounding the product first gave 0x3a000000.

## Scalar absolute difference

`s_absdiff_i32` was decoded but refused ("s_absdiff_i32 is not supported", one compute program in
the story-load log of issue #123). It is lowered as the RDNA2 ISA gives it (SOP2): the 32-bit
difference `S0 - S1`, wrapping, negated when negative as a signed number, and SCC set when the
result is not 0. `addr_tests::absdiff_is_the_magnitude_of_the_signed_difference_on_the_gpu`
(`baremetal-gpu`) runs it on Metal, wrapping cases included.

## Doubles (#531)

Apple GPUs run no 64-bit floats, so a console instruction on doubles cannot become a DXIL double operation the host would run. `v_cvt_f32_f64` (one refused shader in #531's run, until now refused as "v_cvt_f32_f64 is not supported") is lowered on the double's bits as 64-bit integers (`Lower::f64_bits_to_f32_bits`). It rounds to nearest even, carries a mantissa that rounds over into the next exponent, gives infinity past the largest float, and keeps float denormals (gradual underflow). A NaN keeps its sign and the top 22 bits of its payload, quieted, as RDNA2 converts NaNs to narrower floats. The source's `neg` and `abs` act on bit 63 (`Lower::src_f64`, which also reads an inline float constant as that double and a literal as the double's high dword). The result goes through the shared float result path, so `clamp` and `omod` act as for every float result: a denormal or -0 clamps to +0.

Guess: the console's MODE could flush f32 denormal results or round otherwise. This follows the IEEE default, which is also what DXIL's `fptrunc` means and what mandy's translator (mandy, `v_cvt_f32_f64`) chose; there too the flush-to-zero form waits on a check of the console's mode. Other double instructions (`v_add_f64`, `v_mul_f64`, the f64 compares) are still refused. Tests: baremetal-gpu `double_tests::a_double_rounds_to_the_nearest_float_with_its_modifiers` (Metal: about 60 edge doubles with each sign, plus 4,096 random ones over every float exponent, each plain, negated, absolute and clamped, bit for bit against Rust's conversion), baremetal-shader `valu_tests::v_cvt_f32_f64_rounds_a_double_to_the_nearest_float` (Windows: the hardware GPU and WARP).

`v_add_f64` (#12) is lowered the same way, on the doubles' bits as 64-bit integers (`Lower::add_f64_bits`): the IEEE sum rounded to nearest even, with three bits below the significand (guard, round, sticky) for the smaller operand's alignment, denormals kept, an exact zero difference +0 and an overflow an infinity. The sources' `neg` and `abs` act on bit 63 (`Lower::src_f64`). It is refused where the program's MODE does not round doubles to nearest even at that point (`round16`), and with `clamp` or `omod`. The volumetric haze's compute programs (`CS_TransmissionVolumetrics*`, five in the r81 corpus, among them 5dc3b25986622949 and 6f225b641c5b0708) sum doubles over the whole wave (`WaveActiveSum` on doubles: DPP8 moves, a row mirror, `v_permlanex16_b32`, lane 32's sum). They were refused as "v_add_f64 is not supported"; lockstep, where they translate, runs those sections as written, so each sum is the console's own, in the console's order, bit for bit.

Guess: as for `v_cvt_f32_f64`, f64 denormals are kept (the MODE could flush them). Which NaN a sum of two NaNs returns, and the default NaN of infinities of opposite signs, are not documented for RDNA2: the translation returns the first source's NaN quieted, and the positive default NaN. `v_mul_f64`, `v_fma_f64` and the f64 compares are still refused. Tests: baremetal-gpu `double_tests::a_double_sum_is_the_nearest_double_with_its_modifiers` (Metal: every pair of about 50 edge doubles and 4,096 random pairs, as `a + b`, `a - b` and `-|a| + b`, bit for bit against Rust's sum) and `split_wave_tests::whole_wave_double_sums_in_divergent_code_match_the_console_in_lockstep`; baremetal-shader `lower::tests::a_double_sum_lowers_on_its_bits_where_it_rounds_to_nearest_even` and `wave32_tests::whole_wave_double_sums_in_divergent_code_lower_in_lockstep`.

## 16-bit reads of inputs not marked 16-bit

A pixel shader that interpolates an attribute with `v_interp_p1ll_f16`/`v_interp_p2_f16`, or
reads its high half, when the stage data does not mark that input 16-bit (input flag bit 3) was
refused as "a 16-bit read of a 32-bit input" (three guessed pipelines in the story-load log of
issue #123). The refusal now says which, after a colon: "an f16 interpolation of an input not
marked 16-bit" or "the high half of an input not marked 16-bit". Nothing is lowered: what such a
read returns from a 32-bit attribute is not documented, and in a guessed pipeline the missing mark
may be the stage data's (guessed) rather than the program's.

### 16-bit parameters of guessed pipelines

The G-buffer passes' pixel programs interpolate attributes with `v_interp_p1ll_f16`/`v_interp_p2_f16`, low and `high` halves, while their mesh programs pack those parameters themselves (`v_fma_mixlo_f16`/`v_fma_mixhi_f16`, but also a packed dword moved by `v_cndmask_b32`). The two stages of a guessed pipeline are translated apart, and neither says which parameter dwords hold two halves, so they share a convention instead (`emit::graphics::HALF`; a guess of ours, not the console's layout): a guessed vertex or mesh program exports each parameter channel three times, as itself (`TEXCOORD<n>`) and as its low and high halves each widened to an f32 (`HALF<2n>` and `HALF<2n+1>`, rows after `SV_Position`), all interpolated. A guessed pixel program's f16 interpolation of attribute n reads the half it names from the matching `HALF` element and rounds it to f16; its 32-bit reads stay on `TEXCOORD<n>`. Interpolating each half as its own f32 is what interpolating that half computes, so this is right whatever the vertex side packed; it costs two more interpolated rows per parameter. Halves go only to parameters that may hold them (`packed_params`, a guess), judged by the sources of their channels' values, followed back through moves, `v_cndmask_b32` and joins: 32-bit operations (`*_f32` but 16-bit conversions, `*_u32`, `*_i32`) and literals with a low half of 0 are plain; packing and 16-bit instructions (`v_fma_mix*`, `v_cvt_pk*`, `v_cvt_f16_*`, `v_pack_b32_f16`, `v_pk_*`, `*_f16`) and literals that are no normal f32 (0x3c00, 0xffffbc00: halves) hold halves; loads, SGPRs, other literals and instructions are unknown; inline constants and program inputs count as no source (a mesh program's exports read, through joins, what lanes that export nothing on a path hold). A write to one word of a parameter's dword that keeps the other (`sdwa.dst_sel` with `dst_unused:UNUSED_PRESERVE`) is followed through the value it keeps: the console's vertex programs finish a packed half by zeroing the word a lane does not export (`v_cvt_f16_f32 v3, v9`, then `v_mov_b32 v3, 0 dst_sel:WORD_1`), and read by that last write alone the parameter looked plain, so its `HALF` rows were left out and the pixel program's `user(half10)` linked to nothing (one pipeline, the world's particle pass, 27 November). A parameter of plain sources gets no halves. The others get them in order: those of only 16-bit sources first, then those with some, then the unknown ones; the dwords (`TEXCOORD`) of the first kind come last, if there is room (a pixel program may read them as 32 bits, flat). The order matters because the title's G-buffer mesh programs export six to eight parameters, only one or two of which are packed (`v_fma_mixhi_f16` for .xyz and a `v_cndmask_b32` of 0x3c00 or 0xffffbc00 for .w), and the rest come from loads and float arithmetic. And only as many as fit: 31 elements for a vertex program (Metal's 124 scalar fragment inputs), and for a mesh program 32 KiB of outputs at 16 bytes an element per vertex (the converter's mesh size limit: 16 elements for the title's 128-vertex groups, measured by refusals of 3k + 1 elements at 2,048 bytes each). A pixel program reading a half the vertex side left out does not link. The first run with halves for every parameter had 36 mesh pipelines refused for their size; with halves only within the limit, 24 G-buffer pipelines still lacked the halves of parameter 5, 6 or 7 their pixel program reads (all six to eight parameters judged unknown, with halves for the first four). With the order above, a check of every guessed pipeline pair of a run (167, the containers dumped to a scratch folder with `BAREMETAL_DUMP_ALL_SHADERS=1 BAREMETAL_DUMP_REFUSED=<dir>` and their signatures inferred offline) found every pixel input among its vertex side's outputs, the 24 G-buffer pairs and 4 earlier `user(texcoord<n>)` refusals included. Both stages declare every `TEXCOORD` and `HALF` element four channels wide, whatever channels the code exports or reads: Metal links a fragment input only to an output of the same type, and the converter refused pairs whose pixel side read fewer channels than the vertex side exported (24 G-buffer pipelines, `user(half<n>)` "mismatching ... type(s)", in the second run; the pre-existing `user(texcoord<n>)` refusals are the same). Channels an export leaves out are written a copy of one it has, unread: the converter crashes (in its linker) on a mesh output whose channels are partly unwritten, or written a constant (found with hand-assembled pairs). shortcut: a parameter exported twice with different channels keeps only the last export's. A raw dword interpolated as bits would be wrong, and a flat one would lose the interpolation. Not covered: a 32-bit flat read of a packed dword keeps reading `TEXCOORD<n>` (exact bits only if the interpolation keeps them). Tests: `emit::graphics::tests::halves_go_to_parameters_that_may_hold_them`, `emit::graphics::tests::a_half_kept_below_a_zeroed_word_still_counts`, `baremetal-gpu` `mesh_tests::halves_of_many_parameters_stay_within_the_mesh_size`, `mesh_tests::halves_of_some_channels_link`, `mesh_tests::a_parameter_of_halves_only_reaches_the_pixel_program` and `mesh_tests::packed_half_parameters_reach_the_pixel_program` (a hand-assembled mesh program exports two packed dwords, the pixel program reads all four halves; the colours are checked on Metal).

`HALF` and `TEXCOORD` elements have different names but overlapping indices: `HALF<2n>` is param n's low half, not `TEXCOORD<2n>`. An extra `TEXCOORD` is added beside a `HALF` of its index (`emit::mod`, by name). Its values are copied from the original parameter (`Options::copy_params`), and that copy took `HALF` elements of the original index as sources too: it then wrote the original's `HALF` over the `HALF` of the new index, so the pixel shader read another parameter's half whenever that export came last. The copy now takes `TEXCOORD`s only (`Lower`'s copies; `heap_tests::an_extra_parameter_beside_a_half_of_its_index_links_with_its_own_values` checks the values on Metal).

A mesh program's halves are limited by room (16 elements for 128 vertices), so the guess drops the halves of the parameters it ranks last, and a pixel program that reads those was refused by the converter ("Fragment input(s) `user(half16),user(half17)` mismatching mesh shader output type(s) or not written by mesh shader": vertex 4d6904cfd6333fb1 with pixel 70f71c139ea48ac3, 7cc6a519d48ea775 with 2846720137c74a95, 421d204321c4c4c1 with ec7a82737e469daa). The guessed pipeline knows both stages: when its pixel shader reads a `HALF` the vertex or mesh shader lacks, that shader is translated again exporting the `HALF`s its pixel shader reads and no others, and only the `TEXCOORD`s it reads (or that `Options::copy_params` copies) (`Options::pixel_reads`, `glue::guess`). The new `HALF` rows start past every row the program had, since an export finds its parameter's element by row. Test: `mesh_tests::halves_left_out_for_room_are_exported_for_the_pixel_program_that_reads_them`.

## Sweeping a shader corpus

Moved to [native-host-2.md](native-host-shaders.md#sweeping-a-shader-corpus-1) (the corpus, the sweep, its result cache and `compare.sh`).

[Lockstep loop bounds (#288)](native-host-shaders.md#shared-loop-bounds-in-lockstep-compute-288).

## Lane masks joined with data

Moved to [native-host-2.md](native-host-shaders.md#lane-masks-joined-with-data-1) (lane masks joined with data at a block entry, and the forms ported from VIctory-macOS).

## Liveness of phi edges: a bound on the paths walked

`Lower::live_edges` decides which incoming edges of a join can bring a value to a read: it walks back from the read phis, carrying the last four branch conditions a lane took (`MAX_KNOWN`), and an edge is dead if they contradict. It kept every distinct set of conditions it had walked a phi with and compared each new one with all of them. Six of the title's pixel shaders (`0c138380aac06bee`, `1dc240e3ad667c4a`, `3b005093d9f023ac`, `6569ab9190d883bc`, `b84cdfce7b2dcc1e`, `cf5c1203d7f09fa0`) are branchy enough that a phi gathered thousands of sets (150 phis, 3,520 sets on one after 32,768 steps) and the translation never finished. Once the root-view and descriptor changes of late November let these shaders get that far, the world frame's pipeline of vertex `fd0cfdb9141c858c` and pixel `b84cdfce7b2dcc1e` stopped every run: the thread making it waited on the translation under the title lock, nothing else logged but the audio thread, and the title's watchdog fired 30 s later (+120-133 s, warm or cold). Now a phi walked with 64 sets (`MAX_PATHS`) is walked once more knowing nothing, which covers every later set; knowing less only keeps more edges live (a refusal at worst, never wrong code), as the existing rule of four conditions already does. Over the 12,279 containers one run translated (dumped to a scratch folder, translated offline by the `guess` example, arm64 release), the six now finish in 2 s each (two translate, four are refused for a lane mask read as data) and the other 12,273 give byte-identical results; the slowest translation is a compute shader of 10-11 s, before and after. Test: `emit::lower::tests::liveness_through_joins_of_many_conditions_ends` (six joins of twelve branches each: 0.02 s, 80 s without the bound).

## Whole-wave sections the simulation does not follow

The section emitter can reproduce register results. If it encounters a store, atomic, export,
barrier or another instruction it cannot safely treat as a register operation, translation stops
at that instruction's byte offset and names the opcode. This also covers atomics whose result
goes unused.

A whole-wave section (`emit::wave`, decision 0003) is simulated on the console's lanes, and a
value it leaves is lowered by the reduction or prefix it turns out to be. A value without such a
shape was refused as "a whole-wave section step the simulation does not follow". That text is
now followed by a colon and the first step of the section the simulation does not model: "an
EXEC write that is no constant", "a scalar ALU result", "an instruction that is no VALU
operation", "a v_readlane at a lane it does not know", "a VALU result in an SGPR", "a DPP step
with lanes off", "a DPP control it does not model", "an operand or result modifier", "a
v_permlane with computed lane selects" or "a VALU operation it does not model"; or, when it
models every step, "a value that is no reduction or prefix". The first step not modelled is a
hint, not proof: the value refused may not depend on it. `pipeline::pieces_tests::
the_host_refuses_a_whole_wave_section_naming_its_step` (`baremetal-gpu`) checks the refusal on the
native host's own path: the container made from the title's pieces, the host's options. The
story-load log of issue #110 (Series S) has three compute programs refused with the old message.
The simulator now follows a constant loaded by `s_mov_b32` inside the section. For example, a
signed minimum can use `INT_MAX` from an SGPR as its inactive-lane identity. Whether the three
logged programs use this pattern is unknown.
Both `v_permlane16_b32` and `v_permlanex16_b32` also use those tracked SGPR constants as lane
selectors. A selector with a runtime value still produces the computed-lane-select refusal.

An EXEC write inside a section is followed when it is a constant lane set. Those were `s_mov`s of
a constant only. `s_bfm_b32` and `s_bfm_b64` of two constant counts (`((1 << S0) - 1) << S1`) and
`s_bitreplicate_b64_b32` of a constant (bit `i` to bits `2i` and `2i + 1`) are one too
(`wave::exec_constant`). The title's prefix sums select rows with them:
- wave32 finishes the upper row of sixteen lanes under `s_bfm_b32 exec_lo, 16, 16`, adding lane 15
  through `v_permlanex16_b32`;
- wave64 does the upper row of each half under `s_bitreplicate_b64_b32 exec, 0xff00ff00`, then the
  upper half under `s_bfm_b64 exec, 32, 32`, adding lane 31.

The section stopped at those writes. Either the opcode was named, as with "s_bfm_b32 is not
supported" (a step that is no register operation is named by its opcode), or the values it left
were unknown and a later read was refused instead. An `s_bfm` or `s_bitreplicate` with a
non-constant operand is still refused there.

Over a 12,020-shader corpus (Series S boot to the menus, 27 November):
- 17 compute shaders now translate: 9 were refused as `s_bfm_b32`, 2 as `s_bitreplicate_b64_b32`,
  and 6 as "a lane mask holding lanes elsewhere read as data: written by a scalar instruction of
  the other width" (each has the wave64 section above);
- 1 is refused for another reason ("a lane-mask join of an untracked mask: data, at a join of
  several edges");
- no other output changes.

Tests:
- `emit::wave::tests::s_bfm_gives_exec_its_field_of_constant_counts`;
- `emit::lower::tests::a_wave32_prefix_sum_may_set_its_upper_row_with_s_bfm`;
- `split_wave_tests::a_wave32_prefix_sum_whose_upper_row_s_bfm_selects_runs` (`baremetal-gpu`, on
  Metal, with all 32 lanes and with lanes 20 and up off before the section);
- `split_wave_tests::a_wave64_prefix_sum_whose_rows_s_bitreplicate_and_s_bfm_select_runs`
  (`baremetal-gpu`, on Metal, across the two host waves of a console wave).

A `v_readlane_b32` inside a section that reloads an SGPR the program spilled to a VGPR lane
(`v_writelane_b32` on every path, `Lower::spill_slot`) is that SGPR, as outside a section, with no
lane read. The title's pixel programs reload one just before a reduction, and the section's shape
for it, a read of a constant lane, was refused there ("v_readlane_b32 of a constant lane in a
pixel program"; 8 pixel shaders in a 26,849-shader corpus, 27 November). Test:
`emit::gfx_refusal_tests::a_pixel_program_reads_back_a_spilled_sgpr_inside_a_whole_wave_section`.

The simulator keeps the original source lane of a VGPR value through a shuffle. A constant
`v_readlane_b32` of that value reads the original lane with `WaveReadLaneAt`, or through the
group-shared exchange when a console wave spans two host waves. Uniform values and whole-wave
reductions already have the same result in every lane and need no extra lane read.
That also holds when the read comes after the section: the G-buffer's pixel programs
end a whole-wave minimum by restoring EXEC, then read lane 31 of it in a second section or
outside one. That read was refused as "v_readlane_b32 of a constant lane in a pixel program"
(132 draws a frame in the G-buffer's warm log). A section's value shaped as a constant, a
reduction or one lane's value is now that value at any lane (`Lower::section_uniform`).
Test: `emit::gfx_refusal_tests::a_pixel_program_reads_a_lane_of_a_whole_wave_reduction_as_the_reduction`.

A section of `v_add_f16` steps (`Shape::Half`: the low halves summed, the high half that of
one console lane) was lowered only where a console wave is one host wave. Where the host splits
it into two, it was refused as "a 16-bit wave reduction across the host's waves". Now each host
wave's f32 sum is combined across the pair as other float sums are (`halves_reduce`, still one
rounding to f16). The high half's lane is read across them with `wide_read_lane`. A lane that is
elsewhere must give the identity there, but the exchange reads 0 for a lane that wrote nothing, so
it carries `x ^ ident` and is XORed back. Over a 12,020-shader corpus (Series S boot to the menus,
27 November) the 2 compute programs refused for it translate, and no other output changes.
`split_wave_tests::a_whole_wave_half_sum_reads_across_the_host_waves` (`baremetal-gpu`) runs the
title's form on Metal in groups of two console waves: 96.0 under lane 63's high half, and 60.0
with the identity's high half when lanes 40 and up are off.

A section of `v_mul_f32` or `v_mul_lo_u32` (plus `s_mul_i32`) steps is now followed: it is the
product of the lanes (`WaveActiveProduct`, identity `1.0` for `f32` or `1` for `u32`), lowered to
`waveActiveOp` with the product kind, and the two host waves of a console wave multiply their
results (`split_wave_tests::a_whole_wave_product_multiplies_both_halves` and
`split_wave_tests::whole_wave_const_uniform_prefixes_integer_products_and_readfirstlane_run_across_halves`
run them on Metal). For `f32`, the host multiplies in its own order, so the last bits may differ
from the console's; `u32` wrapping multiplication is exact. Prefix products are not refused: `wave::per_lane` takes a prefix of any operation whose identity the inactive lanes hold, and the prefix arm of the reduction lowering gives `v_mul_f32` and `v_mul_lo_u32` prefixes `wavePrefixOp` with the product kind (and, on split waves, the lower half's product for the upper half). No test runs a prefix product yet.

Inside a whole-wave section, `v_cndmask_b32` also follows constant/uniform active-lane terms (for
example `v_cndmask_b32 vdst, 0, s_stride, s_mask`), idempotent reduction active-lane inputs, and
constant scalar lane-select masks (`s_mov_b32`/`s_mov_b64` of row or half bitmasks), while
`v_readfirstlane_b32` under a constant `EXEC` mask (inside or immediately after the section) reads
`exec.trailing_zeros()` (`#508`).

When a wave64 reduction combines its two 32-lane halves into only one lane of a VGPR (for example
through `v_readlane_b32` and `v_writelane_b32` into lane 63, or when only the upper half combines
with the lower half's `v_readlane_b32` result) and a constant-lane `v_readlane_b32` reads that lane
after the section (including after narrowing `EXEC`), `Section::lane_shapes` and
`Lower::section_lanes` evaluate that lane's reduction at the section site while keeping reads of
incomplete lanes refused (`NO_SHAPE`). The simulator also follows associative SALU combinations of
reduction terms (`s_add_u32`/`s_add_i32`, `s_min`/`s_max`, `s_or_b32`/`s_and_b32`/`s_xor_b32`),
`v_writelane_b32`, and `v_sub_co_u32`/`v_subrev_*` exclusive prefix differences (`#258`; tests:
`emit::wave::tests::wave64_single_lane_and_salu_reductions_lower_while_partial_lanes_stay_refused`
and `split_wave_tests::wave64_lane63_writelane_and_salu_or_reductions_run_on_the_gpu`).

## Groups whose lanes are not a multiple of 64 (wave32 host)

With `Options::wave32_host`, what crosses the two host waves of a console wave goes through the
`xchg` group-shared array (`lower/halves.rs`, `docs/metal-backend.md`). A group of 96 lanes has a
last console wave of 32 lanes: one host wave, no upper half, and nothing wrote that half's slots,
so its ballot's high dword, its reductions and lane reads took whatever an earlier exchange (or
nothing) left there. Now a slot no thread writes is not used: a ballot's missing half is 0, a
reduction is the lower half's alone (the console's lanes past the group are off, so a whole-wave
section adds the `v_cndmask` 0 they hold) and a lane read of a missing lane gives 0. Guess: the
console's `v_readlane` of a lane the group lacks reads whatever that lane's VGPR holds; 0 is ours.
`split_wave_tests::a_group_of_96_lanes_exchanges_nothing_with_the_lanes_it_lacks` (`baremetal-gpu`)
runs a ballot and a whole-wave sum in a 96-lane group on Metal.

`tile_wave_tests` (`baremetal-gpu`) runs the cross-lane forms of the title's tile classifier
(`tiled_lighting`, 8 x 8 threads a group, 54 x 30 groups) as programs of our own in dispatches of
4 x 3 groups with inputs that differ by group and by lane: `v_mbcnt` prefix counts and the first
lane of a mask picked by `s_ff1_i32_b64` of EXEC, `v_readfirstlane_b32` and `v_readlane_b32`
(lanes 0, 31, 32, 63) under part of EXEC, a whole-wave sum and an exclusive prefix sum in the
console compiler's steps (DPP adds, `v_permlanex16_b32`, EXEC written a half at a time), LDS
words gathered with `ds_or_b32`, `ds_add_u32`, `ds_max_u32` and `ds_min_u32` with no barrier, and
a switch made by narrowing EXEC (`v_cmpx_ne_u32` and `s_cbranch_execz`) followed by a guarded
rewrite. The programs store through a buffer view of a descriptor table: a program that reaches
title memory by address and has LDS is left out of the console flow (`console::eligible`), so the
tests of `split_wave_tests` that store with `global_store_dword` and use LDS run upstream's
lowering, not the console flow. All pass with the console flow; with `BAREMETAL_NO_CONSOLE_FLOW=1`
all but the first-lane read do (upstream's lowering gives each half its own first lane, whatever
EXEC holds).

## Native shader translation without a GPU

On macOS, `baremetal translate --list --jobs 4 /path/to/shaders.rpf` now runs
the translator directly with the native host's `wave32_host` and
`zero_copy_memory` options. It reads containers and SGD5 records using the
existing scanner, deduplicates complete containers by BLAKE3, and prints
outcomes and totals by reason. It does not open Metal, validate DXIL, create
pipelines, execute title code, or populate the runtime cache. `--validate`,
`--pipelines`, and `--cache` still require the Windows path. Archive containers
carry metadata that runtime-inferred graphics containers do not, so archive
counts are not a measurement of the graphics refusals in a native run.

The wave64 lowering now follows the console control flow for eligible compute
groups of at most 64 threads on a 32-lane host. Both halves take the same
wave-wide branches; EXEC guards vector effects, while scalar lane reads and
writes still execute. This permits group-shared exchanges inside console
branches and loops and orders LDS accesses between the halves. Mask phis retain
their values even for lanes outside EXEC, and saveexec's SCC tests the new EXEC.
Named lane accesses outside recognized whole-wave sections select this path
before lowering; other unsupported mask/whole-wave patterns retry through it.
Recognized reductions retain their existing optimized path. This ports the
approach and conservative exclusions of Wine-route PR #439: it does not permit
divergent group barriers across several console waves, forward permutes, or
the excluded combinations of title-memory reads and LDS/whole-wave sections.
Those exclusions need further evidence before expansion. RDNA2 backward
permutes (`ds_bpermute_b32`) operate within each 32-lane half, without exchanges.
General vertex/pixel cross-lane operations remain limited by the host's
unproven lane correspondence beyond a pixel quad.

Descriptor tracking folds scalar integer construction when its operands are
proven constants and preserves loaded descriptors through exact bit identities
(`and -1`, `or 0`, `xor 0`). A sampler constructed entirely this way uses the
existing static-sampler path. A real edit to a loaded texture descriptor or a
sampler word dependent on a runtime value remains refused; substituting the
original host view or a fixed sampler would change its meaning.

`s_absdiff_i32` uses wrapping 32-bit subtraction followed by signed absolute
value, with SCC set for a nonzero result. `v_ldexp_f32` adjusts the float's
exponent using integer operations, avoiding an overflowing intermediate
`exp2`; it handles signed zeros, infinities, NaNs and extreme signed exponents.
Like the surrounding f32 lowering, it assumes input/output denormals flush to
zero. This is a mode assumption, not newly decoded title MODE state; other
denormal modes remain unmodeled. The instruction rules and 32-lane backward
permute scope follow the [AMD RDNA2 ISA](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture).
Hand-assembled shader tests exercise translation only, without a GPU.

Queue signals now always enter the existing held-action FIFO, even on an empty
queue, and stay there if backend submission fails. A failed submission cannot
discard the signal or allow later work on that queue to overtake it. The
scheduler regression uses a fake executor and verifies retry, producer/consumer
order and progress on independent queues. Fence diagnostics say "requested"
rather than "queued": their timer starts at the title request, which may still
be behind an unsatisfied CPU-side memory wait. This fixes a lost-signal error
path; it does not establish that this error path caused the observed crash.

## Lockstep: refused one-wave compute on a 32-lane host

The fast translation runs a program as one lane does (`structure`, decision 0003): a branch on EXEC is a branch on the lane's own bit. On a 32-lane host a console wave of 64 lanes is two host waves, and a cross-lane operation reaching across them (`lower/halves.rs`) needs both at a group barrier, which lanes that went separate ways never reach together; each such shape needed its own proof, and the rest were refused ("a cross-lane operation between host waves in divergent code", "LDS shared in a wave the host splits, in divergent code" and others).

In compute, `ds_bpermute_b32` reads within each 32-lane half. Address bits 6 through 2 select the source after the instruction offset is added (RDNA2 ISA §10.4.4). An EXEC-disabled source supplies zero. A split wave needs no group-shared exchange or barrier for this instruction.

A wave64 compute program refused that way whose group is one console wave (64 threads or fewer) is translated again in lockstep (`emit/lockstep.rs`): every host thread follows the console wave's one program counter. Each `s_cbranch_execz`/`execnz`/`vccz`/`vccnz` becomes `s_cmp_{eq,lg}_u64 mask, 0` and an SCC branch (`lockstep::branches`), and the structuriser (`structure::lockstep`) takes SCC of a mask operation as a test of the whole mask. A mask read as a number is the console's ballot (`wide_ballot`), the same in every thread, and so is every lane-to-scalar value: `v_readlane_b32` (`wide_read_lane`), and `v_readfirstlane_b32`, which in lockstep reads the lowest lane of the wide EXEC (`lockstep_first_lane`), not each host wave's own first lane. Every branch is then uniform across the group, every thread reaches every block and barrier the same number of times (loops too), and the exchanges are allowed everywhere. EXEC is only a predicate: what reaching a block no longer proves stays each vector instruction's guard (a register write keeps its old value where EXEC is off; a store is skipped). LDS takes a group barrier before and after each write (`lockstep::lds_barriers`), outside its guard: the other half's next read sees the write, and no half overwrites what the other has yet to read. Whole-wave code runs literally, not through the section simulation (`wave.rs`): every thread is there, DPP, `v_permlane16`/`x16` and `ds_swizzle` stay within the host's 32 lanes, and `v_readlane_b32` crosses the halves through the exchange. A program is refused by lockstep (its message is then the refusal) when a branch it cannot make uniform remains ("a branch not uniform across a console wave run in lockstep"). Groups of several console waves run this way only in the paired form, with `BAREMETAL_PAIRED_WAVES=1` (below). Before lowering, a static check (`lockstep::split_branch`) follows what each branch's SCC is made from: scalar inputs, lane masks (their number is the ballot), `v_readlane_b32` of a uniform lane, `v_readfirstlane_b32` and scalar work on those are the same in every thread; a VGPR input, a waterfall loop's first-lane read (each lane keeps its own descriptor dword) or any other scalar a vector instruction writes is not, and a branch on one is refused ("a branch in lockstep on a waterfall loop's first-lane read, each lane's own", "... on a scalar a vector instruction writes per lane", "... on a vector input") rather than left to hang at a barrier. Lockstep reuses the fast path's resource tracking: its program has the same values and sites, and a waterfall loop is proved on the program's own `s_cbranch_execnz`, which lockstep rewrites. None of the dumps measured below trips the check.

Lockstep fallback tests (`baremetal-gpu`, Metal): `split_wave_tests::a_lane_read_behind_an_exec_branch_runs_in_lockstep`, `a_first_lane_read_in_lockstep_is_the_console_waves_first_lane`, `a_per_lane_loop_shares_lds_across_the_halves_in_lockstep`, `a_whole_wave_prefix_sum_behind_an_exec_branch_runs_in_lockstep`, `whole_wave_code_that_is_no_reduction_runs_literally_in_lockstep`; no GPU: `gfx_refusal_tests::a_lane_read_behind_an_exec_branch_translates_in_lockstep`, `lockstep::tests::a_branch_on_a_waterfall_read_would_split_the_halves_and_is_refused`.

Measured offline (27 November) on the 1,765 compute containers the HDR and prologue runs dumped as refused (Series S, `wave32_host` and `zero_copy_memory` as the game translates): main translates 189 of them today; with lockstep 285 (96 more, all wave64 groups of 64 threads or fewer; none of the 189 changes, since lockstep runs only after a refusal). Of the 96, 35 were refused for a cross-lane operation or LDS after the split, 34 for lane-mask joins "on the host's lanes" or "at a join of several edges" (every join is uniform in lockstep) and 27 for whole-wave code the section simulation did not follow (run literally in lockstep). What lockstep still refuses in that class (188): lane masks as data it cannot express, "a lane-mask join of an untracked mask: a value the translation could not make" (53) and "a lane mask holding lanes elsewhere read as data: a scalar operation not modelled" (51), both from masks still being per-lane booleans in the structuriser; then "a hardware SGPR input" (15), others under 8 each. Not run this way: 74 refused programs whose group is several console waves (64 not for a descriptor), and 93 wave32 programs (one host wave each, no split; their refusals are lane-mask joins and descriptors; run in lockstep since #57, below).

### Lockstep for 32-lane programs (#57)

A wave32 compute program the fast path refuses is retried in lockstep too, in a group of any size. A 32-lane console wave is one host wave, so its ballots and lane reads are the host's own wave operations: no exchange, no barrier of lockstep's making, and each wave of a group follows its own program counter as on the console. Branches on a mask compare its one dword (`s_cmp_{eq,lg}_u32`, `lockstep::branches`), and `lockstep_first_lane` reads one dword of EXEC. In a group of several waves a title `s_barrier` is taken only where every thread reaches it once (`once_blocks`), as in the paired form, or where every live wave reaches it alike (`group_blocks`, "Barriers behind branches the whole group takes alike" below); anywhere else the refusal is "an s_barrier the console waves of a lockstep group may reach unevenly".

The class this opens is "a lane mask holding lanes elsewhere read as data: a program input": spill-heavy programs where the mask read as data is a join of masks (a phi, so no defining instruction) and its reader a spill to a VGPR lane. A per-lane reading of such a spill is not the console's: the wave runs every block some lane runs, so a mask spilled in an if's body is what the lanes that skipped the body read back too (`gfx_refusal_tests::SPILLED_JOIN_32`: the console stores 3 in lanes 2 to 31, where a lane on its own would drop lanes 2 to 4). In lockstep:

* a join of masks read as a number (or of a mask and data, or of EXEC no mask tracks) is a phi of the numbers its edges bring (`Lower::mask_join_number`, `exec_join_dword`): every thread enters along the wave's edge;
* a lane mask spilled to a VGPR lane is its number, read back without making the VGPR's other lanes (`Lower::spill_slot`); a way that never wrote the lane brings 0, where the console's lane is undefined;
* in a 32-lane program a bitwise `_b64` operation on two mask registers is that operation on each dword.

Tests: `gfx_refusal_tests::a_32_lane_wave_translates_in_lockstep_where_the_fast_path_refuses`, `a_32_lane_program_runs_in_lockstep_with_a_barrier_every_wave_reaches_once`, `a_join_of_copies_of_two_values_is_refused_on_the_fast_path_and_runs_in_lockstep`; Metal (`split_wave_tests`): `a_joined_mask_spilled_to_a_lane_is_the_waves_number_in_a_32_lane_lockstep`, `each_32_lane_wave_of_a_group_follows_its_own_way_in_lockstep`, `a_register_two_ways_leave_differently_holds_what_the_wave_ran_last_in_a_32_lane_lockstep`.


A scalar written on one arm of a lane-divergent branch is the wave's, not only the lanes' that took the arm: the console runs the arm when any lane is on, so the lanes that skipped it read the arm's value after the join. The fast path is per lane, so those lanes kept the value of the edge they took. The irradiance cache's counter add (`3a3c2b3f2364d207`, #54) shows it: the one lane the program elects (`s_ff1` of EXEC, `v_cmpx`) turns every lane on, sums the lane count over the wave and reads it with `v_readlane_b32 s7`; every lane then stores s7, but on the fast path only the elected lane had 27 and the others 0. So in a wave32 compute program (`lockstep::fits`) the fast path now refuses an SGPR phi at a join that is not uniform (`Lower::uniform_join`) whose edges bring different values ("a scalar register joined where lanes part"), and lockstep, exact for wave32, translates it. Where lockstep refuses such a program, `emit_kept` translates it on the fast path again with the old per-lane reading (`lower::PER_LANE_SCALAR_JOINS`), so nothing translated before is refused now; those programs keep the per-lane reading until lockstep takes them. Wave64 and graphics programs are unchanged. Test (Metal): `split_wave_tests::a_wave32_sum_of_one_lanes_count_over_the_whole_wave_reads_it_at_lane_0` (lane 5 had 27 and lanes 6 to 31 had 0 before).
Corpus counts (dev against #61 on the three corpora): pending the fast sweep tool (#62).

### Lockstep's paired form for groups of several console waves (#376; on by default since #2, `BAREMETAL_PAIRED_WAVES=0` turns it off)

On by default since 29 November (`Options::paired_waves`, set by the native host unless `BAREMETAL_PAIRED_WAVES=0`, `native::shaders::paired_waves`; part of the options, so of the shader cache key; it was opt-in with `=1` before, see "The paired form as the default retry" below). With it, a wave64 compute program the fast path refuses, whose group is several console waves and a multiple of 64 threads, is retried in lockstep in the paired form (`emit/lower/paired.rs`; the design is TaynanGT/Vice-Tay 5e588e8's "paired lanes", after ByFxbian's work on fxceless/baremetal-fork, lowered our own way).

* **One host wave per console wave.** Each host thread holds two console lanes: `n`, the lower, and `n + 32`, the upper, of host lane `n`. The host group is half the console's (`Shader::host_threads`, the `[numthreads]` the host dispatches by); a host wave's first flat id, rounded down to 32, is its console wave's, so the lower lane is `64 w + n` and the upper `64 w + n + 32` (`paired_console_flat`), and thread ids, lane indices and `v_mbcnt` follow from them.
* **Nothing crosses host waves.** Lockstep's reading keeps every branch uniform over a console wave, which is now one host wave. A lane mask's number is the host ballot of the lower lanes' bits (0-31) and of the upper lanes' (32-63) (`paired_ballot`); `v_readlane_b32` and lockstep's `v_readfirstlane_b32` read host lane `k & 31`'s lower or upper value (`paired_cross`). DPP rows, `v_permlane16`/`x16` and `ds_bpermute_b32` stay within 32 console lanes, so each lane's own lowering of them is the console's. No exchange through `xchg`, no group barrier of lockstep's own: the title's `s_barrier` is the group barrier, which every console wave reaches as on the console (only where every thread arrives once, as `once_blocks` finds, or every live wave alike, as `group_blocks` does; anywhere else lockstep refuses: "an s_barrier the console waves of a lockstep group may reach unevenly").
* **Two lanes, one lowering.** The lowering keeps a second copy of its per-lane state (`Twin`: values, guards, lane bits, phis, handles, the console lane id), exchanged by `swap_lanes`. A vector instruction is lowered once for each lane, the lower first, which keeps the wave's order of instructions; a scalar one once, its results copied to the other lane (`mirror`); block phis, inputs and the phis' filling run for each lane (`each_lane`). LDS: all of a console wave's lanes are one host wave, which runs them in order, so an access after a write gets a group-shared fence (no barrier) instead of lockstep's group barriers around writes.
* **Cost.** Each thread does both lanes' vector work; there is half the threads. Measured on an M1 Pro (`split_wave_tests::paired_lanes_at_the_scale_of_a_world_dispatch`, a loop of lane reads): 4,096 groups of four console waves in 5.5 ms against 5.1 ms for the same threads in one-wave groups; `paired_lanes_by_group_count` (ignored, a measurement) is right at every count from 1 to 1,024 groups.
* **Not taken:** groups that are not a multiple of 64 threads (a console wave would be half a host wave), and the shapes lockstep refuses anyway.

This replaces the barrier of two host waves waited for by spinning that #438 tried: right in small tests, it hung the GPU once more groups than run at once were dispatched (128 groups of four waves on an M1 Pro) and timed out in a game run. Tests (`baremetal-gpu`, Metal, `split_wave_tests`): lane reads in groups of two and four console waves with a different EXEC in each, a per-wave loop sharing LDS with different trip counts, whole-wave prefix sums behind a branch each wave takes differently and behind a branch on a mask ANDed with EXEC (the shape of `eee76bf6`, #258), the refusal of a title barrier in such a loop, the two whole-wave votes used as branches that #527 found in the screen-lighting computes, each under an EXEC skip (`s_bcnt1_i32_b64 s6, vcc` then `s_cbranch_scc0`; `s_and_b64 vcc, exec, s[4:5]` then `s_cbranch_vccz`; both refused on the fast path with "a cross-lane operation between host waves in divergent code"), and the world-scale run above; `several_waves_branching_differently_are_refused_today` (the switch off) and a ballot shape the fast path takes, unchanged. Measured (28 November, by alexballvideos-netizen on #541, an M3 Max, Series X): over a corpus of 21,579 shaders, the switch off changes nothing against `main`; on, it gains 10 compute programs (`eee76bf6` among them), loses none and changes no other output, and no shader is still refused for "a cross-lane operation between host waves in divergent code". In game (two headless 330 s runs), that refusal went from 12 to 0, `eee76bf6`, `08b62ac5` and `ab95b63f` ran, and neither run had a GPU time-out or page fault. Not yet established: whether the four ray-traced passes then dispatch real work, and the picture. `--example sweep` reads `BAREMETAL_PAIRED_WAVES` as the native host does.

#### The paired form as the default retry (#2, #5, 29 November)

The paired form was opt-in until 29 November. It is now the native host's retry for a wave64
compute program in a group of several console waves that the fast path and the other forms
refuse (`native::shaders::options`, `paired_waves`); `BAREMETAL_PAIRED_WAVES=0` turns it off. Only
`lockstep::fits` reads the option, so a program that translates today is translated the same way.
What changes is which programs translate, and the reason given for those that still don't: when
the retry is refused too, the refusal is the retry's, as for one-wave lockstep.

Measured on a 40,617-container world corpus (`dev` f6d9cf21, the same tree with and without the
retry):
- 1 in 40 of every container (1,037): 0 changed outputs, 0 regressions.
- The 1,004 containers `dev` refuses:
  - 16 translate. 9 were "a register joining a lane mask and data, read as data", 4 "a title
    barrier not proved exactly once on every group path" (the tiled lighting's `898d9c1a`,
    `7675b795`, and #52's `4e2edbd6`, `f44473eb`), 2 "a cross-lane operation between host waves
    in divergent code" (`60d3de29`, the tiled lighting's `6b9a7a8c`) and 1 "an opaque lane mask".
  - 17 now give the retry's reason, "an s_barrier the console waves of a lockstep group may reach
    unevenly": 14 of the title-barrier refusals (`607fa9c7` and `95d5d072` among them, a barrier in
    a loop whose trip count the program reads from memory) and 3 of the cross-lane ones.
  - 0 regressions, no timeouts.
- The extra attempt: 0.2 s in all over the 33 programs whose result changed, at most 0.1 s for
  one (translated one at a time, no cache, both ways).
- All 16 newly translated programs convert and make their compute pipeline on Metal
  (`baremetal-metal`, native arm64).

Test on Metal: `split_wave_tests::waves_that_end_before_a_barrier_leave_the_others_at_it_in_the_paired_form_at_world_scale`.
In groups of four console waves, two end before a title barrier, and the threads of the other two
meet there, read each other's LDS and a lane of their own. It runs at 1 and 4,096 groups.
`group_blocks`' guess, that Metal's group barrier does not wait for a simdgroup that ended, is
tested here at the scale of a world dispatch; the earlier test of it (`a_32_lane_wave_that_ends_early_leaves_the_others_at_their_barrier_in_lockstep`)
ran one group. The `split_wave_tests` that check a refusal of the paths before the retry now
ask without it (`fast_path`).

#### The unpaired fallback for a barrier a wave64 group reaches unevenly (#12, #308)

The paired form is one host program counter for the group's console waves, so a title `s_barrier`
only some waves reach refuses ("an s_barrier the console waves of a lockstep group may reach
unevenly"). Refused there after every proof (each thread once, each live wave alike in a group
loop, the unroller), a wave64 group now falls back to the unpaired form: each console wave on host
waves of its own, as a wave32 group runs (above), where every wave arrives at the barrier as on
the console, which each wave follows its own program counter to; nothing shares a program counter
across console waves, so a wave that takes another way around the barrier runs apart from the
others, as on the console. A wave32 group is that form already and still refuses. #254's LDS
write-after-write and write-after-read barriers put 16 world-corpus programs in this shape (the
barrier under a guard one wave's lanes pass and the other's do not, LDS under another the barrier
does not cover, in a loop whose trip count is not constants); the fallback translates all 16 and
no other output changes. Test:
`gfx_refusal_tests::a_wave64_group_reaching_a_barrier_unevenly_runs_unpaired_instead`.

### If-conversion for groups of several console waves (#376)

`emit/lower/predicate.rs` implements the acyclic part of this design for wave64 compute
on a 32-lane host: 65–256 threads, no LDS communication or atomics,
waterfalls, indirect branches, conditional execution-mode changes or loops. It is tried
only after the fast path reports a divergent cross-half exchange. The existing
`keep_lanes_to_end` retry has priority; programs it already handles keep their output.
A failed proof preserves the original refusal. `BAREMETAL_NO_CONSOLE_FLOW=1` disables this
fallback too; the existing, off-by-default `BAREMETAL_TRACE_CONSOLE_FLOW` diagnostic reports
`console if-conversion: translated` or the candidate's refusal.

All threads visit the original blocks in topological order. Each original edge carries
a console-wave predicate, computed with `console_branch` and full 64-bit ballots. A block's
predicate is the OR of its incoming edges. Data, SCC, mask, descriptor and spill joins select
on those edges instead of using CFG phis for the removed branches. Vector writes retain
EXEC as well as the wave predicate; instructions that ignore EXEC still do so. Resource
accesses stay inside the wave predicate, including scalar loads, so an untaken arm does not
speculatively access a descriptor or address. Guarded results join before later uses.
Whole-wave code runs literally, and first-lane reads use the full EXEC through the existing
console-flow helpers.

Exchanges stay outside resource and EXEC guards. Each console wave uses its own pair of
slots in the existing `xchg` array; different console waves do **not** exchange their values.
A cross-half exchange still takes two group barriers, independent of the number of console
waves. The final emitted CFG is checked to be acyclic, with every exchange barrier on every
entry-to-return path and every value dominating its uses (including values produced by
instruction-level guards). A candidate that fails either check stays refused.

The cyclic extension below uses a group-wide active condition: a console-uniform loop
condition is not necessarily group-uniform. LDS also requires the phase/order proof
described below. Neither a half-local first-lane approximation nor a barrier under a
divergent condition is allowed.
The 256-thread limit is a conservative cost bound, not a measured hardware limit: all waves
execute both arms' arithmetic. Measure execution cost before raising it.

The 27 November 19,104-container audit has 54 total refusals, 38 for divergent cross-half
exchange; this bounded path translates seven shadow variants, leaving 47 total refusals and
31 in that class. GPU execution and shadow rendering are pending coordinator validation.
See [the site inventory, exact changed filenames, tests and reproduction commands](shadow-if-conversion.md).

### Synchronized multi-wave loops

`emit/lower/synchronized.rs` extends that fallback for cyclic programs and for
acyclic LDS/atomic programs, with 65–1024 threads. Pure acyclic if-conversion
retains its 256-thread bound. It uses the existing full-console scalar/EXEC lowering and
resource predicates. `emit/bitcode/synchronized.rs` carries a console PC, previous
block and numeric SSA state per wave. All threads repeatedly visit every console
block and its instruction guards in a fixed order. A matching PC commits the
original block's values and edge; inactive waves retain state and skip resource
effects while still participating in every exchange. Phis select their original
predecessor's saved values before any updates, including nested-loop backedges.

Every instruction guard must reconverge before wave operations/barriers and the
region tail. The final emitted CFG must have no cycle except the generated group
back edge, all barriers must be mandatory on that traversal, and SSA dominance
is checked to a fixed point. Nonuniform branch sources keep their exact lockstep
refusal. The PC/SSA rewrite is bounded to 65,536 added instructions and 16,384
numeric carried values, plus the group votes and LDS fences described below;
there are no per-iteration body copies.
The original per-console-loop limit counters remain in place.

At the traversal's end all launched threads publish their active flags in disjoint
existing exchange slots, take a TGSM group barrier, read/OR the same host-wave
representatives and take a second barrier before slot reuse. Only this group-wide
OR chooses the back edge. Finished waves therefore remain at all exchanges while
another wave continues. This avoids relying on an unvalidated per-pair atomic
counter/poll barrier and its visibility, reuse and residency/progress assumptions.

Round 3 adds mandatory title phases and guarded LDS accesses. Before scheduling,
every title barrier must be outside cycles and on every original exit path
(`once_blocks`); the existing empty-EXEC exit retry retains priority. Each title
barrier splits its console block into regions. All waves park at that barrier PC
until a group vote proves every wave has arrived, then cross the phase together.
Repeated polling fences do not replay source effects. LDS accesses have collective
fences before/after, with loads, stores and atomics under wave reach plus EXEC.
Inactive lanes preserve old results and never dereference their LDS addresses.
The phase fences include UAV memory for scheduled buffer/image/global effects.

D's four 1024-thread classify helpers pass after the existing empty-wave retry;
E and F pass the static phase proof directly. Two G worklist programs pass;
six G programs and I retain exclusions for waterfalls or cyclic title barriers.
J's acyclic 1024-thread buffer atomics also translate. Source elections use full
64-bit EXEC, so elected LDS atomics execute once per console wave, and first-lane
returns reach both halves even when one half has no active EXEC lanes. Per-lane
buffer/global add, unsigned-min and compare-exchange use the existing thread
atomics. Unlisted atomics/DS operations, GDS, waterfalls, unresolved indirect
control, scalar memory effects and conditional mode changes stay excluded.

A safety-limit escape in a schedule with title barriers cancels the whole group
at the latch; conditional loops cannot use their ordinary exit to release an
incomplete phase. Earlier schedules without title barriers retain their limit
behavior. The full-console exchanges, LDS fences and title polling all execute on
every traversal. F has 67 exchanges, 38 LDS sites and five title barriers: **229
group barriers per traversal**, including continuation/cancellation. At 1024
threads a group vote reads 32 representatives per thread (32,768 loads), and
exchange scratch uses 4096 bytes in addition to title LDS. Hardware cost remains
unmeasured; this implementation favors a checked ordering over dispatch speed.

**Group-shared memory over Metal's 32 KiB (#183).** Metal takes at most 32 KiB of
thread-group memory for a compute pipeline. Its converter counts the title's LDS (`lds`)
and the exchange slots (`xchg`) together. The communicating schedule keeps 8 slots for each
host wave: 1 KiB for a group of 1024 lanes. World compute `aa1673493f23f77b` (1024 lanes,
wave64) asks for exactly 32 KiB of LDS, so it came to 33,792 bytes and the converter refused
the pipeline. The title uses all of its LDS: an interval bound of the program's 112 LDS
accesses ends at exactly 32,768 bytes for 11 of them. Fewer slots do not fit either, because
any scratch on top of 32 KiB is too much. So a compute lowering whose `lds` and `xchg`
together are over 32 KiB is now refused ("group-shared memory over Metal's 32 KiB"), and a
sweep counts it, where before the converter refused it later. Since #336 the paired form
(`BAREMETAL_PAIRED_WAVES`, on by default), which runs a console wave as one host wave and
needs no slots, takes both programs of the Series X corpus with this shape,
`aa1673493f23f77b` and `a4a518b99084f20b`, before the schedule (a sweep of the 21,579
containers against `dev` 457fcdce changes no line). With
`BAREMETAL_PAIRED_WAVES=0` they reach the schedule and are refused, and their dispatches are
dropped. #346 tracks a fix for such programs: put the slots in the title's top LDS words,
saved and restored around each exchange. Tests:
`communicating_tests::title_lds_and_exchange_slots_together_fit_metals_32_kib` (31 KiB of
LDS lowers; 31.5 and 32 KiB are refused) and, on Metal,
`communicating_multi_wave::title_lds_and_exchange_slots_fill_metals_32_kib` (with 31 KiB of
LDS and 1 KiB of slots the converter takes exactly 32 KiB; with 32 KiB of LDS the paired
form runs; the values are right in both; with the paired form off, the translation refuses
32 KiB of LDS).

`BAREMETAL_NO_CONSOLE_FLOW=1` disables this extension too. The existing off-by-default
`BAREMETAL_TRACE_CONSOLE_FLOW` reports region/live-instruction counts, title-barrier
and prologue/scheduled LDS-site counts, prologue/per-traversal barrier counts, and
`console schedule: translated` or the precise failed proof. The round 3 sweep of
19,104 containers has **19,081 translated, 23 refused**: twelve new successes,
zero changed fingerprints among the prior 19,069 successes. Seven of the old
divergent-exchange set remain: two retain that literal message, five now report
`a title barrier not proved exactly once on every group path`.

**A barrier in a loop of a constant trip count (`emit/unroll.rs`).** A compute program refused with that reason (or lockstep's "an s_barrier the console waves of a lockstep group may reach unevenly") is translated once more with such loops unrolled in the console code. The loop must end in a back `s_cbranch_scc0`/`scc1` whose fall-through is the only way out, hold an `s_barrier`, branch only forward inside itself, and exit on a compare of scalars made from constants alone (32-bit moves, adds, subtracts, multiplies and logical and arithmetic shifts of the loop's counters), worked out trip by trip, at most 16 trips. Then every console wave of the group makes the same trips and reaches the barrier on each, as on the console; the copies, one a trip with each back branch an `s_nop`, put each trip's barrier outside any cycle, where the scheduled form takes it. Programs with `s_getpc_b64`, `s_setpc_b64`, `s_swappc_b64` or `s_call_b64` are left alone (their addresses would move). A refusal of the unrolled program reports the original refusal; nothing that translated before is unrolled. The world-bound case is `b0d5ffa0801b7450` (16x16, four console waves, a counter from 0 to 2 around an elected LDS add and a barrier; writes a 256x256 target and a 1x1 count), dispatched and dropped in the first interior room before. Tests: `unroll_tests` (the copies word for word; a counter from a user SGPR or with 64 trips is kept; the program refused without unrolling), and on Metal `split_wave_tests::a_barrier_loop_of_two_trips_unrolled_sums_its_vote_twice_on_the_gpu` (two console waves, a vote in divergent code summed in LDS over two trips: 2,720 in every lane).

**Loops that halve their counter (#288).** Group reductions halve a stride each trip. The unroller
missed three of their forms, and now takes them:
- `s_ashr_i32` (a counter from 192 while not below 6: 6 trips): `eval` didn't know the arithmetic
  shift.
- More than 8 trips (from 512 by `s_lshr_b32` until 0: 10). The limit is now 16; the 16K-word cap
  on unrolled code still bounds the result.
- A program with an IR block copy anywhere (the IR gives a multi-entry loop one entry, and the
  copies share an offset) had none of its loops unrolled. Now only a loop that holds such a copy
  is skipped; the copies are made of the code words, not the IR.

On a 40,617-container world corpus (`dev` bac8f6d9), this took the four programs that translated
before #52 and stayed refused after #215: `67e181d3a101bd72`, `fb9c7f430da14c4c`,
`b33d65393cc79e79`, `eeed82b877b44b5f`. Nothing else changed: 0 regressions on `dev`'s 1,004
refused containers, 0 changed outputs on a 1-in-40 sample. Metal makes the pipelines of the first
two. The other two ask for 33,792 bytes of threadgroup memory, over Metal's 32 KiB, as #183's
program does. Tests: `unroll_tests::a_loop_halving_its_counter_is_copied_once_a_trip` (10 trips by
`s_lshr`, 4 by `s_ashr`, a negative counter keeping its sign), and on Metal
`split_wave_tests::barrier_loops_that_halve_their_counter_are_unrolled_and_sum_their_vote_each_trip_on_the_gpu`.

The [round 2 report](shadow-synchronized-loops.md) records the earlier loop proof.
The [round 3 report](shadow-lds-atomics.md) gives the phase/atomic proof, per-class
ordering findings, precise remaining refusals, cost accounting, synthetic value
tests and exact coordinator GPU commands. GPU values, pipeline acceptance,
resource limits, dispatch cost and rendered shadows remain unverified.

Each of the three fallbacks has its own switch, read by the native host (`native::shaders::options`, part of the options and so of the shader cache key): `BAREMETAL_NO_IF_CONVERT=1` (acyclic if-conversion), `BAREMETAL_NO_SYNC_LOOPS=1` (synchronized loops) and `BAREMETAL_NO_COMM_WAVES=1` (the communicating schedule, round 3). The `sweep` example takes `--no-if-convert`, `--no-sync-loops` and `--no-comm-waves`.

**Checked on the GPU and in game (28 November, M5 Pro 48 GB, `dev` d6584fa1, #1).** The 21 Metal value tests of these paths pass on the device, none skipped (`split_wave_tests::communicating_multi_wave` 9, `synchronized_multi_wave` 8, `predicated_multi_wave` 4). The light-list programs of the prologue's first shot translate through them: `0c028454b58543f0` (16x16, four console waves), `eae3498e6553afa8` and `b8f3f7979d6bbc50` (1024 threads, sixteen waves) through the communicating schedule (refused at 0x6e8, 0xf8c and 0xf9c with `--no-comm-waves`), and `191ecaed66eea3b1` (16x16) through if-conversion (refused at 0x3f8c with `--no-if-convert`); `BAREMETAL_PAIRED_WAVES=1` gives the same outputs. In a windowed 300 s run with the README's lit-world switches and `BAREMETAL_TRACE_PASSES` over two world frames of that shot, Metal accepted their pipelines and all four ran (no pass dropped in the window: 18,082 ran). `0c028454b58543f0`'s two targets hold data: the R32F 853x480 target is 91.9 % non-zero and the R16U 426x240 one 94.0 % (both 0 % on `lit-world/base-3`, where the four were refused). The light-list buffer's five writers ran and its 29 readers a frame too (18 of them were refused there). The tile masks at 27x15, 54x30 and 7x4 are non-zero, apart from three textures whose writers ran (not followed). The deferred light target (R16G16B16A16F 853x480, written by the draws that read the light lists) lights the room: outside the window its mean (as dumped) is 23.3 with 0.1 % black texels, against 10.9 and 24.8 % on `lit-world/base-3`, and the character is lit by the window instead of black (99.2 % black there). That comparison is between two branches, not these programs alone. With `BAREMETAL_NO_COMM_WAVES=1` on `dev` (two runs) the presented frame at 285 s of the same shot loses the window's light on the character's hair and shoulders; the brightness of the rest of the room varies between runs of the same switches as much as between the switches (interior mean 20.7 with the schedule, 22.3 and 22.4 without), so no difference there is claimed. Dispatch cost was not measured.

## Shared loop bounds in lockstep compute (#288)

The last lockstep retry can prove that every wave reads the same loop bound from group-shared
memory (LDS) even when the loop overwrites that word on a later trip. For a read in barrier
phase N, each block has a minimum number of barriers from entry. A store beyond N cannot race
the read. At a scalar join, only incoming edges reachable by N contribute to the address range.
This distinction matters on the first trip, where the induction variable still has its initial value.

A guarded vector address is usable only for lanes that executed its definition on the same visit.
The proof checks both offsets of a strided two-word store and gives up if a byte address could
wrap. A synthetic two-wave group reads its bound, changes the store address after a barrier,
and reports the final value and trip count. A first-trip store that overlaps the bound is refused.

The loop barriers in `0f6e2b2e2dd4b4f8` and `15a505084f355e59` pass this check. Both programs
then reach the separate refusal “a descriptor outside the heaps”. The four locally checked
programs whose loop bound comes from a buffer still fail the barrier check.

## Lane masks joined with data

A lane mask joined at a block entry with a register that holds data on one edge (the BVH walks
pop masks from memory) is, in a lane, that lane's bit of the number the edge brings: bit `i` of a
mask is lane `i` (RDNA2 ISA, EXEC and VCC). It is taken only where the wave takes one edge (a
uniform join) and with the console's lanes. Wave64 programs now take it too, the low dword for
lanes below 32 and the high dword above, from the high register's join on the same edge; they
were refused as "a lane-mask join of an untracked mask". What stays refused says why, after that
text and a colon: "data, on the host's lanes", "data, at a join of several edges", "data whose
high dword is not known", "a value the translation could not make", "an SCC or lane bit" or "no
value on that edge". `addr_tests::a_wave64_mask_joined_with_data_takes_each_lanes_bit_on_the_gpu`
(`baremetal-gpu`) runs such a loop on Metal with the host's options (a console wave as two host
waves): lanes 32 to 35 take their bit from the high dword. The story-load log of issue #110
(Series S) has three compute programs refused with the old message; whether they are this wave64
form is not known.
One kind of data is a lane bit on the host's lanes too: a constant of every lane or none
(`s_mov_b64 s, -1` or `0`, both dwords in wave64), whose bit is the same in every lane
(`Lower::all_or_none`). The G-buffer's pixel programs carry such a mask round a loop. It is
SCC's all-or-nothing (`s_cselect_b64 s, -1, 0`) on entry and -1 on the way round, which the
structure cannot join because it is no function of fixed lane bits. Of the 9,995 dumped pixel
programs, 338 more translate (7,172 to 7,510), and none regress. Test:
`emit::gfx_refusal_tests::a_pixel_program_joins_a_loop_mask_of_all_lanes_or_none_on_the_hosts_lanes`.
Data an edge brings is not needed at all where no lane of that edge reads its bit
(`Lower::unneeded_edges`). That now covers the else part of an if that reuses a data register as
a mask: the then part writes the mask, the lanes that skipped it bring the data to the join, and
the else part, a block further down, first clears its own lanes' bits (`s_andn2` by EXEC, where
every lane of the edge is in EXEC). A read in another block counts only where neither block is on
a cycle. Of the 9,995 dumped pixel programs, 273 more translate (7,606 to 7,879), none regress and
24 lane-mask joins stay refused (285 before); the vertex corpus is unchanged. Test:
`emit::gfx_refusal_tests::a_pixel_program_joins_data_an_else_part_clears_with_its_exec`.

**An EXEC skip through an else part (#11, 30 November).** The edge an `s_cbranch_execz` takes
brings an empty EXEC, so a joined mask read only ANDed with that EXEC needs nothing from it
(`execz_empties` in `Lower::unneeded_edges`). That held only when the skip jumped straight to the
join. When the if has an else part, the skip lands on the else block, which (with no EXEC write of
its own) falls into the join, and the edge into the join comes from that block. Now the check
walks back through such relay blocks: each has the one way in, jumps to the next, and the EXEC the
reader sees is the same SSA value the skip tested, so it is still empty. No relay block may write
either half of EXEC: the readers' EXEC is the low dword's value, and in a wave64 program a block
that sets only `exec_hi` would leave it the same while giving the upper lanes back. This is not a guess: an
AND with an empty EXEC is 0 whatever the other operand holds. A block that writes EXEC makes it
another value, and the edge stays needed. It is the shape of most of the world compute programs
refused as "a descriptor read only as data": a sampler loaded from the sampler heap in one if
leaves its dwords in a register a later if uses as a mask, and the skips of the later ifs bring
those dwords to the joins (`BAREMETAL_STALE_JOINS` guessed 0 there). Sweep of the 40,644-container
corpus against `dev` a84366f5: 115 more compute programs translate (506 to 391 refused), 34 of them refused in recent world runs, 0 regressions. 361 outputs change: lane-mask joins whose skip edge got a number's lane bit or a restored spill now get 0 there, which the AND with the empty EXEC hides. Tests:
`gfx_refusal_tests::a_join_read_only_with_exec_needs_nothing_from_an_exec_skip_through_an_else_part`,
`an_else_part_that_rewrites_exec_still_needs_the_data`,
`an_else_part_that_rewrites_only_exec_hi_still_needs_the_data`.

A join of SGPR data whose every edge brings copies of one value is that value, whatever edges
the lanes took (`Lower::copy_leaf`, `copied_number`): the copies followed are `s_mov`, a swap's
last XOR (`structure::xored_back`) and a spill read back that the structure proved is the same
value on every path (`restored`). This follows from the instructions alone: a copy keeps every
bit, so the register holds the one number on each path. With console lanes (compute) a lane mask
leaf gives its ballot. The 32-lane programs that rotate a value through a mask's register by two
XOR swaps hit it: the second swap's last XOR gives back the first one's, which the structure
counts as a mask (it XORed the mask's register), so the copy had no number and the join was
refused as "a lane mask read as data". Joins of two different values stay refused. On the
tmi-agent corpus (21,600, `local/pr-stack` 4cd9e726 with the tile-class commits): 9 more
translate (compute `28a2afab9c479d55`, `825365a94651e7ea`, `9171e6576a99ef14`,
`b797dd042ea5b43c`, three pixel and two vertex programs), none regress, 3 outputs change (joins
now numbers: copies of an EXEC mask in `0ef1184e45342d20`, of a constant-buffer dword in two
vertex programs), and 137 compute programs move on to "a descriptor read only as data". Tests: `gfx_refusal_tests::a_join_of_swapped_copies_of_one_value_is_that_value`,
`a_join_of_copies_of_two_values_is_refused_on_the_fast_path_and_runs_in_lockstep` (two values stay refused where each lane takes its own edge; a 32-lane program now runs them in lockstep, below).

Three more forms of a per-lane join, ported from VIctory-macOS 6f8fe556 (the ray-traced shadow
traces' BVH walks, `CS_RTShadowTrace32*`):
- An edge that brings a join of masks (a loop's back edge carrying what an inner region left in
  the register: that region's compare for the lanes that ran it, the header's mask for the
  others), or a mask spilled to VGPR lanes and read back, is that join (`Lower::restored_mask`).
- An edge whose lanes are in none of the masks the other edges bring, those masks being joins of
  masks a region made, reads 0 (`no_mask_lane_through_joins`): `no_mask_lane_on_edge` through
  joins, with the same reasoning (the compiler merges no value for those lanes, so where the
  whole wave skips the region the data there is a reused register).
- In compute, wave32, data written along the edge only (a region the other lanes skip reused
  the register for a constant-buffer or descriptor-table dword) is no mask for that edge's lanes:
  with the console's lanes, the lane's bit of the number, as at a uniform join, else 0. Only data
  made from no mask counts (`made_without_masks`: loads, inputs, and scalar work on them); data
  from before the region (it dominates the join, `dominates_join`) stays refused, and so does a
  mask XORed with data (`split_wave_tests::a_mask_swapped_into_a_pair_by_64_bit_xors_in_a_32_lane_wave_is_that_mask_at_a_join`).
Guesses: in the second form, where the whole wave skips the region, the data the skipping lanes
bring is never read as a mask; in the third, the mask was dead where the compiler reused its
register, so what the other edges' lanes read from it (their mask here; on the console, where the
region's write is the whole wave's, the data's bits) changes no result. Neither was checked on the
GPU against the console.
On the r81 corpus (19,127 containers, Series S, the native host's options), 22 more compute
programs translate (19,011 to 19,033): 19 by the first form (`0a5ecfee6b79e13b`,
`17af15c4015cb4b6`, `a53a7977fe762268`, ...) and 3 of the 7 traces, which need all three
(`534b3645dd344ab2`, `d50c03da6d935d87`, `ffd9788ba9fec033`); none regress and no output
changes. Two other traces now stop at a later join. Tests (`emit::lower::tests`):
`a_loops_mask_its_back_edge_brings_as_a_join_of_masks_lowers`,
`a_join_of_masks_a_region_made_is_no_mask_for_the_lanes_that_skipped_it`,
`a_mask_register_reused_for_data_a_region_loads_is_no_mask_for_its_lanes` (each fails without its
arm), and `a_mask_joined_with_a_reused_registers_data_lowers` (data from before the region stays
refused).

The resource tracer follows a descriptor spilled to VGPR lanes the same way (`Tracer::restored`,
`spilled`). When the VGPR is a phi, its edges agree when the values they spilled have one origin
in the copy propagation, not only when they are one value. The title's compiler restores a
spilled descriptor inside a loop and spills it again, so the loop's edge spills the restored copy:
another value with the same dwords. Comparing values refused all of these as "a descriptor
neither loaded nor built" (#400): 309 shaders of a 21,556-shader corpus (305 compute, 4 vertex).
With origins, 8 vertex programs translate (4 of these and 4 that were "a descriptor outside the
heaps"), none regress and no output changes. The 305 compute programs move on to "a view address
field the table gives as 0: a buffer's stride or swizzle" (290), "a descriptor's address or
format read as data" (14) and "a register joining a lane mask and data, read as data" (1). Test:
`resource::tests::a_descriptor_spilled_again_in_a_loop_is_still_the_load`.

In a mesh shader, a uniform branch can skip a block that replaces a scalar mask with a
vector compare result. At the join each mesh thread uses its group index modulo the console
wave size to read its bit. Wave64 takes lanes 32–63 from the high dword on the same edge.
A branch or operand that depends on a first-lane read can differ between the host waves and
stays refused.

## Per-lane reads of the resource heap's own bytes

Some world compute programs size a heap-indexed buffer by reading its descriptor as memory: `v_lshlrev_b32 v, 5, index`, `v_add_nc_u32 v, s<heap>, v` with the address high 0, then `global_load_dword ..., off offset:8` (the record count, dword 2), masked and tested before a waterfall loop loads the same entry as a descriptor. Resource tracking gives the load the `ResourceHeap` parameter as its address, so lowering took it for a root view and refused it as "a root UAV or typed root view". Lowering now reads such a load from the view addresses (`t1`, 32 bytes a heap index, the heap's own layout, so the same byte offset) when its offset is proved to be whole descriptors (`Lower::low_zeros`: constant shifts, masks, products, sums) and it reads only dwords 0, 2 or 3, as a scalar load of fewer than eight dwords already does (`Lower::heap_words_held`). Dword 1 (a texture's width bits in the table, #407), dwords 4-7, other offsets and stores to the heap stay refused. The dwords are checked byte by byte modulo 2^32, as the address adds, so a read that crosses 2^32 (a negative instruction offset, `offset:-4` for dwords 7 and 0) is checked as well; a constant address before the heap is refused ("a per-lane read before the resource heap"). `low_zeros` only trusts a definition that writes every lane the load runs in (`Lower::lanes_of`, the structure's guards, or EXEC in the console-flow form): a shift under a narrower EXEC leaves the other lanes their old value, so a load after EXEC is restored is refused as not in whole descriptors. The same holds for the address registers themselves (`Lower::lanes_written`): the `v_add_nc_u32` adding the heap base, the `v_mov_b32` copies resource tracking follows (`Tracer::vorigin`, `Tracer::vadd`) down to the dynamic term, and the address high in the VGPR-pair form must each write every lane the load runs in, through VALU source operands and phi arguments, 8 definitions deep. Otherwise the lanes a narrower EXEC skipped keep an older address that the traced offset does not give, and the load is refused ("an address written in fewer lanes than the load"). A `global_load_dword*` at an offset that is not a multiple of 4 (`offset:10`) is refused as well: the view addresses' `rawBufferLoad` reads 4-byte-aligned dwords, so it would read the dword at 8. Byte and short loads already pick their bytes out of the aligned dword. Swept with `BAREMETAL_PAIRED_WAVES=1 BAREMETAL_STALE_JOINS=1`, it translates 4 of a 333-program corpus of world compute programs and 2 of the refused world programs (2bffc47bf9036ce6, 121f3539604bca56), every one refused this way before, with no regression and no other output changed. On `dev` at `f6d9cf21` with the two review fixes (`BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`), the same 4 lighting programs translate (147 to 151 of 333: `121f3539604bca56`, `2bffc47bf9036ce6`, `4af599f17ac7104a`, `654b8fae9cc91a9f`) and 2 of the 55 refused-world programs (23 to 25), with no regression and no output changed. In each, the shift, the base addition and the address high sit under the load's own EXEC. Tests: `gfx_refusal_tests::a_per_lane_read_of_the_resource_heaps_bytes_takes_the_view_addresses` (an address register, a copy of it or its high half written under a narrower EXEC, and `offset:10`).

## Joins of data with a stale descriptor dword (`BAREMETAL_STALE_JOINS=1`, an experiment)

**What is refused.** The world's tiled lighting is one command (an indirect dispatch that names many pipelines) with 108 compute programs of 91 to 172 KB, all writing the same two 427x240 targets. With console compute descriptions answered (#1), 10 of them ran and 98 were refused (28 November, `dev` 61a3004b, series-s): 32 as "a buffer's dword 3 (format and type)", 28 "a descriptor read only as data", 21 "a constant buffer's descriptor read as data", 9 "an image dimension (cube or MSAA)", 8 "a lane mask read as data". Traced one shader at a time, the five messages are one shape. These programs run out of SGPRs, so the console compiler (a) reuses a register for a descriptor dword on one path and for data or a lane mask on another, and (b) spills SGPRs, descriptor dwords among them, to the lanes of one VGPR and reuses those lanes the same way. The paths join, and the join is read: by a compare that feeds a branch, by an AND into EXEC, by a reload of the lane. A descriptor's address, format or metadata dword has no host value, so the join has none either and the program is refused at that read. `Lower::dead_on_edge` proves such an edge dead when a constant flag guards the read; here the guard is the same run-time condition tested twice (`if (c) { x = load } ... if (c) use(x)`), which no constant shows.

**The switch.** `BAREMETAL_STALE_JOINS=1` (off by default; a translation switch, so it is part of the shader cache key) takes such a join as two variables sharing a register: the edge that brings the descriptor dword brings nothing the join's readers look at, and it brings 0. It applies in four places of `emit/lower.rs`, each only for a value missing with a descriptor reason (`no_host_value`): a data join (`fill_phis`), a join of mask numbers (`fill_number`), a lockstep mask join (the lane's bit is clear along that edge), and a spill lane a path filled with such a dword (`spill_slot`, decided at the lane's join by `Lower::stale_spills`). In each, some path into the join must bring a value (data, a mask or a number) from outside the joins' cycle (`Lower::join_brings`): the join is followed back through phis, copies (`Lower::copy_of`) and lane writes of other lanes, and only a value at the end of that walk counts, not another phi of the same loop nest nor a register nothing set (`Lower::undefined`, a lane the program found as it was). For a spill lane (`Lower::spill_brings`) the walk follows the lane, so a write of another lane passes it on and only a constant, data or a lane mask written to that lane counts; in a data join a lane write with a DXIL form passes its register on as well, the lane being the spill arm's to judge. Otherwise there are not two variables: two spills of dwords of two descriptors into one lane, a lane that carries one such dword around a loop or two nested loops, or such a dword joined with the lane as the program found it, and the join stays refused (`gfx_refusal_tests::a_spill_join_of_two_stale_descriptor_dwords_stays_refused_with_stale_joins`, `gfx_refusal_tests::a_stale_descriptor_dword_round_nested_loops_or_with_an_undefined_lane_stays_refused`). An SGPR a lane write reads that is not made yet when the spill join is filled (written round a back edge) counts as a value there; where that SGPR's own joins bring only such dwords, their filling refuses the program (the same test, its third case, review of #213). The first version of the switch checked this in `fill_phis` alone; the second, an edge other than the join itself, so the inner and outer phis of nested loops each took the other's edge for a value. `no_host_value` names the refusals of a descriptor dword read as data (a descriptor read only as data, its address or format, a constant buffer's descriptor, a scalar-loaded buffer, an MSAA image dimension). A descriptor resource tracking could not follow ("a descriptor chosen by control flow", "a descriptor load", "a descriptor outside the heaps", a cube image instruction) is not such a dword.

**This is a guess**, about the code the console compiler emits, not about the console: nothing proves the reader is under the condition that guarded the write. Where it is wrong the program computes with 0 where the console would compute with a descriptor's address or format bits, instead of being refused. That is why it is a switch and off by default. What speaks for it: a program that meant to read a descriptor field as a number reads it straight from the load (`Lower::descriptor_data` serves the size fields, and refuses the others there, by name), not through a join with unrelated data.

**Measured.** Of the 98 refused programs, 60 translate with the switch (sweep of the 98 containers with the host's options and `BAREMETAL_PAIRED_WAVES=1`); none without it. The 38 left are 31 "a lane mask read as data" (most of them a joined mask swapped with another register by three XORs and joined again as a number: `mask_number` applies the XOR to its operands' numbers, and the other register holds what has none) and 7 branch conditions that read such a dword through a longer chain. In the game (windowed, 195 s, lit-world switches + `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`), with the switch and a local change for those swapped masks that is not in the tree yet (82 of the 98 translate with both), a run binds about 41 refused compute programs against about 235 without, with no GPU error. Test: `gfx_refusal_tests::a_join_of_data_with_a_stale_descriptor_dword_translates_with_stale_joins` (refused by default naming the dword, translated with the switch; the test helpers do not run the program, so the 0 the stale edge brings is not checked). Since `dev` gives a buffer's dword 3 read as data the host's nominal word, the test's dword is dword 7 of an eight-dword load of a buffer's descriptor ("a dword outside the descriptor").

**Measured again on `dev` 3aa20288 (29 November, with the check that another edge brings a value).** Sweeps with `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`, with and without the switch, of two corpora: `black-screen/gh12` (333 shaders, all compute) and `perf/refused-world` (55: 47 compute, 4 mesh, 4 pixel).

| Corpus | `dev` | switch off | `BAREMETAL_STALE_JOINS=1` | the first version, switch on |
|---|---|---|---|---|
| gh12 | 151 translated, 182 refused | the same, every fingerprint the same | 310 translated, 23 refused | 321 translated, 12 refused |
| refused-world | 25 translated, 30 refused | the same, every fingerprint the same | 44 translated, 11 refused | 46 translated, 9 refused |

With the switch, no shader that translates on `dev` is refused. In gh12, 159 more translate. 2 move from "a constant buffer's descriptor read as data" to "a lane mask read as data" (`30d555b6`, `cb9a5be2`, in both corpora), and `c9fa5492` from "a scalar-loaded buffer of unknown kind read as data" to "a constant buffer's descriptor read as data". In refused-world, 19 more translate, with the same 2 moved.

The first version translated 11 more of gh12 (2 of them in refused-world). The check refuses all 11, every time in the spill arm (traced with a local build, not in the tree). In 8 (`5ae3f4b6`, `610a281f`, `988db86c`, `acdc4c1b`, `c9fa5492`, `e0a417a4`, `eb022d1c`, `fbf14007`), both edges of a lane's join bring a descriptor dword with no host value. In 3 (`427988ef`, `7a6e36ee`, `8d077e5f`), the lane's join is a loop header whose back edge brings the join itself. The first version gave each of them 0. Apart from those 11, both corpora give the same outcome, refusal and output fingerprint as with the first version. That includes the 18 outputs below. So narrowing `no_host_value` changes nothing visible here. It was not measured on its own.

**Measured again on `dev` 9f3aa36f (29 November, with the cycle check).** Same sweeps and switches. Switch off, both corpora are byte for byte `dev`'s (name, outcome and fingerprint). With the switch, gh12 gives 308 translated and 25 refused, refused-world 44 and 11; the previous version (an edge other than the join itself), on the same `dev`, gave 310 and 23, 44 and 11. No shader that translates on `dev` is refused. The 2 the check refuses (`97cd114a`, `a1aac059`, "a constant buffer's descriptor read as data") are refused in the spill arm, at lane 3 of a VGPR whose joins only pass descriptor dwords round a cycle of phis (traced with a local build, not in the tree; still refused with the undefined-register rule turned off). In 2 more that stay refused (`acdc4c1b`, `c9fa5492`) the refusal moves a few instructions. Outputs: 54 shaders of gh12 that translate with both versions translate to another output, and so do 10 of refused-world. All come from the data join in `fill_phis` (with its previous check and the other three arms as they are, the 54 give the previous version's outputs): the join's other edge was a phi of the same cycle, so it now goes to `dev`'s retry instead of taking that edge. 14 of the 17 gh12 outputs the switch changed (and `91c3a450` in refused-world) are now `dev`'s again; 3 still differ from `dev` (`15e5a72f`, `216c04a7`, `e966d4fd`). The other 40 (9 in refused-world) translate on this branch only.

**Outputs the switch changes.** 17 shaders of gh12 and 1 of refused-world (`91c3a450`, also in gh12) translate with and without the switch, to different outputs. Turning the four places on one at a time (a local build, not in the tree) gives each of the 18 its switch-off output with the other three, and its switch-on output with the data join in `fill_phis` alone. Without the switch, that join goes to a retry, which leaves it with no value; the second pass translates without a value there (nothing it lowers reads one, or a reader takes one of `dev`'s guesses, such as a kept value's 0; which, per shader, was not traced). With the switch, the join gets the other edge's data instead. The two outputs were not compared instruction by instruction, so they are not shown to compute the same. One more reason the switch stays off by default.

**Data swapped through a lane mask's register, in lockstep (29 November).** Three lighting programs (`3ef6b26d16dbda70`, `47782258ed06caf5`, `ed243aef3f382fa4`) stayed refused as "a descriptor read only as data". Traced in `ed243aef3f382fa4`: short of SGPRs, the console compiler moves values round by chains of swaps of three `s_xor_b32` (`s_xor_b64` for pairs), and a constant-buffer float reaches its reader (a `v_mul_f32` after a join) through the registers of two lane masks, beside a sampler's dwords moved the same way. A swap's last XOR gives back exactly what was swapped out (`copy_key`; `(a ^ b) ^ a = b`), but `Lanes::sop` takes any XOR with a mask for a mask, so the float came back a lane mask whose number the lowering worked out through the XORs, a sampler dword among them, and the join reading it had no value. In lockstep (`structure::lockstep`) the last XOR of a swap is now a mask only if what it gives back is one (`Lanes::swap_copy`: `Lanes::mask` takes it first, `Lanes::step` does not record such a copy of data). Not a guess. The per-lane form keeps counting such copies masks, on purpose: there a join of SGPR data takes each lane's own edge, not the one the wave ran last, and that count is what keeps a join of two different swapped values off the fast path (`a_join_of_copies_of_two_values_is_refused_on_the_fast_path_and_runs_in_lockstep`; on Metal `a_register_two_ways_leave_differently_holds_what_the_wave_ran_last_in_a_32_lane_lockstep`, which the change applied to both forms would break). A plain `s_mov_b32` in that place is not refused on the fast path: its standing premise, not changed here.

*A copy of a loop's join.* The copy takes its source's judgement, and `join` judges a join from its forward edges alone: a register that is data before a loop (`s_mov_b32 s10, 0`) and a mask round the back edge is taken for data at the loop header, so its copy would be too. Guarded: once a pass has seen a back edge bring a mask to a join it took for data (`Lanes::new_loop_masks`), the structure is run again with those joins in `Lanes::loop_masks`, and a swap copy whose source is judged through one of them (`Lanes::loop_judged`: phis' arguments, spill restores, the operands of lane-width scalar operations; past 64 values, taken as so) is left to `sop`, a mask as before. Measured, the guard costs nothing: every program the change lets through still translates. It is conservative, not a fix of a wrong value found: in the one shape tried, lockstep gives such a join the number its edge brought, so the value is the same either way (`a_swap_copy_of_a_loop_join_is_the_mask_the_back_edge_brings_in_paired_lockstep` passes without the guard).

*A copy of a mask whose operands are data.* Short of a fix, the change refused `c2d8053b05ea9ff9` (`gh12`, bound in the lit world: a first bind near frame 2,000 in three runs of 29 November) as "a descriptor read only as data" at 0x16b10, which the first sweeps below reported as a stand-in made right. Traced again, that was wrong: the join refused there is `s105`, and on the edge from 0x16a08 it brings a `v_cmp_nlt_f32` result, moved by a pair swap (`s_xor_b64`) and five swaps of three `s_xor_b32` through registers holding a descriptor's dwords (reloaded from `v125` lanes 11 to 14, with no host value) and other data. The copy at 0x16b0c has exactly the compare's lane mask before and after the change (the same `Bools` node), and before it the copy was `active` (within EXEC, which is the compare's EXEC there), so its number was a ballot of the compare: the console's number, not a stand-in. The change made the swaps' other copies data, as they are, so no operand of that last XOR was a mask `Lanes::step` had recorded, and `step` skipped it; `Lanes::mask` still took it for the compare's mask, but not `active`, so the lowering worked its number out through the XORs (`mask_number`), which reach the descriptor dword (`(d ^ m) ^ d`) and stop. Now in lockstep `step` marks such a copy `active` when its source's mask is within EXEC there, as it marks a mask `sop` gives (`structure::tests::a_swap_copy_of_a_mask_through_data_is_that_mask_in_lockstep` fails without it). Recording the copy in `masks` from `step` as well was tried: it refuses two programs that translate on #213 (`2a87fe37ec7fc5ff`, and `489b148fc3def752` with stale joins) as "a lane mask read as data", so `step` only marks it, and `mask` keeps recording it when asked.

*Sweeps*, against `olima34/stale-joins-2` (#213, at `e68ecdb4`), the 333 lighting programs (`gh12`) and the 55 of `refused-world`. With `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1 BAREMETAL_STALE_JOINS=1`: 308 to 315 and 44 to 51 translated (7 new in each: the three, four refused for a constant buffer's descriptor), 0 regressions; 267 and 27 outputs change. With `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1` alone: 151 to 154 and 25 to 28 (in each, `247d803c68248403` and `56b2c3345240a988`, refused for a constant buffer's descriptor, and `6df5d7df5e67a8ba`), 0 regressions; 113 and 8 outputs change; 5 and 4 programs move from "a constant buffer's descriptor read as data" to "a descriptor read only as data" (refused a step later). Against the change without the `active` mark (both on #213 before `c9d8d87e`), that mark translates `c2d8053b05ea9ff9` and `6df5d7df5e67a8ba` by default and changes 45 and 9 outputs (135 and 34 with stale joins), with no regression: there a mask copy's number is a ballot at the copy instead of XORs that cancel, the same value where both are worked out; the outputs were not compared instruction by instruction.

*What changes in the outputs.* The suspicion that skipping `sop`'s side effects (atoms and cached masks it makes for the copy's operands), not the copy's meaning, changes the fingerprints was tested with a variant that still calls `sop` and drops its result: of the 280 that changed on #213 before `c9d8d87e`, 188 give the variant's output exactly, 91 a third one, and 1 (`f263c7d7700a01ea`) the old one; so 279 change through the copy's meaning, 91 of them with fingerprints that also move with the side effects, and one only through the side effects. Twelve were diffed instruction by instruction (the lowering's own module, value and block numbers dropped): `f263c7d7700a01ea` gains a redundant `(v ^ c) ^ c`, the same value; in the eleven others XOR chains that cancel (`(a ^ b) ^ b`) go, with what fed only them: phis of a 0 stand-in (four programs), a descriptor's dimension read through `getDimensions` (`af738bb8770f646e`, the "descriptor dword among them" above), and in two programs chains of a few hundred `select`s of 0 stand-ins; five gain one `waveActiveBallot`, a mask's number read from its lane bits where the XORs worked it out. The cancelling chains computed the same value; whether the removed `select` chains did is not established (settled below for the default switches). Tests: `gfx_refusal_tests::data_swapped_through_a_mask_register_comes_back_as_data` (refused without the change, naming the load's dword 7, and refused without the 32-lane host option, so lockstep is what translates it), `gfx_refusal_tests::data_swapped_through_mask_registers_holds_the_data_in_paired_lockstep` (the test executor runs it: each lane stores the data, 1005 and 1069 by console wave; refused without the change), `structure::tests::a_swap_copy_of_a_loop_join_stays_a_mask_in_lockstep` (fails without the guard).

*The 113 outputs the default switches change in `gh12`, classified* (29 November, against #213 at `e68ecdb4`; 76 of them have a first bind in the lit world in nine run logs). Each program's lowering was dumped in both trees (a local text printer of the module as `Module::write_with_plan` writes it, so only what is emitted) and compared by what it computes where it has effects: every value hashed from its operation and its operands' hashes, XOR chains flattened to a set of terms in which equal terms cancel, `select c, x, x` and a phi of one value taken for that value, phis refined round by round until stable; then stores, other void calls, atomics and branch conditions compared, block by block. **100 of the 113 (64 of the 76 bound) compute the same values at every effect and branch**: what changes is only code whose value cancels or feeds nothing, mostly XOR chains `(a ^ b) ^ b` with the phis, `extract`s and `getDimensions` reads that fed only them, chains of `select`s of 0 stand-ins (`14523e6c5e9c296e`: 149), and ballots whose result is not read. Eighteen bound ones were also diffed instruction by instruction (counts of what goes and comes), three of them read hunk by hunk. **13 differ at effects** (12 bound), and were traced in the GFX10 code at the blocks where the two lowerings part:
- *A stand-in replaced by the value the register holds* (more correct): `9ac5c549348bd20c` (bound). The uniform branch at 0x1c6c0 tests `s24`, which is `s64`, which on the edge from 0x1a7ac is `s13`; `s13` was written by the middle XOR of a swap at 0x17c7c and holds a reloaded SCC flag (data). The old lowering took that copy for a mask and gave the join 0 on that edge, the new one the flag. Also `c3a1bbd2e69f34e8` (two joins at 0x140c8 and 0x14368 get a swap block's value where all edges were 0) and `a13a2417f299bb5d` (a 0 edge at 0x97cc goes).
- *A different value only where the console masks it out*: `3a59c2ede3cc41ff` (not bound): on the edge from 0x15438, `s79` (a copy of `s44`, which holds an SCC flag after the swaps at 0x12e2c) was the flag's lane bits and is now 0; the only read of that `s79` is `s_and_b32 s79, s79, exec_lo` at 0x16188, reached from the `s_cbranch_execz` at 0x16068 with EXEC 0, so it is 0 on the console either way. `c2d8053b05ea9ff9` (0xbf48) and `91c3a450b2bf40e2` (0x1b1a0) change the same way: a register's value on an `s_cbranch_execz` edge into a join that starts with `s_and_b32 sX, sX, exec_lo`.
- *Not traced to a register*: in `1855d65ba40fa7dc`, `298d1554f2d4bf85`, `298437e4b4d2c42b`, `424cd8ae96f3d6e5`, `a2fa801e59965f31`, `a1763a5b36a708fe` and `c35588098871ee59` the first differences are phis at joins of `s_cbranch_execz` edges (0x6898, 0x66b8, 0x69f4, 0x84fc, 0x9880, 0x98c0, 0x191d8, 0x14370 ...). The hashing does not settle in some of them, so part of their count may come from the method and not from the lowering.
No changed output was found to give a value the console would not, but seven were not traced.

*Narrowed (30 November, after review).* Since a wrong accept is worse than a refusal, the swap judgement is now a last try: `emit_kept` runs everything else first (`emit_plain`: the fast path, the plain `structure::lockstep`, the per-lane scalar-join fallback, the unroller and #273's loop rule, all with `swaps` off), and `structure::lockstep_swaps` (the only form where `Lanes::swap_copy` and the loop guard act) only when all of them refuse. A program it refuses too keeps the earlier reason. Everything that translated without it keeps its output byte for byte, the three stand-ins above made right included (they keep their 0 again). Against `dev` at `1bdb9cf2` (with #213 and #322), default switches: `gh12` 151 to 154, `refused-world` 25 to 28, `corpus-world` 20,693 to 20,699 translated, 0 outputs changed, 0 regressions, no refusal reason changed. With `BAREMETAL_STALE_JOINS=1` (and `CONSOLE_COMPUTE=1 PAIRED_WAVES=1`): 308 to 315, 44 to 51, 21,114 to 21,124, again 0 changed and 0 regressions. `structure::tests::a_swap_copy_of_a_mask_through_data_is_that_mask_in_lockstep` also checks that the plain form keeps the old judgement. The cost: a program every other way refuses is structured once more.

**Cost.** The programs it lets through are the largest the title has: each is about 1 MB of DXIL, 3 s in the Metal Shader Converter and 5 to 17 s in Metal's pipeline compiler (M5 Pro), about 300 of them in a world's first frames, so the first runs after turning it on spend their frames compiling.

**A sampler heap's dword joined with data: taken by default (#914).** Of the 260 programs the 21,608-shader world corpus (`corpus-world-20261201`) refuses, 179 are this join over a *sampler's* dword: one path leaves the register holding one of the four dwords of a sampler loaded from the dynamic sampler heap (root `SamplerHeap`), the other fills it with data, and the program reads the register after the join — the edit the console compiler makes to a buffer's out-of-range mode (`s_and_b32` with `0xcfffffff` then `s_or_b32` with `0x30000000`, bits 28-29 of dword 3) applied to a register one path held a sampler's dword in. The host keeps none of the console's sampler words, and shader model 6.6's sampler heap hands out sampler objects, not words, so no program can read the dword's value through the join: **a guess** — if it is wrong, those lanes compute with 0 where the console had leftover sampler bits. So `Lower::view_addresses` names the heap in its refusal ("a descriptor read only as data: a sampler heap's dword", `lower::SAMPLER_DWORD`), and `emit::retry_dead_lanes` runs the stale-join judgement once more, as its last retry, only when the refusal is that dword (`lower::SAMPLER_JOINS`, `lower::stale_ok`, `lower::sampler_dword`): the join is two variables sharing a register, and the dword's edge brings 0. Buffer, constant buffer and image dwords keep their refusal (`BAREMETAL_STALE_JOINS=1` still covers them), and a program every retry refuses reports its first reason. A program that translates today cannot change: the retry runs only after every other attempt refused. Test: `gfx_refusal_tests::a_join_of_data_with_a_sampler_heaps_dword_translates_and_a_buffers_still_refuses` (dword 3 of a sampler from the heap, inferred beside the resource heap, joined with data under the condition that guarded the write: translated by default; the same join over a buffer's dword 7 stays refused, and the experiment still takes it).

## Demanded lanes of a stale descriptor dword, and the wave's facts in lockstep (#11)

**What is refused.** After #377, 62 compute programs this Mac's world runs bind (of 89 seen refused since 29 November) stay refused as "a descriptor read only as data". In each, a join brings a descriptor dword with no host value along one edge (a sampler or buffer dword left in a register the console compiler reuses on the other path), and the refusing pass is always lockstep: the fast path refuses first for other reasons, and in lockstep every lane follows the wave's edge, so the per-lane proofs of #377 say nothing.

**The proof.** `Lower::dead_on_edge_with` with `bits` follows the dword forward from the edge: through copies, swaps of three XORs, spills to VGPR lanes and their restores, and lane-mask work, keeping for each register (and spill slot) the lanes its stale bits can be in, as facts on lane masks. A bitwise operation with a mask narrows those lanes; EXEC written from it is clean when no lane is left, and so is a `v_cndmask_b32` reading it as its mask when no lane with a stale bit runs it. In lockstep the facts come from the wave (`Lower::wave_edge`): `lockstep::branches` makes every branch on a mask a test of the whole mask for 0, so along the edge where it is 0 no lane's bit is set. That holds in every lane, so it is pushed into every stale register's facts at the start and on every forward edge the walk takes (`Bits::wave`). A whole-dword read (a scalar operation, a descriptor not traced) in lockstep sees every lane's bits: it is dead only when its facts are all the wave's and no lane runs it. Facts are met per block and register set, so the walk keeps one state per place. Three more things make it go far enough:

- a descriptor operand (image, buffer or `s_buffer_load` resource, sampler) whose site resource tracking traced to loads is no read: the lowering takes the descriptor from those loads, and the register holds their dwords on every path. In `1ba55c88bcc0e76f` the "stale" sampler at 0x5f98 is the same sampler on both edges (the other one restores it from `v142` lanes 11 to 14 through swaps), sampled at 0x6b78;
- a branch on an SCC the path's values fix (`s_and_b32 sX, <0 on this edge>, exec_lo; s_cbranch_scc0`, the console compiler's flag for an if it may skip) goes one way only. In `4713685d1d2a9251` the edge from 0x25c4 sets `vcc_lo` to 0 and 0x25cc/0x25d0 jump past the `v_cmp_neq_f32 vcc_lo, s99, 1.0` at 0x2930 that reads the dword: not a data read after all;
- the guard of a vector instruction under an EXEC the walk found free of stale bits does not count as touching the dword, even when the structure's condition for that EXEC names the join it was cleared from.

The walk is asked at the four joins that refuse such a dword: a data join (`fill_phis`), a lockstep mask join (the lane's bit), a join of mask numbers (`fill_number`) and a spill lane's join (`Lower::dead_slot_on_edge`, the walk started from the slot). Each takes 0 (or a clear bit) there when it holds.

**Only as a last try.** All of it is on only in a second translation of a program every other way refused for such a dword (`lower::DEAD_LANES`, set by `emit_retried`); what translated before keeps its output byte for byte. The first sweep with it always on changed 19 outputs (joins that had translated through a retry took 0 instead): that is why.

**Not a guess.** Every step is a fact about the code: which lanes run, which bits an AND keeps, which edge a constant SCC takes, which loads a traced descriptor comes from.

**Results.** Against `dev` 640362c2 on `corpus-world` (21,600): 24 more compute programs translate (21,292 to 21,316 by default, the same with `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`), all of them refused before as "a descriptor read only as data" (207 to 183); 0 outputs changed, 0 regressions, no other refusal reason. The retry translates a refused program a second time: the default sweep took 1,154 s instead of 857. Of the 62: 14 translate. What stops the rest (the walk's first blocker per join): EXEC written from a stale mask whose facts were lost at a loop's back edge or where two paths' facts met (most), branches on an EXEC built from a mask join whose data join the walk could not clear, VGPR joins of whole spill registers (`v125`, `v142`: the walk starts from SGPRs and slots, not from a VGPR join), and arithmetic reads (`v_fma_f32` and the like) far from the join, after back edges, which look like lost precision rather than real reads. None of the 62 was shown to read the dword as data on the stale path. Tests: `lower::tests::a_stale_dword_anded_with_the_skipped_ifs_mask_into_exec_lowers_in_lockstep`, `lower::tests::a_stale_dword_behind_an_and_with_a_zero_flag_lowers_in_lockstep` (each with a negative that stays refused, and refused without `DEAD_LANES`).

## Sweeping a shader corpus

A translator change can be checked against every shader a title registers without running the title again: dump the containers once, translate them all with the tree before the change and with the tree after it, and compare what came out. Counts alone hide a wrong accept (a shader that still translates, to something else), so a sweep keeps a fingerprint of each translation's output beside its outcome.

**The corpus is game data.** The dumped containers are the title's shaders: the folder lives outside the repo and is never committed, attached to an issue or pull request, or sent to any service. Sweep files and `--show` output describe those shaders and stay outside the repo too. What goes in an issue or pull request is counts, shader hashes and refusal messages.

1. **Dump your own corpus** (needs the game; once per title build). Run with `BAREMETAL_DUMP_ALL_SHADERS=1 BAREMETAL_DUMP_REFUSED=<folder>`, the folder made beforehand: each shader the host translates is written there as `<stage>_<hash>.bin` (`Shader::native`, `baremetal-gpu`'s `pipeline.rs`). The prewarm threads translate every shader as the title creates it, so a run leaves all the shaders registered up to where it got, bound or not.
2. **Sweep each build**, in that build's tree (a `git worktree` for the base and one for the change):

   ```bash
   cargo run --release -p baremetal-shader --example sweep -- <folder> -j 4 > <outside the repo>/base.tsv
   ```

   The example (`crates/baremetal-shader/examples/sweep.rs`) is built with the translator of the tree it sits in and translates each container with the native host's options (`native::shaders::options`: `wave32_host`, `zero_copy_memory`). It prints one line a shader, sorted by name: `<file> \t ok|refused|panic|timeout|missing \t <fingerprint or reason> \t <ms>`, and the counts on stderr. `--list FILE` sweeps only the files named in `FILE`, one a line (the shaders of one refusal take seconds; `compare.sh --names` makes such a list). `--timeout SECONDS` (default 120) is how long one shader may take: past it its line says `timeout` and the sweep goes on without it. `--show` prints the host-side description (the `HostShader` but its DXIL) in place of the fingerprint.

   **What makes a sweep fast.** Most of a sweep's time is a few shaders, but none is near the timeout: on the 4,921 of one corpus (dev a3a53ad6), the slowest 500 take 91 % of the CPU time and the slowest one 9 s, and at `-j 8` a sweep already keeps its threads busy (132 s of wall time for 1,047 s of CPU). What saves time is not translating what was translated before, and three things do that without changing a line of the output:
   - *A cache of results*, outside the repo in `~/.cache/baremetal-sweep-cache` (`--cache DIR` for another folder, `--no-cache` for none). A result is kept under its container's content hash in a file named after a key: the translator's `SOURCE_HASH` (its sources, the dependencies in the lock file and the compiler), this example's own source (the fingerprint and the line), the options and loop limit, and every `BAREMETAL_*` variable set. So the base side of a comparison is translated once per base commit and served from the cache to every later change on that commit, a sweep run again on an unchanged tree translates nothing, and a corpus swept after another translates only the containers the first did not have (the three local corpora hold 30,650 files and 25,341 distinct containers). Timeouts and missing files are swept again every time; `--show` neither reads nor writes the cache. A cache hit replays the time the result took when it was made. Only the 32 result files written last are kept; `rm -rf ~/.cache/baremetal-sweep-cache` empties it.
   - *Each distinct container once*: files of one content in a folder are translated once and each gets its own line.
   - *The slowest first*: the cache's `times.tsv` keeps the last time each container took (under any key), and a sweep starts with the containers never timed, then the slowest, so the end is not one long shader on one core.

   The second stderr line says how many containers were distinct, how many came from the cache and how many were translated. For a quick signal while iterating, `--sample N` sweeps a fixed one in N of the folder's files (chosen by name, the same in every tree), alone or added to `--list` (for example the names `compare.sh --names` gives for the refusal being worked on); sweep both trees with the same flags. The full sweep stays the rule before a change is merged.
3. **Compare.** `tools/corpus/compare.sh base.tsv` tallies one sweep: outcomes per stage, and the refusal reasons by count (code offsets and the numbers of a range taken out, so one reason is one line). `tools/corpus/compare.sh base.tsv new.tsv` says what changed, in four groups: **newly translated**; **REGRESSIONS** (translated before; refused, panicking or timing out now); **output changed** (translated before and after, with another fingerprint); **other reason now**. `--world FILE` takes the names of the shaders a reference run bound (`<stage>_<hash>.bin`, one a line) and adds how many of each count are among them: a change that helps those shows in the game at once. `--names TEXT` lists the files whose reason contains `TEXT`, `--show N` sets how many names a group lists, and `--self-test` runs the script on made-up sweeps (CI runs it).

Reading a comparison: no regression is the bar, and every "output changed" shader needs an explanation. The bar is enforced: a PR that touches `crates/baremetal-shader/` must report the counts (and the `SHADER_OPT` value used) in the "Shader corpus sweep" section of its body, and the CI lint job fails without it (`tools/ci/check-sweep-section.sh`). The sweep itself still runs on a team Mac, since the corpus never leaves it. It is either the point of the change or a side effect to understand before the change is kept.

The fingerprint is a hash (std's `DefaultHasher`) of the DXIL and of the `Debug` text of the rest of the `HostShader`. Two sweeps of one build are identical but for the times. Fingerprints compare only between builds of one toolchain with the same `HostShader` fields: a change that adds a field changes every fingerprint, and the comparison then reports every translated shader as "output changed". Give each tree its own target directory (cargo's default does that; one `CARGO_TARGET_DIR` for both does not): cargo decides what to rebuild from file times, and with one directory for two trees the second sweep can run the first tree's translator without saying so.

Not swept: the host's other translations of a container (`thread_counts` dispatches, rectangle lists, vertex shaders widened with `extra_params`), and everything after translation (the Metal Shader Converter and pipeline creation; `baremetal-metal --corpus` in docs/metal-backend.md covers those for a shader cache).

#### `BAREMETAL_CONSOLE_COMPUTE=1`: console compute pipelines with stream graphics (#54, #1)

`BAREMETAL_CONSOLE_PIPELINES=0` (the lit-world switches) also makes device method 0x218, a
compute pipeline from a console description, answer `E_NOTIMPL`. The title then takes a lighting
path without screen-probe tracing: `2dc364df` and `34fb51b8` run, and the six screen-probe tracers
(`418d9eee`, `57360fb0`, `67f67eda`, `4ed2a910`, `52a7a2d2`, `2b93182d`) and the tiled lighting
(one indirect dispatch naming 108 programs) are never bound (Olima34, issue #1, 28 November).
`BAREMETAL_CONSOLE_COMPUTE=1` answers 0x218 anyway (`pipeline::console_compute`), while graphics
pipelines stay on stream pipelines (0x2b0). A compute description carries all its pieces, so
nothing is guessed. Off by default: in that mode about 100 of the tiled-lighting programs are
still refused (the translator's spilled-descriptor joins), and the first world frames are slow on
a cold cache.

## Shapes the translator accepted and computed wrongly (#5)

Four shapes translated without a refusal but gave wrong values on Metal. A wrong result is worse
than a refusal: it hides the cause, and the culling and light programs that use these shapes can
give wrong counts. Each is now either exact or refused, with a synthetic GPU test per shape. Each
test fails on `dev` from before the change, except where a test name says it guards what stays.

### First lane reads of a split console wave

A wave64 compute program runs as two 32-lane host waves. Outside console flow and lockstep, which
take groups of one console wave, `v_readfirstlane_b32` lowered to DXIL's `waveReadLaneFirst`. That
reads the first lane of each host wave: its own half, whatever EXEC holds. The console reads the
first lane on in its 64-lane EXEC, and every lane sees that value. In a group of two console waves
(128 threads) on Metal, before the change:

* with every lane on, lanes 32-63 read lane 32's value instead of lane 0's;
* with EXEC set to lanes 8 and 9, every lane read lane 0's or lane 32's value, not lane 8's.

The tails of the culling compute programs end in such a read.

`waveReadLaneFirst` also ignores EXEC where a scalar move or `v_cmpx` narrowed it with no branch
around: every thread still runs, and the first host thread can be outside EXEC. That holds in a
32-lane program too (one host wave a console wave): with EXEC set to lanes 8 and 9 and a user
SGPR written to a VGPR there, every lane read thread 0's old value, 0, where the console gives
the SGPR.

`Lower::split_first_lane` (`lower/halves.rs`) is a port to `dev` of marcus-4's fix on the public
repository (`fix/readfirstlane-split-wave`), extended to the narrowed EXEC of one host wave. It
takes one of five routes:

* **A value the same in every host thread of the console wave** (`Lower::wave_uniform`) keeps
  the plain read, which is then exact: each host wave's first thread holds it, whichever lanes
  EXEC holds. Uniform here means:
  * constants, and SGPR inputs (user data);
  * scalar instructions and scalar loads of uniform values. A lane mask a scalar instruction
    reads as a number counts too, but only with the halves on: then it is the console's 64 bits
    in both.
  * first lane reads, except a waterfall loop's;
  * values an earlier whole-wave section left the same in every lane;
  * scalar joins of uniform values where every lane enters by the wave's edge
    (`uniform_join`). At a join some lanes reach by a per-lane branch, a lane holds what its own
    edge brought, so every edge must bring the same value. This condition was added in the port:
    `dev` lowers per lane.
  * VALU instructions of uniform values with no DPP and no lane mask operand, written with no
    guard (`Lower::whole_writes`): every thread that ran them holds the new value. A write
    under a narrowed EXEC with no branch around it leaves the old value in the threads outside,
    so it is not uniform. The destination's old value counts as a source only for
    instructions that use it (`reads_own_dst`: accumulators such as `v_fmac_f32`, swaps, lane
    writes, 16-bit and packed results, SDWA and `op_sel` destinations).
  * nothing made in a loop the lanes leave at different passes (`lane_loops`), read after it:
    each lane holds what its own last pass made, a scalar too.
* **In a console wave of one host wave, under a narrowed EXEC** (the structure's guard, which
  a scalar result does not take), the lane is the lowest bit of EXEC, read in the host wave
  (`wide_read_lane`).
* **Otherwise, with the halves off,** the read is refused with `FIRST_LANE_ACROSS_HALVES`.
  `lower_program` then lowers the program again with the console's lanes, which turn the halves
  on, as it does for masks it cannot see into. A program none of whose reads needs the exchange
  is lowered as before. A first version turned the halves on for every first lane read of a VGPR;
  that changed the output of 167 programs of the corpus below and refused two for an unrelated
  mask reason.
* **Otherwise, where both halves arrive together** (`exchange_site`), the lane is the lowest bit
  of EXEC as the instruction reads it, and the value is read across the halves (`wide_read_lane`).
  An EXEC that a scalar move narrows leaves every thread running, so the repro takes this route.
  Cost: 4 bytes of group-shared memory per thread, plus two barriers per exchanged read and two
  per ballot of its EXEC.
* **Otherwise it is refused** as any exchange in divergent code ("a cross-lane operation between
  host waves in divergent code"). An acyclic group of several console waves is then retried with
  predication, and a group of one with console flow; both read it exactly.

Notes:

* **An empty EXEC** reads lane 0, as the RDNA 2 ISA gives (`v_readfirstlane_b32`). The lane
  selector `lockstep_first_lane` already did not wrap to lane 31 on `dev`. evan-kolberg found that
  wrap in review: `FirstbitLo(0)` is all ones, which plus 32 gives 31. There was no test for it
  until this change.
* **Not changed:** `split_scc` still counts an SCC made from a first lane read as split, which the
  per-half reads of mesh programs need. So in a group of several console waves, nothing behind a
  branch on one exchanges. For compute that is now conservative, not wrong.
* **Wave64 groups of one console wave** with a first lane read take console flow
  (`console::preferred`), which already read it exactly:
  `wave32_tests::a_branch_on_a_first_lane_read_stays_one_wave_wide_through_console_flow`.
  Wave32 programs are not eligible and take the routes above.
* **Tested** (`split_wave_tests`, Metal, two console waves per group):

  | Test | `dev` | Now |
  | --- | --- | --- |
  | `a_first_lane_read_with_every_lane_on_reads_lane_0_in_both_halves` | 32 in lanes 32-63 | 0 (64 in the second wave) |
  | `a_first_lane_read_under_a_narrowed_exec_reads_the_first_lane_on` (the repro) | 0 and 32 | 8 (72) |
  | `a_first_lane_read_with_exec_empty_reads_lane_0` | 0 and 32 | 0 (64) |
  | `a_first_lane_read_in_a_branch_some_lanes_skip_is_the_console_waves` | lanes 32-39 read 32 | 0, through predication |
  | `a_first_lane_read_of_a_wave_uniform_value_stays_in_its_half` (guards the per-half read) | right | still per half, not exchanged |
  | `a_first_lane_read_of_an_accumulator_reads_lane_0_in_both_halves` (`v_fmac_f32`) | 32.0 in lanes 32-63 | 0.0 (64.0) |
  | `a_first_lane_read_of_a_uniform_value_written_under_a_narrowed_exec_is_the_first_lane_ons` | 0 and 32 | the SGPR |
  | `a_first_lane_read_under_a_narrowed_exec_in_a_32_lane_wave_is_the_first_lane_ons` (one 32-lane wave) | 0 | the SGPR |

  The last three were found in review of the first version, which took the first two as
  uniform (made under the read's own EXEC; the accumulator's own read not counted) and did not
  cover one host wave.
* **Helper lanes (#147).** A pixel program under a narrowed EXEC takes the EXEC route too. A
  helper lane inside the read's guard now takes its own value there, as on the plain path
  (`helper_reads_own`): the host's ballot leaves helper lanes out, so with only helpers left in
  EXEC no lane matched and a waterfall loop ran to its limit. A helper outside the guard keeps
  the first lane's value, as the console's wave-wide SGPR has it. The guard is lowered only on
  this route, and one with no per-lane form (a constant or opaque mask) leaves every lane the
  first lane's value, as before. Test:
  `emit::tests::a_helper_lane_reads_its_own_value_under_a_narrowed_first_lane_read`. No program
  in the 21,579-shader world corpus reaches this path today.
* **Mesh programs (#147).** A wave64 mesh program's read in a block every thread runs once
  (`mesh_first_lane`, see "The G-buffer's shards" in `native-host.md`) took the lanes on as
  every thread. A scalar result takes no guard in `Lower::valu`, so the exchange got none, and
  under a narrowed EXEC each host wave read its first thread. It now takes the instruction's
  guard (`Lower::guard`). On Metal, a group whose EXEC is lane 2 read lane 0's index:
  `mesh_tests::a_mesh_first_lane_read_under_a_narrowed_exec_reads_the_first_lane_on` (nothing
  drawn before, the whole target now). Neither this nor the lane reads of "A lane mask read after
  a loop its lanes leave apart" (#147) is in the 19,104-shader corpus of 29 November: against
  `dev` a84366f5, no output changed and nothing was newly refused or translated.

### A guarded write that keeps a value with no DXIL form

`Lower::write_placed` lowers a VGPR write under a guard (EXEC narrower than the lanes that reach
the instruction) as `select(guard, new, old)`. Since a7fc47af, keeping a phi as `old` did not make
it read. So `fill_phis` put 0 on an edge that brings a value with no DXIL form (a timestamp, a
mask it cannot express). A kept value that itself had no form (a phi already marked bad) also
became 0. Lanes outside the guard then read 0 where they should read what they held.

The result of a guarded write now remembers what it kept and the writer's EXEC (`Lower::kept`).
Reading it reads the kept value in the lanes outside every guard on the chain
(`Lower::read_kept`): their phis become read. `live_edges` also follows a result that reaches a
phi. The rule applies only where some lane outside the guards reads:

* an instruction that reads a VGPR only in EXEC's lanes (`exec_reader`: VALU without DPP, lane
  reads, first lane reads or permutes; memory accesses; exports) reads past a write only in its
  lanes outside each guard up to there. A first lane read is not one: outside lockstep it can
  take a thread outside EXEC.
* this is asked of the structuriser's lane masks (`Bools::meet`). So a read under the write's own
  EXEC, or under one inside it, keeps nothing. Two writes under complementary guards, an if/else
  made straight, keep nothing for a read under their join's EXEC, nor for a join after them
  (`kept_chain`; the first version refused that join).
* a DPP write's guard is EXEC and its row and bank masks, so it is recorded as unknown: no read
  is taken to see only lanes it wrote.

Guess (`Lower::write_placed`, `Lower::fill_phis`): a kept value that itself has no DXIL form (a
timestamp, a mask the translation cannot express, the first half of an interpolation) reads 0 in
the lanes outside the guard, as every kept value did before. So does an edge of a join that only
a kept value makes read (one `live_edges` reaches only through `kept_chain`; `fill_phis` walks
the edges again from the phis code reads itself, `Lower::direct_phis`) and whose value has no
form. A join code reads itself still refuses such an edge. The first version of this refused the
program instead. On a 40,644-container cache of the title, against `dev` 2f20884d, going back to
0 translates 1,474 programs it refused: 1,234 pixel programs keeping "the first half of an
interpolation", 201 keeping a lane mask not written by a scalar ALU instruction, 22 a descriptor
read only as data, 7 a mask from a program input, 4 a lane mask read as data, 2 a VGPR of
spilled SGPRs, and 4 compute programs, 3 of which the lighting runs dispatch
(`d1ebbffa7c533040` 892 times in one run). In the pixel programs the lanes reading such a value are helper lanes
(`s_wqm_b64 exec`) keeping a `v_interp_p1*` partial, which only a `v_interp_p2*` means to read.
No case was seen where the kept value matters. 419 programs that translated already change
output: each went through the refusal's machinery (235 gave up on a join and lowered it again
with no value in any lane; in 184 an instruction that read the kept value was left with none).
Against `dev` c24d095a, before the refusal, 4 programs are still refused. They are compute
programs in graphics containers whose first lane reads cross the two host waves of a console
wave, which the same change made exact (see "First lane reads of a split console wave"). The
scheduled exchange then meets an `s_barrier` it cannot place.

On top of #135's per-lane kept reads (`dev` 7bd46dcc), the same rule needed a port. #135's tests
assert where a kept value with no form is read, which refused there. They now count those reads
(`KEPT_ZEROS`, test builds only). The quick sample (2,687 shaders) and the 1,930 shaders the
first version or this rule touch (its newly translated and changed sets, and those `dev` refuses
for an interpolation half) were swept against `dev`. In the sample, 42 more translate, 0 regress,
40 change output and 3 are refused for another reason. In the larger set, 401 more translate
(`dev` had already taken 1,073 of the first version's, by other paths), 0 regress, 362 change
output and 11 are refused for another reason. Nothing the first version translated is refused.
Of the 362, 338 are among the 419 above. The other 24 were refused before the first version, and
`dev` now translates them through the refusal's retry, which this rule skips.

Tests: `lower::tests::a_guarded_writes_kept_value_with_no_form_reads_0_outside_the_guard`
(translated outside the guard, under the same EXEC and under complementary guards, read directly
or stored through a join), and on Metal
`split_wave_tests::a_guarded_write_keeping_a_value_with_no_form_reads_0_outside_it` (0 in the
lanes keeping a timestamp, 7 in the others) and
`a_guarded_write_keeps_a_join_in_the_lanes_outside_it` (7 and 5 kept through a join, not 0);
`export_tests::a_join_read_only_through_a_kept_value_brings_0_for_an_interpolation_half` (the
join is not given up on).

The port skipped the second walk (`direct`, the edges live from the phis code reads itself) when
`read_phis` and `kept_reads` showed no kept read. But a guarded write read only as a later join's
argument reaches its kept phi through `kept_chain` inside the first walk, which neither shows: the
kept phi's edge with no form then counted as direct, the join was given up in every lane, and the
lanes that kept a real value stored 0 with no refusal (#153's review: `P1 -> W -> P2 -> store`
stored `[2, 0 x15, 0 x16]` for `[2, 7 x15, 0 x16]`). The second walk now always runs. Swept
against `dev` 177ffd8a with the lighting runs' switches, on the quick sample and the 1,930 kept
shaders above: no output changes, so none of the 362 changed outputs was this case. Test: `split_wave_tests::a_guarded_write_kept_through_a_second_join_keeps_its_lanes_values`.

#### Which lanes read a kept value (#135)

On the 21,574-shader world corpus, #52 refused 1,421 programs that translated before it (1,194 "the
first half of an interpolation"; the rest lane masks, descriptors and others, each the reason a
kept value had no form). Switching the guarded-write rule off locally gave back 1,416 of them (1,410
with the same output as before #52); the other 5 are #52's own first-lane decisions (two title
barriers, two lane-mask/data joins, one opaque lane mask). The rule was right that lanes outside a
guard read what they hold, but it asked about too many lanes in three places:

* **The guard.** A link of the chain stood for the lanes outside the writer's EXEC. EXEC's lane
  mask also holds how a lane got there (a loop's mask of lanes still waiting, a branch's
  condition), so lanes that never reached the write looked as if they kept the old value. In
  the lowering a guarded write is `select(guard, new, old)` with the structuriser's condition
  beyond reaching the instruction (`Structured::guards`, `Lower::guard`). A lane that reads the
  result reached the write, so it keeps the old value only where that condition fails. Each link
  now records it too (`Kept::guard`, when the write's guard is the one `Lower::guard` made last;
  unknown otherwise, as for DPP), beside EXEC.
* **The reader's block.** A lane that runs an instruction reading only its own lanes
  (`exec_reader`) has reached the instruction's block, so what holds in every lane entering it
  (`Structured::reach`) holds in the reader. After a waterfall loop (`v_readfirstlane_b32`,
  `v_cmpx_eq`, `s_andn2_wrexec`, back) that says a lane left on a pass whose compare held, the
  pass that wrote the register. Not under console flow, where every lane goes the wave's way, and
  not for a reader of other lanes (DPP, lane reads), which may read a lane that never got there.
* **The kept phi's edges.** `read_kept` marked a kept phi read in every lane, and `live_edges`
  followed a kept phi with only the facts of the edge it came in on. An edge no keeping lane
  takes then looked read: typically the `s_cbranch_execz` edge past an if's then arm, which only
  lanes outside the then arm take, while the else arm's write keeps the join in the then arm's
  lanes only. The first half of an interpolation left on that edge then refused the join. Both now
  carry what holds in the keeping lanes into the walk (`Lower::kept_reads`, `kept_chain`).

Measured on the world corpus (dev 3926a6a4 against this change, all 21,574 containers): 1,031
newly translated, no regressions. 1,005 of them give the same output as before #52. Of the other
26, 18 are #52's intended reading of kept values (a kept join now gives its lanes their value, not
0; with the kept phis not followed they give the pre-#52 output), 2 changed through #52's other
parts (the same output as `dev` with the guarded-write rule off), and 6 are a later retry of the
same shader translating where the first form still refuses ("barycentrics read directly"). 77
programs that translated on `dev` give the pre-#52 output again: #52 made a kept phi's edge live
that no keeping lane takes. The 2,352-shader setup corpus: 1 newly translated
(`pixel_fe42de34222ba196`, one of #52's 7), nothing else changed.

Still refused: 390 of the 1,421. 5 are #52's first-lane decisions above. The other 385 are kept
values with no form that this change does not show unread:

* **Read by other lanes (101).** A DPP read (`quad_perm`, the derivatives' differences) reads a
  neighbour that may not have taken the write. Per-lane facts say nothing about that lane, so the
  read stays as #52 made it. A first version applied them anyway and translated these.
* **Helper lanes reading a first half.** A pixel program samples or loads under the exact mask
  (`s_and_saveexec` with the mask saved before `s_wqm`, or `s_mov exec, sN`) in whole-quad code,
  even in a waterfall loop, so helper lanes keep the register's old value, a first interpolation
  half, and a later whole-quad instruction reads it there (seen in `04d356e8535c3513` and
  `044f6f39140cf310`; before the DPP change above, 155 of 284 left failed at a sample or load). On
  the console they read the partial interpolation; before #52 we gave them 0. Only derivatives
  see helper lanes, but the read is real: translating it needs the first half as a value, not a
  looser check.
* The rest have not been taken apart one by one.

Tests: `lower::tests::a_kept_join_is_read_only_along_the_edges_its_lanes_take`,
`a_narrower_reader_reads_a_kept_join_only_in_its_lanes`, `a_waterfall_loops_lanes_leave_it_written`
(each translates here and is refused on `dev`; each has a variant that keeps a value with no form
in a lane that reads it, or reads other lanes, and stays refused).

### A lane mask read after a loop its lanes leave apart

Per-lane control flow lets each lane leave a loop at its own pass, with every value as its own
last pass left it. A lane mask the loop writes, read after it, is then wrong in two ways:

* **Read as data,** its ballot is taken in the loop, over the lanes still looping at that pass,
  not the console's final register.
* **Read as a lane's own bit,** it is right only if later passes leave a departed lane's bit
  alone. The compiler's masks do: gathered exits (`s_or s, s, vcc`) and masks merged under EXEC.
  A mask recomputed from EXEC (`s_not s, exec`) or a fresh compare does not: on Metal, lane 0
  read 0 where the console gives 1.

`Lower::left_loop_mask` refuses those reads outside console flow with "a lane mask read after a
loop its lanes leave at different passes". These are the loops with a per-lane exit
(`lane_loops`), read from outside, as data, by `v_cndmask` or a carry-in, as EXEC (an
instruction's guard) or as a per-lane branch's condition:

* a ballot taken in such a loop;
* any read of a mask whose bit can change in a lane that has left (`left_bit`). A loop header's
  join keeps the bit when its back edges bring it back unchanged, taking the join's own as kept
  on the way round (`s_or s, s, exec` gathers).

Whether the mask comes from the loop is asked of its atoms and of the register's own making,
through scalar instructions and joins of lane masks after the loop (`made_in_loop`). The atoms
alone miss `~EXEC` made EXEC after the loop: per lane its bit from the lane's last pass is 0, so
the structuriser folds it to no lane, and on Metal no lane wrote where the console's early
leavers do. Two limits keep this to the loop's lane masks; without them, 28 more programs of
the corpus below were refused for no lane mask of the loop's:

* scalar data and SCC are not followed (2 of them: a mask `s_cselect` makes from a compare of a
  counter the loop counts);
* a join on the loop's exits is read through the edges out of the loop, each lane leaving along
  one, and joins further on are taken as kept (26 of them: a register the loop wrote, joined
  far down the program with its other uses before its use as a mask).

A ballot of a mask made after the loop (a copy) is taken where every lane is, of each lane's own
bit, so it stands when those bits are kept. Console flow and lockstep leave loops wave-wide, so a
wave64 group of one console wave is retried with console flow (`console::retry_reason`), and a
wave32 compute program with lockstep (`lockstep::fits`), and both read the console's value.

* **guess:** in a lane outside EXEC, a VALU instruction's mask result (a compare's bit, a carry) is
  0. This is the RDNA 2 ISA's reading for compares (VOPC), taken here for carries too.
* A lane read (`v_readlane_b32`, `v_readfirstlane_b32`) writes the same value in every lane,
  outside EXEC too, so it is no such result (#147). A spill read back (`restored`) has the bit of
  the SGPR spilled; any other lane read is not known. Before, both were taken as 0. So `~EXEC`
  spilled, read back and gathered (`s_or s8, s8, s10`) in the loop was taken as kept, and on
  Metal every lane read 0 where the console gives 1 to the lanes that left before the last pass.
  The gathered exits spilled and read back were refused, though a lane that has left keeps its
  bit; they now translate on the fast path.

Tests: `lower::tests::a_mask_read_after_a_loop_its_lanes_leave_apart_is_refused` (refused as
data; translated with EXEC put back from the gathered mask, for a copy after the loop, and for a
uniform exit; refused for `~EXEC` made EXEC, and for `~EXEC` joined at a loop of two exits,
which the first version translated). On Metal, `split_wave_tests`:

* `a_mask_a_loop_lanes_leave_apart_writes_read_after_it_is_the_waves`: a 32-lane wave, retried
  with lockstep. The ballot reads every lane (on `dev` 133ee878 each lane read the lanes still
  looping at its own last pass) and `~EXEC`'s bit is 0 only in the last pass's lanes. The
  gathered mask's own bit stays on the fast path and reads 1 in every lane.
* `a_mask_a_loop_lanes_leave_apart_writes_is_the_waves_after_it_in_console_flow`: wave64, 64
  threads. Each lane's bit of `~EXEC` read 0 on `dev`.
* `a_mask_a_loop_lanes_leave_apart_writes_made_exec_after_it_is_the_waves`: `~EXEC` made EXEC
  after the loop, 32 lanes, retried with lockstep: the lanes that left early write. No lane
  wrote before (found in review of the first version, which checked only data, `v_cndmask` and
  carry-in reads).
* `a_mask_read_back_from_a_spill_in_a_loop_lanes_leave_apart_is_the_waves` (#147): `~EXEC`
  read back and gathered, retried with lockstep, reads 1 in the lanes that left before the last
  pass (0 in every lane before); the gathered exits read back stay on the fast path and read 1.
  Translator test: `lower::tests::a_mask_restored_from_a_spill_in_a_loop_its_lanes_leave_apart_is_the_spilled_ones`.

### 16-bit accesses at a dword's last byte

6be6ab39 made `global_load_ushort`/`sshort` and `buffer_load_ushort`/`sshort` through a raw view
read the next dword for a half at byte address `& 3 == 3`: before, they read only the dword
holding the field's first byte, so the half lost its high byte (it read 0, or the sign of 0).
Both loads read the next dword at `+ 4` in the same view (so through the same page lookup for
title memory) and join `(w0 >> 24) | (w1 << 8)` before extending from 16 bits; byte loads and
halves at bytes 0 to 2 take the same value as before. `half_load_tests` checks them on the GPU (a
global and a buffer case, offsets 0 to 3, unsigned and signed). The other 16-bit accesses took the
field from one dword: the high byte read 0, a signed load got the wrong sign, a store dropped it.
Now:

* `ds_read_u16`/`i16` and their `_d16` and `_d16_hi` forms join the next LDS dword's low byte, or
  0 past the end of LDS (`lds_next_byte`).
* `ds_write_b16` and `_d16_hi` put the high byte in the next dword by a second pair of atomics.
  These are no-ops where the half does not straddle (`lds_next_dword`).
* Typed 16-bit formats (`format_load`, `buffer_load_format_*`/`tbuffer_load_format_*` of `16`,
  `8_8` and kin) join the next dword.
* `buffer_store_short` writes the next dword by a second pair of atomics.
* **A half at a 64 KiB title page's last byte** read (or wrote) its high byte in the pool after
  the page, which the title maps elsewhere. Global and buffer half loads, 16-bit typed loads and
  `buffer_store_short` now look up the next page for the next dword (`memory_tail` of the dword
  pair, `tail_pick`). A store's second dword goes through one view and out of bounds of the
  other, as `tail_store` does.

Cost: one more page-table lookup per 16-bit load or store through title memory, and two more
atomics per 16-bit store.

* **guess:** LDS accesses are unaligned, as `SH_MEM_CONFIG.alignment_mode = UNALIGNED` gives. The
  buffer halves already make the same guess.

Tests (Metal):

* `half_load_tests`:
  * `a_half_at_a_dwords_last_byte_reads_the_next_dword_in_an_lds_read_on_the_gpu`: offsets 0 to
    3, signed.
  * `a_half_at_a_dwords_last_byte_writes_the_next_dword_in_an_lds_store_on_the_gpu`: byte 3 and
    `_d16_hi`, bytes 0 to 2 staying in their dword, and `_d16`/`_d16_hi` reads.
* `addr_tests`, two title pages apart in the pool:
  * `a_{global,buffer,typed}_half_load_straddling_title_pages_apart_in_the_pool_*`;
  * `a_buffer_half_store_straddling_title_pages_apart_in_the_pool_*`;
  * `a_buffer_half_store_at_each_byte_of_a_dword_writes_its_two_bytes` (offsets 0 to 3, one page;
    at 3 the high byte was dropped).

### Over a shader corpus

The corpus is one headless run of 180 seconds (28 November 2026): 2,352 shaders,
setup screens and the story load. It is much smaller than the 21,579-shader world corpus of #517,
so the world's culling and light programs may not be in it. Swept with `dev` (5e9cd324, again at
b92032f5, 133ee878 and 797c35af, and last at f43f4889 after merging each) and with this change.
At f43f4889: 2,233 then 2,226 translated (#115 translates two more on both sides), nothing newly
translated, the same 56 outputs changed and the same 7 newly refused as at 133ee878. By fix, each checked by switching that fix off (at 133ee878):

| Change | Output changed | Newly refused |
| --- | --- | --- |
| First lane read | 28 compute (27 with the read exchanged or console flow retried, 1 reading EXEC's first lane in one host wave), 7 vertex (EXEC's first lane in one host wave) | 4 compute |
| Guarded write | 6 pixel (a kept join now carries its value), 1 compute (lockstep) | 1 compute, 1 pixel, 1 vertex |
| Loop mask | 3 compute (retried with console flow) | none |
| 16-bit at byte 3 | 9 compute, 2 vertex | none |

After review of the first version (51 outputs changed): the one-host-wave route changed 8 more
(`cc41e8be7814d10f` and seven vertex programs), and 3 compute programs
(`39321a95223001ed`, `77360df21e12ea43`, `9fc111d3be79364f`) translate as on `dev` again: their
first lane read's value is written with no guard before it, now uniform, where the first version
asked for the read's own EXEC or the entry EXEC and exchanged it.

The compute program the guarded write sends to lockstep, `b5938a0a42c7ede0`, changed only at
133ee878: the kept value its lanes outside the guard now read is built from a scalar joined where
lanes part, which `dev`'s fast path refuses (fe551edf) for the exact lockstep form. On `dev` those
lanes read 0 and the join was never read.

The seven newly refused programs translated to a value the change shows can be wrong:

* **First lane read, four compute programs.** A first lane read not proven uniform needs the
  console's lanes, and they then stop at another limit.
  * `4e2edbd69fe414f1` and `f44473ebe75e0047`: "a title barrier not proved exactly once on every
    group path". This is the predication retry of the read in divergent code.
  * `d44aa4cdbfb7d229` and `d6a9a11ff71e32fc`: "a register joining a lane mask and data, read as
    data", with the console's lanes.
  * Before, each host half read its own first lane. That is exact only if the value is the same
    in both halves, which the translator cannot show.
* **Guarded write, three programs.** An EXEC-respecting read outside every guard on the chain
  reaches a kept value with no form. Before, those lanes read 0.
  * `compute_5fd877ee998f6c60`: "a carry-in from an untracked mask" ("a constant lane mask"
    before 133ee878).
  * `pixel_fe42de34222ba196`: "the first half of an interpolation".
  * `vertex_880dde2fefcb14b9`: "a lane mask read as data".

A first version of the loop-mask check refused ten more programs. Six read the gathered exit mask's
own bit, and four ballot a mask made after the loop. Both are right per lane, and all ten now
translate as on `dev`, with the same output.

## A half left from a first interpolation half

Guess (`emit/lower.rs`, the export of a half): a pixel program interpolates an f16 attribute (`v_interp_p1ll_f16` into a register, `v_interp_p2_f16` reading it), then writes one half of that register with `v_fma_mixlo_f16` or `v_fma_mixhi_f16`, and a compressed colour export (`exp ... compr`) sends both halves. The other half still holds part of the first half's partial f32 result, which the host never forms (it interpolates in one step), so these programs were refused as "the first half of an interpolation". That half is exported as 0: it is the low or high bits of a partial interpolation, no colour a program means, so the channel is one the target ignores or the title does not read. On the corpus of `dev` 61a3004b this translates 63 of the 85 pixel programs refused so; the other 22 carry such a register through a join, which still refuses.

## Wave index in bits 20-24 of the thread-group info SGPR (#67)

Guess (`emit/lower.rs`, `Input::GroupInfo`): the compute system SGPR `COMPUTE_PGM_RSRC2` bit 10 enables (`TG_SIZE`; see [native-host.md](native-host.md), "Thread-group info SGPR") placed the group's console wave count in bits 0-5 and the wave's index in bits 6-11 (RADV's pre-GFX10 reading), leaving bits 12-31 zero. Across the 48 translated compute programs in the 40,645-shader corpus that read `TG_SIZE`, the 47 Wave64 programs mask bits 6-11 (`s_and_b32 s, tg_size, 0xfc0`, giving `wave_id * 64` directly for `v_mbcnt_lo_u32_b32` / `v_mbcnt_hi_u32_b32`), whereas the Wave32 program `77e145c1726c0912` extracts the wave's 5-bit index in the group from GFX10's `TG_SIZE` field in bits 20-24 (`s_bfe_u32 s, tg_size, 0x00050014`) and combines `(wave_id << 5) | lane_id` (`v_mbcnt_lo_u32_b32`) to address per-thread LDS slots across `s_barrier`. `Input::GroupInfo` now writes the wave's index in bits 20-24 (`w << 20`) as well as bits 6-11 (`w << 6`), with the wave count in bits 0-5.

In the opening interior room, `77e145c1726c0912` (`8x8x1` threads, Wave32, two waves per group, `160x90` groups) is the Performance-mode TAA resolve: it stages a `10x10` neighbourhood tile (`100` texels) into LDS before `s_barrier`, with wave 0 writing slots `0..31` and `64..95` and wave 1 (`wave_id = 1`) writing slots `32..63` and `96..99`. With bits 20-24 zero, wave 1 read `wave_id = 0`, overwrote wave 0's LDS slots, and left `LDS[32..63]` and `LDS[96..99]` zero. Threads `26..33` (`8` of `64` pixels in every lit `8x8` tile) wrote `0.0` every frame (`zero_t26..33 = 1.000` across `6,021` lit tiles, against `0.002` for the other `56` threads), bleeding a fixed tile pattern and ~33 % luma loss (`0.0247 -> 0.0162`) into the TAA history (`TAA_WR:1.17` / `1.20`).

* **Metal value test:** `tile_wave_tests::wave32_group_info_bits_20_to_24_keep_two_waves_apart_in_lds` runs an `8x8x1` Wave32 compute group reading `TG_SIZE` bits 20-24, 6-10 and 0-5 plus `v_mbcnt_lo_u32_b32` across `s_barrier` in LDS (`[1000 + g*64 + tid, 1000 + g*64 + (63 - tid), (2 << 16) | (wave << 8) | wave]` for all `64` threads; fails without bits 20-24).
* **Corpus sweep (`64e8e366` -> `HEAD`, 40,645 distinct containers):** `38,084` translated, `2,561` refused, `0` regressions, `0` newly translated, `0` changed refusal reasons, and `48` changed outputs (every translated compute program reading `Input::GroupInfo`, including `77e145c1726c0912`).
* **In-game check** (28 November, M5 Pro 48 GB, Series S, `1280x720`, `BAREMETAL_RENDER_SCALE=1.0`, opening interior room): together with #43's unaligned typed-buffer views (`0x84c1dd2` `R16Uint` spatiotemporal noise read by `034d47fe13b9b33e` GTAO and `b47f609d97a8c806` GI/contact shadows, where GTAO wall shift-`(0, 0)` high-pass correlation fell from `+0.455..+0.570` to `-0.039..-0.007`), `77e145c1726c0912`'s `zero_t26..33` across lit `8x8` tiles fell from `1.000` (`6,021` tiles) to `0.000` (`9,427` tiles), TAA output luma matched its `RGBA16F` input (`0.0287 -> 0.0286`), and adjacent-frame high-pass correlation at shift `(0, 0)` fell from `+0.594..+0.936` (`rms` `0.0008..0.0233`) to `-0.007..+0.061` (`rms` `0.0001..0.0066`; presented swapchain `Hair` `rms` `0.0530 -> 0.0029`, `corr(0, 0)` `+0.892 -> +0.083`). The Fidelity-mode `df11dcd012cd7382` / `1702071f810bed34` path in #67 does not read `TG_SIZE` and remains open under #67.

## A swap of a lane mask and data by three `s_xor_b64` (#23, #54)

32-lane world lighting programs swap two SGPR pairs by three `s_xor_b64` where one dword of a pair is a lane mask
and the other data. The swap's last XOR was taken as a copy (`Lower::xor_copies`) only when no dword was a mask;
with the mask in the low dword the instruction was lowered as a mask write and the data dword came out with no
number, refused as "a lane mask read as data" where it was read. Now each dword of that XOR is what it gives back:
the data's dword its number (exact: `(a ^ b) ^ a = b`, `crate::structure::xored_back` requires the same SSA value),
the mask's dword the structure's mask, which already follows the swap. SCC is the console's, the whole 64-bit
result's: some lane of the mask, or the data dword non-zero. With the mask in the high dword nothing changes.

In the lit world (28 November, `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1 BAREMETAL_STALE_JOINS=1`), the
world bound 35 refused compute programs, 21 of them for this; all 21 translate with the change. On a 333-program
corpus of world compute programs (sweep with those switches): on `dev`, 102 to 143 translated, no regression, 21 more
now refused further on for a descriptor or constant buffer descriptor read as data (the stale-join shape of #91); on
the stale-joins branch #91, 204 to 299. 27 programs that translated before (on `dev`) translate to other bytes. Programs that translated before change DXIL bytes where they had the data dword without a number,
tolerated only where nothing live reads it: a non-effect instruction that read it gave no code and now does, a phi
edge proven dead or unread got `i32 0` and now gets the true value, a read edge went through `copied_number`, the
same value built elsewhere. A review traced each path: no live read changes value. Test:
`gfx_refusal_tests::a_pair_swap_of_a_mask_and_data_gives_the_data_back_as_a_number`.

**The data's read is a read (29 November).** That case read the value the swap gives back straight from
`Lower::vals`, round `Lower::get`, so a join read only there was never put in `read_phis`. `fill_phis` fills an
unread join's edges with what they hold, and an edge with no DXIL form with 0: a join of data and a descriptor dword
with no host value, swapped through a mask's register (the first XOR is a mask to the structure, so it does not read
the data), came out as 0 on that path, silently. It now reads through `Lower::i32_of`: the join is read and refused,
naming the dword ("a dword outside the descriptor"), as any read join with such an edge is. Test:
`gfx_refusal_tests::a_swap_giving_back_a_join_reads_the_join` (translated on the fast path without the fix; now
refused on the fast path and in lockstep; with a number written over the dword first, the join of two numbers
translates and, run in lockstep's paired form, every lane stores the path's 7). Sweeps against `dev`, `gh12` (333)
and `refused-world` (55), with `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`: nothing changes (151 and 17
compute programs translated, no regression, no output changed), so no program of either corpus reached that path
with an unread join.

## One scalar load of two descriptors read as data (#1)

The console compiler loads two adjacent image descriptors of a table with one `s_load_dwordx16`, then reads the second one's size bits as data (its dword 1, the load's dword 9). `Lower::load_use` mapped a load to the first descriptor that used it, so only dwords 0 to 7 got host values. Dword 9 was refused as "a descriptor's address or format read as data: a dword outside the descriptor". The table now holds, for each first dword of a load, the first descriptor the program uses there. `descriptor_data` rebuilds the fields of each (`Lower::descriptor_words`) at that descriptor's own dwords. A dword no descriptor covers is still refused as before.

Compute `7b38de48`, refused every frame in the dark room (273 dropped dispatches a run), writes 64^3 RGBA16F volumes that the room's full-screen material draws read. It now translates. Test: `lower::tests::a_load_of_two_image_descriptors_gives_each_its_own_size_fields`, which fails without the change.

Measured on 40,644 shaders (`cache40k`, the run's switches: paired waves, console compute, BVH builder), against `dev` 527d5961:
* 3 newly translated (compute: `317fb0e0`, `7b38de48`, `8561b131`), 0 regressions, 0 refused for another reason.
* 2,031 outputs changed (511 compute, 1,520 graphics). Each changed shader has a load that holds several descriptors: a probe found one in all 150 changed shaders tried, and in none of 200 unchanged ones. Before, the later descriptors' dwords had no value. These shaders translated anyway, so their output never read those dwords. The change builds those descriptors' size fields too (size queries, read-none), and nothing reads them. The host-side layout is the same in 147 of the 150. The other 3 now bind the view-address table, because their dword-0 descriptor's address words are built wherever the program reads that SGPR at all (`548dc5d4`: when a sibling at `first > 0` appeared earlier in `res.descriptors`, `load_use` previously visited only `first > 0` and skipped `first == 0`). That check predates this change and is coarse. The native host serves that table.
* Follow-up (#164): `descriptor_data` now scopes any `descriptor_words` error to that descriptor's own dwords (`first..first + 8` for an image, `first..first + 4` otherwise) instead of failing the whole load, so an unsupported sibling (such as a CBV used only by `s_buffer_load_dword`) no longer refuses a sibling SRV/UAV's size fields while reads of the failed descriptor's own dwords still report its refusal; `use_at` also filters `u32::from(first) < count` so a narrower load borrowing uses from a wider load at the same base does not build handles or size queries for descriptors past its count. Swept on 40,645 containers (`BAREMETAL_PAIRED_WAVES=1 BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_BVH_BUILDER=1`): 0 regressions, 0 changed outputs, 0 changed refusal reasons. Tests: `lower::tests::srv_size_field_beside_cbv_in_one_load_lowers`, `lower::tests::narrower_data_load_borrowing_wider_uses_skips_descriptors_past_its_count`.
* An image and a constant buffer in one `s_load_dwordx16` (29 November). The resource pass records a CBV read by `s_buffer_load_dword` as a resource used at that scalar load, so `load_use` lists it beside the image. Its `descriptor_words` failed ("a constant buffer's descriptor read as data"; since #11 it reads the CBV's words from the view address table) and, as above, only its own dwords took that refusal: the image's size fields still lower, and the scalar load's descriptor operand is never a read as data (only a `Lower::get` of the dword is). An earlier version of this fix on another branch (`725b8f2d`) built a later descriptor only when an instruction other than an image or buffer instruction read one of its dwords, and returned the first error. A `s_buffer_load` counted as such a reader, so that version would refuse this whole program; it was not ported, `dev`'s per-descriptor scoping already covers its program (`7b38de48`). Test: `lower::tests::image_size_field_beside_cbv_in_one_load_lowers`, which fails when the error is returned for the whole load.

## `ds_append` in lockstep's paired form (#1)

In lockstep's paired form (`BAREMETAL_PAIRED_WAVES=1`), one host wave of 32 threads holds a console wave of 64 lanes: lanes n and n + 32 in thread n. `ds_append` and `ds_consume` there were refused as "ds_append or ds_consume in a console wave the host splits". The paired form now lowers them as the console does (`Lower::paired_append`). It takes the ballots of both lanes' EXEC guards and counts the valid lanes. The first host thread with a valid lane, in either half, does one atomic add (or subtract) of that count at M0 plus the offset. Every valid lane gets the old value, read from that thread. Lanes outside the guard keep their register. The console wave is the host wave, so there is no exchange and no barrier.

Compute `785aac59`, refused every frame in the dark room (223 dropped dispatches a run), writes a 768x768 BGRA8 target that the room's G-buffer and shading draws read. It now translates. Test on Metal: `split_wave_tests::ds_append_in_a_block_each_wave_enters_differently_gives_each_lane_its_own_slot`. It uses a group of two console waves where wave 0 is whole and wave 1 keeps its lanes 0 to 35. Each lane stores the old value plus its `v_mbcnt` rank, so the 100 lanes take slots 0 to 99 once each, in lane order within a wave, in either wave order. Without the change it is refused.

Measured on 40,644 shaders (`cache40k`, the run's switches), against `dev` 527d5961: 5 newly translated (compute: `3884b262`, `785aac59`, `b550dc5b`, `bda8690d`, `db6479b6`), 0 outputs changed, 0 regressions.

Follow-up (from an earlier take of the same lowering, `olima34/refuse-ds-append`): the result now goes through the guarded write, each lane under its own guard, so the lanes outside it keep their register with the usual record of what they keep (`kept`, `kept_missing`), where it was a hand-made select written to every lane (which marked the register as written everywhere). GDS is refused, as in `ds_by_m0`. `here` and `mask_ok` are set as `inst` sets them, since the paired path does not go through it. Test without the GPU: `console_tests::a_paired_append_is_one_atomic_per_console_wave` runs the paired form in the test executor (now two lanes a thread, `run_paired`): a divergent append on lanes 0-39 of each wave, and a `ds_consume` at offset 4 on lanes 40-63, where no lower lane is valid and host thread 8 leads. Each case gives one atomic per console wave, its base in every valid lane and 7 kept in the others, in both wave orders. Sweeps (`BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`, against `dev` d23b1864): `gh12` (333) and the lit world's refused set (55) show 0 newly translated, 0 outputs changed and 0 regressions. `docs/native-host.md`, "LDS instructions addressed by M0", has no stale refusal on `dev` and is left as it is.

## Mesh programs: a waterfall over descriptors at an address passed in root constants (open, #11)

**Superseded in part (#11):** the pipelines' root signature (b500 one dword, flag 0x400), now carried into the graphics container, places the resource heap at user data 14 under the placement guess, the first reading below. Both programs now translate and their draws run; whether they draw pixels is open (#11).

Two G-buffer mesh programs (`6727d4b9c8c84c2f` with pixel `c1e97a61dd4cb575`, 37 draws a frame, and `7ac1c2d16849a749` with `df4fb703db09ab4a`, 26 a frame, in the prison-cell start) are refused as "a descriptor outside the heaps". They load per-instance records (80 bytes) through a waterfall loop: the first lane's byte offset (`(v & 0xfffff) << 5`) is added to s22, with the address's high dword the carry (`s_add_u32 lo, s22, off`, `s_add_u32 hi, 0, src_scc`). The loop loads four dwords there and makes them a raw view (clears the stride, scales the record count by it). s22 is user data 14, which no metadata record names (b500's root constants are one SGPR at 13), so the tracer takes the load as one from title memory (`MEMORY`) and lowering refuses it (`Lower::heap_index`). Two readings were tried and both are wrong, so the programs stay refused:

- *s22 is the resource heap* (inferring it from that carry the way `resource::infer_roots` infers heaps from a high dword of 0): the programs translated and their draws ran, but left no pixel in the G-buffer in a `BAREMETAL_DEBUG_PS=id` run, even with `BAREMETAL_DEBUG_DEPTH_ALWAYS` on them. The mesh programs with the same parameters that index the heap (`35d5616385a0a8f8`, `8bb976169533cb2f`, `6eedbc0771df10ab`) have it at user data 15.
- *s22 is b500's second dword, an address of an entry of the bound resource heap* (heap index = address less the heap's first entry, over 32, the host passing that first entry): the values the title sets say no. Logged at the draws (2026-11-29, Series X): the bound resource heap starts at title address `0x493a0000` with 1,245,184 entries (to `0x4b9a0000`). The title's b500 holds two dwords, e.g. `[0x38a50b87, 0x0331c870]` or `[0x38a500ae, 0x03d24d50]`, and at some draws only one (`[0x38a9568a]`). `0x0331c870` and `0x03d24d50` lie far below the heap and are 16-byte, not 32-byte, aligned.

So s22 most likely addresses descriptors (buffer V#s) the title keeps in memory of its own, outside any shader-visible heap. Translating that needs to know what is in title memory there (the host writes the title's descriptor memory on `Create*View`) and to read the descriptor's address and size from it (as `Source::BuiltMemory` does for descriptors built around a computed address, which mesh programs do not take: `resource::track_graphics`). Note also that most of the frame's mesh records are 0 when executions are recorded (`BAREMETAL_TRACE_RECORD_WRITERS=1`: 3,568 of 3,702), and three compute programs holding the record buffers are dropped as "a title barrier not proved exactly once on every group path" (`4e2edbd69fe414f1`, `898d9c1a5605ad81`, `f44473ebe75e0047`; #73), so these draws may have no groups in this scene until #73 lands either way.

## Intra-wave LDS in multi-wave wave64 compute groups and paired-form block fences (#232)

`split_wave_tests::a_per_lane_loop_sharing_lds_in_each_wave_of_a_group_runs_each_waves_trips` intermittently failed under GPU load on M5 Max (upper halves `32..63` and `96..127` keeping starting values, `64..95` reading `160, 259, 164, 265 ...`). Disassembling the converted Metal AIR showed that the test never reached `lower/paired.rs`: in `emit/lower.rs`, both `split_wave_barriers` and the `SPLIT_LDS` refusal were gated on `one_wave` (`lanes <= 64`). For a 128-lane wave64 group (`!one_wave`) with no other cross-half wave op, `emit_fast` accepted the program with `[128, 1, 1]` threads (four independent 32-lane SIMD-groups) and zero barriers (`refusal_of(&w, 128)` in the test passed `rsrc2 = 0`, so it had only checked `"LDS the program does not allocate"`). When SIMD-groups 1 and 3 ran to completion before SIMD-groups 0 and 2 started, `32..63` and `96..127` read `0` from unwritten partner slots while `64..95` read `96..127`'s initial values on both loop trips (`65 + 97 + 97 = 259`, `67 + 99 + 99 = 265`).

What changed:

- **Multi-wave intra-wave LDS check (`emit/lower.rs`, `emit/lower/predicate.rs`):** on `host32` (`wave32_host && native.wave64`) outside `paired`, `split_wave_barriers_in` and `SPLIT_LDS` now run for multi-wave groups (`lanes > 64`) as well, using `once_blocks | barrier_blocks` as the group-uniform barrier sites (`wave_blocks` remains for `one_wave`). Non-returning LDS atomics of the same commutative family (`ds_add_u32`/`ds_sub_u32`, `ds_and_b32`, `ds_or_b32`, `ds_xor_b32`, `ds_min_{i,u}32`, `ds_max_{i,u}32`) commute across host waves between `s_barrier`s without extra barriers (`e4a6014f583d79c2`). When `SPLIT_LDS` is refused on a multi-wave group, `lower_graphics_pruned` also routes it through `predicate` (`synchronized.rs`, with `buffer_atomic_umax` and `global_atomic_umax` added alongside `umin`) before `lockstep::retry` (`paired.rs`).
- **Paired-form block-entry LDS fence (`emit/lower.rs`, `emit/lower/paired.rs`):** `Lower::lds_last` was carried linearly across RPO blocks, so a loop body or join block starting with `ds_read` could omit its `@air.simdgroup.barrier` (`dx.op.barrier` mode `8`) when the preceding RPO block ended in a `ds_read` (`Some(false)`) even though a CFG predecessor or loop back-edge wrote LDS. Blocks with predecessors now start with `lds_last = Some(true)`, and `s_barrier` clears `lds_last` to `None` since its group barrier (`1 | 8`) already fences group-shared memory. Because `lockstep::retry` proves every IR block exit uniform across each console wave's 32-thread host SIMD-group (`structure::lockstep`, `divergent`, `split_branch`) and `lds_fence` is emitted in `paired_inst` outside `self.inst`'s per-lane `EXEC` guard, all 32 threads of the host SIMD-group always reach `@air.simdgroup.barrier` together even in console-divergent blocks.

Swept across all 40,645 kept containers (`BAREMETAL_PAIRED_WAVES=1`, against `dev` `61034a05`): 39,653 translated, 992 refused, **0 regressions**, 0 newly translated, 0 changed refusal reasons, and 97 changed compute outputs (0 graphics, all placement/path changes among already-translated shaders): 14 in `paired.rs`, 14 routed to `synchronized.rs`, and 69 with updated `split_wave_barriers_in` barrier placement (`61` multi-wave groups gaining `once_blocks | barrier_blocks` barriers and `8` one-wave groups eliding redundant barriers between commuting non-returning LDS atomics). Tests: `split_wave_tests::paired_lanes_of_one_thread_read_each_others_lds_after_one_lane_loops` (fails deterministically on Metal without the fix: `got[32..64] == [0; 32]`), `console_tests::multi_wave_divergent_lds_is_refused_on_the_fast_path_and_runs_in_paired_lockstep`, `console_tests::paired_lds_fences_a_join_read_after_an_else_read_and_clears_after_s_barrier`, `console_tests::commutative_non_returning_lds_atomics_between_barriers_keep_the_fast_path`, and `communicating_tests::acyclic_buffer_add_min_max_and_compare_exchange_are_per_lane_with_console_wide_results`.

### Memory scope of inserted split-wave barriers (#250)

The multi-wave split analysis added in #253 can reject the fast lowering when an LDS dependency needs a barrier in divergent code. The shader then retries through the synchronized schedule. That retry inserted LDS barriers with a UAV fence whenever the shader could write UAVs. In the house scene, the affected compute shader (`92298455bb30ed0e`) writes a 5×1 float texture read by tone mapping. An A/B changing only that shader's generated barrier scope restored the scene on the same save.

In the Metal Shader Converter's AIR for that shader, both variants have 130 thread-group barriers. Each barrier block lies on every entry-to-exit path and none lies on a cycle. In 109 sites, the combined DXIL fence becomes an execution-only rendezvous with a separate atomic fence. The LDS-only variant instead emits a thread-group-memory rendezvous at those sites. An independent Metal compiler check with synthetic `threadgroup_barrier` calls confirmed the AIR flag values 0 for execution-only, 2 for thread-group memory and 3 for combined thread-group and device memory. This shows a difference in how the converter lowers the memory fence. The exact visibility behavior of the separate atomic fence on the GPU is still unverified.

Only the synchronized schedule reached through the split-LDS refusal omits the UAV fence from its synthesized LDS barriers. Explicit console barriers, fast-path barriers, lockstep and schedules reached for other reasons retain their original scope. `only_the_split_lds_retry_uses_lds_only_schedule_fences` verifies both schedule modes and the explicit title barrier. The fast-path and lockstep fixtures check that their barriers still fence UAV memory.

### How the converter lowers combined barriers, and `BAREMETAL_BARRIER_FENCE` (#323)

A group barrier in a program that writes UAVs is emitted as `dx.op.barrier` mode `1|2|8` (group sync, a UAV fence at device scope, an LDS fence): the title's own `s_barrier`, lockstep's LDS barriers, the fast path's split-wave barriers, the console-flow halves barrier and the console schedule's barriers all go through `Lower::group_barrier`. Every other barrier the translator writes is LDS-only (`1|8`, the halves' exchanges) or a fence with no group sync (`8` in the paired form, `2|8` around the atomic locks).

**What the converter makes of it** (metal-irconverter 4.0.3, macOS 26.5.1; read with Homebrew `llvm-dis` 22 on the AIR bitcode inside the converted metallib; counts only, nothing from the corpus kept). `1|2|8` becomes `air.atomic.fence(7, 4, 3)` followed by `air.wg.barrier(0, 1)`, an execution-only rendezvous, at every site. Over every compute program of a local corpus (21,571 containers, 2,306 compute programs translated with the native host's options, the paired retry on), all 7,077 such sites, in 392 of the 679 programs with a group barrier, lower that way, each to one fence and one execution-only rendezvous. The other 50,941 rendezvous are `air.wg.barrier(2, 1)`, the thread-group memory flag: what `1|8` becomes (6,008 of 6,008 in a 1-in-9 sample, where the 548 `1|2|8` sites became 548 fences and execution-only rendezvous). Calibrated against Metal's own compiler (`xcrun metal` on synthetic kernels): the `wg.barrier` flags are 0 none, 2 thread-group and 3 thread-group and device memory; the fence's first argument is a mask of device (1), thread-group (2) and texture (4) memory, its second the order (0 relaxed, 5 seq_cst; 4 is presumably acq_rel), its third the scope (1 thread-group, 2 device, 4 SIMD-group; 3 not placed). So the thread-group memory fence is not dropped: it moves from the rendezvous into a fence just before it. In AIR the barrier call has unknown memory effects, so LLVM moves no access across it; what the GPU compiler does with flag 0 is what the tests below look at.

**On the GPU (M5 Max) no lost LDS ordering is reproduced.** `baremetal-gpu`'s `barrier_fence_tests` run a wave32 program of ours, groups of eight waves that arrive in turn (each spins in proportion to its index): each thread writes an LDS word and a UAV word, meets the group at an `s_barrier` and reads the next wave's words (`glc dlc` for the UAV), counting misses with UAV atomics. `a_title_barrier_orders_lds_and_uav_writes_across_the_waves_of_a_group` does it once (128 dispatches of 128 groups), `title_barriers_between_phases_order_lds_reads_and_the_next_writes` in 16 phases of write, barrier, read, barrier (the console schedule's shape; 64 dispatches). Both pass with every form, with 0 misses (the UAV check is not asserted for the LDS-only form, which has no UAV fence). The tests can fail: measured with an uncommitted local switch on the barrier's mode, with no rendezvous (mode `8`) both miss words, and with fences and no rendezvous (`2|8`, a fence and a SIMD-group barrier in AIR) the phase test misses about 9.7 million words; the `s_barrier` made an `s_nop` misses LDS and UAV words (`without_the_barrier_the_exchange_misses_words`, ignored: a race). With every form, the split-wave, synchronized, communicating, predicated and tile-wave GPU tests pass too (131 tests). Only 14 of them reach a barrier that fences UAVs (most store through `global_store`, a UAV write only in the console schedule), 5 of those through the split-LDS retry's schedule: those 5 pass with `combined` too, the form #313 replaced. Not shown: that UAV writes need the UAV fence here (the LDS-only form passes the UAV check too), or anything about the exposure shader's own barriers.

So #313's stated cause (the combined barrier loses LDS ordering) is not reproduced. Its fix changed two things at once: the rendezvous got the thread-group flag back, and the device fence went away. Which one restored the house scene is open.

**`BAREMETAL_BARRIER_FENCE`** (off by default; `Options::barrier_fence`, read by `native::shaders::options`, so part of the shader cache key; `--example sweep` reads it the same way) picks the form of those barriers for an A/B:

| Value | Barriers that fence LDS and UAVs | AIR |
|---|---|---|
| unset | `1\|2\|8`; `1\|8` in the schedule reached by the split-LDS retry (#313) | fence(7) + `wg.barrier(0)` |
| `combined` | `1\|2\|8` everywhere, the retry's too (as before #313) | fence(7) + `wg.barrier(0)` |
| `lds` | `1\|8` everywhere: no UAV fence | `wg.barrier(2)` |
| `split` | a UAV fence alone (`2`), then `1\|8` | fence(5) + `simdgroup.barrier(0)` + `wg.barrier(2)` |

Over the same corpus `split` converts the same 2,306 programs, with no execution-only rendezvous left and 58,018 rendezvous with the thread-group flag (50,941 + 7,077). It has 10,477 device fences, not 7,077: where the order-fence elision (`elide_order_fences`) drops a split-wave barrier it judges redundant, which the other forms lose whole, `split` keeps that barrier's lone `2`, a fence more but no rendezvous. `split` keeps the device fence before a rendezvous that keeps the thread-group flag, with no second rendezvous: run on the exposure shader `92298455bb30ed0e` at the house scene against `combined`, it tells the flag from the fence. Another value warns once and is ignored. Test: `emit::lower::tests::barrier_forms_change_only_the_barriers_that_fence_lds_and_uavs` (in the ordinary schedule and the retry's, each form replaces only the `1|2|8` barriers).

## Split-wave LDS: write after read and write after write (#254)

`split_wave_barriers_in` (the fast path's check for a console wave the host runs as two halves) added a group barrier only before a read of LDS that an earlier write had touched. The halves run one after the other between barriers, so a write that follows a read of the other half's address is a hazard too (the other half may read after the write lands), and so is a write after a write. The check now keeps a `Read` state between `Clean` and `Dirty`: a read after reads needs no barrier, any write after a read or a write does. As before, a conflict in group-uniform code gets a barrier, and one in divergent code refuses with `SPLIT_LDS`, which sends the program to a retry form. Test: `console_tests::split_wave_lds_writes_after_reads_and_writes_get_a_barrier` (write after read 1, write after write 1, read after read 0; the write-after-read case gives 0 on `dev`).

Swept on the kept corpus (21,598 containers, against `dev` 84d5eba0): 0 newly translated, 16 regressions and 156 changed outputs.

- **Regressions:** 16 programs translated before without the barrier they need, and their retry form now refuses: 10 with "a join of mismatched values" (#272) and 6 with "an s_barrier the console waves of a lockstep group may reach unevenly" (#273). A refusal was taken over a possibly wrong value (#5).
- **94 changed outputs keep their form**, and differ only in the number of split-wave barriers (the change in `dx.op.barrier` calls equals the change in split barriers, shader by shader). 39 fast-path programs and 32 console-flow programs gain barriers. 23 console-flow programs lose all their split barriers: their check now meets a conflict in divergent code and returns none, which the console flow allows, since it already places a group barrier before every LDS instruction when it runs as halves (`if self.console_cf && self.halves && !self.synchronized`). The barriers they lose were duplicates.
- **62 changed outputs take another form:** the fast path now refuses them with `SPLIT_LDS`, and they translate in a retry form that orders their LDS: 34 in the keep-lanes retry (`ir::keep_lanes_to_end`), 18 in the console schedule and 10 in the console flow. 59 have more barriers than before. 3 have fewer (the console schedule replaces scratch release barriers with its existing rendezvous).

The counts come from a local, uncommitted print of `written_calls("dx.op.barrier")` and the split-barrier set in both trees, with `BAREMETAL_TRACE_CONSOLE_FLOW=1` for the form.

## A root constant first read at a join (#272)

A root parameter's SGPR has no value until something reads it: the first read loads it, in the entry block (`user_at`). A join could be that first read and didn't load it. The title copies such a register away, clears it for a 64-bit address (`s_mov_b32 s11, s9`, `s_mov_b32 s9, 0`, a load through `s[8:9]`) and copies it back. Both edges of the join after that branch bring the input itself, and nothing reads it before. Lockstep's paired form found no value on those edges and refused the program with "a join of mismatched values". `fill_phis` now loads such an argument as any first read does. The load sits in the entry block, so it holds on every edge. Test: `console_tests::a_root_constant_first_read_past_a_join_is_loaded_there` (paired form, both arrival orders; refused with that reason without the change).

Swept on the kept corpus (21,598 containers, against #256's branch f2a7e225): 16 newly translated, 0 regressions, 0 changed outputs. The 16 are every program refused with this reason: the 10 that #256 sent to the paired form, and 6 that were already refused on `dev`.

## Compressed colour exports to integer targets (#13)

World pixel programs `cba42e6f40917fe3` (`integer_targets = 0b100`, `exp mrt2 ... compr`) and `134f45123d4ef042` (`integer_targets = 0b1`, `exp mrt0 ... compr`) pack 16-bit integer outputs with `v_cvt_pk_u16_u32` and export them with `compr`. `Lower::export` refused every compressed colour export whose target output element had `comp != 9` (`"a compressed export to an integer target"`), because the half unpack unconditionally called `legacyF16ToF32`.

`Lower::export` and `Lower::inst_reads_only_half` now accept compressed colour exports for DXIL integer output `ComponentType`s (`comp == 5` U32 unsigned, `comp == 4` I32 signed; today `Format::is_integer` and `Options::integer_targets` only produce `comp == 5`) alongside float (`comp == 9` F32): unsigned 16-bit halves are zero-extended (`And 0xFFFF` / `LShr 16`) and signed 16-bit halves are sign-extended (`Shl 16` + `AShr 16` / `AShr 16`), storing `.i32` without `legacyF16ToF32`.

Verified:
- Both `cba42e6f40917fe3` (`integer_targets = 0b100`) and `134f45123d4ef042` (`integer_targets = 0b1`) now translate and convert through Apple's Metal Shader Converter (11,888-byte and 14,104-byte metallibs).
- Full corpus sweep (40,648 containers, `BAREMETAL_PAIRED_WAVES=1`, default `integer_targets = 0`, against `dev` `a6949218`): 39,629 ok, 1,019 refused; **0 regressions, 0 changed outputs** (confirms the float path is unchanged; the integer path is exercised by the two world shaders above and the unit/Metal tests below).
- Tests: `baremetal-shader` `emit::export_tests::compressed_export_to_integer_targets_unpacks_16bit_integer_halves`, and real Metal GPU execution `baremetal-gpu` `native::tests::mesh_tests::a_pixel_program_writes_compressed_16bit_halves_to_integer_targets` (`Rgba16Float`, `Rgba16Uint`, and `R16Uint` targets rendered in one pass with bit-15 values `0x8123`/`0x8055` preserved).

## Pixel discard `s_cselect` / `s_cmov` using the discard lane mask (#13)

Many pixel programs follow a discard (`s_andn2_b64 s_live, s_live, s_killed`, matched by `Lanes::kills`) with `s_cselect_b64 exec, exec, 0` before `s_cbranch_scc0 .kill_exit`. `Lanes::masks_in_order` already rewrites the `s_andn2_b64` into a host `discard(s_killed)` while keeping `s_live` as the surviving+helper mask (`self.scc_lane[scc] = m`), so the closing `s_cbranch_scc0` takes `m` and keeps helper lanes in lockstep. `s_cselect`, `s_cmov`, and split 32-bit `SplitPair::Select` (`crates/baremetal-shader/src/structure.rs`) ignored `self.scc_lane` and created `Atom::Uniform(scc)` instead, which contradicted the branch, left a spurious guard on the fallthrough path, and forced lowering to read the live-lane mask `s_live` as data (refusing whenever `s_live` held lanes outside the narrowed branch's `EXEC`).

`Lanes::select_scc` now reuses `self.scc_lane[scc]` whenever `!self.lockstep` and `scc` was written by an instruction in `self.kills` (leaving non-discard `s_andn2_b64` selects on `Atom::Uniform(scc)` so wave-wide semantics are preserved).

Verified:
- Full corpus sweep (40,648 containers, against `dev` `5094c66b`): **+35 newly translated** (`39,649 -> 39,684` ok, `999 -> 964` refused: 26 `a lane mask holding lanes elsewhere read as data: not written by a scalar ALU instruction`, 6 `shifted on the host's lanes`, 3 `a program input`; all 35 are `Ps` programs with `s_cselect_b64 exec, exec, 0` after a discard), **0 regressions**, **0 refusal changes**, **110 changed outputs** (all 110 are `Ps` programs with the same post-discard `s_cselect_b64 exec, exec, 0` pattern where `dev` previously emitted a spurious ballot guard; **0 unexplained**). All **35/35** newly translated and **110/110** changed outputs convert cleanly through Apple's Metal Shader Converter (`145/145`).
- Tests: `structure::tests::discard_cselect_and_cmov_use_discard_lane_mask_instead_of_uniform_scc` (positive `s_cselect_b64` and `s_cmov_b64` plus negative non-discard `s_andn2_b64`), and `emit::export_tests::pixel_discard_cselect_exec_translates_without_reading_live_mask_as_data` (refused as `"a lane mask holding lanes elsewhere read as data: a program input"` without the fix).

## Constant-`EXEC` branches and wave-1 LDS count broadcasts in mesh programs (#13, #12)

Two-wave 128-lane mesh programs save a constant lane-0 mask (`s_mov_b64 exec, 1; s_mov_b64 s[8:9], exec`) and in wave 1's epilogue (after an `s_barrier` publishing wave 0's vertex and primitive counts to LDS) run `s_mov_b64 exec, s[8:9]; s_cbranch_execz`, then `v_mov_b32` of a constant address, `ds_read_b32`, and `v_readfirstlane_b32`. Two bugs compounded there on 32-lane hosts:

1. `Lanes::branch` (`crates/baremetal-shader/src/structure.rs`) lowered `s_cbranch_execz` as per-lane `not(exec)` even when `EXEC` held a directly-moved non-zero constant bitmask (not masked with entry `EXEC`). Lanes 1..63 branched around the wave-wide `v_readfirstlane_b32` writes — refusing 35 mesh programs (including live world programs `f89a0ef85ac9fbda` and `5b54d21b22f3c507`) as `"a lane mask read as data"` when `v_readfirstlane_b32` overwrote the saved mask register, and leaving lanes 1..63 with stale counts in thousands of already-translated mesh programs. `Lanes::nonzero_const_exec` now resolves `s_cbranch_execz` to `Bool::FALSE` and `s_cbranch_execnz` to `Bool::TRUE` for directly-moved non-zero constant bitmasks (leaving `s_and_saveexec_*` per-lane for partial waves), while per-instruction guards keep vector operations restricted to the mask's lanes.
2. In wave 1's branch (`once_blocks` is false, so `mesh_first_lane`'s group barrier cannot run), `v_readfirstlane_b32` fell back to host `waveReadLaneFirst`. On 32-lane Apple Silicon hosts, wave 1's upper half (lanes 96..127) read lane 96's unwritten VGPR instead of lane 64's `ds_read_b32` result (reproduced on Metal in `mesh_tests::a_two_wave_meshlet_reads_wave0_counts_behind_const_execz`: 328 lit pixels instead of 344, dropping primitives 96..99). `Lower` (`crates/baremetal-shader/src/emit/lower.rs`) now tracks constant `v_mov_b32` addresses (`guarded_const`) and guarded post-barrier `ds_read_b32` reads in LDS-write-free barrier phases (`lds_read_phase_clean`, `guarded_uniform`): using the constant address avoids out-of-bounds inactive-lane LDS loads and lets a matching `v_readfirstlane_b32` under the same guard take the uniform loaded word directly across both 32-lane halves without a wave op or group barrier.

Verified:
- Full corpus sweep (40,648 containers, against `dev` `5094c66b`): **35 newly translated** (39,649 -> 39,684 ok; 999 -> 964 refused; all 35 are wave64 128-lane mesh programs and all 35 convert cleanly via Apple MSC), **0 regressions**, **0 refusal changes**, **7,208 changed outputs** (all 7,208 accounted for: 6,911 mesh programs with both constant-`EXEC` branch and guarded post-barrier `ds_read_b32 -> v_readfirstlane_b32`, including 6 newly translated on `dev` by #279; 203 mesh programs with guarded post-barrier `ds_read_b32 -> v_readfirstlane_b32`; 34 mesh programs with guarded constant-address `ds_read_b32`; 49 compute programs with constant-`EXEC` branches; 11 compute programs with predicated/guarded constant-address `ds_read_b32`; all 60 changed compute + 40 sampled changed mesh programs verified 100/100 via Apple MSC).
- Tests: `structure::tests::nonzero_constant_exec_branch_is_not_per_lane`, `emit::graphics::tests::a_mesh_program_reading_first_lane_behind_a_constant_execz_branch_translates`, `emit::export_tests::guarded_post_barrier_lds_first_lane_read_in_wave_divergent_mesh_block_needs_no_wave_op` (including negative same-phase check), and real Metal GPU test `baremetal-gpu` `native::tests::mesh_tests::a_two_wave_meshlet_reads_wave0_counts_behind_const_execz` (344/344 lit pixels across 8 runs).

## 64-bit scalar ops on two 32-bit registers, and masks swapped in half by half (#12)

The title's programs sometimes work on two SGPRs at once with a 64-bit scalar op, where each dword is its own register. These rules follow the ISA's per-dword meaning of those ops, so they guess nothing about the console:

1. **A 32-lane program's `s_mov_b64`** (`structure::Lanes::pair_dword`). An example is `s_mov_b64 s[24:25], s[58:59]` moving a compare's mask beside a float, or two masks.
   - Each destination dword is a copy of the source's same dword, so a copied mask is that mask, as an `s_mov_b32` copy already was.
   - Before, `Lanes::sop` took only `_b32` ops in a 32-lane program, so such a dword was `Atom::Opaque`. A pixel program then refused it ("an opaque lane mask"), and a compute program rebuilt the mask's number by ballots and tested its own bit of it.
   - Only the move is taken. The bitwise 64-bit ops set SCC from both dwords, which a mask of one dword does not give (a-sheff's review, #339), and only the move was found in use across the 307 world-corpus programs the first form of the rule touched.
2. **Moving a mask and data by one `s_mov_b64`** (`Lower::sop`) in pixel, vertex and mesh programs.
   - The data dword is moved as data.
   - The mask dword is given no value, so it is read as a mask, as any other is, and never as a host ballot's number.
   - Before, with the mask in the low dword, the whole move was refused as a mask op, and the float became "a lane mask read as data".
3. **In compute, a 32-lane 64-bit scalar op that writes no EXEC** (`Lower::sop`, `console_move`).
   - Both dwords are worked out as numbers, and SCC is of both. With the console's lanes, a mask's number is the console's (a ballot on its lanes).
   - Before, such an op was refused whole once its low dword was a mask. Its dwords lost their numbers, and its SCC was the low dword's mask alone.
   - Without this, rule 1 regressed one world program (`1f55cd2d`). There, a pair of masks moved by `s_mov_b64` is swapped with VCC by three `s_xor_b64`, and the swapped high dword, a copy of a mask, is read only as a number.
4. **A wave64 mask moved into VCC half by half** (`Lanes::unwrap_half_step`): the low dword is moved by `s_mov_b32` and the high one swapped in by three `s_xor_b32`. The swap's last XOR gives back the dword swapped out (`structure::xored_back`), so it is followed as the move is.
5. **`Lower::left_bit`** evaluated a 64-bit op's high destination dword from the operands' low dword. It now reads the same dword: inline constants are sign-extended, and a literal's high dword is not known.

Swept on the 40,617-container world corpus against `dev` ecf0c5fe (paired waves on).

**50 newly translated, 0 regressions.** Refusals go from 503 to 453.
- 32 pixel programs refused as "an opaque lane mask": 21 through rule 1, 4 through rules 1 and 2, and 7 through rule 4.
- 15 pixel programs refused as "a lane-mask join of an untracked mask: a value the translation could not make": 13 through rule 1, 2 through rule 4.
- 2 compute programs refused as "a lane mask read as data", through rules 1 and 3 together: an `s_mov_b64` of a mask beside data that a swap of masks by `s_xor_b64` follows.
- 1 compute program refused as "a descriptor read only as data", through rule 1.

**2 now stop at another reason**, both pixel, through rule 4: from "a lane-mask join of an untracked mask: data, on the host's lanes" to "a lane mask read after a loop its lanes leave at different passes".

**350 outputs changed.** Each was attributed by sweeping with one change switched off; none comes from rule 5.

| programs | stage | rules | what changed |
|---:|---|---|---|
| 329 | compute | 1 and/or 3 (6 from rule 3 alone) | see below |
| 18 | pixel | 1 | a dword of an `s_mov_b64` read as a mask is now the source's mask, where it was an opaque number refused or tested per lane |
| 3 | pixel, vertex | 4 | the same, for a mask moved and swapped into VCC half by half |

In the 329 compute programs, a mask dword moved by `s_mov_b64` is read as the source's mask rather than as its own bit of a rebuilt ballot number, and a 64-bit op whose low dword is a mask now also gets each dword's number and SCC of both. The 6 compute programs changed by rule 3 alone hold `s_xor_b64` swaps of mask pairs only. Their dwords had no number before and were read only as masks, so they now get numbers as well.

Metal value tests check that these new forms give the console's results. That each changed output is the same computation as before is reasoned here, not tested: a ballot on the console's lanes is that mask's register value bit for bit, and a compare's mask holds 0 outside the EXEC it was made under, as the console's register does.

**Apple's converter:** the DXIL of all 400 programs newly translated or changed converts with `metal-shaderconverter`, with 0 failures.

**How the new programs translate.** Join fills were logged on both trees, and each arm the new programs use that base never reached was recorded.
- Most reach the edge whose value was missing through a now-tracked mask, or through the proof-based arms: unneeded edges, a lane function the structure knows, a uniform join's number.
- 12 of the 50 also reach the existing `no_mask_lane_on_edge` rule ([native-host.md](native-host.md), "Three more forms of a per-lane join", partly a guess), now that the other edges' masks are tracked. No new guess is made.
- `9fa6bb5d` (compute, "a descriptor read only as data" on base) translates because a now-tracked mask makes the edge that brought the descriptor dword unneeded.

**Loop check.** A mask dword given a number by rule 3 is read as that number before `Lower::left_loop_mask` runs. Probed over the 400 programs: 20 hold such a read where that check would refuse the mask, and all 20 did so on base too, so that is not this change (#12, reported there). The two programs newly translated through rule 3 have none.

Tests:
- `emit::gfx_refusal_tests::a_32_lane_pixel_program_moving_a_mask_and_data_at_once_translates` (fails without rule 1 or rule 2).
- `emit::gfx_refusal_tests::a_pixel_mask_moved_and_swapped_half_by_half_into_vcc_translates` (fails without rule 4).
- `structure::tests::a_32_lane_move_of_two_registers_copies_each_dword_and_bitwise_ops_stay_opaque`.
- On Metal, in `baremetal-gpu`:
  - `addr_tests::a_32_lane_pixel_program_moving_a_mask_and_data_at_once_is_drawn`, where each colour channel checks one dword;
  - `addr_tests::a_pixel_mask_moved_and_swapped_half_by_half_into_vcc_is_drawn` (pixel programs run as 32-lane host waves, so it checks that VCC is the compare's mask);
  - `split_wave_tests::a_32_lane_pair_of_masks_swapped_with_vcc_keeps_each_dword` (the shape of `1f55cd2d`, refused without rule 3);
  - `split_wave_tests::a_32_lane_scc_of_a_64_bit_op_on_a_mask_and_data_is_of_both_dwords` (in compute, `s_and_b64` and `s_not_b64` with a low dword of 0 and a high one that is not: SCC 1, as rule 3 works them out). It passes without this change too. Rule 1 takes only the move, so it never makes a bitwise op's low dword a mask, and in pixel programs such a dword read as a mask is refused today, so no test can read it there.
- Rule 5 has no test of its own and changes no output in the corpus.

## Paired form before the communicating schedule (#334)

A wave64 compute group of several console waves that the fast path refuses for LDS or a cross-half exchange in divergent code (`DIVERGENT_EXCHANGE`, `SPLIT_LDS`) can be taken two ways: round 3's communicating schedule, inside `emit_fast` (`lower/predicate.rs`, `lower/synchronized.rs`), or lockstep's paired form, tried only after `emit_fast` fails (`lockstep::retry`). So the schedule always won. It runs one console lane per host thread and makes each exchange between the two host halves of a console wave a group rendezvous (two barriers and a slot store and load per thread; `crates/baremetal-shader/docs/multi-wave-cost.md`). The paired form holds both halves in one host thread, so ballots and lane reads are its own host wave's operations, and only the title's `s_barrier`s are group barriers.

`emit_kept` now tries the paired form first for these programs (`paired_first`: compute, wave64, more than 64 threads, `paired_waves` on, round 3 not switched off, `lower::communicates` (round 3's own test), and **no atomic**: `lower::atomic` is a buffer, global or image atomic, or any LDS instruction other than a plain read, write, swizzle or permute, which covers LDS atomics such as `ds_add_u32` or `ds_max_u32` as well as `ds_append`/`ds_consume`, GWS and ordered count). That attempt runs `emit_fast` with `no_comm_waves` set and, when it is refused, `lockstep::retry` (the paired form) with the same options, and it takes nothing else: none of the rest of `emit_retried`'s chain (the per-lane scalar join shortcut, unrolled barrier loops, lockstep with barriers in group loops, #273). If both are refused, the program is translated by `emit_retried` with the options as given, exactly as before, so the schedule stays the fallback. Programs with atomics keep the schedule for now: no Metal test covers the paired form's atomics in a group of several console waves, and none of them was measured slow. `BAREMETAL_PAIRED_WAVES=0` and `BAREMETAL_NO_COMM_WAVES=1` keep their meaning, and both are part of the cache key as before.

Why the paired form is exact where it accepts a program (these are the checks it already makes for every program the schedule refuses, where it is the default retry, `shaders::paired_waves`):
- One console wave is one host SIMD group (`lower/paired.rs`): host lane `n` holds console lanes `n` and `n + 32`. Ballots, lane reads and first-lane reads are that SIMD group's own operations, so nothing crosses host waves.
- `structure::lockstep` makes every branch on a lane mask a test of the whole console-wave mask (the wide ballot), so the SIMD group follows one console program counter. EXEC stays a guard on each vector instruction. A branch it cannot make uniform is refused (`NOT_UNIFORM`).
- In the paired attempt a title `s_barrier` is accepted only in a block every thread reaches once (`once_blocks`): `GROUP_LOOPS` (#273) is off there. Otherwise the paired form refuses it (`UNEVEN_BARRIER`) and the program goes through `emit_retried` as before.
- LDS between console waves is ordered only by the title's own barriers, as on the console. Between the two lanes of one thread it is program order.
- Covered by: `split_wave_tests` (lane reads with a different EXEC per wave in groups of two and four waves, a ballot in a block one wave skips, per-lane loops sharing LDS with different trip counts per wave, the two lanes of a thread reading each other's LDS after one loops, `ds_append` per wave), the `console_tests` value emulators (`run_paired` against the schedule and the expected values), and the #273 loop tests.

- Measured before (dev 33606891, M4 Pro 48 GB, Series S, 1280x720, upscaler 6, 600 s on the newgame2 route, `BAREMETAL_PASS_TIMING=1 BAREMETAL_PASS_TIMING_BY_PROGRAM=1`, last 20 timing windows): compute `b0095eb50222e808`, a 16x16 LDS reduction with 9 title barriers and 22 first-lane reads, mostly behind `s_cbranch_execz`, ran once a frame at **10.86 ms a dispatch: 14.3% of all GPU time**. The next program was at 2.6%.
- Compute corpora, swept against `dev` 1bdb9cf2 (with #291 and #322), compute programs only, since the change gates on compute: r81 (2,763 programs) has **31** changed outputs and r57 (2,761) has **20** (1 in both). Neither has a regression or a newly refused program. Every changed output equals the one the same `dev` tree gives with `--no-comm-waves`. By construction it is `lockstep::retry`'s paired output, because the paired attempt returns nothing else that could differ from `dev`: an `emit_fast` success there is the fast path `dev` takes too. The changed programs use only plain LDS reads and writes (`ds_read*`, `ds_write*`, `ds_swizzle_b32`) and no atomics. In r81, 21 are acyclic and 10 have loops, with groups of 128 to 1,024 threads. The 4 programs the paired form refuses for an uneven `s_barrier` are unchanged, and so are the programs with atomics, LDS atomics included. The house scene's exposure program `92298455bb30ed0e` is not among them; its output is unchanged.
- After, headless, on the same route and switches with fresh copies, build a9b23fe8. Its output for `b0095eb50222e808` is the same as this rule's (fingerprint `261e96f09b8c17d8`). `b0095eb50222e808` drops out of the top 40 (each of its windows is under the 40th program's 9 ms), so it costs under ~0.4 ms a dispatch, against 10.86 ms. Total GPU time is 34.7 s against 36.6 s in the last 20 windows, last frame 2,298 against 2,179, 0 GPU errors, and the same refusals as `dev`. An earlier windowed A/B (build ea36d228, all 89 programs) showed the same picture as `dev` in matched scenes. Both runs translated cold, so the fps figures are approximate.
- Test (Metal): `split_wave_tests::a_group_sharing_lds_takes_the_paired_form_before_the_communicating_schedule`. In a group of four console waves sharing LDS across a title barrier and then reading a first lane behind an EXEC branch, the host's translation is the paired one, and both forms give the console's values. `split_wave_tests::a_group_sharing_lds_with_an_atomic_keeps_the_communicating_schedule`: the same program with a `ds_append`, and with a `ds_add_u32` (an LDS atomic that the earlier name test missed), keeps the schedule.

## Dead-edge precision for interpolation, descriptor, and mask joins (`Lower::dead_on_edge`, #13)

Pixel and compute programs often reuse a VGPR or SGPR across mutually exclusive branches: e.g. writing `v_interp_p1_f32` (the first half of an interpolation) on one arm, selecting away from that register on the arm's lanes with `v_cndmask_b32`, and overwriting the whole 32-bit VGPR with `v_mov_b32`, `v_cvt_f32_f16`, or a load before any lane on that arm reads it. `Lower::dead_on_edge` (`crates/baremetal-shader/src/emit/lower.rs`) previously failed to prove those incoming phi edges dead for five reasons:

1. **No forward lane-path conditions (VGPRs only):** it did not carry the incoming edge's `st.reach[pred]` / `st.exits[pred]` conditions, forward `LaneExit::Branch` conditions, or mask phis decided along forward edges (`Bools::atom_bool`), clearing path facts on back edges (`rpo[t] <= rpo[b]`). Lane-divergent path facts are restricted strictly to per-lane VGPRs (and cleared if a pure op taints an SGPR/SCC): wave-wide SGPRs/SCCs run both arms of a divergent branch on the console and keep an empty lane path so wave-level checks such as `SCALAR_LANE_JOIN` cannot prune the opposite arm.
2. **`v_cndmask_b32` treated both data operands as unconditionally read:** it now checks `src0` only where the select mask is false and `src1` only where it is true (after checking that the mask register itself is untainted).
3. **Synthetic kept-destination VGPR reads (`ir.rs`):** `ir.rs` adds every written VGPR to `inst.reads` for inactive lanes, so full 32-bit overwrites looked like reads of the stale VGPR. `Lower::writes_without_reading_dst` skips those synthetic destination entries for pure full-width overwrites (excluding SDWA, DPP, single-half 16-bit writes, `v_cvt_pk_u8_f32`, `v_fma_mix*`, `v_fmac*`/`v_mac*`/`v_dot*`/`v_pk_fmac*`, `v_swap*`, `v_writelane*`/`v_permlane*`/`v_movrel*`, `v_interp_p2*`, `_d16`, and partial/LDS/TFE/LWE loads, while allowing full 32-bit `v_cvt_f32_f16`). For guarded overwrites covering all lanes on `path`, the register is removed immediately when no cross-lane VGPR instruction (`DPP`, `v_readlane`, `ds_swizzle`, etc., cached in `cross_lane_vgprs`) reads it in the program, and otherwise kept with a `Bool::TRUE` sentinel so per-lane readers see it dead while cross-lane readers stay conservatively refused (#135).
4. **`src_scc` after uniform `s_cbranch_scc0`/`s_cbranch_scc1`:** `Lower::branch_known_scc` folds `Operand::Const(253)` (`src_scc`) to `0` or `1` when read in a single-predecessor block whose predecessor closed with `s_cbranch_scc0`/`s_cbranch_scc1` on that exact single-atom `Atom::Uniform(scc)` condition (leaving per-lane `scc_lane` branches untouched), and `Lower::konst` now also requires `st.guards[b][i].is_none()` and no VOP3 float modifiers on `v_mov_b32`.
5. **RPO worklist and BDD/guard fast paths:** switching `dead_on_edge` from DFS to an RPO-ordered `BTreeMap` worklist merges diamond joins before visiting them (preventing `visits`-cap blowups on diamond chains); `Bools::meet_in` (`crates/baremetal-shader/src/structure.rs`) resolves same-node contradictions and single non-constant OBDD nodes in 0 splits with bounded `meet_bounded` calls inside `dead_on_edge`, and `dead_on_edge` skips `touches` when `tainted` holds no scalar/mask values or the block's guard is unchanged.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache`, `-j 4`, against `dev` `1bdb9cf2`): **+60 newly translated** (`39,731 -> 39,791` ok, `917 -> 857` refused; total CPU time **-15.5%**, 424.2 s vs 514.4 s on `dev`), **0 regressions**, **4 refusal changes** (all 4 moved past `"a lane mask read as data"` to `"a descriptor read only as data"`), **58 changed outputs**. Newly translated breakdown: **22/22** `"the first half of an interpolation"` (100%, 0 remaining in the corpus, including live world `1e359a620e5eee2e`), **2/2** `"a lane mask holding lanes elsewhere read as data: shifted on the host's lanes"` (100%, 0 remaining), **12** `"a descriptor read only as data"`, **12** `"a lane mask read after a loop its lanes leave at different passes"`, and **12** `"a lane mask read as data"`.
- All **58/58 changed outputs accounted for** (`HostShader` metadata identical on 58/58, **0 unexplained**): 33 `Ps` avoid 7–8 `Stop::Retry` passes (`bad_len=0` on pass 1 instead of poisoning dead lane-mask phis); 10 `Ps` prove interpolation edges dead directly (`bad_len=0`, `kept_zero=0`) instead of retrying or using `#5`'s kept-zero fallback; 1 `Ps` (`5067d502a1b4ffb4`) translates on pass 1 without enabling `barycentrics`; 1 `Ms` (`9aae2e2d80abafe1`) drops from 5 to 3 `Stop::Retry` passes (`bad_len` 108 -> 97, `kept_zero` 36 -> 15, emitting real values instead of 21 silent zeros); and 13 `Cs` (8 `mask_dword`, 5 `copied_number`) prove SGPR phi edges unread purely via `branch_known_scc` on single-predecessor uniform `s_cbranch_scc0`/`s_cbranch_scc1` edges (empty lane path) followed by unguarded overwrites.
- Apple Metal Shader Converter: **60/60** newly translated and **58/58** changed outputs convert cleanly (**118/118**, `msc_fail=0`).
- Tests: `structure::tests::atom_bool_and_meet_bounded_shortcuts`, `emit::lower::tests::dead_on_edge_tracks_path_cndmask_full_overwrites_and_branch_scc`, `emit::lower::tests::scalar_written_in_divergent_then_and_read_in_else_triggers_scalar_lane_join`, `emit::export_tests::first_half_of_interpolation_skipped_by_cndmask_and_overwritten_translates`, and real Metal GPU value tests in `baremetal-gpu` `native::tests::stale_tests` (`dead_edge_cndmask_and_guarded_full_overwrite_produce_exact_values_on_metal`, `dead_edge_branch_known_scc_selects_clean_arm_on_metal`, `scalar_written_in_divergent_then_reaches_else_lanes_on_metal`).

## Wave-uniform VGPR compares in mesh programs (#13, #12)

GFX10 has no scalar floating-point unit or scalar image gather, so uniform float calculations (from CBV/SGPR loads and explicit-LOD read-only `image_gather4_lz` lookups on uniform coordinates) run in VGPRs before `v_cmp_*` + `s_and_b64 ..., exec` recovers a scalar boolean in `SCC` (for example `s_mul_i32 sN, 1.0, src_scc` or `s_cselect_b32`). `Lower::uniform_atom` rejected every VGPR operand (`Reg::V(_) => false`), leaving `SCC` unmodelled and refusing 54 wave64 vertex-as-mesh programs (`0417ed059965af63`, `013027be4fe0c149`, `535a4b6ec5a322f2`, `71fc1bdd14720e1a`, `cb6a7370f1e15445`, ...) as `"a lane mask read as data"`.

- **`Lower::uniform_atom_on`, `uniform_vgpr`, `uniform_scalar`, `uniform_operand`** (`crates/baremetal-shader/src/emit/lower.rs`): used by `uniform_and_exec` and `uniform_with_exec` (leaving `uniform_atom` unchanged for DPP). Accepts a `v_cmp_*`/`v_cmpx_*` compare (no DPP, no carry) whose VGPR operands are non-phi chains of allowlisted pure full-width 32-bit VALU ops (allowing full-dword SDWA `dst_sel == 6` and checking `v_fmac_f32`'s accumulator) and explicit-LOD read-only image gathers/samples (`image_gather4_lz`, `image_gather4_l`, `image_sample_lz`, `image_sample_l` with `!d16 && !tfe && !lwe && !cache.glc`) whose `EXEC`, block reach, and instruction guard all cover every lane reaching the compare's block (`st.reach[use_b]`, without narrowing to `EXEC`, so lanes outside a narrowed unbranched `EXEC` cannot read a stale per-lane VGPR value). Scalar operands unwrap `s_mov`, three-XOR swaps, and SGPR spill restores via `copy_of` and exclude lane masks as well as `v_readfirstlane_b32`/`v_readlane_b32`.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `1bdb9cf2`): **+54 newly translated** (`39,731 -> 39,785` ok, `917 -> 863` refused; all 54 are `FSPG` stage 0 vertex-as-mesh programs formerly refused as `"a lane mask read as data"`, disjoint from `#342`), **0 regressions**, **0 changed outputs**, **0 refusal changes**. All **54/54** newly translated outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `emit::graphics::tests::a_mesh_program_tests_a_compare_of_a_wave_uniform_vgpr_chain` (positive branched and unbranched full-EXEC chains plus negative per-lane VGPR, narrower-EXEC write, unbranched narrowed-EXEC write, and `v_readfirstlane_b32` counterexamples), and real Metal GPU execution `baremetal-gpu` `native::tests::mesh_tests::a_mesh_uniform_vgpr_compare_scales_output_via_src_scc_on_metal`.

## Uniform masks under disjunctive `EXEC` in mesh programs (#13, #12)

194 wave64 vertex-as-mesh programs (`015d08bce0d3db43`, `03586e84c9f68bf4`, `0d9b154f333fc74c`, ...) test a uniform compare's mask with `s_andn2_b64 s[..], exec, vcc; s_mov_b32 sN, src_scc; s_cmp_lg_i32 sN, 0; s_cbranch_scc0` inside a narrowed disjunctive `EXEC` of the form `exec = a & (!b | !u)` (where `a` and `b` are per-lane compares and `u` is a uniform scalar test) with `vcc = exec & uniform_cmp`. `Lower::uniform_with_exec` previously required `Bools::decides(&[(exec, true)], atom)` for every non-uniform atom in `support(m)`. Because `b` can be either false or true when `exec` holds (via `!u`), `decides` returned `None`, leaving SCC unmodelled and refusing the program as `"a lane mask read as data"`, even though `b` cancels out on every active lane of `EXEC`.

- **`Bools::agrees_on`** (`crates/baremetal-shader/src/structure.rs`): memoized OBDD check proving `exec => (m == m[fixed])` across every assignment to all atoms (bounded by `MAX_MEET`, returning `false` conservatively on budget exhaustion).
- **`Lower::uniform_with_exec`** (`crates/baremetal-shader/src/emit/lower.rs`): keeps the `decides` fast path when every non-uniform atom in `support(m)` is decided by `exec`; when `1..=4` non-uniform atoms remain undecided and `exec != Bool::FALSE`, checks assignments to those atoms and returns the first `fixed` proved exact by `Bools::agrees_on(exec, m, &fixed)` (still gated by the existing `uniform_with_exec` guess that `EXEC` is non-empty when reached).

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `1bdb9cf2`): **+194 newly translated** (`39,731 -> 39,925` ok, `917 -> 723` refused; all 194 are `FSPG` stage 0 vertex-as-mesh programs formerly refused as `"a lane mask read as data"`), **0 regressions**, **0 changed outputs**, **0 refusal changes**. All **194/194** newly translated outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `structure::tests::agrees_on_proves_uniform_equivalence_under_disjunctive_exec`, `emit::graphics::tests::a_mesh_program_tests_a_uniform_mask_under_a_disjunctive_exec` (fails on `dev` with `"a lane mask read as data"`), and real Metal GPU execution `baremetal-gpu` `native::tests::mesh_tests::a_mesh_uniform_mask_under_disjunctive_exec_branches_cleanly_on_metal` (checks all four `(sign(s8), bit0(s8))` combinations).

## Output stores follow their values (#181)

The export lowering (`Lower::export`) makes every channel's value first and then emits the
`storeOutput`, `storeVertexOutput` or `storePrimitiveOutput` calls of the export back to back. It
used to store each channel as soon as its value was made, so a float cast or a 16-bit conversion
of the next channel sat between two stores of one output. Apple's Metal Shader Converter gathers
the component stores of one output into a vector at the first of them, and the library it wrote
then used that later value before its definition: `metal-as` refuses such a module ("Instruction
does not dominate all uses"), and Metal's compiler failed on mesh programs whose outputs a pixel
stage reads. Only the order of instructions inside the export's block changes, so the DXIL of
most programs with exports differs byte for byte from before while what they compute does not.
Tests: `emit::export_tests` (the order, for pixel, vertex and mesh programs) and
`native::mesh_tests::a_converted_mesh_program_with_run_time_parameters_is_valid_ir` (a converted
mesh program listed with `metal-objdump` and assembled again with `metal-as`; skipped without the
converter or the Metal toolchain).

## Exact Wave64 pair lookups for selects and carry-ins (#13, #12)

Six Wave64 programs (five vertex-as-mesh `FSPG` stage 0: `0f2e7d548372d843`, `45e38a97f9068af1`, `a2372791cc7478bc`, `d329c7d2330782db`, `e529840c88de7d46`; one compute: `2e847f25346f9f21`) write a compare mask into a Wave64 SGPR pair (e.g. `v_cmp_* s[10:11]`), read it in `v_cndmask_b32` (and `v_add_co_ci_u32` in `2e847f25346f9f21`), and later overwrite the high dword and re-pair the low dword. `Lanes::finish` dropped every ambiguous low dword from `Structured::masks` and `Structured::other`, and `v_cndmask_b32`, `*_co_ci_u32`, and `selects_by_lane_set` looked up masks only by low dword, refusing all six as `"a select on an untracked mask"` (or `"a carry-in from an untracked mask"`).

- **`Structured::paired_other` & `Structured::mask_or_other`** (`crates/baremetal-shader/src/structure.rs`): keeps exact Wave64 `(lo, hi)` entries in `paired_masks` and `paired_other`; `mask_or_other` rejects any paired entry whose support references `Atom::Opaque(x) | Atom::Split(x) | Atom::Phi(x)` of an ambiguous low dword `x` (so lowering never calls `pair_high(x)` on an ambiguous low dword).
- **`selects_by_lane_set`, `v_cndmask_b32`, and `*_co_ci_u32`** (`crates/baremetal-shader/src/emit/lower.rs`): look up `(lo, hi)` via `st.mask_or_other(lo, hi)` using both halves of the Wave64 scalar pair.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `079c41ed`): **+6 newly translated** (`39,731 -> 39,737` ok, `917 -> 911` refused; clears all 6/6 `"a select on an untracked mask"` refusals to 0), **0 regressions**, **0 changed outputs**, **0 refusal changes**. All **6/6** newly translated outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `emit::gfx_refusal_tests::two_wave64_masks_sharing_a_low_dword_are_not_taken_for_each_other` (two constant pairs sharing `s10`, `v_cmp` pair in select + carry-in with later `s11` overwrite, and negative refusal for selecting on the re-paired `Atom::Split`), and real Metal GPU execution `baremetal-gpu` `native::tests::split_wave_tests::wave64_paired_masks_sharing_a_low_dword_select_and_carry_accurately_on_metal` (all 64 lanes verified on both programs).

## Spilling `src_scc` to a VGPR lane (`v_writelane_b32`, #13)

Three Wave64 mesh programs (`678ca6e4dc2733d9`, `54e78d3a40bf3c11`, `e2761c91f974a6b0`) spill `src_scc` (`Operand::Const(253)`) to a VGPR lane via `v_writelane_b32 vN, src_scc, lane` and restore it later with `v_readlane_b32`. Both `Lanes::spilled` (`crates/baremetal-shader/src/structure.rs`) and `Lower::spill_slot` (`crates/baremetal-shader/src/emit/lower.rs`) looked up `Operand::Const(c)` only in `resource::inline(c)` (which returns `None` for `253`), leaving the restore untracked so `v_readlane_b32` fell through to reading the spill VGPR per-lane (`"a VGPR of spilled SGPRs read per lane"`) or cross-lane (`"a cross-lane operation in a mesh shader"`).

- **`Lanes::spilled`** (`crates/baremetal-shader/src/structure.rs`): maps `Operand::Const(253)` to `Spilled::Value(inst.read(Reg::Scc)?)`, so single-path restores enter `st.restored` and zero-extend `Val::Bit` to `i32` via `i32_of`.
- **`Lower::spill_slot`** (`crates/baremetal-shader/src/emit/lower.rs`): maps `Operand::Const(253)` to `inst.read(Reg::Scc)`, zero-extending `Val::Bit` at the defining block's tail (or `self.cur` while still inside it) when `make` is set for multi-path spill joins.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `94acb3bf` / `a84366f5`): **+3 newly translated** (`40,145 -> 40,148` ok, `503 -> 500` refused: `678ca6e4dc2733d9` clearing **1/1** `"a VGPR of spilled SGPRs read per lane"` to 0, and `54e78d3a40bf3c11`, `e2761c91f974a6b0` clearing **2/2** `"a cross-lane operation in a mesh shader"` to 0), **0 regressions**, **0 refusal changes**, **23 changed outputs** (all **23/23** are Wave32 compute programs with `scc_writelane=2, scc_restored=2` that previously lowered the two `src_scc` spills via cross-lane `WaveReadLaneAt` and now resolve them directly through `st.restored`; `HostShader` metadata identical on 23/23, **0 unexplained**). All **26/26** (3 newly translated + 23 changed) convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `emit::graphics::tests::a_mesh_program_reads_back_spilled_src_scc_from_single_and_joined_paths`, and real Metal GPU execution `baremetal-gpu` `native::tests::mesh_tests::a_mesh_program_restores_spilled_src_scc_on_metal`.


## Single-half `s_not_b32` on Wave64 lane masks (#13, #12)

Two Wave64 compute programs (`0044833ae66f6413`, `3086c38965b5005e`) implement cross-half `ds_bpermute_b32` by computing `v_cmp_ge_u32 vcc, 31, vN`, inverting only the upper 32 lanes with `s_not_b32 vcc_hi, vcc_hi`, and masking `EXEC` with `s_andn2_b64 exec, s[8:9], vcc`. Because only one half was written by `s_not_b32`, `Lanes::split_wave64` returned `None` and emitted `Atom::Split(vcc_lo)`, refusing both programs as `"an opaque lane mask read with another high dword than its own"`.

- **`Lanes::not_half`, `Lanes::split_wave64`, and `Lanes::derives_mask`** (`crates/baremetal-shader/src/structure.rs`): when `split_pair(k)` does not match both halves, unwraps a single-half `s_not_b32` on `k.1` (or `k.0`) when `(k.0, src)` (or `(src, k.1)`) resolves via `try_known` to `(m, d)`, returning `m ^ Atom::Constant(0xFFFF_FFFF_0000_0000)` (or `m ^ Atom::Constant(0x0000_0000_FFFF_FFFF)`). On host-lane pixel shaders, non-quad-periodic `Atom::Constant` masks continue to be refused by `Lower::atom`.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `94acb3bf`): **+2 newly translated** (`40,145 -> 40,147` ok, `503 -> 501` refused: `0044833ae66f6413`, `3086c38965b5005e`, clearing all 2/2 `"an opaque lane mask read with another high dword than its own"` refusals to 0), **0 regressions**, **0 changed outputs**, **0 refusal changes**. Both (**2/2**) newly translated outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `structure::tests::single_half_not_resolves_wave64_mask`, and real 64-lane Metal GPU execution `baremetal-gpu` `native::tests::split_wave_tests::wave64_single_half_not_flips_only_that_half_on_metal`.


## Wave-uniform mask phis in mesh programs (#13, #12)

Six wave64 vertex-as-mesh programs (`07d71b5447491335`, `0cee05dd9aed1ef6`, `7498fea7b6159359`, `ab4f3b4377059500`, `cd42456d7b5f22b4`, `f14342bf45633406`) compute a wave-uniform lane mask along both arms of an acyclic uniform diamond (`s_cselect_b64 vcc, -1, 0` on one arm and `s_mov_b64 vcc, -1` on the other) and test the joined `Atom::Phi` mask with `s_and_b64 ..., vcc, exec` + `s_mul_i32 ..., 1.0, src_scc`. `Lower::uniform_atom` rejected every `Atom::Phi`, refusing all six as `"a lane mask read as data"`.

- **`Bools::share_uniform`** (`crates/baremetal-shader/src/structure.rs`): read-only memoized OBDD proof checking whether any wave-wide assignment to atoms matching `is_uniform` allows one lane to satisfy `a` and another lane (with possibly different non-uniform atoms) to satisfy `b` (conservatively returns `true` on `MAX_MEET` budget exhaustion).
- **`Lower::uniform_mask_atom` & `Lower::uniform_phi_join`** (`crates/baremetal-shader/src/emit/lower.rs`): used by `uniform_with_exec` alongside `uniform_atom_on(a, cur_ir)` at the top level (leaving `uniform_atom` unchanged for DPP and inside incoming phi recursion). Accepts an `Atom::Phi(v)` at an acyclic forward join (`!on_cycle(b)`, every reachable predecessor `q` has `rpo[q] < rpo[b] && !on_cycle(q)` with a `Jump(b)` or `Branch` into `b`) where no two predecessor edges can be taken simultaneously in one console wave (`!share_uniform` over non-`split_scc`, non-loop-defined `Atom::Uniform` atoms on Wave64), every Wave64 incoming high-dword phi argument equals `pair_high(lo)` and no instruction pairs `v` with a different high dword, and every incoming mask's support atoms are recursively non-loop-defined wave-uniform atoms (cycle-safe memoized recursion capped at 32 phis).

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `94acb3bf` / `ecf0c5fe`): **+6 newly translated** (`40,145 -> 40,151` ok, `503 -> 497` refused: `07d71b5447491335`, `0cee05dd9aed1ef6`, `7498fea7b6159359`, `ab4f3b4377059500`, `cd42456d7b5f22b4`, `f14342bf45633406`, all `FSPG` stage 0 vertex-as-mesh programs formerly refused as `"a lane mask read as data"`), **0 regressions**, **0 changed outputs**, **0 refusal changes**. All **6/6** newly translated outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `structure::tests::share_uniform_distinguishes_uniform_and_per_lane_joins`, `emit::graphics::tests::a_mesh_program_tests_a_uniform_mask_phi_at_a_uniform_join` (positive uniform diamond plus negative per-lane join, per-lane arm, split-wave `v_readfirstlane_b32` join, loop-enclosed `on_cycle` join, acyclic join fed by loop exits on a loop-defined SCC, and Wave64 rewritten `vcc_hi` before/after join counterexamples), and real Metal GPU execution `baremetal-gpu` `native::tests::mesh_tests::a_mesh_uniform_mask_phi_scales_output_on_metal`.


## Common dominating phi in `Lower::copy_leaf` (#13)

Four Wave64 mesh programs (`6f85a72819335f92`, `92543fca3c04c44c`, `cdd24d6936e160f5`, `fd85d9f076cf1f55`) join an earlier scalar phi `P` (with two distinct incoming edges) with a copy of `P` that a divergent arm spilled (`v_writelane_b32` / `v_readlane_b32`) and rotated through two chained three-XOR swaps (`s_xor_b64`) with lane masks. Because per-lane `Lanes` keeps the swapped copies in `st.masks` (protecting divergent scalar joins from per-lane phis), the swapped arm enters the join as `Val::Missing(LANE_MASK)` and relies on `Lower::copied_number` / `Lower::copy_leaf` to prove every incoming edge carries the same value. Previously, `copy_leaf` unconditionally expanded every phi it encountered, splitting the common earlier phi `P` into its own distinct inputs and returning `None` (refused as `"a lane mask read as data"`).

- **`Lower::copy_leaf`** (`crates/baremetal-shader/src/emit/lower.rs`): maintains the frontier of stripped (`copy_of*`) values and expands the latest-in-RPO phi first, stopping as soon as every path collapses to one surviving common root `root` whose defining block strictly precedes `phi` in RPO (`rpo[root_block] < rpo[phi_b]`).
- **`Lower::live_edges_from`** (`crates/baremetal-shader/src/emit/lower.rs`): when an incoming edge of a live phi holds `Val::Missing(_)` and `copy_leaf` resolves to an earlier phi `leaf`, pushes `(leaf, k)` onto the liveness worklist so `fill_phis` validates and populates `leaf`'s edges instead of defaulting an otherwise-unread `leaf` to `0`.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `94acb3bf` / `d44716a8`): **+4 newly translated** (`40,145 -> 40,149` ok, `503 -> 499` refused: `6f85a72819335f92`, `92543fca3c04c44c`, `cdd24d6936e160f5`, `fd85d9f076cf1f55`), **0 regressions**, **101 changed outputs** (`90 Cs`, `6 Ps`, `4 Ms`, `1 Vs`; `101/101` have byte-for-byte identical `HostShader` metadata under `sweep --show`, and resolve a `Val::Missing` join edge via `copied_number` to its real common earlier phi instead of falling through to a `0` placeholder or retrying), and **1 refusal-offset shift** (`6980d8d74cd62c61`, still `#11` `"a descriptor read only as data"`, `0x8d84 -> 0x9cd0`). Apple `metal-shaderconverter`: **105/105 ok, 0 failures** across all 4 newly translated and 101 changed shaders.
- Tests: `emit::graphics::tests::a_mesh_join_of_swapped_copies_of_an_earlier_phi_resolves_to_that_phi` (positive single-arm join to earlier phi, negative genuine two-value join, and positive/negative both-arms-missing `live_edges_from` validation), and real Metal GPU execution `baremetal-gpu` `native::tests::mesh_tests::a_mesh_join_of_swapped_copies_of_an_earlier_phi_preserves_value_on_metal`.


## Zero-allocation BDD implications and lazy SCC resolution in `Reg::Scc` phis (#13)

Four Wave32 compute programs (`288d43370f94f9e2`, `7ec122fc9eedf367`, `f7d86c9b85172fc5`, `fb515ca95d694c18`) were refused as `"lane conditions too large"` (`MAX_NODES = 1 << 21`), even though their diagrams after `Lanes::wrong_joins` fit below the limit (e.g. `574,972` nodes for `7ec122fc9eedf367` and `1,971,042` for `288d43370f94f9e2`). `Bools::implies` previously materialized `and(a, not(b))` into the shared node table, and `Bools::given` called `mk`, `not`, and `implies` twice per variable of `b`, allocating over 1.5M throwaway nodes in `Lanes::finish`. Once past structurization, all four reached a `Reg::Scc` phi joining an `s_and_saveexec_b32` mask-op SCC (recorded lazily in `Lower::mask_scc`) with an `s_cmp_eq_u32` SCC before `s_cbranch_scc1`; `Lower::get` materialized lazy SCC entries on demand, while `Lower::fill_phis` only checked `self.vals`, refusing the edge as `"a lane mask read as data"`.

- **Zero-allocation BDD queries (`crates/baremetal-shader/src/structure.rs`):** `Bools::implies` and `Bools::implies_not` walk both diagrams read-only with a `Seen<(Bool, Bool)>` cache without allocating any nodes; `Bools::decided_in` finds every variable of `b` forced by `known` in a single read-only DFS over `known` (using a difference array for skipped variables along satisfiable edges) before `Bools::given` restricts `b`; `Bools::and_not` / `Bools::or_not` fold `andn2`/`orn2`/`andn1`/`orn1` and `Lanes::edge` into a single `ite` without temporary `not` diagrams.
- **Lazy SCC resolution in `Lower::fill_phis` (`crates/baremetal-shader/src/emit/lower.rs`):** extracts `Lower::resolve_lazy_scc` (shared by `Lower::get` and `Lower::fill_phis`, emitting any `ZExt` at the defining block `at` rather than `self.cur`). Before filling data phis, `fill_phis` materializes pending `mask_scc`, `uniform_scc`, and `uniform_bits` entries on live, non-dead incoming edges of `Reg::Scc` phis at wave-uniform joins (`st.lockstep`, `console_cf`, or `uniform_join` with uniform-only predecessor reachability), refreshing `live_edges` if doing so reads an earlier phi. Divergent per-lane joins stay refused on the fast path so they retry in lockstep instead of letting inactive lanes observe the wrong edge's SCC.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `9a546075`): **+2 newly translated** (`40,151 -> 40,153` ok, `497 -> 495` refused: `7ec122fc9eedf367`, `f7d86c9b85172fc5`), **4/4 `"lane conditions too large"` -> 0** (`288d43370f94f9e2` and `fb515ca95d694c18` move past structurization and `0x3b4` to `0x458: "a hardware SGPR input"`), **0 regressions**, **10 changed outputs** (`0b6e985768705551`, `221925bf9ed4e06e`, `22f3f0f74693bff9`, `3792ca13ed1fe712`, `693d1d787d4a22eb`, `a41f0b553a07e79d`, `b285a996cdee2d3f`, `bd576bc12d105609`, `e02a4cbc06718eec`, `ffd9788ba9fec033` — all 10 Wave32 compute programs in the same family whose `lockstep::retry` previously failed on `PHI Scc` and fell back to `PER_LANE_SCALAR_JOINS`, now translating in exact console lockstep with identical `HostShader` metadata), and **-14.2%** sweep wall time (`467.2 s -> 400.7 s`). All **12/12** newly translated and changed outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `baremetal-shader` `structure::tests::implies_and_implies_not_match_truth_tables_without_allocating_nodes`, `structure::tests::given_and_decided_in_do_not_allocate_query_nodes`, `structure::tests::and_not_and_or_not_match_negated_ops_truth_tables`, `emit::gfx_refusal_tests::scc_phi_resolves_lazy_mask_scc_only_at_uniform_joins` (fails without the fix as `"a lane mask read as data"`), and real Metal GPU execution `baremetal-gpu` `native::tests::split_wave_tests::wave32_scc_phi_joining_saveexec_and_compare_runs_in_lockstep_on_metal` (fails without the fix; verifies all 32 lanes across all three runtime control-flow paths).


## High-dword lane masks in 32-lane `s_xor_b64` swaps (#13, #12)

Two 32-lane pixel programs (`ca94f147b0888b0d`, `d7a584ee8d34eb69`) swap a pair `(data_lo, mask_hi)` with another pair using three `s_xor_b64` instructions before moving the data dword through a follow-up `s_xor_b32` swap and float arithmetic. In `Lower::sop`, the `xor_copies` path previously handled mixed `(mask, data)` swaps only when the low dword was the mask (`self.is_mask(lo)`), falling through on `(data_lo, mask_hi)` swaps to XOR the high-dword mask as data; in pixel shaders (`MaskData::Host`), that refused the low-dword data as `"a lane mask read as data"`.
- **`Lower::sop`** (`crates/baremetal-shader/src/emit/lower.rs`): allows `xor_copies` to handle both `(mask_lo, data_hi)` and `(data_lo, mask_hi)` swaps in 32-lane programs (`!self.x.native.wave64`), assigning `Val::I32` to the data dword, `Val::Missing(LANE_MASK)` to the mask dword, and recording `self.mask_scc` with whichever dword holds the mask alongside the data dword (`(mask | data) != 0`).

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `640362c2`): **+2 newly translated** (`40,330 -> 40,332` ok, `318 -> 316` refused: `ca94f147b0888b0d`, `d7a584ee8d34eb69`, clearing the entire `"a lane mask read as data"` refusal bucket `2 -> 0`), **0 regressions**, **0 refusal changes**, and **178 changed outputs** (all 178 are 32-lane compute shaders whose `(data_lo, mask_hi)` `s_xor_b64` swaps previously emitted a ballot and double-XOR on the data dword and now copy the data dword directly via `xor_copies`; `HostShader` metadata is byte-for-byte identical on 178/178). All **180/180** newly translated and changed outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `emit::gfx_refusal_tests::a_wave32_pair_swap_with_mask_in_high_dword_gives_low_dword_data_back` (fails without the fix as `"a lane mask read as data"`), and real Metal GPU execution `baremetal-gpu` `native::tests::split_wave_tests::wave32_xor_swap_with_mask_in_high_dword_preserves_data_mask_and_scc_on_metal` (all 32 lanes verified across all four `(data == 0 / != 0) x (mask == 0 / != 0)` cases).

## Three-XOR mask swaps inside divergent-exit loops (`Lower::left_bit`) (#13, #12)

Two 32-lane pixel programs (`251feb56620919c3`, `96de7bdfcdbc5a60`) carry a lane mask across a loop whose lanes leave at different passes and swap it in-place with an unknown scalar SGPR inside the loop via three `s_xor_b32` instructions (`a ^= b; b ^= a; a ^= b`). `Lower::left_bit` previously evaluated `"s_xor"` strictly as `a.xor(c)` (`Unknown ^ Unknown = Unknown`), losing `LeftBit::Kept` on the recovered mask and refusing both programs as `"a lane mask read after a loop its lanes leave at different passes"`.

- **`Lower::left_bit`** (`crates/baremetal-shader/src/emit/lower.rs`): in the `"s_xor"` arm, checks `crate::structure::xored_back(inst, h, |x| self.def_inst(x))` first; when the second XOR of a three-XOR swap recovers an earlier SSA value `orig` (exact bitwise identity `(orig ^ u) ^ u == orig` on identical SSA value `u` in reducible SSA), recurses on `self.left_bit(orig, body, assumed, depth + 1)`. Non-`Kept` masks swapped the same way (e.g. `~EXEC`, `LeftBit::One`) keep their own `LeftBit` and stay refused.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `640362c2`): **+2 newly translated** (`40,330 -> 40,332` ok, `318 -> 316` refused: `251feb56620919c3`, `96de7bdfcdbc5a60`, clearing the entire `"a lane mask read after a loop its lanes leave at different passes"` bucket `2 -> 0`), **0 regressions**, **0 changed outputs**, **0 refusal changes**. Both (**2/2**) newly translated outputs convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `emit::lower::tests::a_mask_swapped_by_three_xors_in_a_loop_its_lanes_leave_apart_keeps_its_left_bit` (positive `Kept` swap and negative `~EXEC` `One` counterexample) and real Metal GPU execution `baremetal-gpu` `native::tests::split_wave_tests::wave64_xor_swapped_loop_mask_read_after_exit_runs_on_metal` (128 lanes / 2 Wave64 waves on the fast path across 3 dynamic scalar `flag` values).

## Lockstep `WaveIsFirstLane` non-zero `EXEC` branch proof (#13)

Two 32-lane compute programs (`288d43370f94f9e2`, `fb515ca95d694c18`, both `[8, 4, 1]` = 32 threads; unblocked from `"lane conditions too large"` by #390) begin in `B0` with the compiler's `WaveIsFirstLane()` prologue: `s74 = exec_lo; exec_lo = s_wqm_b32(exec_lo); v6 = v_mbcnt_lo_u32_b32(-1, 0); s0 = s_and_b32(s74, exec_lo); s1 = s_ff1_i32_b32(s0); v_cmpx_eq_i32 exec_lo, s1, v6; s_cbranch_execz B2`, then initialize `s3` (an undeclared hardware SGPR below `user_data 4`) only in `B1` and join `PHI S(3) = [INPUT S(3), B1's s3]` at `B2`. Because `lockstep::branches` lowers `s_cbranch_execz` into `s_cmp_eq_u32 exec_lo, 0; s_cbranch_scc1 B2`, `structure::lockstep` kept the skip edge `B0 -> B2` live, causing both programs to refuse at `0x458` as `"a hardware SGPR input"`.

- **`Lanes::nonzero_first_lane_cmp_scc` & `Lanes::nonzero_first_lane_mask`** (`crates/baremetal-shader/src/structure.rs`): in `Lanes::branch` under `self.lockstep`, when `s_cbranch_scc{0,1}` tests an `s_cmp_{eq,lg}_u{32,64}` (or `_i32`) against constant `0` of a mask written by `v_cmpx_eq_{i,u}32` / `v_cmp_eq_{i,u}32` comparing `s_ff1_i32_b{32,64}(M)` against the hardware lane index (`v_mbcnt_lo_u32_b32(-1, 0)` on Wave32; `v_mbcnt_hi_u32_b32(-1, v_mbcnt_lo_u32_b32(-1, 0))` on Wave64), folds the compare to `false` (`== 0`) / `true` (`!= 0`) whenever `!p.thread_counts` (so every launched wave has `entry_exec != 0`), `entry_exec ⊆ M` (`mask_covers_entry` via `s_mov`/`s_wqm`/`s_and`/`s_or`), `M ⊆ e_prev` (`mask_subset`), and `e_prev ⊆ lane_exec`. Under those conditions `k = ctz(M)` is an active lane of `e_prev` with `lane_id[k] == k`, so bit `k` is guaranteed set and the mask is never zero. Disabled under `p.thread_counts = true`, where a multi-wave dispatch can launch a wave with `entry_exec == 0`.

Verified:
- Full corpus sweep (40,648 containers, `--no-cache -j 4`, against `dev` `c7d4bdda` (after #390)): **+2 newly translated** on top of #390 (`288d43370f94f9e2`, `fb515ca95d694c18`, moving from `0x458: "a hardware SGPR input"` to `ok`, clearing all 4/4 former `"lane conditions too large"` programs to `ok`), **0 regressions**, **0 refusal changes**, and **7 changed outputs** beyond #390 (`6` Wave32 `[8, 4, 1]` compute programs `1250dc0656b3c091`, `188b5d8dc29f2a14`, `534b3645dd344ab2`, `6a38c37009898c65`, `813783478ebb80e6`, `c0fb3abb461b27ed` with the same `B0` `WaveIsFirstLane` prologue, plus `1` Wave64 `[64, 1, 1]` compute program `caf96a3229145fa6` with `B322` `WaveIsFirstLane`; `7/7` have byte-for-byte identical `HostShader` metadata). All **9/9** newly translated and changed shaders convert cleanly through Apple's Metal Shader Converter (`msc_fail=0`).
- Tests: `emit::lockstep::tests::lockstep_proves_first_active_lane_branch_nonzero` (Wave32 `execz`/`execnz`, Wave64 `v_mbcnt_lo`+`v_mbcnt_hi`, plus negative `thread_counts = true`, non-entry compare mask `M`, narrowed `e_prev`, and narrowed `v_mbcnt` `EXEC` counterexamples), and real Metal GPU execution `baremetal-gpu` `native::tests::split_wave_tests::wave32_first_lane_branch_eliminates_uninitialized_sgpr_edge_on_metal` (32 lanes across 3 dynamic `flag` values; fails without the fix as `"a hardware SGPR input"`).

## The 267 programs still refused after #632, by reason (#11, #12, #13, #2)

Corpus of 21,589 containers, `main` f0657bb4 plus the carried-heap inference (`native-host.md`, "Compute programs that index the heap themselves"): 21,322 translate, 267 are refused. What each reason needs, from instrumented local builds (not in the tree):

- **"a descriptor read only as data" (179: 175 wave32 compute, 4 pixel).** Every one is a join where one edge brings a sampler or view dword left in a register the console compiler reuses, mostly as a lane-mask variable it updates with `(m & ~exec) | (c & exec)`. With `BAREMETAL_STALE_JOINS=1` (the guess) 173 translate, so nothing else stops them. The exact walk (`Lower::dead_on_edge_with`, last retry) stops first, over all failing joins of the 179, at a non-mask read of the dword (`v_fma_f32` 195, `v_cndmask_b32` 173, `v_mov_b32` 133, `v_subrev_f32` 113, `v_mul_f32` 101), at stale bits reaching EXEC (`s_and_b32` 137, `s_and_saveexec_b32` 96), at its visit cap (75) and at branches (65). A trial that follows the dword through VALU arithmetic into VGPRs, as it follows scalar work, translates none of them: the taint reaches EXEC through `s_and_saveexec_b32`, the address of a load (`buffer_load_format_xyz ... idxen`, `image_sample_lz` coordinates) or the visit cap. Example: `00f20444a03e513f`, join 0x7518, `s99` is dword 3 of the sampler loaded at 0x737c on one edge; it is carried as a mask through nested regions and read at 0xa35c (`v_cndmask_b32 v58, 0, 1.0, s99`), whose result 0xa37c selects by `s57`. A proof needs lane facts that survive loop back edges and the merges of those regions. The host cannot give the dword's value instead: a title descriptor slot holds the host's view record, not the console's words, and a sampler's console words were never made (`CreateSamplerX` gives the description, not the hardware encoding).
- **"a lane mask holding lanes elsewhere read as data: not written by a scalar ALU instruction" (26 pixel).** 24 translate with `BAREMETAL_STALE_JOINS=1`: the same joins as above, reached on a retry.
- **"a lane-mask join of an untracked mask: data, on the host's lanes" (47: 30 mesh, 17 pixel, all wave64).** Data meets a mask at a join and is read as a mask after it: a constant-buffer dword at a uniform join in the pixel programs (`s_buffer_load_*`), a table address on the edge that skips a region with no lane in it in the mesh programs (`98dca9b3ce58b9e3`: `s10` from 0x68, edge 0x18c to 0xfdc, read as a mask at 0x10c8). The lane's bit of the data needs the console lane a host thread is, which a pixel thread does not know, or a proof that no lane reads it.
- **"a lane-mask join of an untracked mask: a value the translation could not make" (6 mesh, wave64).** An EXEC mask spilled to `v127` lanes and read back per lane (`a2217fcc62753463` at 0x3188, `3bd616200f156efe` at 0x2f88): "a VGPR of spilled SGPRs read per lane" without console lanes.
- **"a descriptor outside the heaps" (4 mesh).** The G-buffer record loads at user data 14 (see "Mesh programs: a waterfall over descriptors at an address passed in root constants").
- **"an s_barrier the console waves of a lockstep group may reach unevenly" (5 compute, wave64).** The loop around the second barrier runs `(n + 1023) >> 10` times, `n` a `v_readfirstlane_b32` of a `buffer_load_dword` with no `offen` or `idxen` (one address for every lane and wave) after the first barrier. `group_split` takes only scalar loads as alike. The same program writes that address (thread 0, after the loop), and with `n` 0 it gets there with no barrier after its read, so another wave could read the new value: alike holds only through what the value is (0 again), not through an order of barriers.

## Wave64 mesh masks restored from scalar copies (#11)

Two paths can spill different SGPR copies of the same mask to the same VGPR
slot. The mesh translator retries an unmade mask join and follows each slot's
incoming `s_mov` copies to one SSA definition. The proof requires the definition
to execute at most once. Each dword of a Wave64 mask must resolve on its own.
`BAREMETAL_PROVE_MESH_SPILL_COPIES=0` disables the retry.

The remaining linked mirror mesh refusal has incoming scalar data instead
of a second copy. Its pixel stage reads `TEXCOORD4.y`, so pruning that channel
cannot skip the join. The join must be resolved before Metal output fitting.

## Guessed vertex stages: trailing root constants

Guessed vertex metadata gives only the first SGPR of the final root constant block. Extend the block through consecutive scalar inputs. Stop at the first gap or the next inferred parameter. This keeps the draw's strand record index and width constants in the vertex shader's user data. Set `BAREMETAL_GUESS_VERTEX_CONSTANT_TAIL=0` to restore the previous layout. The switch is part of the translation cache key. Test: `a_guessed_vertex_program_binds_its_trailing_draw_constants`.
