# Native macOS host

These frozen notes are organized by topic. The links in this index preserve the original section addresses. Files of the old Windows host are at the tag `last-windows-host`.

This is the design and status of the host that runs baremetal on macOS with no Wine: a macOS process that maps the title's x86-64 PE image itself, binds its imports to `baremetal-hle`, and runs it. The title's code is lifted ahead of time and runs as recompiled arm64 code in an arm64 macOS process (Rosetta support was removed in #196). The recompiler plugs into the same host interfaces, and the Metal backend runs behind `baremetal-gpu`.

See [switch documentation](switches/) for individual switch entries.

- [Native host platform and loader](native-host-platform.md)
- [Native GPU host and submission](native-host-gpu.md)
- [Native shader translation](native-host-shaders.md)
- [Native textures and descriptors](native-host-textures.md)
- [Native rendering and lighting](native-host-rendering.md)
- [Native host diagnostics and performance](native-host-diagnostics.md)

<a name="macos-setup-and-launcher-paths"></a>

[macOS setup and launcher paths](native-host-platform.md#macos-setup-and-launcher-paths)

<a name="status"></a>

[Status](native-host-platform.md#status)

<a name="function-pointers-we-hand-to-title-code-and-title-pointers-we-call"></a>

[Function pointers we hand to title code, and title pointers we call](native-host-platform.md#function-pointers-we-hand-to-title-code-and-title-pointers-we-call)

<a name="which-win32-apis-the-loader-and-hle-depend-on"></a>

[Which Win32 APIs the loader and HLE depend on](native-host-platform.md#which-win32-apis-the-loader-and-hle-depend-on)

<a name="memory"></a>

[Memory](native-host-platform.md#memory)

<a name="threads-and-synchronisation"></a>

[Threads and synchronisation](native-host-platform.md#threads-and-synchronisation)

<a name="files"></a>

[Files](native-host-platform.md#files)

<a name="exceptions-seh-and-vectored-handlers"></a>

[Exceptions: SEH and vectored handlers](native-host-platform.md#exceptions-seh-and-vectored-handlers)

<a name="tls"></a>

[TLS](native-host-platform.md#tls)

<a name="time"></a>

[Time](native-host-platform.md#time)

<a name="not-in-these-groups-still-needed"></a>

[Not in these groups, still needed](native-host-platform.md#not-in-these-groups-still-needed)

<a name="the-platform-seam"></a>

[The platform seam](native-host-platform.md#the-platform-seam)

<a name="interfaces-for-the-metal-backend"></a>

[Interfaces for the Metal backend](native-host-gpu.md#interfaces-for-the-metal-backend)

<a name="interfaces-for-the-recompiler"></a>

A buffer or image descriptor whose dwords are not one load's consecutive dwords, though one of
them is loaded, was refused as "a descriptor changed after loading" (34 compute programs in the
story-load log of issue #123). The forms the translator reads stay as they were (a descriptor made
raw for byte accesses, `made_raw`). Any other is now refused naming the first dword that is not the
load's next one and what made it (`Tracer::changed`), after that text and a colon: "dword N is a
constant", "comes from another load or place in it", "masked or merged (s_and, s_or, s_bfi...)",
"added to (s_add, s_sub...)", "shifted, multiplied or extracted (s_lshl, s_mul, s_bfe...)",
"chosen by a select or a join", "is a program input" or "computed otherwise". Nothing new is
lowered: the next tester log tells which forms to lower (a V# base address moved by an offset in
dwords 0 and 1, the record count in dword 2, per the RDNA2 ISA's buffer resource layout).
One form is lowered: a buffer descriptor loaded whole except dword 1, which is the loaded dword 1
ANDed with a constant that clears the whole stride and nothing else (bits 16-29 cleared; the base
address bits 0-15 and the swizzle bits 30-31 kept; a partial clear may leave a stride, so it stays
refused), as in a real run's `s_and_b32` with 0xc000ffff, for a buffer access that
is not typed (`Tracer::stride_cleared`). With stride 0 the address is the base plus the offsets,
index × stride adding nothing (RDNA2 ISA 8.1.5): the access reads the loaded view raw and drops its
index (`Resources::unstrided`). Guess: the bounds stay the host view's size, which is the console's
when the title's V# checks raw bounds in bytes (OOB_SELECT 3 without swizzle: offset + payload >
num_records, in bytes with stride 0, ISA tables 33 and 35); OOB_SELECT 0 would put every access out
of range, and OOB_SELECT 1 would check the index against num_records on the console, a check the
dropped index no longer makes here. Typed accesses and other masks stay refused.
`addr_tests::a_descriptor_with_its_stride_cleared_reads_the_view_raw_on_the_gpu` (`baremetal-gpu`)
reads a structured view (16-byte elements) by index and offset on Metal: each lane gets dword
`lane`, not `lane × 4 + lane`.
`pipeline::changed_descriptor_tests` (`baremetal-gpu`) checks the refusal on the native host's own
path: the container made from the title's pieces, the host's options.
A mask or merge by a scalar ALU instruction names it and its constant operands (for a 64-bit one,
the half the dword is), for example "dword 1 masked or merged (s_and_b32 with 0x3fffffff)", or
"with computed values" when none is constant: a real run's 78 refusals at dword 1 (base address
bits 47:32, stride, swizzle in a buffer V#, RDNA2 ISA 8.1.5) need the exact form. These texts are
made at run time; refusals are `&'static str`, so each distinct one is kept for the program's life
(`resource::interned`).

Three forms, grouped from the game's dumped containers (an HDR-lighting run and a prologue
run):

* **"dword 0 computed otherwise" was no descriptor edit** (461 dumped containers, all the guessed
  pixel shaders of the HDR lighting chain). They are wave32 programs (`s_and_saveexec_b32`,
  `exec_lo`, `vcc_hi` as a spare SGPR) that also move the VCC pair as a 64-bit SGPR pair
  (`s_mov_b64 vcc, s[82:83]`). The wave-size inference took that move as a sure wave64 sign, so
  the program was built as wave64, a `v_cmp_* s[15:16]` wrote a 64-bit lane mask over s16, and the
  descriptor in `s[16:19]` read the mask. A 64-bit SOP naming VCC is now a weak wave64 sign
  (`graphics::infer_wave64`; one naming EXEC stays a strong one); with a wave32-only instruction
  the program is wave32. Guess: a wave64 program never uses the wave32-only instructions.
* **A descriptor made raw before a typed load that names its own format**
  (`tbuffer_load_format_*`, 961 dumped compute containers, "dword 1 masked or merged (s_and_b32 with
  0xc000ffff)"): the same made-raw words as above, read by bytes. That load is lowered as a format
  read of the raw view by bytes anyway, so the loaded view serves it. `buffer_load_format_*`, which
  reads the view's elements in the descriptor's format, stays refused: the cleared stride would
  change which element an offset names.
* The third form, a dword swapped into another register by three `s_xor` (about 150 of each
  dump), is lowered on main by `Tracer::xor_undone` (below).

## Known limits of this slice

- Only x86-64 hosts run title code; `native::image` also builds and tests on arm64.
- `host_posix` (kernel32 side) is a few dozen functions, enough for the probe, not a title; the C runtime is complete enough for a title that links it dynamically.
- `VirtualQuery` reports as `AllocationBase` the image or the region of ours (`VirtualAlloc`, `XMemVirtualAlloc`) holding the address, as `XMemVirtualQuery` does; only other memory gets the Mach region's base, which is where a run of one protection starts.
- `VirtualAlloc` reserves 64 KiB granules at 64 KiB boundaries (also for `MEM_COMMIT` alone with no address, as Windows does); `VirtualFree(MEM_RELEASE)` takes a base from `VirtualAlloc` only.
- `VirtualFree(MEM_DECOMMIT)` decommits the pages holding any byte of the range, and with size 0 the rest of the region (all of it from the base), as Windows does. A range that is not inside one region `VirtualAlloc` or `XMemVirtualAlloc` made fails with `ERROR_INVALID_ADDRESS`: it used to decommit whatever the host had there, and size 0 decommitted nothing.
- `VirtualFree(MEM_RELEASE)` of `XMemVirtualAlloc` memory, or of a range `XMemMapPhysicalPages` mapped into, gives its physical-page views back too (`xmem_posix::forget_physical`, as `XMemFreeDefault` does). It used to give back only the address space, so the freed pool stayed in the GPU's pool table and the aliases at an address the next allocation was given: two memories at one title address (issue #15).
- `VirtualFree(MEM_DECOMMIT)` over physical-page views (`XMemVirtualAlloc`'s pool backing, `XMemMapPhysicalPages`) keeps the views and makes them no access, instead of decommitting them (`xmem_physical::decommit`); the rest of the range is decommitted as before. Decommitting put anonymous pages in place of the pool's while the views and the GPU's pool table still showed the pool, so after a recommit the title wrote one memory and the GPU and aliases read another (issue #15). Windows only promises that a recommitted page reads zeros, so a page is zeroed when it is `XMemVirtualAlloc`'s pool backing and no other address shows it: no one else can read it. Other pages keep their bytes, since a page shown at other addresses (aliases, `map_alias`) is still read there, and pages `XMemAllocatePhysicalPages` made outlive their mappings (the title may map them again). Guess: the console keeps those pages' contents too; what it does is unknown, and `BAREMETAL_TRACE_OWNERS` names such a decommit. Zeroing touches every page it zeroes, also those never written.
- File calls (`CreateFileW` and the rest, `host_posix::files::win32_error`) report host errors as Windows does, from one table shared with other callers (`win32_errors::code`, the UCRT's `_dosmaperr` read backwards): `EMFILE` and `ENFILE` are `ERROR_TOO_MANY_OPEN_FILES`, `EBADF` `ERROR_INVALID_HANDLE`, `ENOMEM` `ERROR_NOT_ENOUGH_MEMORY`, `EXDEV` `ERROR_NOT_SAME_DEVICE`, `EINVAL` `ERROR_INVALID_PARAMETER`, `ENOSPC` `ERROR_DISK_FULL`, and as before `ENOENT` (`ERROR_PATH_NOT_FOUND` when the parent folder is missing too), `EACCES`, `EEXIST` and `ENOTEMPTY`. Any other host error is still `ERROR_ACCESS_DENIED`; those above used to be too.
- `FindFirstFile*` and `_findfirst*` match a pattern as Windows matches long names: it is first rewritten as kernel32 does (trailing dots and spaces dropped; a `.` before `*` or `?` may match the end of the name; every `?` matches one character, or none at a `.` or the end; a `*` before dropped dots stops at the name's last `.`), so `*.*` lists every file, `name.*` finds `name` too, and `*.` lists names without an extension. `<`, `>` and `"` in a pattern are those DOS wildcards. Checked against the long-name results of Wine's `test_FindFirstFile_wildcards` table, which runs on Windows too: the only differences are names Windows also matches by their 8.3 short names, which the host has none of.
- TLS images must be registered before the threads that use them; thread notices go to every registered image on every title thread.
- A `PagePool::map` over an existing mapping replaces it silently on macOS.
- `XMemMapPhysicalPages`, its scatter form and the GPU's `map_alias` map only over a region `VirtualAlloc` or `XMemVirtualAlloc` made, over views of ours, or over free address space (`xmem_physical::may_map`). Anything else there (the host's heap, a library, a stack) was replaced silently by the `VM_FLAGS_OVERWRITE` mapping; now the call fails, with one warning per run.
- The relocated-image test picks a free address and maps there a moment later; another thread could take it in between (it has not).
- The probe's `.tls` handling is hand-written (`_tls_used`, `_tls_start`, `_tls_end`), since it links no CRT. A real MinGW or MSVC title brings its own.

## Constant operands of packed 16-bit instructions

`v_pk_fmac_f16` (VOP2, no `op_sel`) with a constant source was refused ("a constant operand of v_pk_fmac_f16"). It now reads the constant as the 32-bit value its two halves come from, as the VOP3P path (`packed_src`) already did: an inline float constant is its f16 in the low half and 0 in the high one, an integer inline constant its sign-extended 32 bits, a literal its own two halves. Source: LLVM's assembler, not AMD's ISA text, which does not say: `llvm-mc -mcpu=gfx1030` (LLVM 23) encodes `0x3c00` as the inline constant `1.0` but needs a literal for `0x3c003c00`, and `0xffffffff` as `-1` but `0xffff` as a literal. The Windows GPU test `packed_fmac_reads_constant_halves` checks the translation on the host, not the console's result.

## Root signatures without a host `d3d12.dll`

`D3D12SerializeRootSignature`, its versioned form and `D3D12CreateRootSignatureDeserializer` call the host's `d3d12.dll` when there is one (Windows). On macOS `baremetal-gpu/src/rootser.rs` does both in Rust: it writes `RTS0` blobs (versions 1.0 and 1.1) and reads them back, bare or as the `RTS0` part of a DXBC container, into an `ID3D12RootSignatureDeserializer` whose description lives as long as the object. A malformed blob (truncated, an offset or count outside the blob, more than 4096 parameters or 2048 static samplers, a version other than 1 or 2, a parameter type above 4) gives `E_INVALIDARG` and no object. The AMD FidelityFX upscaler deserializes its root signatures at the first world frame (29 calls in testers' logs, which used to fail with `E_NOTIMPL`).

Guess: a 1.1 blob is returned as the 1.0 description, its range and root descriptor flags dropped, which is believed to be what Microsoft's 1.0 deserializer does. The Windows test `we_read_the_hosts_blobs_as_it_does` has Microsoft's serializer write 1.0 and 1.1 blobs, compares Microsoft's reader and ours on them, and settles it. Microsoft's blobs are DXBC containers with an `RTS0` part, which ours reads by the same path; our serializer writes a bare `RTS0`, which only our reader is given. The container parse rules (header fields, declared total, part bounds, duplicate fourccs) are pinned by `dxbc::tests` in `baremetal-shader`.

Further forms are taken at a join of several edges (27 November; met in the title's compute passes around its HDR scene colour, 1280x720, and its shadow pass). The console compiler reuses mask registers for descriptors and constants on paths the lanes leave by, so a join often holds data on an edge whose lanes never read it. `Lower::unneeded_edges` finds those (join, edge) pairs as a greatest fixpoint, once per program: every instruction reading the join is an AND or NAND with EXEC (or an `s_orn2` by EXEC) in the join's block with no lane of the edge in that EXEC as the edge brings it (their bits of the result are 0, or 1, whatever the join holds), and every later join taking it is on an edge those lanes do not take from the block, or is in the set itself (a nested if's else part writes the register again before any read; a loop passes it round), propagated backward by a dependency worklist with memoized `(block, pred, succ)` reachability so deep SGPR phi chains in large pixel programs do not re-evaluate `bools.meet` quadratically (`io::PrimMaskUses` likewise indexes SSA uses once across entry SGPR checks). Such an edge brings any bit. A first version searched this recursively to a fixed depth, which went exponential (9 s to minutes a program, time that feeds the watchdog); the fixpoint takes well under a second. A join argument no mask tracks but the structure knows as a lane function without opaque or quad atoms (a constant moved before the edge, `s_cselect` of -1 and 0 by SCC, a loop join that resolved) is each lane's bit of that function, unless another edge of the join brings a mask that may differ from it in a lane of this edge (`Lower::mask_differs_on_edge`): the console wave runs every path some lane takes, so where that edge's block ran the register holds its mask for the skipping lanes too (a constant 5 or 0 on the skip edge of an if whose body copies the saved EXEC: those lanes read 1 on the console; a back edge, from a block the join dominates, is left out, as its block runs after those lanes have gone on). Where the skip edge brings a join made in its own block (an if's then part writes the register and this edge skips the else part), that join is an atom the structure knows nothing of, so where the atom alone does not show the two agree, each edge into that block is weighed for its own lanes: the then lanes against what the then part wrote, the others against what they brought, and lanes brought a value not known differ wherever there are any. Without this the check refused 104 pixel programs whose then part writes -1 and whose else part sets the bits of the lanes outside it (`s_orn2` by EXEC), which read 1 either way (`lower::tests::a_then_parts_constant_on_the_else_skip_edge_is_weighed_for_its_own_lanes`, with the refusal of 5 against the saved EXEC beside it). Known gap: the older rule for a constant of every lane or none on the host's lanes (`s_mov_b64 s, -1`) has no such check, so a constant 0 there is still taken as the skipping lanes' bit (the ignored test `lower::tests::a_skip_edge_constant_of_no_lane_is_not_the_bit_either`). The check was tried on it and taken off: it refused pixel programs translated rightly for long (a loop with a per-lane break whose mask is only ORed with EXEC at the counter's exit, as `pixel_0313649a` at 0x5b8, where the lanes that broke early are in no such EXEC), which the structure cannot prove without knowing a loop's passes. The first version lacked this check and translated that case wrongly, which the Windows-only `synthetic_tests::a_compare_mask_joined_with_data_on_the_skip_edge_is_0_there` caught in CI; `lower::tests::a_skip_edge_constant_is_not_the_bit_where_the_arm_keeps_the_skipping_lanes` is the same case on every host, inside a uniform loop's body besides. With these the HDR pass (`5f8b2e3b`), the small pass beside it, the two indirect passes and the shadow pass's wave32 program translate offline; the shadow pass's wave64 program stops at LDS in a split wave instead. A run on 27 November with the first rules had the HDR target go from 8 draws a frame and black to about 60 draws, lit over 0.2 to 0.4% of the image (max up to 5,800): still dim, as the G-buffer before it is mostly black and 240-odd forward draws into it are refused. The rules were found with an adviser's study of those programs. Tests (`baremetal-gpu`, Metal), in `split_wave_tests`: the positives `data_joined_into_a_mask_seen_only_anded_off_at_a_later_join_is_not_needed`, `data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed`, `a_mask_join_read_by_two_ands_with_execs_its_skipping_lanes_are_not_in_is_theirs_at_zero`, `a_mask_a_uniform_loop_carries_round_anded_off_is_not_needed`, `data_joined_with_a_mask_nanded_with_exec_is_set_for_lanes_outside_it`, `a_mask_selected_by_scc_is_scc_for_every_lane`, `a_mask_selected_by_scc_joined_with_data_nanded_with_exec_is_each_lanes_bit`, `a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them`, `a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes`, `a_mask_anded_with_an_exec_its_skipping_lanes_are_not_in_is_theirs_at_zero`; and negatives that must stay refused (reads by `s_or` or `s_xor` with EXEC, a select of an address by SCC).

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

## Bring-up diagnostics (native path)

`BAREMETAL_TRACE_FORMATS=1` logs each DXGI format the title uses that the native host's format
table (`native::descriptors::format`) does not map, with its count (at 1, 10, 100 ...). A shader
view in such a format is refused (`descriptors::texture_view`), so nothing is bound in its place;
before that it fell back to the texture's own format, which is how a stencil view once read depth.
A view that names no format at all still takes its texture's, which is what D3D12 means by it.
This list should be empty or explained.

Off by default, environment variables of the host process. The native host's switches that draws and submissions check are read once, at their first check (`env_set!`, and `BAREMETAL_TRACE_CONTENT`'s options), so setting one after the process started has no effect:

- `BAREMETAL_COUNT_GREEN=1`: each presented frame has nine pixels copied out after it is drawn (`baremetal_metal::present`); a frame whose pixels are mostly pure green (zero YCbCr planes, a movie frame sampled blank) is counted. Once a second stderr gets `present pacing t=<s> presents=<n> longest_ms=<gap> green=<n> partly_green=<n> green_total=<n>`: presents in that second, the longest gap between two, and green frames. Costs one small blit a frame.
- `BAREMETAL_STATS_HUD=1` shows the window title's game FPS in the [macOS stats overlay](native-host-2.md#macos-stats-overlay).
- `BAREMETAL_TITLE_QOS=0|frame|all`: on macOS, opt-in `QOS_CLASS_USER_INTERACTIVE` promotion (#29; default `0`/`off`, `frame` promotes `title-main` and `queue::present`, `all`/`1` promotes `CreateThread` workers too; [native-host-2.md](native-host-2.md#game-mode-bundle-hud-commit-and-opt-in-title-qos-29)).
- `BAREMETAL_BUFFER_FAST=0`, `BAREMETAL_TABLE_CLEAN=0`, `BAREMETAL_MIRROR_BATCH=0`, `BAREMETAL_LIST_LOCAL=0`, `BAREMETAL_LIST_BINDS_LOCAL=0`, `BAREMETAL_SYNC_PROBES_OFFLOCK=0`, `BAREMETAL_TIMER_IDLE=0`: disable the second host-lock pass's buffer path, clean-table checks, copy batching, local list locking, list-local heap/table/reset/pipeline binds, unlocked texture probes, and idle timer check (`BAREMETAL_MIRROR_CACHE_LIMIT=N` bounds snapshots, default 8,192; read once, no logging; [Host-lock second pass](host-lock-second-pass.md)).
- `BAREMETAL_FOLLOW_POOL_VIEWS=0`: heap buffer views one pool run holds are not followed when the title maps other pool pages under them (the state before upstream's #513; entries in bound tables are still mirrored again through their pool-generation stamp). For A/B runs of the cost of the follow pass. Read at initialization, no logging.
- `BAREMETAL_DENSE_ENTRIES=0`, `BAREMETAL_RECORD_LOADS=0`: disable the third host-lock pass (dense per-entry heap state, quick buffer mirrors and the Metal ownership slab; plain loads of descriptor records). Read at initialization, no logging. [Host-lock third pass](host-lock-third-pass.md) documents the invariants, the new frame-time counters (`miss_empty`, `miss_foreign`, `miss_dead_view`, `miss_unregistered`, `mirror_quick`, `record_loads`, `region_queries`, `hold_mirror`, `hold_fence`, `hold_resource`, `timer_pump`, `timer_fences`), the CPU benchmarks and the risks.
- `BAREMETAL_MIRROR_CACHE=0`: disable the native host's bounded descriptor-content cache for A/B runs. Restores decoding, resource/pool resolution and view lookup for each changed slot, including the original per-handle table-mirror path. The shared stamp storage and Metal residency optimization remain active. Default: cache enabled; this switch adds no logging. Compare identical world-frame windows with `BAREMETAL_TRACE_FRAME_TIME=1`.
- `BAREMETAL_TRACE_PIPELINE_SKIPS=<first present>,<count>` (macOS, off by default): log `pipeline skips since previous present` once per present in the inclusive window (presents start at 1). For first-world comparisons, trace from before the expected world entry. Adjacent lines' `graphics_recorded_total` and `graphics_encoded_total` deltas locate the jump in graphics work in each run. Both totals include mesh records. For draw, mesh and compute separately, the fields count work dropped because shader translation was pending, Metal compilation was pending, or the pipeline was refused. A direct request adds one. Indirect work adds the requested maximum record count because the GPU has not evaluated its count buffer. The trace covers the locked path and published pipeline cache hits. It counts pipeline refusals and deferrals ahead of encoding. Target, binding, topology and debug-policy drops have their existing diagnostics. Counts near concurrent presents can move by one interval. Compare equivalent scene windows across runs, with the same cache state and pipeline settings.
- `BAREMETAL_TRACE_FRAME_TIME=1`: on macOS, one warning starting `frame time:` at the end of every `glue::present`, with `key=value` fields since the previous present (the first interval starts at the switch's first check). Times are milliseconds with one decimal; counts are integers. `wall` is the interval length; `lock_held`, `lock_wait` (summed over all waiting threads), `lock_takes`, and `lock_max_hold` describe `TITLE`, with holds split into `hold_submit`, `hold_sync` (texture sync jobs/apply), `hold_timer`, `hold_list`, and `hold_other`. `submits`, `order_wait`, and `sync_prepare` describe submission ordering and texture preparation outside `TITLE`; `pump`/`pumps`, `execute`/`executes`, `prep`/`cmds` (all input commands, including drops), `mirror`/`mirrors`, `remirror`/`remirrors` (table checks, including their mirror calls), `refresh_spans`, `twin`, and `backend` locate host CPU work, with the rest of a submission (`NativeHost::execute`) under `released` (pools let go), `follow` (`follow_title_pages`), `build` (the kept commands grouped into passes) and, inside it, `resident` (`make_resident`). `mirror_same` counts already current mirrors; `mirror_cached` counts replayed content-cache snapshots (raw mirrors and lazy typed promotions); `stamp_revalidated` counts successful key-version checks after an unrelated resource change, shared by slots naming the same cached view. `mirror_buffer`, `mirror_typed`, `mirror_image`, `mirror_sampler`, and `mirror_null` count actual Metal heap entry writes by kind, including internal buffer tables and release clears; identical entries are excluded, a typed view that falls back to a raw buffer counts as a buffer, and zero-length buffers count as null. `view_made`/`view_cached` count creation/cache hits in `create_texture_view` and `texbuf_made`/`texbuf_cached` count texture-buffer views in `write_typed_buffer`; `entry_same` counts identical backend entries skipped. `set_commits`/`set_commit` count/time every heap residency-set commit, including creation, membership changes, the retirement limit and destruction (not the separate pool set); unchanged membership skips the commit. `set_adds`/`set_removes` count actual heap-set `addAllocation`/`removeAllocation` calls, including the heap buffer addition at creation but excluding destruction's `removeAllAllocations`. `safe_reads`/`safe_read` count/time table scans and device-mirror record reads, including per-record fallback reads. Table mirrors reuse the scanned bytes and completed stamp check; their `mirror` time covers entry preparation/replay. Direct device mirrors also include heap lookup and the record read. `device_mirrors`/`device_mirror` count/time `glue::mirror`, including its lock wait; `realize` times its `texture_placed`, `texture_created`, and `realize` calls inside the lock. `cbs` counts buffers committed by `submit_passes`, including split pieces; `passes_compute`, `passes_render`, `passes_blit`, and `passes_clear` count attempted passes by kind, with rectangular clears under clear and full attachment clears under render. `dispatches` and `draws` count Metal commands actually encoded, including indirect gate dispatches. `enc_compute`, `enc_render`, and `enc_blit` time pass encoding; rectangular clears, including their scratch render and copies, are charged to render. `enc_gate`/`gates` time/count the gates of `ExecuteIndirect` records inside those (a render pass's records are one dispatch). `commit` times command-buffer commit and `heap_sets` times `use_heap_cb`, including residency-set commits and attachment. `gpu`, `kernel`, `cbs_done`, `cb_latency`, and `cb_latency_max` cover buffers completed in the interval, with latency measured from commit to entry into the completion handler; `gpu_span` is latest GPU end minus earliest GPU start among valid completed-buffer timestamps, including gaps and overlaps, not a union or utilization. These buffer counters exclude the separate presentation buffer. `present` times the glue call, including its lock wait and any diagnostic delay; `drawable` times the worker's `nextDrawable`, which can finish in a later interval. `fence_wait`/`fence_waits` cover whole blocking fence-wait calls, including polls and sleeps; `fence_polls` counts explicit polls; `timer_ticks` counts timer refreshes. Timings are inclusive and overlap, so do not sum them to get `wall`; waits and holds crossing a present are charged when they finish, and relaxed atomic snapshot/reset boundaries are approximate across threads. The switch is read once; off, instrumentation does not read clocks, allocate, or update counters.
- `BAREMETAL_TRACE_GPU_FAILS=1`: on macOS, command buffers are made with encoder execution status, labelled (`q<queue> #<serial> t=<secs> waits signals passes`) and so are their encoders (compute: pipeline name and group counts per dispatch; render: draw count; blit: op count), and a command buffer the GPU fails is logged with `tracing::warn!` (timestamped, up to 200) with each encoder's label and state (Completed, Pending, Faulted, Affected). Without it the first 20 failures are an untimestamped `eprintln!`. It also logs each command buffer that took over 1 s to complete (`metal: slow command buffer`, with GPU and kernel times) and, at each submission, each one still in flight after 3 s (`metal: command buffer in flight`, once each; both capped at 100 lines). While work stays held (the `pending queue work or incomplete fence` warning after 2 s, formerly `work held for a wait that does not hold`) the same in-flight report is made, with a line giving how many command buffers are in flight, each queue whose order event is behind the command buffers encoded with it (`queue <title queue> at <reached> of <encoded>`), and the commands dropped so far at unmapped memory.
- `BAREMETAL_TRACE_HOLD=1`, `BAREMETAL_HOLD_LIMIT=<seconds>` (#10): on macOS, a trace of each held queue head and its release, and a last-resort break of a head held that long (off unless set). Log lines and why the break stays off: [native-host-2.md](native-host-2.md#a-held-wait-is-broken-after-baremetal_hold_limit).
- `BAREMETAL_TRACE_WRITES=1`: on macOS, a warning for every bottom-of-pipe value write a list records (value, address, whether a pool holds it, the list), every memory-value wait (address, comparison, reference, the list) and every `ExecuteCommandLists` (queue and lists): which list of which queue owes the word another queue waits for. About 100 lines a world frame. Without it, a value write the host has to drop (its address in no mapped pool, or not preparable) is still a warning, once per page (`native host drops a value write`): a queue may wait for that word for good.
- `BAREMETAL_PROBES_ASYNC=1`: on macOS, the off-lock texture probe reads run on a worker thread ("baremetal probes"): a submission applies what the worker finished since the last one (`apply_probes` still rejects results a release, upload or GPU write made stale) and hands it the next round only when it is idle, so the title's submitting thread no longer waits for them (`sync_probe`, ~57 ms a world frame, is then the worker's time). A texture write is noticed up to one more submission later. Measured on an M5 Max (Series S, lit world, dev + #93/#94/#97, 5 alternating runs each): 275 to 255 ms a settled frame. Off by default.
- `BAREMETAL_SUBMIT_THREAD=1`: see native-host-2.md.
- `BAREMETAL_PROBE_PER_FRAME=1`: on macOS, hot and blank texture probes (`PROBE_BUDGET` = 2 ms a round, both off-lock and locked) share one budget per presented frame instead of per submission, capping later rounds at `MIN_SYNC_HOT`; only `=1` turns it on (off by default; [host-lock-second-pass.md](host-lock-second-pass.md#per-frame-probe-budget-on-the-off-lock-path-111-23)).
- `BAREMETAL_PLACED_AGAIN=1`: on macOS, a placed description placed again over other bytes than its host copy holds is read again at the next submission instead of when the scanner finds it (`Title::placed_again`). Off by default, an experiment: see "The opening cutscene's outfit".
- `BAREMETAL_TRACE_STALE=<seconds>`: on macOS, every that many seconds (5 if not a number), whether what the heap entries show is what title memory holds (`stale check: ..`): the entries that show a texture; those written for a key forgotten or made again since (they still show the old host texture); the copies forgotten because another description took their address, how many an entry still shows and how many of those stand over memory that changed since; the live copies filled from memory that an entry shows, those the scanner does not watch, those whose memory samples differ from their upload now, and those that differed at the last check too with no upload in between (the copy did not follow its memory; up to 12 examples of each kind, with format, size and state); the placements of a description whose copy was live and those of them that found other bytes in memory than the copy's (`Title::placed_again`), and how long the scanner's last round took. Reads a few hundred bytes of every shown copy under the host's lock: 100-250 ms a check in the world.
- `BAREMETAL_TRACE_XMEM_PROTECT=1`: on macOS, each `XMemVirtualAlloc` with its whole protection (`xmem protection`: the host's bits apart from the console's `PAGE_GRAPHICS_*` GPU-access bits, which the host drops; the first 256 calls, then each power of two, with the ranges so far by protection), and every 10 s how many watched textures and bytes the texture scanner reads lie in each protection, render targets apart (`texture scanner memory by protection`), followed by `texture scanner marks since the last line`: the rounds since the line before, and for render targets and other textures apart, the entries hashed, the MiB read and the entries marked changed (a target's first reading is its baseline, not a change; `a_scanner_round_counts_targets_apart_from_textures`), so a run says whether the scanner ever finds CPU writes to targets (#109). It is for #23: memory the CPU may not write would need no scan or probe, and memory the GPU may only read no copy-back (#22). Values are raw; the trace assumes no meaning for the GPU bits (`cpu_kind`).
- `BAREMETAL_TRACE_TEXTURE_SYNC=1`: on macOS, once a second, what keeping the host's textures in step with title memory cost (`texture sync in the last ..`): the submissions that read textures (batches), the textures and MiB they read (those never uploaded before, those read and found unchanged, the blank ones, those with memory that could not be read at once), the time under the host's lock (probing the hot textures, with how many of them went to be read whole; probing the blank ones; uploading), the time the submitting thread spent reading without the lock and the reading threads' time by step (read, hash, detile), and the placements that replaced another at their address (with how many of those had been at that address before). See "Texture sync without the host's lock".
- `BAREMETAL_TEXTURE_SCAN_MBPS=<n>`: on macOS, the texture scanner (the thread that hashes every watched texture's title memory to catch CPU writes no probe saw) reads at most `n` MiB a second; 300 when unset or empty (on by default, unlike the list's other switches), 0 runs it as fast as it can (tests keep no limit). It took a settled lit-world frame on an M5 Max (Series S) from 442 to 365 ms (3 alternating runs each). On a Mac near its memory limit the scanner keeps pulling the title's cold texture pages back out of the compressor (about 1 GiB a second each way on a 24 GB M4 Pro in the world); with a limit, a write to a texture that is neither hot nor blank is uploaded later (one round takes the watched bytes divided by the rate), so this is a speed switch that can show a stale texture for a while.
- `BAREMETAL_SCAN_TARGETS=1`: the texture scanner reads render targets too, as it did before #222. Off by default, so it skips them. The GPU writes targets and the host records those writes, and a run to the world on an M1 Pro (Rosetta, console compute, paired waves, BVH builder, 420 s, frame 3300) found no target changed in 265 rounds: it read 21,660 MiB of targets for nothing, two thirds of all it read, while 3,418 of 113,699 texture readings found a change (`texture scanner marks since the last line` under `BAREMETAL_TRACE_XMEM_PROTECT`). Set it if a title writes target memory with the CPU and a target then shows stale content. Test: `a_scanner_round_counts_targets_apart_from_textures`.
- `BAREMETAL_BARRIER_OWNERSHIP=1`: on macOS, parses enhanced texture barrier groups (`barrier_groups`) and treats transitions from `UNDEFINED` (`0xffffffff`) or with `DISCARD` (`0x1`) as transferring ownership to the GPU (without clearing texels); a texture made by `create_at_address` (device 0x428) in initial layout `UNDEFINED` is GPU-owned from creation. Also drains `note_written` and barrier-owned keys before `sync_jobs` so `Watch` and `unloaded` do not upload stale title memory over GPU-owned textures (even `rt=false` textures with `uploads == 0`), unless a CPU `Map`/`Unmap` write re-enables watching. A CPU write through a pointer the title kept from an earlier `Map`, with no new `Map`/`Unmap`, is not seen while the texture is GPU-owned.
- `BAREMETAL_TRACE_WATCH=1`: on macOS, logs every `watch-dirty` upload of an `853x480` format-26 texture and emits a periodic `watch-trace: summary` counting uploads by `(format, width, height, rt, uav, reason)` for A/B verification.
- `BAREMETAL_TRACE_RECORD_WRITERS=1`: for indirect mesh draws that leave no pixels. At each present with indirect mesh executions it logs `mesh records` (the frame's records, and how many had a group count of 0 in title memory as the execution was recorded; a culling pass that ran fills them on the GPU later, one that was dropped never does), `mesh record buffer holder` for each compute program, `ran` or `dropped`, whose descriptor tables hold a record buffer for unordered access (with the records in those buffers and the textures it reads), and `texture read by a mesh record buffer holder` with the compute programs that hold that texture for unordered access. Tables are read 64 entries deep whatever their length, so a holder is a candidate writer, not a proven one; the texture keys are those of the `BAREMETAL_TRACE_TARGETS` frame line.
- `BAREMETAL_TRACE_IC[=<every>]`: what the irradiance cache's `CS_IrradianceCache_ShadeVerify` sees before it raises counter 18, copied on the GPU after it runs; see native-host-2.md, "`BAREMETAL_TRACE_IC`".
- `BAREMETAL_TRACE_DISPATCH_FLAGS=1`: logs the first `DispatchX` with each flags value (`DispatchX: the first dispatch with these flags`, with its counts and the bits the host does not know: it knows 0x20 and 0x8000, see "`DispatchX` with thread counts"), and the first `ExecuteIndirect` of a type-105 dispatch, whose counts run as group counts.
- `BAREMETAL_TRACE_TITLE_LOCK=1`: on macOS, once a second, how long the native host's `TITLE` lock was held and waited for (`title lock in the last ..`), in all and for the 12 places in `native/glue.rs` that held it longest (by the line that took it; `timer refresh` is the 1 ms timer thread): count, held, waited, longest hold; and how long the submissions' first taking spent in `keep_named`, `keep_to_budget`, `give_up_covered` and the texture probes, and the `ExecuteIndirect` executions recorded (executions, records, time finding the pipeline, time recording the records). Every title call into the host (each descriptor write, each list method, each submission) takes this one lock, so its held time bounds a frame from below. Costs two clock reads and a small mutex per taking while on. In a world (two 200 s headless runs) the lock was held about 0.9 s of every second: the title's frame waits on it. The largest single holder was a submission's first taking (`keep_named` and `Title::sync_jobs`, ~13 ms each, 14-15 a second), and most of that was `give_up_covered` checking every one of ~9,000 covered placed copies (~120 ms a second); a sync now checks at most `COVERED_CHECKS` (512) of them, round-robin.
- `BAREMETAL_TRACE_COMMITS=1` (with `BAREMETAL_TRACE_GPU_FAILS=1`): on macOS, a line for each command buffer as it is committed (`cb commit #<serial> q<queue> t=<s>`, then its encoders: compute pipelines by shader hash with their group counts, render passes with their draw count and each pipeline's vertex and pixel hashes with its draws, blits with their fills) and one as it completes (`cb done #<serial>`, GPU time, failed or not). With `BAREMETAL_PASSES_PER_BUFFER=1` the command buffer the GPU never finishes, and so the pass, is the one committed and never done (#79).
- `BAREMETAL_TRACE_RESIDENCY=1`: times the residency-set calls (`add_commit`, `remove_commit`, `request`, `end`, `made`, `drop_commit`, `pool_commit`) and command buffer commits (`cb_commit`): each call over 50 ms is logged at once ("residency: slow call"), and once a second a line gives count, total and longest per kind, with the bytes and allocations of the last set seen. Lines the host's residency work up with wired memory samples (#79).
- `BAREMETAL_TRACE_HEAP_SET=<frames>`: every 64 frames, with the native-draws line, what the descriptor heaps' residency sets hold: textures and buffers apart, each allocation counted once over all heaps: all of them, those no table a draw or dispatch bound has named for that many frames (`idle_*`; each entry's last use is noted where tables are remirrored, `NativeHeap::used`), and those never named by one (`never_*`). Entries a shader reaches by indexing the heap itself are never seen, so `idle` and `never` are upper bounds. Measures what an eviction of idle allocations from the sets could save (#79).
- `BAREMETAL_PASSES_PER_BUFFER=<n>`: on macOS, the most passes of a submission in one command buffer (default 0: no limit, the whole submission in one; 1 is the safest value to try). See "Command buffers of at most N passes".
- `BAREMETAL_SUBMIT_TIMING=1`: one line per `ExecuteCommandLists` (`NativeHost::execute`), the submission's CPU time from entry to commit split into prep and encode+commit: `submit timing: lists=<n> cmds=<n> prep=<ms>ms encode_commit=<ms>ms total=<ms>ms`. Prep is everything before the passes are encoded (page following and per-command preparation: pipeline translation on first bind, descriptor remirror, memory syncs); encode_commit is `submit_passes` (encoding the passes into command buffers and committing them). For measuring how much of a world frame's CPU time submissions take (#461). Off, the cost is one read of the switch per submission.
- `BAREMETAL_TRACE_GPU_FAILS=1`: on macOS, command buffers are made with encoder execution status, labelled (`q<queue> #<serial> t=<secs> waits signals passes`) and so are their encoders (compute: pipeline name and group counts per dispatch; render: draw count; blit: op count), and a command buffer the GPU fails is logged with `tracing::warn!` (timestamped, up to 200) with each encoder's label and state (Completed, Pending, Faulted, Affected). Without it the first 20 failures are an untimestamped `eprintln!`. It also logs each command buffer that took over 1 s to complete (`metal: slow command buffer`, with GPU and kernel times) and, at each submission, each one still in flight after 3 s (`metal: command buffer in flight`, once each; both capped at 100 lines). While work stays held (the `pending queue work or incomplete fence` warning after 2 s, formerly `work held for a wait that does not hold`) the same in-flight report is made, with a line giving how many command buffers are in flight, each queue whose order event is behind the command buffers encoded with it (`queue <title queue> at <reached> of <encoded>`), and the commands dropped so far at unmapped memory. Each piece of a split submission (`BAREMETAL_PASSES_PER_BUFFER`) is traced as a whole command buffer is, under its own passes: `metal: slow piece` or `metal: failed piece` with its time, and it is in the in-flight report (a time-out carries no encoder states, so the labels are what names the pass). An indirect dispatch's label shows its record as title memory held it at encode time (`indirect[x, y, z]`), and every indirect draw goes through the gate so that the lines above can end with what the GPU read (`gpu read <compute shader, or "draw k" / "mesh draw k" by place in the pass> [counts]`, zeros for a gate that has not run yet); `metal: an indirect record past the most the gate runs ran nothing` names the first four records of each pipeline (or draw place) that asked for more than the gate runs (see "ExecuteIndirect on the native host"). Seen on 2026-11-27 and not explained: with this switch, 5 of 14 world runs of the day's builds (main with the indirect-dispatch limit) ended on the title's own watchdog at the first world frames (30 s without a frame, no GPU error, no command buffer in flight, the title's threads all waiting), against 0 of 9 without it; in the evening, on the maintainer's preview branch with the indirect-draw limit, 0 of 10 runs with it did. Compare traced runs with traced runs, and take a watchdog end of a traced run with care.
- `BAREMETAL_PASS_TIMING=1` (#460): on macOS, GPU time per pass (`baremetal-metal/src/pass_timing.rs`). Each compute, render and blit pass of a submission gets two timestamp samples through its pass descriptor, at its encoder's start and end (render: start of the vertex stage to end of the fragment stage); Apple GPUs sample at stage boundaries only, so a pass is the finest grain. Passes are keyed by kind, their dispatch, draw or op count and their pipelines (names when `name_pipeline` gave one, else addresses; up to four, each with its count). About every 10 s one `pass timing` line gives the GPU time of all timed passes, how many and in how many command buffers, the share of the command buffers' own GPU time they cover (the rest is the gaps between passes: waits, fences, barriers), and the 12 keys with the most time. GPU ticks are converted with the device's CPU/GPU clock correlation (`sampleTimestamps:gpuTimestamp:`). Compute passes are made with `computeCommandEncoderWithDescriptor`, blits with `blitCommandEncoderWithDescriptor`, only while the switch is on. Not timed: a submission split into pieces (`BAREMETAL_PASSES_PER_BUFFER`), colour-clear rectangle passes, the gate pass a render pass encodes before itself for its indirect draws (its time is in the gaps), and command buffers the GPU failed. A GPU without stage-boundary timestamps logs that once. Test (Metal): `gfx::owed_tests::pass_timing_times_each_pass_and_ranks_the_long_one_first`.
- `BAREMETAL_TRACE_UNMAPPED_LEVELS=1`: every 64 submissions, one line `unmapped levels: <MB>MB in <n> levels of <n> textures (f<fmt>=<MB>MB …)` — the bytes of texture mip levels whose title pages are all unmapped (mip-streamed textures are placed whole, but their fine levels map as they stream in, while the host texture is made with the whole chain). Total and the six largest formats; title-level bytes stand in for host bytes (same texel count), slice 0's range for every slice's. Measure-first for making host textures level by level (#458). Off, the cost is one read of the switch per submission.
- `BAREMETAL_MSC_UNALIGNED_TYPED=0` (default on when the converter has the switch): convert modules with typed buffers without `IRCompilerSupportUnAlignedTypedBuffers`, so typed views that start inside a 16-byte unit index from the unit's start again (the behaviour before 27 November; see "typed buffer views" below).
- `BAREMETAL_TRACE_WRITES=1`: on macOS, a warning for every bottom-of-pipe value write a list records (value, address, whether a pool holds it, the list), every memory-value wait (address, comparison, reference, the list) and every `ExecuteCommandLists` (queue and lists): which list of which queue owes the word another queue waits for. About 100 lines a world frame. Without it, a value write the host has to drop (its address in no mapped pool, or not preparable) is still a warning, once per page (`native host drops a value write`): a queue may wait for that word for good.
- `BAREMETAL_TRACE_FREED=1`: names host and GPU uses of title memory the title's allocator has freed. `XMemAllocDefault` notes every range it hands out, `XMemFreeDefault` the ones it takes back (the block header holds the size), and `Host::resolve` - the way every host and GPU use of title memory begins - logs any range it is asked to map that overlaps a freed span, with both ranges and a serial. Part-reuse leaves the freed ends beside it. What it cannot see: the title can hook the allocator, and pools it sub-allocates inside a live block free and reuse memory without any call here; this names the `XMem`-granularity class only (#339: a host copy or a GPU write into freed memory, one candidate for the corrupted pool links).
- `BAREMETAL_TRACE_TEXTURE_SYNC=1`: on macOS, once a second, what keeping the host's textures in step with title memory cost (`texture sync in the last ..`): the submissions that read textures (batches), the textures and MiB they read (those never uploaded before, those read and found unchanged, the blank ones, those with memory that could not be read at once), the time under the host's lock (probing the hot textures, with how many of them went to be read whole; probing the blank ones; uploading), the time the submitting thread spent reading without the lock and the reading threads' time by step (read, hash, detile), and the placements that replaced another at their address (with how many of those had been at that address before). See "Texture sync without the host's lock". It also logs the texture budget once a second (`host texture copies: ..`; "A byte budget on host texture copies" below), whose size `BAREMETAL_METAL_TEXTURE_BUDGET_MB=<n>` sets (off unless set). The figures are logged with the budget off too.
- `BAREMETAL_TRACE_RECORD_WRITERS=1`: for indirect mesh draws that leave no pixels. At each present with indirect mesh executions it logs `mesh records` (the frame's records, and how many had a group count of 0 in title memory as the execution was recorded; a culling pass that ran fills them on the GPU later, one that was dropped never does), `mesh record buffer holder` for each compute program, `ran` or `dropped`, whose descriptor tables hold a record buffer for unordered access (with the records in those buffers and the textures it reads), and `texture read by a mesh record buffer holder` with the compute programs that hold that texture for unordered access. Tables are read 64 entries deep whatever their length, so a holder is a candidate writer, not a proven one; the texture keys are those of the `BAREMETAL_TRACE_TARGETS` frame line. With compute shader hashes for a value (`BAREMETAL_TRACE_RECORD_WRITERS=<hash>[,<hash>...]`) the records watched are those of these shaders' indirect dispatches instead of the mesh records: the holders are then the candidate writers of their group counts.
- `BAREMETAL_SKIP_PIPELINES=<hash>[,<hash>...]`: drops every draw and dispatch of a pipeline with a shader of one of the listed 16-digit hashes (the hashes shader logs and traces name), on macOS as on the D3D12 path, to find which work puts a fault in the picture by taking it away. Each dropped one is counted in "native draws so far" ("a draw skipped by ...", "a dispatch skipped by ..."), and the pass trace notes it as skipped. Hashes of another length are warned about and left out. Off unless set; read once.
- `BAREMETAL_TRACE_PASSES=<dir>,<skip>,<presents>`: on macOS, an ordered trace of a few world frames, to find the first pass that writes nothing (`dive-lighting` research). It lets `<skip>` world presents go by (a present after 500 or more recorded draws; default 100), then for the next `<presents>` presents (default 4) writes to stderr, in the order each submission queues the work: `PASS exec=<submission> q=<queue> li=<list> ci=<command> kind=<draw|mesh|dispatch[..]|clear-rtv|copy-region|...> out=<"ran" or the drop reason> sh=[shaders] tg=[targets] rd=[shader-resource views] wr=[unordered-access views] none=<empty table entries> topo=<topology>` for every draw, dispatch, clear and copy recorded in the window; `PASSFAIL exec= li= ci= err=` for each of those the submission could not prepare (dropped then, e.g. "not in a mapped pool"); `PASSSUB exec= li= ci= changed=[entries]` when a noted draw's or dispatch's table entries read differently at submission than when it was recorded (the title rewrote them in between; D3D12 reads them at execution); `PASSUPLOAD` for each upload of title memory over a render-target or unordered-access texture; and, at the window's last present, `PASSTEX key= fmt= WxH at= nonzero=` (plus range, mean and non-finite counts for DXGI 2, 10, 24, 26, 67) for every texture the window named, with a `.ppm` of each in `<dir>` (only formats the dump decodes; a 2D array's layers are stacked top to bottom in one image). A texture is written `<key>:f<DXGI format>:<W>x<H>@<title address>`, a shader-resource view of a buffer the host knows `<key>:buf`, of a null resource `null:f<format>:dim<view dimension>` (from its view description; it reads as zeros), and of anything else without a host texture `<key>:untracked`; a shader-resource view of a texture with a minimum LOD clamp is followed by `:clamp<n>` (in the resource's mips), and one with a component mapping other than the default (`0x1688`) by `:map<hex>` (the native host does not apply mappings); a texture `PASSTEX` decodes no image of (block-compressed formats, placed textures too, which the listing now names), when it is a single 2D texture, gets `mips_nonzero=[..]` (the share of non-zero blocks in each mip of the host texture) and `title_mips_nonzero=[..]` (the same in title memory, mips before the tail); a depth texture gets `depth_nonzero=`, `depth_min=` and `depth_max=` of its depth plane instead, read by a blit (until 29 November a combined depth and stencil target, format 19, read as all zero: `read_texture` gives it no bytes; `render::a_depth_target_is_read_through_a_blit`); a view of placed memory that is a buffer `placed:buf`, and of any other dimension that is not a texture `placed-dim<dimension>`; tables are read to the entries the shader's binding names (24 for a dropped draw or a dispatch, and never past the heap). Set `BAREMETAL_TRACE_PASSES_DUMP_EACH=1` to dump at every present of the window. The listing also writes a constant-buffer view as `cbv:<address>+<size>:<dwords>` and a placed buffer view as `placed:buf:<address>+<size>:desc[<first ten description words>]:<dwords>` (the first 512 bytes, in hex), and `<slot>.past-heap=<n>@<index>/<heap size>` when a table names entries past its heap; `PASSTEX` reads a 3D texture whole, and a 2D array layer by layer (before, arrays were skipped, except RGBA8 ones, of which only layer 0 was read), and adds `depth=` (`layers=` for an array), `slices_nonzero=`, `distinct_texels=` and `slice_hashes=[..]` (8 hex digits per slice, at most 64), so two presents' lines show which layers of a noise or dither table changed between frames (#67), and for a DXGI 2 texture of 16 texels or fewer, `values=[...]`. Constant buffers and buffer contents are game data too. Off unless set: the switch is read once, at the first present; outside the window every hook is one relaxed load of a flag and nothing is formatted or kept, and the commands are prepared once either way (a failure is reported from the submission's own preparation). Images hold game content: keep `<dir>` outside the repository. `<dir>` is made if it does not exist (as for `BAREMETAL_DUMP_TARGETS` and `BAREMETAL_DUMP_TITLE`); before that, a missing folder silently wrote no images (#532), and now the first image that cannot be written is logged as a warning. Runs that end with exit code 134 a minute or two after the window were seen with and without the trace on the same build (the dive's runs and the untraced c2comb run), so that abort is not the trace's.
- `BAREMETAL_TRACE_ROOT_MEMORY=<hash>,...`: on macOS, for the first 400 draws whose pipeline has one of those shaders, a `root view memory` line per graphics root view: its title address, `mapped` (the bytes from that address one pool maps, up to 16 MiB) and `unmapped` (how many 64 KiB pages of the 16 MiB from its page no pool maps, the first eight as offsets). A program that reads title memory through the page table (a root view of a guessed pipeline) reads 0 on an unmapped page. For the forward pass's mesh program `99efd78f`, whose vertex positions come from its root view: a vertex read as 0 lands on the mesh's offset point, and its triangles fan out from there. It also logs the first 400 draws' arguments of those pipelines (`draw arguments`: count, instances, first, base vertex, first instance). The forward pass's vertex program `d95786a1` splits `SV_VertexID` into a corner and an instance itself, so it depends on the first vertex the host adds.
- `BAREMETAL_SKIP_DRAWS=<hash>,...`: on macOS, drops every draw whose pipeline has one of those shaders (16-digit hashes as the traces print them), to see what a group of draws puts on screen; with `BAREMETAL_SKIP_DRAWS_ALTERNATE=1` only in the frames recorded after an even number of presents, so one run's consecutive dumps show the scene with and without them. Dropped draws count as dropped work ("a draw BAREMETAL_SKIP_DRAWS names"). `BAREMETAL_DUMP_TARGETS` logs `targets dumped of this frame` with the present count and `skip_draws` (whether the dumped frame dropped them).
- `BAREMETAL_TRACE_DISPATCH_FLAGS=1`: logs the first `DispatchX` with each flags value (`DispatchX: the first dispatch with these flags`, with its counts and the bits the host does not know: it knows 0x20 and 0x8000, see "`DispatchX` with thread counts"), and the first `ExecuteIndirect` of a type-105 dispatch, whose counts run as group counts; and the first three indirect dispatches of each pipeline (`an indirect dispatch`: its shader, the record's title address and the three words title memory holds there as the call is recorded, which is before the GPU writes them).
- `BAREMETAL_TRACE_IMPORTS=1`: the same for every import bound to a host function (name and DLL), whatever the result. Slow (millions of lines in a title's startup).
- `BAREMETAL_KEYS=<seconds>:<key>,...`: on macOS, scripted input next to the live keyboard (below; the two are OR-ed): each key is held for 0.2 s that long after `GameInputCreate`, and drives the stand-in pad (`Enter` is A, `Esc` is B, `Tab` is Menu; letters, digits, `Tab`, `Back` and the arrows as in the README). `BAREMETAL_KEYS_FILE=<path>`: live keys for a headless run. Each line appended to the file while the game runs (one key name as above) is held 0.2 s from when the host reads it; the file is read at most every 100 ms from where the last read stopped, lines already there at the start are skipped, a half-written line waits, and a truncated file is read again from its start. So a run can be driven by looking at a target dump and then pressing, instead of guessing timings in advance (`gameinput::tests::live_keys_hold_lines_appended_while_running`). **Live keys (windowed run):** `window.rs` takes key-down and key-up events (macOS key codes, not characters; Cmd shortcuts are left to AppKit) and calls `gameinput::set_live_key` with the Windows virtual key; the macOS `Source::keys` returns them with the scripted ones, so the stand-in pad (`FALLBACK_BUTTONS`, shared with Windows) sees both. Held while down, released on key-up or when the window loses key status. Enter or Space is A, Esc or Backspace B, X, Y, arrows the D-pad, W/A/S/D the left stick (I/J/K/L the right, F/H the stick clicks), Tab Menu, V View, Q/E the shoulders, Z/C the triggers. **Controllers (windowed run):** while the window has key status, each loop turn `window.rs` reads one `GCController`: `GCController.current` (the one used last) when it has an `extendedGamepad`, otherwise the first connected one that has. The Xbox layout comes from the extended gamepad's elements, so a DualShock 4 (`GCDualShockGamepad`) and a DualSense (`GCDualSenseGamepad`) are read like an Xbox pad: Cross/Circle/Square/Triangle are A/B/X/Y, Options (`buttonMenu`) is Menu, Share (`buttonOptions`) is View. Those two profiles also have `touchpadButton` (found with `respondsToSelector:`), and its click is View too: our choice, as PlayStation titles use the touchpad for back and map. The PS button (`buttonHome`) is not mapped: GameInput has no Guide bit for titles, and macOS keeps it for its own overlay. `gameinput::set_live_pad` OR-s the result with the keyboard's stand-in pad. Each change of controller is logged once at info level (`controller: drives the pad`, with `vendor`, `category` such as `DualShock 4`, and `touchpad`). The window tests read a software gamepad (`+[GCController controllerWithExtendedGamepad]`, whose elements take `setValue:`), so the read path is checked without hardware. A headless run needs it to get past the title's engagement screen (below); `BAREMETAL_KEYS=$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)` presses Enter every 2 s.
- `BAREMETAL_INPUT_LATCH=1` and `BAREMETAL_STICK_DEADZONE=<share>` (both off by default; `gameinput_slow.rs`, ported from halfwave50/VIctory-macOS-halfwave50 52e0325 and f01d73e): input for play at a few frames a second. The title takes a pad's current reading once a frame, so at world frame rates a press and release between two readings (sprint, jump) was never seen. With the latch, a button change the title has not seen waits for its next reading: up last time and down at any time since shows down; down last time and let go since shows up (pressed again too: down in the reading after). Triggers show their peak since the last reading, sticks their latest value; readings within 15 ms agree, and with no reading for 2 s the latch lets go. The dead zone makes host pad stick travel within that share of the centre read centred (round, per stick) and spreads the rest over 0 to 1; host values are raw, and a stick at rest reads a few per cent off centre. Both apply to host pads and the keyboard's stand-in pad. On macOS the one host pad is the window's controller (`LIVE_PAD`), which reaches the title through the stand-in pad, so the dead zone is applied to it before it is merged with the keyboard's sticks: drift at rest does not offset WASD or IJKL (`live_controller_stick_inside_the_dead_zone_reads_centred`; the first version only reached `Hub::poll`'s host pads, which macOS never has). The title's own dead zone still comes after ours.
- `BAREMETAL_READ_CACHE=<dir>:<prefix>`: on macOS, keeps every 64 KiB block that DirectStorage reads from a file under `<prefix>` (checked after resolving links) in `<dir>`, as `<name>-<length>-<mtime>.data` (sparse) plus a `.map` with one byte per block, so a patched file gets a fresh entry, and a later run reads those blocks from local disk. For game files on a slow network share, where the first boot can spend minutes on reads. A missing block is fetched together with the missing blocks after it that the same read covers (up to 64). A run adds at most 12 GB; past that, reads go straight to the source. Each fetched run of blocks is synced before its map bytes are written, so a crash can lose blocks but never leave one marked present with no data. Nothing is evicted: delete `<dir>` to reclaim the space.
- `BAREMETAL_PEEK=rva,rva,...`: at the first-chance exception log, prints those qwords of the faulting image (an operand above `0x10000000` is an absolute address), the qwords `rcx` points at, and a call chain by the unwind tables. Use it with `llvm-objdump` on the title (analysis only).
- `BAREMETAL_FAULT_STACK=1`: at each first-chance exception, a `fault stack` line after the `fault` line (#366). `chain`: the return addresses up the stack by the unwind tables, each as `<module>+<rva>` (`BAREMETAL_PEEK`'s chain gives offsets from the faulting module only). `stack`: the qwords in the first 16 KiB above `rsp` that point into an image just after a `call` instruction, with their offset from `rsp`; the unwind chain stops at the first frame it cannot follow, the scan does not, but it also finds return addresses old frames left behind. For an access violation, `address` (the one read or written), `host` (`unmapped`, or the protection and extent of the host region holding it; `---` is address space with no access, which is what an unmapped physical-page view or a decommitted range becomes) and `hle`: the `VirtualAlloc` region holding it, and the last releases over it (`VirtualFree` release or decommit, an `XMem` reservation released, a physical-page view unmapped), each with how long before the fault, the outermost call it was made in and the title's return address. The HLE keeps the last 65,536 releases while the switch is on (`modules/xmem_released.rs`). The line is built on the faulting thread without waiting: the chain stops at the first frame whose code cannot be read (`(code unreadable)` when that is the faulting one; the unwinder reads code with plain reads), and a lock another thread holds (a thread `SuspendThread` may have stopped) reads as `busy`. Off, the cost is one read of the switch per first-chance exception and per release.
- `BAREMETAL_TRACE_OWNERS=1`: who made the memory that comes to share pages (#15), logged as a warning (`BAREMETAL_TRACE_OWNERS`) with both owners when it happens: a new physical page view over another view (`xmem_physical::record`; the mapping paths unmap first, so it should not happen), page numbers past the 25 bits the title keeps (`number >> 4` in 21 bits) with the page whose number it would rebuild, `VirtualFree(MEM_DECOMMIT)` of a range that still shows views (`MEM_RELEASE` gives them back first, `forget_physical`), and a title mapping (`XMemMapPhysicalPages`, its scatter form, the GPU's `map_alias`) outside every region `VirtualAlloc` or `XMemVirtualAlloc` made (macOS only). Each owner is the public call that made it (the outermost one on that thread), its range, pool id and page index, a sequence number and the title's return address from the host call (`image+offset`; on other threads 0 or a stale one). Off, nothing is recorded: the cost is one read of the switch per view, allocation and free.
- `BAREMETAL_TRACE_PASSES_KEY=1` (with `BAREMETAL_TRACE_PASSES`): F9 in the game window opens the window instead of `<skip>`, and table entries note a mirror that is not current (`:mir=none`, `:mir=stale`). See docs/native-host-2.md, "Opening the pass trace on a key".
- `BAREMETAL_DEBUG_PS=id`: every float export of every translated pixel program writes one colour, the low three bytes (red, green, blue) of the 32-bit FNV-1a hash of its console code (a container's `ACCC` code piece, as the `disasm` example takes it; alpha 1), so a target dump (`BAREMETAL_TRACE_PASSES`, `BAREMETAL_DUMP_TARGETS`) says which pixel program drew each pixel, and through the pass trace which draw and vertex program. Read a UNORM target (an sRGB one stores the encoded value). A translation switch (`BAREMETAL_DEBUG_PS` is in the cache key). Made for the world's G-buffer shards ("World geometry drawn as shards (open)"): the 40 pixel programs of the traced G-buffer draws have 40 different colours.
- `BAREMETAL_TRACE_ROOT_SPAN[=<bytes>]`: root SRVs and UAVs whose title range stops being linear in its pool within `<bytes>` (default 1 MiB) of the root address (#15). A shader that does not read title memory reaches a root view through a view pair (`addr::root_view`): the pool from the mapping holding the address on, linearly, so past that mapping's end it reads and writes whatever the pool has next, not the title's next mapping. At each draw and dispatch a translated shader's root views are measured (`addr::linear_run`: following mappings that start where the last ended, in the same pool, at the next pool offset), and each one whose run is shorter is logged once per pipeline, root parameter and mapping (`a root view's range leaves its pool's linear run`, at most 2000): the pipeline's shader hashes, SRV or UAV, the dispatch's groups, the run, the first mapping, the mapping the title has where the run ends (`title_next`) and the title address of the pool bytes a pair view reaches there (`pool_next_is`). Root views of programs that read title memory (`through = "table"`) look each access up in the page table; they are logged too. Heap buffer views need no check: a range that is not linear in one pool wraps the title's own mapping instead (see "Heap buffer views not linear in one pool"). Off, the cost is one read of the switch per draw and dispatch. Run of 2026-11-26 (M5 Pro, Series S, crash at frame 2682): the 117 lines are all vertex shaders' root SRVs (root parameter 3, vertex fetch), and 30 of them do have a next title page elsewhere in pool 10 (pages mapped in descending pool order); no dispatch and no root UAV has a run under 1 MiB, so root views do not write the empty BVH nodes over other resources. Those vertex shaders read the wrong vertices past the first page, though: vertex and pixel programs now read root SRVs and UAVs through the page table (`root_memory` in `emit::lower`, with `zero_copy_memory`), one lookup per access, so they log as `through = "table"`; compute programs keep the views (no short run seen there). Tested by `a_vertex_root_view_follows_the_title_across_pages_apart_in_the_pool` (`addr_tests.rs`): a triangle whose first vertex ends one 64 KiB page and whose others start the next one, mapped elsewhere in the pool, was not drawn. Limit: the table has 64 KiB pages, so a page not wholly inside one mapping (mappings of 16 KiB) reads as zeros through it, where a view read it.
- `BAREMETAL_TRACE_DESCRIPTORS=1`: the table entries the host mirrors again: records the title rewrote with plain stores, which no device call reports (#43), or stamps gone stale (#15). `NativeHost::remirror_tables` compares each bound table's records with those it last mirrored at every draw and dispatch; with the switch on, the frame log (`native draws so far`, every 64 frames) is followed by a `descriptor remirror` line with the records changed and checked since the previous one, per frame, per heap (by its first descriptor address, most changed first), and the most changed in one submission (`NativeHost::execute`), and the tables a submission checked again after checking them at an earlier draw, root slot 0 apart from the other slots, with how many of those had changed records (#15; read with the root signatures this switch also logs, `BAREMETAL_TRACE_ROOT_SIGNATURES`, for whether those ranges are static or volatile). "Changed" means mirrored again; the line says why (native-host-2.md, "Why table entries are mirrored again"). It counts only what that check sees: the first 16 entries of each bound table (more when the shader's metadata says so), at the draws that bind them; it does not say which code wrote the records. Off, the cost is one read of the switch per table and per submission. `BAREMETAL_TRACE_DESCRIPTORS=sites` also finds which title instructions store the records, for the choice between patching those store sites and remirroring: at each `ExecuteCommandLists` the pages of every descriptor heap's records (the title's own view, not the GPU's) are made read-only (`baremetal_platform::watch`). The loader's signal handler hands every write fault to the watch first, whoever wrote: a fault in a watched page makes that page writable again and the store runs again. It counts as a site (the instruction as an image offset) only when the instruction lies in the title image and the address in a heap's records, so the device's own view calls and title stores that only share the page go on unseen. The handler takes no lock and allocates nothing: a fixed table of 4096 sites (overflow counted), and the watched ranges (64 at most) in two tables behind sequence counts, so that a store faulting while a submission replaces the ranges is still the watch's: the handler reads the table in use and the one before it, and pages are opened only once neither holds them. The one before is skipped while it is being written. The one in use is read again until it reads whole: a handler slowed down across two updates found both tables being written in turn, and took a store into a watched page for someone else's fault (#148). Opened pages become read-write, which descriptor records' pages always are (the device's view calls write them). The frame log then adds a `descriptor store sites` line: the distinct sites so far and the 64 with the most stores, most first. Limit: a page stays writable until the next submission, so what is counted is the first store into each page per submission, not every store; a site that only stores after another one opened the page is seen less often, or not at all. A kernel write into a watched page (a `read` into it) would fail with `EFAULT` instead of faulting. Off, the handler's cost is one relaxed load per fault.
- `BAREMETAL_TRACE_ROOT_SIGNATURES=1` (also on with `BAREMETAL_TRACE_DESCRIPTORS`): each distinct root signature the title creates, once (`root_trace`, at `root::create`): `root signature: version 1.x flags .. | 0: table [SRV 4 at 0 space 0 offset 0 flags 0x0 (static); ...] | 1: CBV flags 0x2 | ...`, every parameter in root order with each table range's type, count, base register, space, offset and 1.1 flags, read as static or volatile descriptors (a 1.0 signature's are all volatile). The blob is read raw or as the `RTS0` part of a `DXBC` container; one not understood logs its size. For deciding which tables `remirror_tables` must check again within a submission (#15). Off, the cost is one read of the switch per root signature.
- `BAREMETAL_WASAPI_WAV=<file>`: the audio device (`host_posix/wasapi.rs`) writes everything that reaches it as a float WAV - hearing exactly what the title's mixer produced, dry sound and (until #17 lands) silent reverb alike.
- `BAREMETAL_SHADER_LOOP_LIMIT=<n>`: a translated loop stops after this many iterations per entry, and a lane that reaches the limit leaves the program as killed (a pixel discards; a genuine loop of more iterations is cut short too). The default is 2^14 (a lane doing 2^20 passes took 60 to 195 ms on an Apple M5 GPU, where 2^14 take 1 to 3 ms). A lower limit shows whether such a loop is what makes a frame slow, a higher one whether the limit cut a genuine loop short. The value is part of the translation, so the shader cache keys on it.
- Diagnostics build only (`--features diagnostics`): `BAREMETAL_DUMP_REGISTRY=<dir>` writes the title's subsystem-registry state (the singleton, its tables and their raw memory) to files in that directory at the first title `int3`, so an assert that checks the registry can be read after the fact (#24), and `BAREMETAL_XMA_DUMP=<dir>` saves the context words (`<n>-<index>.ctx`) and input buffer 0 (`.xma`) of the first 32 XMA voices enabled, to test the decoder on a title's streams outside the title.
- `BAREMETAL_DSTORAGE_LOG` (any build, any value): every 3 s, a `dstorage state` line with the staging bytes held against the limit and, for each queue lane still holding work, its counts — unsubmitted, held, reads, statuses, running, and its capacity — so a lane that stops draining is visible in a log rather than only in the per-poll "a status entry is still pending" warnings.
- `BAREMETAL_FRAME_DUMP=<seconds>,<file.ppm>` (any build): once, that many seconds in, saves the frame last presented as a PPM and logs the frame count with the shader work refused so far.
- `BAREMETAL_DUMP_WRITERS=<substr>,...` (with `BAREMETAL_DUMP_TARGETS` set, since it works through the same capture): a buffer written by a pipeline whose shader hash contains one of the substrings has its first 64 MiB read when it is first bound, and the present logs how many of its dwords the pipeline changed and how many are not zero; such a pipeline's textures are dumped with the frame it first runs in (`baremetal-gpu/src/capture.rs`).
- Diagnostics build only (`--features diagnostics`), also: `BAREMETAL_PIPELINE_LOG=<file>` creates the file and writes one tab-separated line per pipeline key first seen — `created` (its shaders and the state it describes), `used` (its first draw or dispatch) and `built` (its host library's name, also from the pre-build) — so what a run creates can be compared with what the pre-build makes; `BAREMETAL_TRACE_SHADERS=<hash substring>,...` logs a noted command whose shader hash contains one of the substrings with everything it binds (all of them in a listed capture frame, the first 500 elsewhere); and `BAREMETAL_GPU_TIMING=1` reports, since the last frame-rate line, GPU time per kind of command and pipeline (ms and commands) and each list's wall time against the sum of its commands', and names the commands of a list during which the device was found removed.

The first-chance log (`seh::dispatch`) shows a breakpoint's `rip` as the `int3` itself, as Windows x64 does; each fault also logs module+offset, `[rcx]` and its bytes, and the abort prints the last 8, so the fatal null read cannot hide the fault behind it.

The load-time cache-line loop patches and the SSE4a site rewriting (#110) ran only under Rosetta; they were removed with it (#196).

## Sweeping a shader corpus

Moved to [native-host-2.md](native-host-2.md#sweeping-a-shader-corpus) (the corpus, the sweep, its result cache and `compare.sh`).

[Lockstep loop bounds (#288)](native-host-2.md#shared-loop-bounds-in-lockstep-compute-288).

## Lane masks joined with data

Moved to [native-host-2.md](native-host-2.md#lane-masks-joined-with-data) (lane masks joined with data at a block entry, and the forms ported from VIctory-macOS).

## Liveness of phi edges: a bound on the paths walked

`Lower::live_edges` decides which incoming edges of a join can bring a value to a read: it walks back from the read phis, carrying the last four branch conditions a lane took (`MAX_KNOWN`), and an edge is dead if they contradict. It kept every distinct set of conditions it had walked a phi with and compared each new one with all of them. Six of the title's pixel shaders (`0c138380aac06bee`, `1dc240e3ad667c4a`, `3b005093d9f023ac`, `6569ab9190d883bc`, `b84cdfce7b2dcc1e`, `cf5c1203d7f09fa0`) are branchy enough that a phi gathered thousands of sets (150 phis, 3,520 sets on one after 32,768 steps) and the translation never finished. Once the root-view and descriptor changes of late November let these shaders get that far, the world frame's pipeline of vertex `fd0cfdb9141c858c` and pixel `b84cdfce7b2dcc1e` stopped every run: the thread making it waited on the translation under the title lock, nothing else logged but the audio thread, and the title's watchdog fired 30 s later (+120-133 s, warm or cold). Now a phi walked with 64 sets (`MAX_PATHS`) is walked once more knowing nothing, which covers every later set; knowing less only keeps more edges live (a refusal at worst, never wrong code), as the existing rule of four conditions already does. Over the 12,279 containers one run translated (dumped to a scratch folder, translated offline by the `guess` example, arm64 release), the six now finish in 2 s each (two translate, four are refused for a lane mask read as data) and the other 12,273 give byte-identical results; the slowest translation is a compute shader of 10-11 s, before and after. Test: `emit::lower::tests::liveness_through_joins_of_many_conditions_ends` (six joins of twelve branches each: 0.02 s, 80 s without the bound).

## Console pipeline descriptions (device slots 0x1c8 and 0x218)

Observed at run time (`BAREMETAL_DUMP_DESC=1` dumps the first descriptions and the bytes behind every pointer and size pair). The title creates most of its pipelines through these two device methods, `(this, desc, iid, out)` with the pipeline state's IID.

* **0x218, compute.** `desc` is a root signature object pointer and one 0x60-byte record: pairs (pointer, size) of the pipeline registers (0x1c bytes), the hash (0x14), the GFX10 code and the metadata, then two pointers and a 64-bit hash. These are the entries of kinds 0, 1, 6 and 7 of the `FSPX` layout `baremetal_shader::native::fspx_program` reads, so the host builds that part and a container (`pipeline::create_compute_pieces`) and the compute path translates it. When `desc`'s root signature is one of ours, its blob goes in as one more entry, which sizes root constants (below, "Compute root constants").
* **0x1c8, graphics.** `desc` is a root signature pointer, then stage slots of 0x160 bytes from +0x08. A slot holds 16-byte (pointer, size) pairs: pair 0 a register image (0x17c to 0x1d8 bytes, starting `08d80540` or `00d80540`), pair 1 a blob that holds an input signature (element count, then rows with the semantic names, "POSITION", "COLOR", "TEXCOORD", as an `ISG1` part does), then up to three (code, metadata) pairs at pairs 2/3, 4/5 and 6/7, which of them filled varies. At slot+0x108 there is a block of host pointers, `0x0401000000000160` (the slot size), a 40-byte hash and `0x8000000000000000`. The metadata is the compute metadata with a 0x10-byte header, `u32 2, u32 size - 0xc, u32 (0x76 seen), u8 0x40, u8 first user-data dword, u8 count of 0x41 records, u8 0`, then the same 32-byte tagged records (0x41 resource, 0x42 view declaration, 0x43 hash). The slot layout is therefore known; what is not: which of the code pairs is the vertex shader, the pixel shader or a variant, how the register image maps to the stage records (`SPI_SHADER_*`, `SPI_PS_INPUT_*`, `DB_SHADER_CONTROL`), where a pixel shader's export patches are, and the graphics state (blend, rasterizer, formats), which is not in the description. Until the translator takes these pieces, `pipeline::create_unread_1c8` hands out a pipeline with no shaders and its draws are dropped.

**The graphics state is device method 0x1b8.** Found by `BAREMETAL_TRACE_MISSING=<bytes>` (every unwritten slot logs its first calls, `BAREMETAL_TRACE_MISSING_CALLS=n` more, with its arguments and the bytes behind pointers): the title calls device slot 0x1b8 about 42,000 times at start-up, `(this, base, count, records, iid, out)`, `base` a pipeline 0x1c8 made, `iid` the pipeline state's, and uses the result as the pipeline it binds (`BAREMETAL_TRACE_BIND=1` counts binds by kind). Each of the `count` (1 to 3) records is 83 dwords, a tag then the D3D12 structure of its kind: 0 `D3D12_DEPTH_STENCIL_DESC`, 1 `D3D12_RASTERIZER_DESC`, 2 `D3D12_BLEND_DESC`. The GDK reference settled the rest: 0x1b8 is CreateDerivedGraphicsPipelineStateX, a record is its derived state description (a type, then a union whose largest member is the blend description), and tag 5 is depth-stencil options (back-face stencil masks, stencil reference values, depth bounds and color-write switches; ignored, `native::console_state`). A state a call leaves out is the base pipeline's, not D3D12's default; the host already starts each variant from a copy of its base's state. The register image (pair 0) is the reference's packet, which holds blend, rasterizer, depth-stencil and target state as well as the shader registers. Target formats are in no record: a draw takes them from the targets `OMSetRenderTargets` bound, and the topology from `IASetPrimitiveTopology`. `native::console_state` decodes the records into `native::state::Graphics` (`apply`, `graphics_state_for`), `variant.rs` is the device method, and `glue::pipe` makes a console pipeline again for each set of targets. Command lists have no Xbox-specific state methods (every slot the title calls is written), and the title writes no packets into list memory while our lists keep it on the call path. `BAREMETAL_TRACE_STREAM=1` shows that the stream pipelines (device 0x2b0, PC style) carry all their state, and `BAREMETAL_DUMP_STATE=1` dumps what the host pointers at the end of each 0x1c8 slot point at (not understood).

Labelling the code pairs (by scanning the code for `exp` and `v_interp` encodings, 12 graphics descriptions, `BAREMETAL_DUMP_DESC_DIR=<dir>` writes every piece to a file): pair 2/3 (`c0`) is the pixel shader (it has `v_interp`, and `exp` to mrt0 and others), pair 4/5 (`c1`) the vertex shader (`exp pos0` and `exp param`), and pair 6/7 (`c2`) a second vertex shader (more exports, larger: probably the variant that runs with a geometry stage or as a primitive shader). A slot with no `c0` is a pipeline without a pixel shader (depth only). So a description is a root signature and one slot per pipeline, the slots after the first being the next pipelines of an array the title keeps (as for compute, whose descriptions are 0x68 apart). What is still open is the vertex input mapping (the signature blob says which semantics, not which VGPRs), the pixel shader's export patch source, and the register image fields.

## Guessed graphics pipelines (`BAREMETAL_GUESS_GRAPHICS=1`)

Without ground truth for the 0x1c8 register image, `BAREMETAL_GUESS_GRAPHICS=1` builds pipelines from what the code and metadata say; without it nothing changes (pipelines have no shaders, draws are dropped). Every item is a guess:

* **Which pieces.** Pixel shader: pair 2/3. Vertex shader: pair 4/5, or pair 6/7 when 4/5 is empty (most descriptions: a large pixel shader, empty 4/5, the vertex shader in 6/7). Only the first slot of a description is read. Container: `baremetal_shader::emit::graphics::container` (an `FSPG` part, code and metadata, plus `ISG1`/`OSG1` made from the inference below), read by `native_programs`.
* **Metadata.** v2 records start at +0x10 and share `native::metadata_resources` with compute (kind 7). Root constants (root type 0, observed as b500, the sampler index) are one SGPR, widened up to the next slot's first SGPR (`native::expand_constants`, a guess); a `SamplerHeap` parameter is added one SGPR after the last declared user data (pixel shaders only; s9 constant, s11 heap, s12 primitive mask). Records of other root types are refused, each with its own message naming the root type number (not the record, so refusals tally by cause): `root type 5` or `6: a descriptor heap (SM 6.6 dynamic resources)` (a declared `ResourceHeap` or `SamplerHeap` record; graphics only infers heap SGPRs from the code), and `root type <n>: an unknown root type` (2, or 7 and above). No shader with root type 2 or 7+ has been seen: before the messages were split (commit `c3e1ba8`), all of these refusals read "an FSPX resource of an unknown root type", 266 unique compute shaders in a story-load run (Series S, windowed, 26 November). With root constants accepted (27 November, same setup, `BAREMETAL_DUMP_REFUSED`), 222 of them translate, and each of the other 44 has a root type 0 record and is refused for something in its code; none of the 146 refused shaders dumped (139 compute, 7 pixel) has a record of type 2, 5, 6 or 7+, and a translated one cannot. So that whole group was compute root constants; what 2 and 7+ mean is still unknown (the FSPX numbering is not D3D12's: 0 constants, 1 a root descriptor, 3 a table, 4 an immediate sampler, 5 and 6 the heaps).
* **Compute root constants.** A metadata record gives a parameter's first user-data dword, not its size, so a constant of N dwords takes user SGPRs `user_data .. user_data + N`. The count does not move the other parameters (each record names its own dword, the group ids follow `COMPUTE_PGM_RSRC2`'s user SGPR count, and the host fills each dword the shader reads by slot and dword); it only decides which SGPRs are the constant's. Too small, the shader's read of a later dword is refused (`a hardware SGPR input`); too large, the constant would take another parameter's SGPRs or the group ids (parameters are matched first), which reads wrong values. So compute takes the exact count: device method 0x218 puts the blob of its root signature object (kept by `root::create`, read back by `root::blob_of`) into the `FSPX` part as an entry of our own, `native::FSPX_ROOT_SIGNATURE` (kind `RTS0`), and `fspx_program` takes `Num32BitValues` of the record's slot from it (`RTS0` versions 1.0 to 1.2, bare or in a DXBC container). The console compiler puts all N dwords of a constant in consecutive user SGPRs from the record's dword (the GDK reference, below in "Method tables checked against the GDK reference"; this was a guess); the checks below refuse a count that disagrees with the other records or the SGPR count. Without a readable root signature (no entry: containers not made by 0x218, a root signature that is not ours, or a blob that does not read as `RTS0`), compute falls back to the graphics guess, `native::expand_constants` (d02869f): one SGPR, widened up to the first SGPR of the next slot's record. That guess is wrong when a constant is followed by a gap (it takes the gap's SGPRs) or when slot + 1 has no record, as for the last one (it stays one dword). With a readable root signature, these are refused with `root type 0`: `root constants the root signature does not size` (slot absent, not root constants, 0 or more than 64 dwords), `root constants overlapping another root parameter`, and `root constants past the user SGPRs`. Graphics keeps the guess (`emit::graphics`).
* **Vertex shaders** fetch for themselves: v0 is the vertex id, `s[0:1]` the table of 16-byte vertex buffer descriptors (`s_load` before `buffer_load`/`tbuffer_load` with `idxen`), base vertex and instance (s2, s3) read 0. The translator turns such a load into a stage-in element `VB<F|U|N><n>` (float, uint, unorm8x4; n channels) of index `slot << 16 | byte offset`; the host maps those to attributes of vertex buffer `slot`, with the stride the title's `IASetVertexBuffers` gave (the `system_gaps` placeholders keep the converter's numbering by signature position). Only bound streams with nonzero addresses and sizes are submitted to Metal, each at its original input slot. One index per vertex: no per-instance streams. Other formats are refused. Outputs: `exp param<n>` is `TEXCOORD<n>` of register n (channels as enabled), `SV_Position` last.
* **Pixel shaders.** Attribute n is `TEXCOORD<n>` (identity with the vertex parameters), channels as read; flat when only `v_interp_mov` reads it. `SPI_PS_INPUT_ADDR` comes from the description's register image when it gives one (see "Pixel input enables"); otherwise it is inferred from the VGPRs read on entry: perspective centre (bit 1) when it interpolates, then position x.. front face (bits 8-12). Colour exports `exp mrt<n>` go to `SV_Target<n>`, declared float unless target n has an integer format: then the pixel shader is translated for the draw's targets (`Options::integer_targets`, `glue::make_host_pipe`, any pipeline with a pixel stage) and the output is uint, storing the exported dword's bits (the console keeps integer colours in its float registers; Metal refuses a float output for an integer attachment, which dropped the whole deferred-lighting pass); a compressed export is taken as FP16_ABGR (two halves per dword, as `v_cvt_pkrtz_f16_f32` makes them); no export patches. Wave size (`graphics::infer_wave64`) is 64 when the code names `exec_hi` or runs a 64-bit SOP on EXEC or a wave64-only instruction (`*_saveexec_b64`, `s_wqm_b64`...); else 32 when it runs a wave32-only one (`*_saveexec_b32`...); else 64 when it names `vcc_hi` or runs a 64-bit SOP on VCC (weak signs: a wave32 program may use the VCC pair as spare SGPRs), 32 when a 32-bit SOP reads or writes `exec_lo`, and 64 by default.
* **Pixel input enables.** Guess: a 0x1c8 slot's register image (pair 0) holds `SPI_PS_INPUT_ENA` at byte 0x58 when its word 1 is 4, and at 0xac when word 1 is 6 (`graphics::ps_input_ena`). Found from values across 23,022 dumped images, not a console document: a 16-bit word next to the interpolant-count word, one value per pixel program, covering the VGPRs the program reads on entry in about 96% of programs (the rest read implausibly high VGPRs), and with a barycentric bit set wherever the code interpolates. The image holds one such word; it is taken as both `SPI_PS_INPUT_ENA` and `SPI_PS_INPUT_ADDR` (the VGPR layout), so a console that packs VGPRs by a different ADDR would place them elsewhere. When present it replaces the guess from the VGPRs read (`graphics::container_with_inputs` carries the word after the metadata in the FSPG part; `pipeline::graphics_containers` decodes it). Guess: `POS_FIXED_PT` (bit 15) is the pixel's integer x in bits 0-15 and y in bits 16-31, made as `uint(pos.x) | uint(pos.y) << 16` from `SV_Position` (the programs read it as 16-bit halves and as an `a16` image address); a sample-rate or sub-pixel meaning is not modelled. Guess: the line stipple coordinate (bit 7) reads 0, as for a triangle; lines are not modelled.
* **Pixel user SGPRs.** Guess: the same image holds `SPI_SHADER_PGM_RSRC2_PS`, whose `USER_SGPR` field (bits 1-5) is the pixel program's user SGPR count: the word at byte 0x3c when word 1 is 4, and at 0x50 when it is 6 (`graphics::ps_user_sgprs`; the word 0x14 bytes later has the same field). Found from values across 23,044 images of one Series X run (#432), not a console document: in all 19,342 images whose pixel program moves its primitive mask to M0 for interpolation, the field is that mask's SGPR, the one after the user SGPRs, also in the 952 where the mask sits above the last root parameter the metadata names. The part carries the count after the input enables (`graphics::container_with_inputs`; the enables word is 0 when the image gives none), and a pixel program's last root constants reach it (below, "Root constants of a guessed pixel program"). On a 21,579-shader corpus of that run, with each pixel container rebuilt with its image's count: 3 pixel programs translate (`effdd754ccbf3efd`, the Series X upscale program that is the only writer of the 2560x1440 picture, `6ceb02f77b5024e6`, `c371ae91d6e36c4a`), none regress, and one output changes: `616aee4a0258dad2` reads s13, which read as 0 (above a primitive mask guessed at s11) and is now the fourth dword of its root constants, s10 to s14 (15 user SGPRs). Seven more pixel programs refused as "a hardware SGPR input" (s17, which the image confirms) did not read the mask for more than M0: they reuse its register for a load or a `v_readfirstlane` of other data, and the join of the mask with that value looked like the mask read as data. A join with a value made from other data now ends the mask's trail (`PrimMaskUses::is_prim_mask_only`), and they translate (`8cb18f43378f99c9` is bound in the world).
* **Pixel input enables.** Guess: a 0x1c8 slot's register image (pair 0) holds `SPI_PS_INPUT_ENA` at byte 0x58 when its word 1 is 4, and at 0xac when word 1 is 6 (`graphics::ps_input_ena`). Found from values across 23,022 dumped images, not a console document: a 16-bit word next to the interpolant-count word, one value per pixel program, covering the VGPRs the program reads on entry in about 96% of programs (the rest read implausibly high VGPRs), and with a barycentric bit set wherever the code interpolates. The image holds one such word; it is taken as both `SPI_PS_INPUT_ENA` and `SPI_PS_INPUT_ADDR` (the VGPR layout), so a console that packs VGPRs by a different ADDR would place them elsewhere. When present it replaces the guess from the VGPRs read (`graphics::container_with_inputs` carries the word after the metadata in the FSPG part; `pipeline::graphics_containers` decodes it). Guess: `POS_FIXED_PT` (bit 15) is the pixel's integer x in bits 0-15 and y in bits 16-31, made as `uint(pos.x) | uint(pos.y) << 16` from `SV_Position` (the programs read it as 16-bit halves and as an `a16` image address); a sample-rate or sub-pixel meaning is not modelled. Guess: the line stipple coordinate (bit 7) reads 0, as for a triangle; lines are not modelled. Guess, for a program whose description gives no enables (an image of another kind, or a container made before the enables rode in it): the last entry VGPR, when the code reads it only as 16-bit words (SDWA `WORD_0` / `WORD_1` sources), is taken as the fixed-point position (bit 15) instead of the next float system value (`graphics::word_only_entry_vgprs`). Seen in a world run on an M-series Mac: the full-screen programs that address their source by pixel (the final scene pass into the 3840x2160 swapchain buffer among them) got the float `position.y` bits where they unpack x and y words, so every pixel of a row read the same source texel: rows 0-127 one colour (low word 0), rows 128-2047 another (low word past the image), and every 16th row from 2048 a third (low word 0x800).
* **Root layout.** Each stage is converted with the host's layout of its arguments (`Binding::layout`: user data inline, then root views, then the page table), as compute is; with its immediate samplers as static samplers.
* **Typed image stores.** `image_store` with a dmask of fewer than four channels (and its `d16` form) writes the whole texel, with 0 in the channels dmask leaves out; the data VGPRs hold the enabled channels in turn. For a prefix dmask (0x1, 0x3, 0x7) this is not a guess: on GFX11 and older the hardware stores 0 in the missing trailing channels (LLVM 88421ea "[AMDGPU] Trim zero components from buffer and image stores"; Mesa 4a6ee2c4833 "aco: shrink buffer stores with undef/zero components"), as for typed buffer stores. For a gapped dmask (such as 0x5, or one without red) it is a guess: that evidence only covers trailing channels, and the 0 in the gaps is assumed the same way. A dmask of 0, whose effect is not documented, stays refused ("an image store of no channel").
* **State.** Blend, culling, depth, stencil, write masks and polygon offset from the register image (`Graphics::guess_from`, below; which polygon offset float is which is a guess), formats from the targets bound at the draw, strides from the vertex buffers bound; the host pipeline is made at the draw (`Pipe::Guess`, cached per formats and strides). Topology 17 (rectangle list) is drawn as a triangle list, so half of each rectangle: the fourth corner needs a geometry stage.
* **Copy propagation that does not settle.** The tracer's copy propagation (`Tracer::propagate_copies`) is an optimistic fixpoint whose phi rule is not monotone, so phis that feed each other across nested loops can cycle instead of settling (a register saved and restored inside an inner loop). After `MAX_ROUNDS` sweeps a phi that still changes is kept as a join, standing for itself. That never names a wrong origin, but it can retain less copy information than an exact answer would: a descriptor or address traced through such a phi may then be refused later where an exact propagation would have resolved it. Programs that settle within `MAX_ROUNDS` are not affected.
* **Vertex user data.** If a v2 vertex stage has a nonzero first user-data dword and a 0x41 register index below it, try those record indices relative to the header's start. Accept that layout only when it resolves an otherwise unbound address to a declared table or root view and agrees with existing root-address uses. The title's root slot and descriptor table offsets come from the record. Absolute indices remain the default until the register image is decoded.
* **SCC of `s_add_i32`, `s_sub_i32` and `s_addk_i32`.** The signed overflow, from the sign bits (RDNA2 ISA, SOP2 2 and 3, SOPK 15): for the adds, both sources of one sign and the result of the other (`s_addk_i32` takes its constant sign-extended); for the subtraction, sources of different signs and a result whose sign differs from the first source's. A shader that read it was refused before ("the carry of a scalar operation").
* **Undeclared SGPR addresses.** A load or store whose address base is a live-in SGPR pair no root parameter fills is taken as a title-memory address (as an address loaded from memory is), and lowers through the memory-space page table. The guessed layout declares such a pair as root constants so lowering can read it from the user-data block. Guesses: such a pair always holds a title address (the console's user data carries raw addresses), and its root-signature slot is the first free one - the register image does not yet say which root parameter holds the pair, so a draw whose title never set that slot fails loudly ("root parameter was never set"). A descriptor built around such an address is still refused, and a shader translated with a real (non-guessed) layout still refuses the undeclared read itself ("a hardware SGPR input").

* **Pixel primitive mask.** Scalar masks, shifts and unsigned bit-field extraction (`s_bfe_u32`) may feed M0 for interpolation. When the resulting value and SCC have no other use, the inferred primitive-mask SGPR anchors the existing POPS collision-id mapping in the next SGPR. A hand-assembled regression covers extraction and rejects exports of either the original or extracted mask, as well as observable SCC. This extends the guessed-path heuristic; it has not been verified against the seven remaining title shaders in issue #4.
* **Sample and gather variants.** Each `image_sample*` and `image_gather4*` suffix adds address VGPRs in the order of the RDNA2 ISA (section 8.2.5, "VGPR Usage"; LLVM's `AMDGPUSampleVariant` agrees): offset, bias, z-compare, derivatives, then the coordinates and the level or clamp. With `a16` the coordinates, level and clamp are f16 pairs and the derivatives stay 32-bit, one VGPR each: only the `_g16` opcodes (not translated) pack derivatives, each direction from a new VGPR. LLVM sizes the address so from gfx1010 to gfx1030; before #320 the derivatives were read as f16 pairs, and 1D and 3D gradient samples with `a16` were refused. The offset word holds three 6-bit signed offsets (x in bits 0-5, y 8-13, z 16-21). So `_o` is accepted on every sample the translator takes (`sampleLevel`, `sampleBias`, `sampleCmp`, `sampleCmpLevelZero`, `sampleGrad`): the offsets must be constant and within DXIL's -8..7, and a cube sample with offsets is refused. `image_gather4_c_lz` and `_c_lz_o` become `textureGatherCmp` (DXIL op 74). Guess: a comparison gather compares the channel its dmask picks, as a plain gather gathers it; DXIL compares red only, so any other channel is refused. Still refused: comparisons at an explicit level or with bias or gradients (`image_sample_c_l`, `_c_b`, `_c_d`: DXIL 1.7 and 1.8 operations), and comparison gathers at a computed level (`image_gather4_c`, `_c_l`, `_c_b`).
* **Computed pixel and vertex buffers.** In a guessed pixel or vertex shader, scalar and vector dword loads through linear descriptors with a known control word use the pool page table at the computed address. The descriptor supplies the stride, record count and bounds mode. The Metal host binds that table for both render stages, as for compute: each stage's root arguments get the table's address (`memory_args` in `native/host.rs`), and the heap and the pool buffers are made resident for the vertex and fragment stages (`bind_root_render` in `baremetal-metal`'s `gfx.rs`). Vertex shaders were refused ("a buffer descriptor built around a computed address") until the tester log in #123 showed four guessed ones; `addr_tests::guessed_vertex_buffer_reads_the_pool` draws with positions read this way. A pipeline the title describes (console state, not guessed) gets the table the same way: it was refused ("reads title memory through the page table in a graphics pipeline", one or two draws a world frame, shader 8157a974) only because the check allowed the table for guessed pipelines alone; `addr_tests::a_fragment_buffer_reads_the_pool_and_checks_record_bounds_in_guessed_and_described_pipelines` draws through both. The translator requires proof that the descriptor's swizzle flags are clear. Vector byte/halfword loads (`buffer_load_ubyte`, `sbyte`, `ushort`, `sshort`) also use this path, with zero/sign extension and bounds checked at the element width. Each byte is resolved separately, so halfwords can cross dword/page boundaries and carry into the address high word. Bounds mode 0 checks each component's starting offset against the stride; mode 3 checks its end. Bounds mode 2 skips range checks but still treats a zero record count as out of bounds. Alignment is a guess: these subword reads assume `SH_MEM_CONFIG.alignment_mode = UNALIGNED`; the register is not yet decoded, so DWORD/strict modes are not emulated. See the [AMD RDNA2 ISA](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture), sections 8.1.5 and 8.1.7 and the MUBUF opcode table. Hand-assembled translation tests and Windows GPU/WARP value tests cover this extension; it is not evidence that any of issue #4's seven title shaders now works. Any four SGPR dwords the translator cannot trace (last dword constant) are classed this way, so an image instruction can meet one too: as its sampler it is refused with "a sampler built from computed words" (all 17 such shaders of a story-load run, 27 November, built a constant sampler with `s_bfm_b64` and a 64-bit literal move; the descriptor tracer now folds `s_bfm_b64` of inline constants as it did `s_bfm_b32`, so those samplers are immediate ones), as a 128-bit image descriptor with "a computed buffer descriptor used as a view". Buffer accesses never give the second message. A refusal of an instruction without side effects is reported at the first instruction that needs its result, not at the image instruction.
* **Buffer loads through a descriptor around the code's constant table.** The console compiler builds a raw buffer descriptor around the table it appends to the code (`s_getpc_b64`, `s_add_u32` of the table's offset, a byte count in dword 2, control word `0x31016fac`) and reads it per lane with `buffer_load_dword ... offen` (the spline tables of an ACES output transform: the world's 64^3 display LUT, compute `1b1365c6711630be`). The translator read such tables through scalar and global loads but refused this vector buffer load. A load has no side effect, so the refusal was not reported: its result became a missing value and the program ran on without the table, writing one value (0.2278) to all 262,144 texels of the LUT; the tone-map then turned the whole world into a flat grey. `code_buffer_load` in `lower.rs` now reads the table's dwords, and 0 for a dword whose end passes the byte count (RDNA2 ISA table 35, mode 3; SOFFSET does not move the bound). Shortcut: every bounds mode is taken as mode 3, and an indexed (`idxen`) load is still refused. `addr_tests::a_buffer_load_through_a_descriptor_around_the_code_table_reads_it_on_the_gpu` covers it.
* **Halves at a dword's last byte.** Every 16-bit load and store at byte address `& 3 == 3` reaches the next dword: see "16-bit accesses at a dword's last byte" in native-host-2.md (#5).
* **Computed pixel and vertex buffers.** In a guessed pixel or vertex shader, scalar and vector dword loads through linear descriptors with a known control word use the pool page table at the computed address. The descriptor supplies the stride, record count and bounds mode. The Metal host binds that table for both render stages, as for compute: each stage's root arguments get the table's address (`memory_args` in `native/host.rs`), and the heap and the pool buffers are made resident for the vertex and fragment stages (`bind_root_render` in `baremetal-metal`'s `gfx.rs`). Vertex shaders were refused ("a buffer descriptor built around a computed address") until the tester log in #123 showed four guessed ones; `addr_tests::guessed_vertex_buffer_reads_the_pool` draws with positions read this way. The translator requires proof that the descriptor's swizzle flags are clear. Vector byte/halfword loads (`buffer_load_ubyte`, `sbyte`, `ushort`, `sshort`) also use this path, with zero/sign extension and bounds checked at the element width. Each byte is resolved separately, so halfwords can cross dword/page boundaries and carry into the address high word. Bounds mode 0 checks each component's starting offset against the stride; mode 3 checks its end. Bounds mode 2 skips range checks but still treats a zero record count as out of bounds. Alignment is a guess: these subword reads assume `SH_MEM_CONFIG.alignment_mode = UNALIGNED`; the register is not yet decoded, so DWORD/strict modes are not emulated. See the [AMD RDNA2 ISA](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture), sections 8.1.5 and 8.1.7 and the MUBUF opcode table. Hand-assembled translation tests and Windows GPU/WARP value tests cover this extension; it is not evidence that any of issue #4's seven title shaders now works. Any four SGPR dwords the translator cannot trace (last dword constant) are classed this way, so an image instruction can meet one too: as its sampler it is refused with "a sampler built from computed words" (all 17 such shaders of a story-load run, 27 November, built a constant sampler with `s_bfm_b64` and a 64-bit literal move; the descriptor tracer now folds `s_bfm_b64` of inline constants as it did `s_bfm_b32`, so those samplers are immediate ones), as a 128-bit image descriptor with "a computed buffer descriptor used as a view". Buffer accesses never give the second message. A refusal of an instruction without side effects is reported at the first instruction that needs its result, not at the image instruction.
* **Buffer loads through a descriptor around the code's constant table.** The console compiler builds a raw buffer descriptor around the table it appends to the code (`s_getpc_b64`, `s_add_u32` of the table's offset, a byte count in dword 2, control word `0x31016fac`) and reads it per lane with `buffer_load_dword ... offen` (the spline tables of an ACES output transform: the world's 64^3 display LUT, compute `1b1365c6711630be`). The translator read such tables through scalar and global loads but refused this vector buffer load. A load has no side effect, so the refusal was not reported: its result became a missing value and the program ran on without the table, writing one value (0.2278) to all 262,144 texels of the LUT; the tone-map then turned the whole world into a flat grey. `code_buffer_load` in `lower.rs` reads `buffer_load_{dword*,ubyte,sbyte,ushort,sshort}` (including `idxen` indexed loads using dword 1's stride and unaligned 16-bit loads straddling two dwords), applies all four RDNA2 ISA table 35 `OOB_SELECT` range checks without 32-bit unsigned wrap-around (SOFFSET does not move the bound), and refuses swizzled, `ADD_TID_ENABLE`, non-buffer, or store/atomic accesses. `addr_tests::a_buffer_load_through_a_descriptor_around_the_code_table_reads_it_on_the_gpu` covers dword loads on the GPU; subword, indexed, and multi-mode `OOB_SELECT` code-table loads are currently translation-tested in `gfx_refusal_tests`.
* **Thread-group info SGPR.** The compute system SGPR `COMPUTE_PGM_RSRC2` bit 10 enables (`TG_SIZE`) is synthesised: bits 0-5 the group's console wave count, bits 6-11 the console wave's index in the group (from the console-lane flat id when lanes are relabelled), the rest 0. Guess: the bit layout is RADV's reading of the register (`ac_unpack_param(tg_size, 6, 6)` for the wave index); the title's shaders only mask bits 6-11 and add `v_mbcnt` to get the thread's index. Before, these were refused as "the thread-group info SGPR" (5 unique shaders in a story-load run, 27 November). Tested on the GPU: `split_wave_tests::the_thread_group_info_sgpr_numbers_the_console_waves`.
* **Computed compute buffers.** A compute shader's buffer descriptor built around an address it computes (loaded from memory or passed in root constants) is treated like the pixel case above (same limits: loads only, linear, no swizzle) when the host uses title memory (`zero_copy_memory`). Before, such a load was refused ("a buffer descriptor built around a computed address"). Guess: compute shaders get the same subword alignment assumption (UNALIGNED). `addr_tests::a_compute_buffer_descriptor_around_a_computed_address_loads_title_memory` and `addr_tests::a_compute_buffer_descriptor_honours_stride_and_mode_zero_bounds_on_the_gpu` (`baremetal-gpu`) run it on Metal through the host's own translation of an FSPX container: a raw descriptor (bounds mode 3) over a root-constant address above 4 GiB, plus 16, loads per-lane dwords up to the byte count and 0 past it, while bounds mode 0 checks offsets against the descriptor's stride (reading 0 in every lane when stride is 0 or `offset >= stride`, and reading indexed records up to `num_records` otherwise). The translation is also tested in `gfx_refusal_tests.rs`. Stores, atomics and typed access through such a descriptor stay refused. Root constants in FSPX compute metadata (root type 0) are accepted as in graphics; a trailing block fills the user SGPRs up to the count `COMPUTE_PGM_RSRC2` declares (guess, see `native::constants_to_the_end`: the words after the first were read as "a hardware SGPR input", 19 unique shaders in a story-load run of 27 November, all past it now).
* **Indexed table buffers without a stride.** FSPX metadata gives a used resource no stride (0). A structured access by `idxen` through a buffer loaded from a descriptor table, with stride 0, used to be refused ("a structured buffer of unknown stride"). It now takes the element size from the view-stride table, as a buffer loaded from the resource heap does (the table entry's heap index is its table offset plus the load's, in the same heap). Guess: the host's view-stride table has an entry for every view slot, table entries included, and the views are raw (`descriptor/host.rs`). `heap_tests::an_indexed_load_through_a_table_buffer_without_a_stride_reads_its_elements` (`baremetal-gpu`) runs it on Metal through the host's translation of an FSPX container over 8-byte and 12-byte placed structured SRVs at a non-zero descriptor offset in the table, verifying per-lane element reads and out-of-bounds zeros. The translation is also tested in `gfx_refusal_tests.rs`. A stride the metadata gives is kept.
* **Typed buffer stores.** `buffer_store_format_x`, `_xy` and `_xyz` (and their `_d16_` forms) write the whole element, with 0 in the channels the instruction does not name. This is not a guess: on GFX11 and older the hardware stores 0 for them (LLVM 88421ea "[AMDGPU] Trim zero components from buffer and image stores"; Mesa 4a6ee2c4833 "aco: shrink buffer stores with undef/zero components"). A typed view cannot address bytes inside an element, so only a store at offset 0 lowers: no immediate offset, no `offen`, and a scalar offset register that is absent or proved to hold 0 by moves of the constant (`s_mov_b32 s2, 0`). Any other offset, also one that may be 0 at run time but is not proved so, is refused ("a typed buffer store at an offset") rather than dropped. The `idxen` index is the element and is not part of this.
* **SCC of `s_lshl1_add_u32`..`s_lshl4_add_u32`.** SCC is whether `(S0 << N) + S1`, taken in 64 bits, reaches 2^32: the add's carry or a bit the shift moves out (RDNA2 ISA, SOP2 46-49; the RDNA3 manual spells the 64-bit sum out). Mesa ACO ignores the bits shifted out (it fuses `s_lshl` and `s_add_u32` even when SCC is read); the manual is followed here. SCC was `result != 0` before.
* **Mesh-style vertex programs.** A vertex piece that exports primitives (`exp prim`) is an NGG program (7,718 of the 8,841 vertex pieces of a prologue run, 27 November), translated as a mesh shader (`emit::graphics::mesh_io`). Guesses, the register image being undecoded: the group size is `1 << k` lanes for the program's `v_lshrrev_b32 vN, k, v5` of the group input (k = 7 in every one sampled), the maximum vertex and primitive counts are the group size (the programs count both in 7 bits plus one), triangles, every output per vertex, LDS up to the highest `ds_*` offset plus 16 bytes (they share three dwords at offsets 0, 4 and 8). User data starts at s8, as for the console's merged stages (`HwStage::user_sgpr`); SGPRs the tracer infers as heaps or memory addresses are renumbered so. A constant EXEC (the programs' `s_mov_b64 exec, 1`) is lane 0 of each console wave: mesh lanes are the console's. Test: `emit::graphics::tests::a_vertex_program_exporting_primitives_is_a_mesh_program`.
* **Masked carry in a descriptor heap address.** After adding a byte offset to a table pointer, a shader can form the high word with `s_addc_u32 hi, 0, 0` and mask it to eight bits. The carry is either 0 or 1, so this mask preserves it. The address tracer removes a scalar AND when the mask retains every possibly set input bit, then checks the underlying high word. Regression: `resource::tests::a_mask_that_preserves_a_heap_address_carry_keeps_the_table_offset`.
* **`src_scc` carry in a descriptor heap or table address (`#258`).** When adding a 32-bit byte offset to a 32-bit descriptor heap or table base (`s_add_u32 lo, <base>, <offset>`), the compiler also forms the high word with `s_add_u32 hi, 0, src_scc` (or `src_scc, 0`) instead of `s_addc_u32`. `Tracer::scc_carry` (`resource.rs`) accepts that high word when `base` is a table or heap, one operand of the low `s_add_u32` is `base` itself (a copy stripped), and the high `s_add_u32` adds constant `0` and the exact `SCC` value left by that low `s_add_u32`; `s_add_i32`, non-zero constants, chained low adds, overwritten `SCC`, and 64-bit root descriptors stay refused (`resource::tests::a_heap_or_table_address_carry_added_as_scc_source_tracks_the_offset`).

* **Graphics shaders that index the heap themselves.** A guessed vertex, mesh or pixel shader that loads descriptors from an SGPR the tracer infers as a `ResourceHeap` base (a 32-bit address, high half 0; heap index = byte offset / 32 from 0) used to be refused ("indexes the descriptor heap itself"), although it translated: the translator reads those descriptors with `createHandleFromHeap`, and the host already binds the title's resource and sampler heaps at the converter's heap slots 0 and 1 for the vertex (or mesh) and fragment stages (`bind_root_render` in `baremetal-metal`), with the converter told the heaps are directly indexed (`msc.rs`). Only the refusal went (`native::shaders::unsupported`). Tests: `heap_tests` (a vertex, a mesh and a pixel shader each load the image descriptor at heap entry 1 and draw with its texel). shortcut: the host still keeps current only the heap entries device calls write and the first entries of bound tables (`remirror_tables`); a record the title copies with plain stores into an entry no bound table covers is not mirrored for a shader that indexes it, and reads what the entry held before. Compute shaders that index the heap themselves stayed refused until a compute value test covered them (below).
* **Compute programs that index the heap themselves.** A pair of the title's compute programs (wave32 and wave64, 160x90 groups, about 100 image reads and two four-channel image stores each; first guessed to be the deferred lighting, but the views their tables hold are 2048x1824 and 7680x90, so more likely a shadow pass, still a guess) loads a shadow map descriptor with `s_mov_b32 sN, s6; s_mov_b32 sN+1, 0; s_load_dwordx8 ..., s[N:N+1], <index * 32>`: s6 is a user SGPR no FSPX metadata record names (the records are two tables, at s4 and s5). It was refused as "a descriptor outside the heaps" (the address traced to title memory). FSPX compute programs now take the guessed graphics programs' heap inference (`native::infer_heaps`, guess: an undeclared user SGPR below the program's user SGPR count, used as a 32-bit descriptor base, is the resource or sampler heap), and the host no longer refuses compute shaders that index the heap (`Title::compute_pipe`): the heaps were already bound for compute at the converter's heap slots. Over the 1,756 compute containers a run's refusals dumped (`BAREMETAL_DUMP_REFUSED`), 74 now translate, all heap-indexing (translated offline by the `guess` example); those two programs move on to their next refusals ("a lane-mask join of an untracked mask: data, at a join of several edges" for the wave32 one, LDS in a split wave for the wave64 one). Test: `heap_tests::a_compute_shader_loads_a_texture_by_heap_index` (the title's shape: a UAV table at s4, the heap at s6; reads heap entry 1 on Metal).
  Four more compute programs (`0f6e2b2e2dd4b4f8`, `15a505084f355e59`, `4125e0d430431df4`, `e51f18f6d1133a8c`) index the heap through a waterfall loop over a per-thread index: `v_readfirstlane_b32 sI, ...; s_add_u32 lo, s6, sI; s_add_u32 hi, 0, src_scc; s_load_dwordx4 ..., s[lo:hi]`, then make the four dwords a raw view (stride cleared, record count scaled by it). The high half is the add's carry, not a constant 0, so `infer_roots` did not take s6 (s10 in `e51f18f6`, the SGPR right after the declared parameters in all four) for the heap and the loads stayed title memory ("a descriptor outside the heaps"). A compute program's inference now also takes the carry of the add that makes the low half (`Tracer::scc_carry_of_add`, the same form `Tracer::scc_carry` already takes for a declared heap); the guess is the one above. Graphics programs keep the constant-0 rule: the G-buffer mesh programs that load records this way do it at an SGPR the guessed layout gives no parameter but that is a root constant, and reading it as the heap draws nothing ([native-host-2.md](native-host-2.md#mesh-programs-a-waterfall-over-descriptors-at-an-address-passed-in-root-constants-open-11)), so those four stay refused. Test: `resource::tests::infer_roots_finds_a_heap_indexed_with_the_carry_as_high_half` (also checks that a mesh program and an unrelated add's carry infer nothing).
* **Mesh programs: uniform lane masks and root constants.** Two guesses let most of the title's mesh programs translate (27 November; of the 4,153 vertex programs a prologue run to the first world frame refused, 2,965 mesh programs now translate). (1) The G-buffer programs test a wave-uniform value as a lane mask: `v_cmp` of SGPRs, `s_and_b64 sN, vcc, exec`, then `s_mov_b32 sY, src_scc` and a branch on sY much later, inside an EXEC region of `lane < count` (`v_cmpx`). A mesh program has no ballot over the console's wave, but none is needed: when the mask is a VALU compare of SGPRs and constants made under the same EXEC, SCC is the compare's bit, in every lane, those outside EXEC included, as the console's wave holds it (`Lower::uniform_and_exec`; whatever EXEC is, a join of lane conditions included). Guess: EXEC is not empty there (the programs branch around their EXEC regions with `s_cbranch_execz`); with an empty EXEC the console's SCC is 0. Test: `emit::graphics::tests::a_mesh_program_keeps_the_scc_of_a_uniform_lane_mask`. (2) "A hardware SGPR input" in the mesh programs was not s0-s7 (of those only s3, the merged wave info, is read) but s22, user data 14: the b500 root constants are read as two dwords (13 and 14) with the descriptor heap's SGPR inferred at 15, while the metadata gives one. Root constants with no parameter after them but an inferred heap now reach up to the heap (guess: the heap SGPRs follow the last parameter's). Test: `root_constants_reach_up_to_an_inferred_heap`. `s_sext_i32_i8`/`_i16` are lowered too. Neither sets SCC (RDNA2 ISA, SOP1), so a compare before them still decides a select after them; the Windows GPU test `emit::valu_tests::scalar_sign_extensions_keep_scc` checks that SCC is kept. Value tests on Metal (`baremetal-gpu`): `mesh_tests::a_mesh_program_branches_on_the_scc_of_a_uniform_lane_mask` (the SCC rule decides whether a mesh triangle is drawn), `addr_tests::scalar_sign_extensions_on_the_gpu` and `addr_tests::a_compare_with_dpp_reads_the_quad_neighbour_on_the_gpu` (`quad_perm:[2,3,0,1]` of a compare, per lane).
  Later the same day: the NGG vertex programs ahead of the G-buffer (`08173be1`, `d7447e18`, `f537f5a1`) test EXEC without such a mask instead. The compare is ANDed with an `s_cselect` of -1 and 0 by SCC, then `s_andn2_b64 sN, exec, mask`, and its SCC is kept and branched on. The atoms of the mask are not all uniform: a compare holds 0 outside its own EXEC, which shows up as that EXEC's atoms. On the current EXEC, though, those atoms are decided (`Bools::decides`), and what is left is uniform. So SCC is the mask's bit with those atoms fixed, or its complement for `s_andn2` (`Lower::uniform_with_exec`; same guess as above: EXEC is not empty). The three programs now get from 0xf30 to about 0x7c2c. There they stop at "a cross-lane operation in a mesh shader": a `v_readlane` of an SGPR spill whose lane was written on two paths into a join. The spill analysis (`restored`) maps a read back to one value only. Of 8,843 dumped vertex programs, 37 more translate (8,121 to 8,158), and none regress. Tests: `emit::graphics::tests::a_mesh_program_keeps_the_scc_of_exec_without_a_uniform_lane_mask`, and on Metal `mesh_tests::a_mesh_program_branches_on_the_scc_of_exec_without_a_uniform_lane_mask` (both atoms decide whether the triangle is drawn).
  Then three more rules take all three programs through. (1) A `v_readlane_b32` of a constant lane reads a VGPR that only `v_writelane_b32` fills on every path (an SGPR spill). It is the value written there, and where paths wrote different SGPRs into a VGPR join, a phi of them (`Lower::spill_slot`; the phis are filled with the other joins). The structure's `restored` map holds one value per read-back, so it could not take this. (2) The compiler swaps two SGPRs by three XORs, a mask's and data's say. The last XOR is a copy of what it XORs back out (`structure::xored_back`). In lowering, that gives the data its number back (`Lower::xor_copies`), where it used to be "a lane mask read as data". (3) `Lanes::unchanged` follows those XOR copies too, and the two halves of a wave64 copy each on their own (one half moved by `s_mov_b32`, the other swapped). All three programs now translate offline. Of the dumped corpora, 26 more vertex programs translate (8,163 to 8,189 on main's merged code) and 5 more compute programs (398 to 403), with none regressing. Tests:
  * `emit::graphics::tests::a_mesh_program_reads_back_an_sgpr_spilled_on_two_paths`
  * `emit::graphics::tests::a_mesh_program_swaps_a_mask_and_data_by_three_xors`
  * on Metal, `mesh_tests::a_mesh_program_reads_back_a_spill_joined_and_swapped_with_a_mask`, where the spilled scale decides whether the triangle is drawn
  * `split_wave_tests::a_mask_a_divergent_loop_swaps_away_and_back_by_xors_is_the_mask_it_entered_with`

  Each test fails without its rule. The per-half copy has no test of its own; the vertex programs above need it.
* **Mesh programs: a descriptor waterfall (open, #11):** see [native-host-2.md](native-host-2.md#mesh-programs-a-waterfall-over-descriptors-at-an-address-passed-in-root-constants-open-11).
* **Missing vertex stage.** When both vertex piece pairs are empty, skip the slot. A vertex-only slot can still draw depth. The raw 0x1c8 mesh register layout still needs decoding; mesh pipelines supplied as native shader containers now use the path described below. Pixel shaders with opaque lane masks, system inputs the signature lacks, and vertex fetches with other formats are refused (see the frame log).
* **A mask swapped by `s_xor_b64` in a 32-lane program is the mask it gives back.** The tile classifiers (`f1a0f42fc6c79ad7`, `3ade34337c5736e1`, two of the indirect dispatches that write the 80x45 tile texture the output draw reads) leave a waterfall loop by swapping SGPR pairs with three `s_xor_b64`, though they are 32-lane programs, then join the swapped loop masks with what the loop's EXEC-zero skip brings and AND them with EXEC. The structure modelled no 64-bit scalar operation of a 32-lane program, so the swapped value was an opaque lane function and the join was refused ("a lane-mask join of an untracked mask: data, at a join of several edges"). `Lanes::mask` now takes a swap's last XOR (`structure::xored_back`, of either width, each dword on its own) as the mask it gives back. Moves stay `Lanes::sop`'s: taking 64-bit moves of a 32-lane program as mask copies too made 8 pixel programs read such a copy as a host-lane mask number, which they cannot ("not written by a scalar ALU instruction"). Not a guess: the last XOR of a swap holds the other register's bits exactly, in every lane, so each lane's bit is the copied mask's (proof as for `xored_back` above); with console lanes or split host waves the bits are then lowered as for that mask itself. A third XOR with any other register is no swap and stays refused. In these two programs the copied masks are ORed in a waterfall loop only with bits of the pass's EXEC, and the loop leaves by `s_cbranch_scc1` of `s_andn2_wrexec`, a wave-wide branch, so every lane leaves on the same pass and reads the final mask (the #257 shape does not arise). Tests: `split_wave_tests::a_mask_swapped_into_a_pair_by_64_bit_xors_in_a_32_lane_wave_is_that_mask_at_a_join` (Metal values, and the look-alike refused).
* **Missing vertex stage.** When both vertex piece pairs are empty, skip the slot. A vertex-only slot can still draw depth. Mesh pipelines still need their stage registers decoded. Pixel shaders with opaque lane masks, system inputs the signature lacks, and vertex fetches with other formats are refused (see the frame log).
* **`v_cvt_pknorm_u16_f32`, `v_cvt_pknorm_i16_f32` and NaN.** Assumption: a NaN source packs as 0. No public source states what the hardware gives; this follows Direct3D's float-to-normalized conversion rule, and the code comment marks it as a guess. The rest is not a guess: src0 in the low half and src1 in the high half (RDNA2 ISA, Mesa ACO), clamped, scaled and rounded to nearest even (Mesa NIR `pack_unorm_1x16` / `pack_snorm_1x16`).
* **`s_pack_{ll,lh,hh}_b32_b16`, `s_bfm_b64`, `s_bitreplicate_b64_b32`, `v_mad_u32_u16`.** Lowered from the RDNA2 ISA opcode tables (SOP2 50-52 and 37, SOP1 59, VOP3 883); none writes SCC. `s_bfm_b64` reads six bits of each count, as its opcode entry says (the summary table's `[4:0]` is the 32-bit form's). `v_mad_u32_u16` takes op_sel bits 0 and 1 (table 21) to pick the high halves of src0 and src1; op_sel bits 2 and 3 (the 32-bit addend and result) and source modifiers have no documented meaning and are refused rather than guessed.
* **Refused shaders.** `BAREMETAL_DUMP_REFUSED=<dir>` writes the container of each shader the native host cannot translate as `<stage>_<hash>.bin` (the hash the refusal log line names); with `BAREMETAL_DUMP_ALL_SHADERS=1` every shader translated. A compute container carries the FSPX part (code, kind 6; metadata, kind 7); a guessed graphics one the `FSPG` part. Game data: keep the folder outside the repo.
* **Debugging.** `cargo run -p baremetal-shader --example disasm` (`BAREMETAL_PIECE=<piece>`) disassembles a dumped code piece; `--example guess` (`BAREMETAL_STAGE=vs|ps BAREMETAL_CODE BAREMETAL_META`) runs the guessed translation on a pair; `--example sweep` translates a whole folder of dumped containers ("Sweeping a shader corpus").

### Native present planes

The measured title run presents two RGBA8 planes: plane 0 is the finished, tone-mapped
1280x720 scene with alpha near zero; plane 1 is a 3840x2160 UI/HUD texture, transparent
outside the UI. Showing only the largest plane therefore hides the scene. The native host
now composites the first resources of two known texture planes in the drawable's existing
full-screen render pass. Both inputs use linear scaling to the output size and their own
format handling, including plain views of sRGB textures to preserve stored display values.
The bottom picture still determines SDR/HDR presentation. Pipelines and sRGB views are
cached; compositing needs no intermediate texture, per-frame resource allocation or readback.
[Interfaces for the recompiler](native-host-platform.md#interfaces-for-the-recompiler)

<a name="exceptions-threads-and-files-on-macos-nativeseh-host_posix"></a>

[Exceptions, threads and files on macOS (`native::seh`, `host_posix`)](native-host-platform.md#exceptions-threads-and-files-on-macos-nativeseh-host_posix)

<a name="running-a-title-natively-baremetal-run-on-macos"></a>

[Running a title natively (`baremetal run` on macOS)](native-host-platform.md#running-a-title-natively-baremetal-run-on-macos)

<a name="next-steps-in-order"></a>

[Next steps, in order](native-host-platform.md#next-steps-in-order)

<a name="the-c-runtime-host_posixucrt"></a>

[The C runtime (`host_posix/ucrt`)](native-host-platform.md#the-c-runtime-host_posixucrt)

<a name="descriptors-changed-after-loading"></a>

[Descriptors changed after loading](native-host-textures.md#descriptors-changed-after-loading)

<a name="known-limits-of-this-slice"></a>

[Known limits of this slice](native-host-platform.md#known-limits-of-this-slice)

<a name="constant-operands-of-packed-16-bit-instructions"></a>

[Constant operands of packed 16-bit instructions](native-host-shaders.md#constant-operands-of-packed-16-bit-instructions)

<a name="root-signatures-without-a-host-d3d12dll"></a>

[Root signatures without a host `d3d12.dll`](native-host-shaders.md#root-signatures-without-a-host-d3d12dll)

<a name="lane-masks-holding-lanes-elsewhere-read-as-data"></a>

[Lane masks holding lanes elsewhere, read as data](native-host-shaders.md#lane-masks-holding-lanes-elsewhere-read-as-data)

<a name="buffer-atomic-subtraction"></a>

[Buffer atomic subtraction](native-host-shaders.md#buffer-atomic-subtraction)

<a name="integer-pairs-packed-to-16-bits"></a>

[Integer pairs packed to 16 bits](native-host-shaders.md#integer-pairs-packed-to-16-bits)

<a name="clamped-integer-sums-and-differences"></a>

[Clamped integer sums and differences](native-host-shaders.md#clamped-integer-sums-and-differences)

<a name="a-half-kept-by-one-v_fma_mix-and-replaced-by-the-other"></a>

[A half kept by one `v_fma_mix` and replaced by the other](native-host-shaders.md#a-half-kept-by-one-v_fma_mix-and-replaced-by-the-other)

<a name="barycentrics-read-as-data"></a>

[Barycentrics read as data](native-host-shaders.md#barycentrics-read-as-data)

<a name="lds-instructions-addressed-by-m0"></a>

[LDS instructions addressed by M0](native-host-shaders.md#lds-instructions-addressed-by-m0)

<a name="legacy-multiply-adds-on-rdna2-321"></a>

[Legacy multiply-adds on RDNA2 (#321)](native-host-shaders.md#legacy-multiply-adds-on-rdna2-321)

<a name="scalar-absolute-difference"></a>

[Scalar absolute difference](native-host-shaders.md#scalar-absolute-difference)

<a name="doubles-531"></a>

[Doubles (#531)](native-host-shaders.md#doubles-531)

<a name="16-bit-reads-of-inputs-not-marked-16-bit"></a>

[16-bit reads of inputs not marked 16-bit](native-host-shaders.md#16-bit-reads-of-inputs-not-marked-16-bit)

<a name="16-bit-parameters-of-guessed-pipelines"></a>

[16-bit parameters of guessed pipelines](native-host-shaders.md#16-bit-parameters-of-guessed-pipelines)

<a name="bring-up-diagnostics-native-path"></a>

[Bring-up diagnostics (native path)](native-host-diagnostics.md#bring-up-diagnostics-native-path)

<a name="sweeping-a-shader-corpus"></a>

[Sweeping a shader corpus](native-host-shaders.md#sweeping-a-shader-corpus)

<a name="lane-masks-joined-with-data"></a>

[Lane masks joined with data](native-host-shaders.md#lane-masks-joined-with-data)

<a name="liveness-of-phi-edges-a-bound-on-the-paths-walked"></a>

[Liveness of phi edges: a bound on the paths walked](native-host-shaders.md#liveness-of-phi-edges-a-bound-on-the-paths-walked)

<a name="console-pipeline-descriptions-device-slots-0x1c8-and-0x218"></a>

[Console pipeline descriptions (device slots 0x1c8 and 0x218)](native-host-gpu.md#console-pipeline-descriptions-device-slots-0x1c8-and-0x218)

<a name="guessed-graphics-pipelines-baremetal_guess_graphics1"></a>

[Guessed graphics pipelines (`BAREMETAL_GUESS_GRAPHICS=1`)](native-host-rendering.md#guessed-graphics-pipelines-baremetal_guess_graphics1)

<a name="native-present-planes"></a>

[Native present planes](native-host-rendering.md#native-present-planes)

<a name="why-guessed-draws-leave-the-target-black-findings"></a>

[Why guessed draws leave the target black (findings)](native-host-rendering.md#why-guessed-draws-leave-the-target-black-findings)

<a name="the-fullscreen-quad-draws-trace-of-what-they-bind"></a>

[The fullscreen quad draws (trace of what they bind)](native-host-rendering.md#the-fullscreen-quad-draws-trace-of-what-they-bind)

<a name="rectangle-lists-dropped-command-counters-variants-guessed-path"></a>

[Rectangle lists, dropped-command counters, variants (guessed path)](native-host-rendering.md#rectangle-lists-dropped-command-counters-variants-guessed-path)

<a name="the-sampled-targets-title-memory-and-the-compute-at-frame-600"></a>

[The sampled target's title memory, and the compute at frame ~600](native-host-rendering.md#the-sampled-targets-title-memory-and-the-compute-at-frame-600)

<a name="the-int3-at-image0x4dcbc9d-analysis-nativeperf"></a>

[The int3 at image+0x4dcbc9d (analysis, `native/perf`)](native-host-rendering.md#the-int3-at-image0x4dcbc9d-analysis-nativeperf)

<a name="what-the-boot-waits-on-20-to-50-s-runs-call-profile-and-failing-call-trace"></a>

[What the boot waits on (20 to 50 s runs, call profile and failing-call trace)](native-host-rendering.md#what-the-boot-waits-on-20-to-50-s-runs-call-profile-and-failing-call-trace)

<a name="extra-vertex-outputs-periodic-dumps-first-content-draws"></a>

[Extra vertex outputs, periodic dumps, first content draws](native-host-rendering.md#extra-vertex-outputs-periodic-dumps-first-content-draws)

<a name="the-content-draws-baremetal_trace_contentdirsecondsformat"></a>

[The content draws (`BAREMETAL_TRACE_CONTENT=<dir>[,<seconds>[,<format>]]`)](native-host-rendering.md#the-content-draws-baremetal_trace_contentdirsecondsformat)

<a name="rectangle-corner-order-a-content-pixel-shader-and-the-depth-suspect"></a>

[Rectangle corner order, a content pixel shader, and the depth suspect](native-host-rendering.md#rectangle-corner-order-a-content-pixel-shader-and-the-depth-suspect)

<a name="split-pixel-inputs-depth-video-guessed-path"></a>

[Split pixel inputs, depth, video (guessed path)](native-host-rendering.md#split-pixel-inputs-depth-video-guessed-path)

<a name="the-logo-and-why-the-content-draws-are-invisible-constant-buffer-reads-zero-in-their-vertex-shader"></a>

[The logo, and why the content draws are invisible (constant buffer reads zero in their vertex shader)](native-host-rendering.md#the-logo-and-why-the-content-draws-are-invisible-constant-buffer-reads-zero-in-their-vertex-shader)

<a name="first-real-frame-two-causes-of-the-zero-constant-buffers-resolved"></a>

[First real frame: two causes of the zero constant buffers (resolved)](native-host-rendering.md#first-real-frame-two-causes-of-the-zero-constant-buffers-resolved)

<a name="green-movie-frames-textures-written-after-their-first-upload-resolved"></a>

[Green movie frames: textures written after their first upload (resolved)](native-host-rendering.md#green-movie-frames-textures-written-after-their-first-upload-resolved)

<a name="texture-sync-without-the-hosts-lock-27-november-series-s-headless"></a>

[Texture sync without the host's lock (27 November, Series S, headless)](native-host-rendering.md#texture-sync-without-the-hosts-lock-27-november-series-s-headless)

<a name="text-drawn-as-boxes-blend-from-the-0x1c8-register-image-resolved"></a>

[Text drawn as boxes: blend from the 0x1c8 register image (resolved)](native-host-rendering.md#text-drawn-as-boxes-blend-from-the-0x1c8-register-image-resolved)

<a name="method-tables-checked-against-the-gdk-reference-40"></a>

[Method tables checked against the GDK reference (#40)](native-host-rendering.md#method-tables-checked-against-the-gdk-reference-40)

<a name="kit-gaps-the-title-may-hit-baremetal_trace_kit1"></a>

[Kit gaps the title may hit (`BAREMETAL_TRACE_KIT=1`)](native-host-rendering.md#kit-gaps-the-title-may-hit-baremetal_trace_kit1)

<a name="indirect-mesh-dispatches-dispatchmeshx"></a>

[Indirect mesh dispatches (`DispatchMeshX`)](native-host-rendering.md#indirect-mesh-dispatches-dispatchmeshx)

<a name="dropped-work-is-logged-loudly"></a>

[Dropped work is logged loudly](native-host-rendering.md#dropped-work-is-logged-loudly)

<a name="title-memory-view-pairs-of-released-pools-are-reused"></a>

[Title memory view pairs of released pools are reused](native-host-rendering.md#title-memory-view-pairs-of-released-pools-are-reused)

<a name="placed-textures-are-released"></a>

[Placed textures are released](native-host-rendering.md#placed-textures-are-released)

<a name="a-placed-view-at-a-gpu-written-textures-address"></a>

[A placed view at a GPU-written texture's address](native-host-rendering.md#a-placed-view-at-a-gpu-written-textures-address)

<a name="a-byte-budget-on-host-texture-copies-294"></a>

[A byte budget on host texture copies (#294)](native-host-rendering.md#a-byte-budget-on-host-texture-copies-294)

<a name="one-copy-per-range-of-title-memory-356"></a>

[One copy per range of title memory (#356)](native-host-rendering.md#one-copy-per-range-of-title-memory-356)

<a name="a-views-component-mapping"></a>

[A view's component mapping](native-host-rendering.md#a-views-component-mapping)

<a name="bcpack-index-order-in-bc1-three-colour-and-bc4-six-value-blocks"></a>

[BCPack index order in BC1 three-colour and BC4 six-value blocks](native-host-rendering.md#bcpack-index-order-in-bc1-three-colour-and-bc4-six-value-blocks)

<a name="a-views-minimum-lod-clamp"></a>

[A view's minimum LOD clamp](native-host-rendering.md#a-views-minimum-lod-clamp)

<a name="texture-views-over-2d-arrays"></a>

[Texture views over 2D arrays](native-host-rendering.md#texture-views-over-2d-arrays)

<a name="earlier-eager-typed-buffer-implementation-historical"></a>

[Earlier eager typed-buffer implementation (historical)](native-host-rendering.md#earlier-eager-typed-buffer-implementation-historical)

<a name="typed-and-structured-buffer-views-lazily-carry-a-metal-texture_buffer"></a>

[Typed and structured buffer views lazily carry a Metal `texture_buffer`](native-host-rendering.md#typed-and-structured-buffer-views-lazily-carry-a-metal-texture_buffer)

<a name="stage-in-vertex-buffers-index-buffers-and-blits-across-non-linear-title-pages-442"></a>

[Stage-in vertex buffers, index buffers, and blits across non-linear title pages (`#442`)](native-host-rendering.md#stage-in-vertex-buffers-index-buffers-and-blits-across-non-linear-title-pages-442)

<a name="a-command-buffer-the-gpu-fails-still-pays-its-signals-and-value-writes"></a>

[A command buffer the GPU fails still pays its signals and value writes](native-host-rendering.md#a-command-buffer-the-gpu-fails-still-pays-its-signals-and-value-writes)

<a name="a-command-buffer-the-gpu-never-reports-on-is-paid-too"></a>

[A command buffer the GPU never reports on is paid too](native-host-rendering.md#a-command-buffer-the-gpu-never-reports-on-is-paid-too)

<a name="a-held-wait-is-broken-after-baremetal_hold_limit"></a>

[A held wait is broken after `BAREMETAL_HOLD_LIMIT`](native-host-rendering.md#a-held-wait-is-broken-after-baremetal_hold_limit)

<a name="a-refused-submission-still-pays-its-value-writes"></a>

[A refused submission still pays its value writes](native-host-rendering.md#a-refused-submission-still-pays-its-value-writes)

<a name="a-split-submission-still-pays-its-fence-signals"></a>

[A split submission still pays its fence signals](native-host-rendering.md#a-split-submission-still-pays-its-fence-signals)

<a name="a-pass-refused-mid-encoding-ends-its-encoder"></a>

[A pass refused mid-encoding ends its encoder](native-host-rendering.md#a-pass-refused-mid-encoding-ends-its-encoder)

<a name="heap-samplers-live-as-long-as-the-backend"></a>

[Heap samplers live as long as the backend](native-host-rendering.md#heap-samplers-live-as-long-as-the-backend)

<a name="cpu-texture-transfers-are-bounds-checked"></a>

[CPU texture transfers are bounds-checked](native-host-rendering.md#cpu-texture-transfers-are-bounds-checked)

<a name="rectangle-list-corners-and-the-brightness-logo-resolved-16"></a>

[Rectangle-list corners and the Brightness logo (resolved, #16)](native-host-rendering.md#rectangle-list-corners-and-the-brightness-logo-resolved-16)

<a name="raster-depth-stencil-and-write-mask-from-the-register-image"></a>

[Raster, depth, stencil and write mask from the register image](native-host-rendering.md#raster-depth-stencil-and-write-mask-from-the-register-image)

<a name="the-first-world-frame-is-black-27-november-series-s-headless"></a>

[The first world frame is black (27 November, Series S, headless)](native-host-rendering.md#the-first-world-frame-is-black-27-november-series-s-headless)

<a name="render-targets-of-different-sizes"></a>

[Render targets of different sizes](native-host-rendering.md#render-targets-of-different-sizes)

<a name="independent-depth-and-stencil-clears"></a>

[Independent depth and stencil clears](native-host-rendering.md#independent-depth-and-stencil-clears)

<a name="large-sampled-textures-without-their-top-mips-baremetal_texture_drop_top_mip1-or-2"></a>

[Large sampled textures without their top mips (`BAREMETAL_TEXTURE_DROP_TOP_MIP=1` or `2`)](native-host-rendering.md#large-sampled-textures-without-their-top-mips-baremetal_texture_drop_top_mip1-or-2)

<a name="gpu-written-textures-copied-back-into-title-memory-baremetal_texture_back1"></a>

[GPU-written textures copied back into title memory (`BAREMETAL_TEXTURE_BACK=1`)](native-host-rendering.md#gpu-written-textures-copied-back-into-title-memory-baremetal_texture_back1)

<a name="a-pool-link-with-a-garbage-offset-image0x4dac5bf-339"></a>

[A pool link with a garbage offset (image+0x4dac5bf, #339)](native-host-rendering.md#a-pool-link-with-a-garbage-offset-image0x4dac5bf-339)

<a name="size-queries-of-writable-images-read-0-fixed"></a>

[Size queries of writable images read 0 (fixed)](native-host-rendering.md#size-queries-of-writable-images-read-0-fixed)

<a name="stencil-plane-views-read-the-stencil-in-green"></a>

[Stencil-plane views read the stencil, in green](native-host-rendering.md#stencil-plane-views-read-the-stencil-in-green)

<a name="a-loop-left-lane-by-lane-before-a-null-export-is-no-discard"></a>

[A loop left lane by lane before a null export is no discard](native-host-rendering.md#a-loop-left-lane-by-lane-before-a-null-export-is-no-discard)

<a name="texture-formats-the-host-lacked"></a>

[Texture formats the host lacked](native-host-rendering.md#texture-formats-the-host-lacked)

<a name="cube-cube-array-3d-and-1d-texture-views-uav-mip-words-and-heap-samplers-16"></a>

[Cube, cube-array, 3D and 1D texture views, UAV mip words and heap samplers (#16)](native-host-rendering.md#cube-cube-array-3d-and-1d-texture-views-uav-mip-words-and-heap-samplers-16)

<a name="scaled-byte-vertex-fetches"></a>

[Scaled byte vertex fetches](native-host-rendering.md#scaled-byte-vertex-fetches)

<a name="whole-wave-sections-the-simulation-does-not-follow"></a>

[Whole-wave sections the simulation does not follow](native-host-shaders.md#whole-wave-sections-the-simulation-does-not-follow)

<a name="groups-whose-lanes-are-not-a-multiple-of-64-wave32-host"></a>

[Groups whose lanes are not a multiple of 64 (wave32 host)](native-host-shaders.md#groups-whose-lanes-are-not-a-multiple-of-64-wave32-host)

<a name="executeindirect-on-the-native-host"></a>

[ExecuteIndirect on the native host](native-host-gpu.md#executeindirect-on-the-native-host)

<a name="wine-route-fixes-ported-to-the-native-host-2026-11-26"></a>

[Wine-route fixes ported to the native host (2026-11-26)](native-host-platform.md#wine-route-fixes-ported-to-the-native-host-2026-11-26)

<a name="native-mesh-pipelines-known-containers-raw-0x1c8-layout-still-open"></a>

[Native mesh pipelines (known containers; raw 0x1c8 layout still open)](native-host-gpu.md#native-mesh-pipelines-known-containers-raw-0x1c8-layout-still-open)

<a name="mesh-programs-over-metals-output-limit"></a>

[Mesh programs over Metal's output limit](native-host-gpu.md#mesh-programs-over-metals-output-limit)

<a name="native-shader-translation-without-a-gpu"></a>

[Native shader translation without a GPU](native-host-shaders.md#native-shader-translation-without-a-gpu)

<a name="dispatchx-with-thread-counts"></a>

[`DispatchX` with thread counts](native-host-gpu.md#dispatchx-with-thread-counts)

<a name="g-buffer-and-upscale-pipelines-refused-guessed-path"></a>

[G-buffer and upscale pipelines refused (guessed path)](native-host-rendering.md#g-buffer-and-upscale-pipelines-refused-guessed-path)

<a name="the-g-buffers-mesh-draws-dispatch-no-groups-their-culling-shaders-were-refused-182"></a>

[The G-buffer's mesh draws dispatch no groups: their culling shaders were refused (#182)](native-host-rendering.md#the-g-buffers-mesh-draws-dispatch-no-groups-their-culling-shaders-were-refused-182)

<a name="heap-buffer-views-not-linear-in-one-pool-258"></a>

[Heap buffer views not linear in one pool (#258)](native-host-textures.md#heap-buffer-views-not-linear-in-one-pool-258)

<a name="view-addresses-on-the-native-host-306"></a>

[View addresses on the native host (#306)](native-host-textures.md#view-addresses-on-the-native-host-306)

<a name="descriptor-dwords-read-as-data"></a>

[Descriptor dwords read as data](native-host-textures.md#descriptor-dwords-read-as-data)

<a name="the-devices-own-memory-ceiling-logged-at-native-host-startup-issue-8"></a>

[The device's own memory ceiling, logged at native host startup (issue #8)](native-host-diagnostics.md#the-devices-own-memory-ceiling-logged-at-native-host-startup-issue-8)

<a name="each-submission-drains-its-own-autorelease-pool"></a>

[Each submission drains its own autorelease pool](native-host-diagnostics.md#each-submission-drains-its-own-autorelease-pool)

<a name="reverb-and-convolution-dsp-chaddll-a-cpu-fallback-baremetal_guess_dsp1"></a>

[Reverb and convolution DSP (`chad.dll`), a CPU fallback (`BAREMETAL_GUESS_DSP=1`)](native-host-platform.md#reverb-and-convolution-dsp-chaddll-a-cpu-fallback-baremetal_guess_dsp1)

<a name="depth-stencil-textures-are-not-watched-or-uploaded-from-cpu-memory"></a>

[Depth-stencil textures are not watched or uploaded from CPU memory](native-host-textures.md#depth-stencil-textures-are-not-watched-or-uploaded-from-cpu-memory)

<a name="depth-textures-compute-writes-colour-twins-258"></a>

[Depth textures compute writes: colour twins (#258)](native-host-textures.md#depth-textures-compute-writes-colour-twins-258)

<a name="command-buffers-of-at-most-n-passes"></a>

[Command buffers of at most N passes](native-host-gpu.md#command-buffers-of-at-most-n-passes)

<a name="the-g-buffers-shards-a-mesh-programs-first-lane-read-was-each-host-waves-517"></a>

[The G-buffer's shards: a mesh program's first-lane read was each host wave's (#517)](native-host-gpu.md#the-g-buffers-shards-a-mesh-programs-first-lane-read-was-each-host-waves-517)

<a name="the-g-buffers-shards-a-mesh-programs-first-lane-read-was-each-host-waves-517-1"></a>

[The G-buffer's shards: a mesh program's first-lane read was each host wave's (#517)](native-host-gpu.md#the-g-buffers-shards-a-mesh-programs-first-lane-read-was-each-host-waves-517-1)

<a name="zero-count-dispatches-draws-and-buffer-blits"></a>

[Zero-count dispatches, draws and buffer blits](native-host-gpu.md#zero-count-dispatches-draws-and-buffer-blits)

<a name="described-pipeline-rectangle-list-draws-complete-their-outputs"></a>

[Described pipeline rectangle-list draws complete their outputs](native-host-gpu.md#described-pipeline-rectangle-list-draws-complete-their-outputs)

<a name="described-rectangle-lists-with-stage-in-attributes"></a>

[Described rectangle lists with stage-in attributes](native-host-gpu.md#described-rectangle-lists-with-stage-in-attributes)

<a name="the-page-table-in-described-graphics-pipelines"></a>

[The page table in described graphics pipelines](native-host-gpu.md#the-page-table-in-described-graphics-pipelines)

<a name="dual-source-conversion-on-every-render-entry-path"></a>

[Dual-source conversion on every render entry path](native-host-gpu.md#dual-source-conversion-on-every-render-entry-path)

<a name="texture-copies-on-the-native-metal-host"></a>

[Texture copies on the native Metal host](native-host-textures.md#texture-copies-on-the-native-metal-host)

<a name="depth-textures-written-through-unordered-access-the-writable-twin-native-host"></a>

[Depth textures written through unordered access: the writable twin (native host)](native-host-textures.md#depth-textures-written-through-unordered-access-the-writable-twin-native-host)

<a name="what-the-tiled-lighting-still-lacks-state-of-2026-11-27"></a>

[What the tiled lighting still lacks (state of 2026-11-27)](native-host-textures.md#what-the-tiled-lighting-still-lacks-state-of-2026-11-27)

<a name="the-opening-cutscenes-outfit-placed-copies-that-are-nulled-or-late-27-november-2026"></a>

[The opening cutscene's outfit: placed copies that are nulled or late (27 November 2026)](native-host-textures.md#the-opening-cutscenes-outfit-placed-copies-that-are-nulled-or-late-27-november-2026)

<a name="interior-lighting-after-the-merge-three-causes-27-november-2026"></a>

[Interior lighting after the merge: three causes (27 November 2026)](native-host-rendering.md#interior-lighting-after-the-merge-three-causes-27-november-2026)

<a name="upstream-integrations"></a>

[Upstream integrations](native-host-platform.md#upstream-integrations)

<a name="world-geometry-drawn-as-shards-open"></a>

[World geometry drawn as shards (open)](native-host-rendering.md#world-geometry-drawn-as-shards-open)

<a name="loads-whose-dwords-cross-a-title-page-fixed"></a>

[Loads whose dwords cross a title page (fixed)](native-host-rendering.md#loads-whose-dwords-cross-a-title-page-fixed)

## Moved to `native-host-2.md`

To keep this file under the repository's size limit for one file, these sections are in
[native-host-2.md](native-host-2.md): the shader and pipeline cache on disk, the ray-tracing
structure builder's defaults, the native loader, the shader corpus sweep, the shapes the
translator accepted and computed wrongly (#5), output store order (#181), vertex-ID rectangle
lists (#360) and mip-aware texture probes (#179).
