# Native rendering and lighting

Frozen notes from the [native host diary](native-host.md) and its [continuation](native-host-2.md).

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
  Four more compute programs (`0f6e2b2e2dd4b4f8`, `15a505084f355e59`, `4125e0d430431df4`, `e51f18f6d1133a8c`) index the heap through a waterfall loop over a per-thread index: `v_readfirstlane_b32 sI, ...; s_add_u32 lo, s6, sI; s_add_u32 hi, 0, src_scc; s_load_dwordx4 ..., s[lo:hi]`, then make the four dwords a raw view (stride cleared, record count scaled by it). The high half is the add's carry, not a constant 0, so `infer_roots` did not take s6 (s10 in `e51f18f6`, the SGPR right after the declared parameters in all four) for the heap and the loads stayed title memory ("a descriptor outside the heaps"). A compute program's inference now also takes the carry of the add that makes the low half (`Tracer::scc_carry_of_add`, the same form `Tracer::scc_carry` already takes for a declared heap); the guess is the one above. Graphics programs keep the constant-0 rule: the G-buffer mesh programs that load records this way do it at an SGPR the guessed layout gives no parameter but that is a root constant, and reading it as the heap draws nothing ([native-host-2.md](native-host-shaders.md#mesh-programs-a-waterfall-over-descriptors-at-an-address-passed-in-root-constants-open-11)), so those four stay refused (superseded, #11: with a root signature, at the heap SGPRs its flags place). Test: `resource::tests::infer_roots_finds_a_heap_indexed_with_the_carry_as_high_half` (also checks that a mesh program and an unrelated add's carry infer nothing).
* **Mesh programs: uniform lane masks and root constants.** Two guesses let most of the title's mesh programs translate (27 November; of the 4,153 vertex programs a prologue run to the first world frame refused, 2,965 mesh programs now translate). (1) The G-buffer programs test a wave-uniform value as a lane mask: `v_cmp` of SGPRs, `s_and_b64 sN, vcc, exec`, then `s_mov_b32 sY, src_scc` and a branch on sY much later, inside an EXEC region of `lane < count` (`v_cmpx`). A mesh program has no ballot over the console's wave, but none is needed: when the mask is a VALU compare of SGPRs and constants made under the same EXEC, SCC is the compare's bit, in every lane, those outside EXEC included, as the console's wave holds it (`Lower::uniform_and_exec`; whatever EXEC is, a join of lane conditions included). Guess: EXEC is not empty there (the programs branch around their EXEC regions with `s_cbranch_execz`); with an empty EXEC the console's SCC is 0. Test: `emit::graphics::tests::a_mesh_program_keeps_the_scc_of_a_uniform_lane_mask`. (2) "A hardware SGPR input" in the mesh programs was not s0-s7 (of those only s3, the merged wave info, is read) but s22, user data 14: the b500 root constants are read as two dwords (13 and 14) with the descriptor heap's SGPR inferred at 15, while the metadata gives one. Root constants with no parameter after them but an inferred heap now reach up to the heap (guess: the heap SGPRs follow the last parameter's). Test: `root_constants_reach_up_to_an_inferred_heap`. `s_sext_i32_i8`/`_i16` are lowered too. Neither sets SCC (RDNA2 ISA, SOP1), so a compare before them still decides a select after them; the Windows GPU test `emit::valu_tests::scalar_sign_extensions_keep_scc` checks that SCC is kept. Value tests on Metal (`baremetal-gpu`): `mesh_tests::a_mesh_program_branches_on_the_scc_of_a_uniform_lane_mask` (the SCC rule decides whether a mesh triangle is drawn), `addr_tests::scalar_sign_extensions_on_the_gpu` and `addr_tests::a_compare_with_dpp_reads_the_quad_neighbour_on_the_gpu` (`quad_perm:[2,3,0,1]` of a compare, per lane).
  Later the same day: the NGG vertex programs ahead of the G-buffer (`08173be1`, `d7447e18`, `f537f5a1`) test EXEC without such a mask instead. The compare is ANDed with an `s_cselect` of -1 and 0 by SCC, then `s_andn2_b64 sN, exec, mask`, and its SCC is kept and branched on. The atoms of the mask are not all uniform: a compare holds 0 outside its own EXEC, which shows up as that EXEC's atoms. On the current EXEC, though, those atoms are decided (`Bools::decides`), and what is left is uniform. So SCC is the mask's bit with those atoms fixed, or its complement for `s_andn2` (`Lower::uniform_with_exec`; same guess as above: EXEC is not empty). The three programs now get from 0xf30 to about 0x7c2c. There they stop at "a cross-lane operation in a mesh shader": a `v_readlane` of an SGPR spill whose lane was written on two paths into a join. The spill analysis (`restored`) maps a read back to one value only. Of 8,843 dumped vertex programs, 37 more translate (8,121 to 8,158), and none regress. Tests: `emit::graphics::tests::a_mesh_program_keeps_the_scc_of_exec_without_a_uniform_lane_mask`, and on Metal `mesh_tests::a_mesh_program_branches_on_the_scc_of_exec_without_a_uniform_lane_mask` (both atoms decide whether the triangle is drawn).
  Then three more rules take all three programs through. (1) A `v_readlane_b32` of a constant lane reads a VGPR that only `v_writelane_b32` fills on every path (an SGPR spill). It is the value written there, and where paths wrote different SGPRs into a VGPR join, a phi of them (`Lower::spill_slot`; the phis are filled with the other joins). The structure's `restored` map holds one value per read-back, so it could not take this. (2) The compiler swaps two SGPRs by three XORs, a mask's and data's say. The last XOR is a copy of what it XORs back out (`structure::xored_back`). In lowering, that gives the data its number back (`Lower::xor_copies`), where it used to be "a lane mask read as data". (3) `Lanes::unchanged` follows those XOR copies too, and the two halves of a wave64 copy each on their own (one half moved by `s_mov_b32`, the other swapped). All three programs now translate offline. Of the dumped corpora, 26 more vertex programs translate (8,163 to 8,189 on main's merged code) and 5 more compute programs (398 to 403), with none regressing. Tests:
  * `emit::graphics::tests::a_mesh_program_reads_back_an_sgpr_spilled_on_two_paths`
  * `emit::graphics::tests::a_mesh_program_swaps_a_mask_and_data_by_three_xors`
  * on Metal, `mesh_tests::a_mesh_program_reads_back_a_spill_joined_and_swapped_with_a_mask`, where the spilled scale decides whether the triangle is drawn
  * `split_wave_tests::a_mask_a_divergent_loop_swaps_away_and_back_by_xors_is_the_mask_it_entered_with`

  Each test fails without its rule. The per-half copy has no test of its own; the vertex programs above need it.
* **Mesh programs: a descriptor waterfall (open, #11):** see [native-host-2.md](native-host-shaders.md#mesh-programs-a-waterfall-over-descriptors-at-an-address-passed-in-root-constants-open-11).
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

**Guess about console plane order:** plane 1 goes over plane 0, based on that measured run,
not a decoded console ordering rule. Alpha is assumed straight by default:
`out.rgb = bottom.rgb * (1 - top.a) + top.rgb * top.a`, with `out.a = 1` regardless of
the scene's alpha. Diagnostic overrides (unset by default):

- `BAREMETAL_PRESENT_PLANE=<n>` disables compositing and shows just that plane, counted from
  zero, preserving its alpha as before. An out-of-range index keeps the old largest-plane
  fallback. A single plane is unchanged; other plane counts or unknown texture formats
  use the existing single-plane selection.

The held queue action retains both textures, waits behind earlier work and fences, and keeps
later signals behind drawable acquisition. `BAREMETAL_TRACE_PRESENT=<every>` still follows
draws into the bottom picture. The `frame targets` line's `present=` and its address/format
refer to that picture; `overlay=` and `overlay_alpha=` name the top texture and convention.
`BAREMETAL_DUMP_TARGETS` still dumps the individual targets, not a composited CPU image.
The synthetic GPU test `present_composites_two_planes_and_keeps_single_plane_overrides`
covers zero scene alpha, opaque/transparent/half-alpha UI, scaling, unlike sRGB formats,
both alpha conventions, single-plane overrides, and texture release during held presents.
GPU pixel checks and a title run still need verification on a host with Metal.

### Why guessed draws leave the target black (findings)

Tools (all off by default): `BAREMETAL_TRACE_TARGETS=1` logs per present which title textures were drawn to or cleared (address, format, size) and which was presented, plus texture copies and resolves the host drops, and a warning the first time a draw, dispatch or clear is dropped at submission ("Dropped work is logged loudly" below); `BAREMETAL_DUMP_TARGETS=<dir>,<seconds>` writes the 8-bit colour targets drawn since the last present as PPMs and tone-maps HDR targets (DXGI 2, 10, 24, 26, 67); `BAREMETAL_DEBUG_PS_RED=1` makes every translated pixel shader write red, `BAREMETAL_DEBUG_VS_TRI=1` makes every translated vertex shader position a triangle covering the target (translator debugging, `emit/lower.rs`). `BAREMETAL_TRACE_PRESENT=<every>` logs draws into a texture the title has presented (the first, then every `<every>`th, at most 12): shaders, static samplers, root parameters and table entries (textures with how much of their memory is non-zero, constant and placed buffers with their first bytes); `BAREMETAL_TRACE_TARGETS` does not reach the present pass.

* The first frames are 3840x2160, one MRT draw per frame into the swapchain buffer, a second RGBA8 target and a depth target; no texture copy or resolve was ever dropped, no UAV or compute work touches them before frame ~700. The presented buffer is the one drawn to.
* Host textures are separate host allocations (`Textures::realize`), not views of pool memory; only sampled textures are uploaded from title memory, render targets never are.
* With the real shaders every target dumps all black. With `BAREMETAL_DEBUG_PS_RED` and `BAREMETAL_DEBUG_VS_TRI` together, a target dumps solid red: pipeline, targets, formats, viewport (3840x2160) and the draw path work. With only `BAREMETAL_DEBUG_PS_RED` it stays black (the real vertex shader's triangle covers no pixel); with only `BAREMETAL_DEBUG_VS_TRI` it stays black (the real pixel shader writes black or transparent there). So two things remain: the vertex shader's position (its matrix comes from a constant buffer read through a descriptor table, likely zeros) and the pixel shader's sample (its texture and sampler).
* The title draws rectangle lists (topology 17) from vertex buffers of 24-byte vertices (float3 position, unorm8x4 colour, float2 uv): fullscreen rectangles in clip space (-1, 1). Only the half-rectangle triangle is drawn; a proper expansion is not done.
* `descriptor_table_buffers_decode_into_metal_heap` also fails on c542e9d (title address not in a mapped pool): not caused by this work.

#### The fullscreen quad draws (trace of what they bind)

`BAREMETAL_TRACE_TARGETS=1` also logs, for the first draws with vertex buffers, the root parameters and the views of their descriptor tables (`native/host.rs`, `trace_draw`). Observed at start-up (frames 2 to ~700), per frame three fullscreen draws (a 3-vertex triangle with no vertex buffer, and rectangle lists of 24-byte vertices) into 3840x2160 RGBA8 targets:

* The descriptor tables hold the title's own view records (`vVIE` tag, view index, generation; 32 bytes per entry), not GFX10 descriptors. For the quad's pipeline the table is three entries: a placed depth view (R32, format 39), a 2D SRV of a 3840x2160 RGBA8 render target (the previous pass's output), and a 480-byte constant buffer whose first rows are the identity matrix. The pipeline's metadata offsets (SRV at 0 and 8, CBV at 16, in dwords) are these entries at the host's 32-byte step, so the vertex shader's matrix is the identity and the binding is right; the SGPR-above-s1-reads-0 guess does not zero anything here.
* The sampled render target and the dumped targets are all zero: every pass of these frames samples a target that only these passes (or clears to black) write. No mesh dispatch and no compute work were seen in these frames (dispatch and draw counters agree), so nothing ever puts content into that chain. The black is therefore consistent with a real black input, not with a binding error found so far; the scene is drawn by pipelines this path does not run (mesh dispatches are dropped on the native host) or later than the frames examined.

#### Rectangle lists, dropped-command counters, variants (guessed path)

* Rectangle lists (topology 17) of a guessed pipeline are drawn as instances of four vertices (a triangle strip): the vertex shader is translated again with `Options::rect_list`, which reads each fetched attribute for the rectangle's three corners (stage-in elements of corner 0 to 2, index `corner << 28 | slot << 16 | offset`, instance-stepped with three times the bound stride) and picks a corner by vertex id, the fourth being the two other corners less the right-angle one (so only affine vertex shaders are right; a uint attribute takes a stored corner; see "Rectangle-list corners" below). Indexed rectangle lists are dropped.
* The 64-frame log line counts dropped command kinds: `mesh`, `mesh_indirect`, `indirect`, `texture_copies`. Frames 2 to ~1000 show 0 of each: no mesh dispatches, indirect executions, texture copies or resolves, in the boot frames. The Bink DLL (`bink2scarlett.dll`) is loaded at start-up, but no compute dispatch or texture copy happens before frame ~695 (so no GPU or upload-based video decode before then); calls into its exports are title code and are not counted.
* State variants (device slot 0x1b8, `native/gfx-state`) of a guessed base inherit its shaders; their decoded blend/raster/depth state replaces the guessed defaults, and `Graphics::for_draw` adds the inferred vertex layout and bound targets. With them every draw of the boot frames has a host pipeline (`no_pipeline=0`), still all black through frame ~1000.
* Keep large-frame code out of `PresentX`'s call chain (`queue.rs`, `glue::present`): enlarging its stack frame crashed the title under Rosetta, the host removed in #196 ("unexpectedly need to EmulateForward"); the draw-counter log and the present trace are `#[inline(never)]` helpers for that reason.

#### The sampled target's title memory, and the compute at frame ~600

* `BAREMETAL_DUMP_TITLE=<dir>,<s>,<s>` reads the title memory behind each 8-bit colour target drawn to, whole, and detiles it into a scratch texture. At 20 s and 120 s every one is entirely zero (33,423,360 bytes, 0 non-zero), including the 3840x2160 RGBA8 target the quad passes sample. So the black chain is not a CPU, DMA or DirectStorage write the host misses.
* Render-target textures are nevertheless watched now (`textures.rs`, the scanner of `native/perf`): a change of their title memory after its first sighting is uploaded.
* The first compute dispatch (frame ~580) is groups [5,5,33] of 8x8x1 writing a 33x33x(33) R16G16B16A16_FLOAT unordered view (`BAREMETAL_TRACE_TARGETS=1` logs dispatches): a colour-grading LUT, not video or a splash.

#### The int3 at image+0x4dcbc9d (analysis, `native/perf`)

* It is an overflow assert in an append routine (`0x4dcbc40`: used + length past a 0x18000-byte capture buffer), reached when a profiling scope ends (`0x4e529a0`, started in `0x5ab12e0` with a 32 KiB stack buffer and the scope hash `0xf0a244ef`). The scope is one iteration of the main thread's boot wait loop (`0x21b7070`): update the main loop (`0x21b7970`), `Sleep(33)`, wait 100 ms on a semaphore (`0x5ab12e0`), test again. Each iteration appends 0x6c0 bytes, so the buffer holds 56 and the 57th asserts (about 8 s). It is not a clock limit: running QPC and the tick counts at half speed (`BAREMETAL_CLOCK_SLOW=2`) moves nothing.
* The loop ends when `0x41e8c0(&0x1478ac9c8, [0x1478acba0])` is true: record `[0x1478acba0]` (4) of a ring of 0x50-byte records at `0x1478ac9c8` has a non-zero dword at +0x18 (`0x1478acb20`). Other threads stamp their own record's first dword each time they poll (the two counters that grow 1000 a second are such stamps). A write trap of the Rosetta host (removed in #196; the page was kept read-only, and title writes faulted, were logged with the title call chain and resumed) showed nothing ever writes `0x1478acb20` or the other records' +0x18, and the cell `0x1478acba0` only once, at static initialisation (`0x222db2a`). A host write would have crashed on the read-only page. So the code that sets the flag never runs here, or sets it before the trap starts and something clears it.
* Ruled out as the flag's writer: frame statistics (device 0x288 now answers; they feed a different ring at `0x1475de4b0`), GPU list writes (all 2.6k land in pools, none in the image), fences, DirectStorage, and the shared semaphores (the two semaphores of the loop are never released; they are only sleeps).
* Diagnostics added: a memory watch, a memory dump and that write trap (all three removed in #196), a stack and a register add-on to the thread dump (`DUMP_STACK`, `DUMP_REGS`; removed in #23), `BAREMETAL_TRACE_HANDLES`, `BAREMETAL_WATCH_HANDLE`, `BAREMETAL_TRACE_WRITES`, `BAREMETAL_CLOCK_SLOW`.
* The "mark ready" function is `0x145862370(this = ring, &cell)`: if the ring parent gate (`0x1458623e0` on `[ring+0x1a0]`, null for this ring) allows, it stores the tick (`0x144e4ba80`) into `[ring + cell*0x50 + 0x18]` when `[ring+0x190] == cell`. Its callers are `0x140dcbc08`, `0x141cfc349`, `0x1421b741e`, `0x1421b751d`, `0x142207863`, `0x142355d6d`, `0x1427ed3bb`, `0x14289e5b2`, `0x1429df27f`, `0x1458622b4`; those passing another object (`0x147bd2140`, cell `0x147bd2318`) are other rings of the same class. For ring `0x1478ac9c8` the only caller is `0x142355d6d`, in slot 12 (`0x142355d40`) of the class whose vtable is `0x1461b2790` (constructor `0x145a8fbe0`); slot 13 (`0x142355dd0`) resets the ring. Slot 12 is never called in a run (the write trap sees no store); who calls it, and on what event, is not found yet. The title app state is not it: its state byte (`0x1471b9048`, context `0x1471b8c78`) is already 2 (running) at 10 s, and delivering the app-state and constrained-change routines the title registers (`0x142217c70`, `0x142217c90`, later `0x1455f8720`) with "running" did not set the flag (the state routine blocks waiting for a handshake bit, by design).
* Frame count or time: presents delayed by 100 ms (`BAREMETAL_PRESENT_DELAY_MS=100`) still hit the int3 at the same wall time (about 18 s) at frame 64-128 instead of 384, so the boot wait runs on time (its iterations), not on frames. Bink: `movies.rpf` is opened (title RPF device, `CreateFileW`) but never read, by `ReadFile` or DirectStorage (`BAREMETAL_TRACE_FILES=1`, `BAREMETAL_TRACE_DSTORAGE_FILES=1`), and no XAudio2 engine, voice or buffer is created before the int3, so the wait is before the boot movie starts, not a stalled movie. `TRACE_CALLBACKS` (removed in #23) listed every title code address passed to a host import or method and not called by the host when the thread dump fired (the dump was removed in #196) (7,655 registered, 38 called in the first 10 s; most are timestamps in structures, so read it with a filter for names such as Register, Create and Set).

* **Found (native/perf):** the wait is the title's engagement screen, a front-end state waiting for a button press. The state object (method table `0x1461b2790`, inside a wrapper with table `0x1461bc490`, state name hash `0xbaab6434`, found on the heap at the int3 with the qword search and the thread dump of the Rosetta host, both removed in #196) has run slot 13 (enter): its listener at +0x80 points at itself and is registered for UI event 0xe of the event hub `[0x147f00518]` with handler `0x142355ef0`, which takes menu actions (up, down, toggle, accept). Slot 12 (exit, which marks ring `0x1478ac9c8` ready) is then left to the player accepting (inferred: not traced to the call). The macOS input source had no keys and no pads, and `BAREMETAL_KEYS` was Windows-only, so nothing ever accepted; under Wine the runs pressed Enter (`BAREMETAL_KEYS`). With Enter pressed (`BAREMETAL_KEYS`, now served on macOS) the wait ends, the main thread leaves the wait for the frame loop at `0x1421b7530` (it runs while state `0xbaab6434` is current), the world loads (`core_restofworld.rpf`), and the run reaches frame ~1400 at about 53 s. After it, in the same run: `insertq` at `0x1402e7ff1` (now emulated), a texture view with more levels than its texture (Metal asserts; views are now cut to the texture), the render thread in `clwb` flush loops at one signal per line (now one signal per loop), and then a Metal command buffer GPU time-out at about 53 s (`kIOGPUCommandBufferCallbackErrorTimeout`, a fence stuck 4 behind) that stops presents: the next problem, on the GPU side.
* **Found (Metal): an event wait that lasts about 5 s ends its command buffer.** Measured on an Apple M4 (macOS 15.7) with our own kernels: a command buffer whose `encodeWaitForEvent` is not satisfied within about 5 s fails with `kIOGPUCommandBufferCallbackErrorTimeout` (5.006 s for waits of 5, 10 and 20 s; a 2 s wait completes). Its work does not run and the signals encoded in it are not delivered, so a fence it would have moved stays behind, and buffers behind it on the queue fail the same way. Buffers queued behind a long-running one fail too (a single 30 s dispatch completed; the two buffers queued after it failed). D3D12 lets a queue's `Wait` last until its signal comes, so `native/title.rs` keeps every unsatisfied fence wait on the CPU until observed backend completion, even when its producer has committed: that producer can still be delayed or fail asynchronously. This trades GPU-side wait scheduling for CPU polling: an already-committed producer completing between polls can add roughly one nominal 1 ms timer interval before dependent work is submitted (potentially longer under host scheduling or lock contention; title calls also pump). A before/after headless frame-rate comparison is not yet available because the development machine has no game installation; the functional tests do not establish the frame-rate impact. Each queued wait retains its specific backend fence through title release and address reuse, releasing it after consumption. Presents join the same held FIFO as signals, retaining their texture and surface until submission, so they cannot overtake a CPU-held fence wait or rendering; a later signal stays behind the present. Drawable acquisition runs on a per-surface worker, outside the shared title lock. A pending drawable leaves its present at the FIFO head while other queues continue; per-frame autorelease pools release drawable references when draining multiple presents. Deferred presentation failures are logged by the pump. The standalone blocking `Metal::present` helper polls at 1 ms intervals and returns an error after a 2 s drawable wait; the title uses only nonblocking `try_present`. Unmapped GPU reads and writes do not fail a command buffer on this hardware (they are dropped), so they cannot be used to provoke a failure in tests. Whether this was the 53 s time-out above is not confirmed; the regression test is `a_queue_wait_longer_than_metals_event_wait_limit_still_runs_the_work`.
* **Found (Metal, macOS 26.5): a process stopped while its command buffers wait can leave their GPU memory allocated** (#357). Twice on an M5 Max (36 GB), a world run stopped by a watcher (SIGTERM, then SIGKILL) right after its first command-buffer time-out left about 20 GB "In use system memory" on the GPU driver (`ioreg -c IOAccelerator`), owned by no process, until a reboot. The kernel logged two of the game's command queues "timed out waiting for prior signals" 3.5 s after the process was gone. One run that ended on the title's own fault after its time-outs got its memory back (others that ended that way did not, below), and a 1 GB standalone repro (`kill -9` of a process with a command buffer asleep on an event) never stranded anything, so scale or memory pressure matters too. So SIGTERM, SIGINT and SIGHUP now stop the GPU's work first (`baremetal_metal::gfx::stop_gpu`, from a `sigwait` thread in `apps/baremetal`): every shared event the backend made (queue order events, fences, piece events; tracked weakly by `track_event`) is raised past any awaited value, the command buffers in flight get 3 s to complete, and what is left is paid on the CPU. Then every residency set the backend made (each heap's and the pool's; tracked weakly by `track_residency_set`) is emptied and committed, since process exit skips `Heap`'s `Drop` and a run that hung the GPU at world entry with ~16 GB in its heaps' sets left 19.7 GB in use after it exited. A fatal fault of the title (its watchdog's write to address 0, say) runs the same stop once when the process ends on it (`baremetal_loader::native::seh::set_fatal_hook`): after the unhandled-exception filter has answered, before the exit it asks for or the abort that follows, and not when the filter resumes the title: some runs that ended on such a fault after GPU time-outs stranded memory (tests: `the_fatal_hook_runs_once`, `the_fatal_hook_runs_only_when_the_filter_ends_the_process`). The stop drains on a thread of its own for at most 5 s and the faulting thread waits 6 s for it, since a fault in host code that holds a lock the drain needs would otherwise hang the exit. Tests: `a_stop_wakes_command_buffers_waiting_on_events_nobody_signals`, `a_stop_empties_the_residency_sets`. tmi13 (28 November) still stranded 21 GB: 9 command buffers on one queue, committed 2.7 s before the stop, waited on no event (so raising events could not help), and were still in flight after the 3 s (5.7 s old); the drain paid their debts (the five "a command buffer failed; paid .." lines at the exit were those payments, not GPU failures) and the process exited with them running. Guess: exiting while command buffers run on the GPU is what strands the memory. So those still in flight after the 3 s now get up to 20 s in all (a pass of res5 ran 25 s and completed), with a line naming them (`stopping: N command buffers still in flight`); the recovery line now says "failed, was lost or was left at a stop". Test: `a_stop_waits_longer_for_command_buffers_its_events_do_not_wake`. Not proven without a run: that a hung command buffer finishes within 20 s, and that waiting prevents the stranding.

#### What the boot waits on (20 to 50 s runs, call profile and failing-call trace)

* The boot is not waiting on sign-in, store, packages or a missing file: the title's GDK calls are `InitializeApiImplEx` and GameInput only, no failed file open is logged, nothing polls an XAsync block. Calls by time: `WaitForSingleObject` (70k calls in 18 s over many threads), `Sleep`, `d3d12` slot 0x1c8 (pipeline creation, 23k), 0x1b8 (state variants, 41k), `qsort`, string compares.
* The one long poll is DirectStorage: the title loads about 9,500 requests (`G:\data\ttdb\...ttpf`, the `.rpf` archives) through one queue and polls entry 0 of its status array in a `Sleep(1)` loop (20,000 polls in 20 s, `dstorage status array` slot 0x18 returning `E_PENDING`). The queue is not stuck (`BAREMETAL_*` log of its lanes: reads 3,361 falling to 27, no failures, `held 0`), it drains at about 20 MB/s with workers 90% idle (the title submits in small batches); it finishes at about 30 s into a run (frame ~770 on the fast build). Right after it, the draw count jumps from 3 to about 21 per frame and new pipelines appear: that is the first content-producing work, and with the shader fixes merged it encodes (frame 1024: recorded 5749, encoded 5747).
* The title then hits its int3 (the perf agent's) at frame ~850 to ~1030, before a frame dump of the new work could be taken.

#### Extra vertex outputs, periodic dumps, first content draws

* Guess: a pixel shader's `TEXCOORD` n that the vertex shader does not write is declared as an (undefined) vertex output (`Options::extra_params`, made at the draw by `Shader::translate_extra`), as the converter refuses a pipeline whose fragment inputs the vertex stage lacks. After it every draw of the boot has a host pipeline (`no_pipeline=0` to frame ~900).
* `BAREMETAL_DUMP_TARGETS=<dir>,<seconds>,<every>` dumps repeatedly (files `t<n>_<second>.ppm`).
* First content draws (frame ~830 on, ~20 per frame into a 3840x2160 RGBA8 target with depth, after the DirectStorage load): with the real shaders the target stays black; with `BAREMETAL_DEBUG_PS_RED=1` a red band covers the bottom ~9% of the target, its right edge slanting (a ground-like surface seen from a camera: real geometry reaching the screen through the real vertex shaders). So the vertex path draws; the real pixel shaders write black there (probably sampling textures not streamed in yet, not examined).

#### The content draws (`BAREMETAL_TRACE_CONTENT=<dir>[,<seconds>[,<format>]]`)

* The ~20 draws per frame after the DirectStorage load (frame ~830) sample no texture at all: each has a descriptor table of constant buffers only (64 or 1536 bytes, 62 to 460 non-zero bytes: colours such as (1,1,1,1) and (0.976,...), scale and offset values like 3.05e-5, 0.748 and -0.92) and two root constants [0, 0]. They look like a batch of screen-space quads (UI, a fade or a mask pass), not world geometry.
* The boot passes (3 per frame) sample the 3840x2160 RGBA8 target these draws write (`0x73c7520000`), which is all zero including its alpha: so everything downstream stays black as long as these draws write (0,0,0,0).
* With the real pixel shaders the target and its alpha are 0 everywhere; with every pixel shader forced to (1,0,0,1) a band shows, so coverage, blend, depth and formats let pixels through. The cause is the real pixel shaders' output (their math, an input the vertex shader supplies, or the undefined extra vertex outputs), not yet identified.
* `D32_FLOAT_S8X24_UINT` (DXGI 19) now maps to the host's depth-stencil format; before, the scene's depth target had no host texture, so its draws ran without depth.

#### Rectangle corner order, a content pixel shader, and the depth suspect

* Rectangle lists come as top-left, bottom-left, bottom-right (observed in the title's vertex data), so the missing corner is `v0 + v2 - v1`, and the strip is v0, v1, missing, v2 so both triangles wind alike (the first try, `v1 + v2 - v0` last, covered half the target: the second triangle was back-face culled by the console's rasterizer state). With every pixel shader forced red the rectangle passes now cover 100% of the target.
* A content pixel shader (`825a5674`): `rgb = clamp(attr0.xyz * attr2.yzw + attr1.yzw)`, `a = clamp(attr0.w * attr3.x + attr2.x) * attr1.x`, one compressed FP16 `exp mrt0`, no kill. Its vertex shader (`2927a7de`) exports param0 = vertex colour (unorm8x4), param1 = (an R8 byte at offset 7, then constants), params 2 and 3 constants, position = a matrix from the constant buffer times the vertex's float2 at offset 8 (values near +-32768, scale 3.05e-5). The vertices are 16-byte, indexed (u16, 30 to 4500 indices per draw) with white or dark colours, the constants near (1,1,1,1): so the expected output is vertex colour, i.e. white UI geometry, and nothing in the shaders explains zero.
* Forcing the vertex parameters 0 to 3 to 1.0 (`BAREMETAL_DEBUG_VS_PARAM=0,1,2,3`) with the real pixel shader still gives black targets, and with the pixel shader forced red the content draws showed a band only in the run before the depth-stencil format mapping (DXGI 19) was added, not after. So the prime suspect is the depth test now active on these draws (their depth state comes from 0x1b8 variants or the guessed default less-equal; a reversed-Z title cleared to 0 with a less-equal test passes nothing). A `BAREMETAL_DEBUG_NO_DEPTH=1` run was inconclusive (all dumps black, boot passes included: the run probably died early).

#### Split pixel inputs, depth, video (guessed path)

* The merged `lower.rs` splits a pixel input read two ways (perspective and flat) onto a fresh semantic index. That index was the "texcoord4" the vertex shader never wrote; declaring it as an undefined output made every such input read zero, which is why the content pixel shader (`rgb = colour * constant + constant` with the constant inputs flat) wrote (0,0,0,0). `HostShader::splits` now reports (original, new) indices and `Options::copy_params` makes the vertex shader write the new index with the original's values (`Guessed` passes them at the draw).
* No Bink video before frame ~1000: the draws of frames 695 to 830 sample no texture that changes (the boot passes sample the 4K target, the content draws sample none), and the only compute is the LUT.
* Debug switches added: `BAREMETAL_DEBUG_PS=white|alpha`, `BAREMETAL_DEBUG_NO_DEPTH`, `BAREMETAL_DEBUG_NO_DEPTH_ATTACH`, `BAREMETAL_DEBUG_VS_PARAM`. `MTL_DEBUG_LAYER=1` overflows the title threads' stacks (a Metal call on a title thread), so it cannot be used; command buffers that fail now log `metal: command buffer failed`.

#### The logo, and why the content draws are invisible (constant buffer reads zero in their vertex shader)

* Debug switches `BAREMETAL_DEBUG_PS=in<N>` (raw pixel input N as the colour), `BAREMETAL_DEBUG_ONLY_INDEXED=1` (skip the non-indexed boot passes, so the content target holds the content draws alone) and `BAREMETAL_DEBUG_VS_POS=1` (vertex positions from the raw vertex xy times 1/32768 instead of the constant-buffer matrix).
* Content draws alone, real constant buffers: nothing is drawn even with every pixel shader forced red, so their vertex positions are degenerate. With `BAREMETAL_DEBUG_VS_POS=1` they draw: a dark background quad and then a large white vector logo (a "Y" crossing an ellipse and an "X", the first content the title shows), filling the target at that scale (the real matrix scales it down and places it).
* The vertex shader's constant-buffer dwords read zero on the GPU although the title memory holds them at submission (`BAREMETAL_TRACE_CONTENT`): `in2` (param 2 = s11..s14, expected (0,1,1,1)) is black; `in1.x` (the vertex's R8 byte) is correct. The boot passes' constant buffers (an identity matrix, 480 bytes) read fine with the same machinery, so the open difference is these content draws' tables (1536-byte buffers in a table at heap index ~680k to 980k, two root constants [0,0]), or the memory being reused before the GPU reads it. (Resolved below.)

#### First real frame: two causes of the zero constant buffers (resolved)

* **Root layout.** Guessed render pipelines gave the converter the host's root layout (`Binding::layout`) only for stages that read title memory. Without it the converter makes the user-data block a root CBV, a pointer in the argument buffer, while `translated_args` writes the dwords inline; so every guessed vertex and pixel shader read its user data (descriptor table offsets, root constants) through the address formed by user-data dwords 0 and 1, here 0. Seen by converting the translated vertex shader both ways and reading the AIR (`llvm-dis` on the bitcode in the metallib): without a root signature it loads a pointer from the argument buffer, with one it reads dword 8 inline. Compute pipelines always had the layout. Now render stages get it too. A stage with immediate samplers needs them in the layout (the converter refuses it otherwise, "Resource SMP ... not referenced by the root signature"): `RootLayout::static_samplers` carries the decoded `StaticSampler`s (`s<n>`, space 0) and `msc.rs` passes them as the root signature's static samplers. With it the boot passes' pixel shader (`9406103f`, which samples the content target) runs, and the presented image shows the menus.
* **Copied descriptor records.** The title copies view records into its shader-visible heap with plain stores, which no device call reports: at submission the host heap entry of a content table was all zero (read back from the Metal heap) while the title's record named the constant buffer. `NativeHost::remirror_tables` now checks, at each draw and dispatch, the first 16 entries of every bound table against the record each was last mirrored from (`NativeHeap::mirrored`) and skips an unchanged record after a successful mirror only while its dependencies still match. Every successful `MirrorStamp` keeps the exact 12 record bytes and the pool-mapping generation, including for image views: placed images are resolved through the pool table in `glue::mirror`. Resource SRVs and UAVs without counters (buffers or images) also keep the named key's version; placed images keep the version of `textures::placed_key(address, &res)`. Registering, replacing, forgetting or releasing that key invalidates the stamp; unrelated resource changes do not. Versions come from a monotonic global counter, with absent keys at version 0 and a fresh nonzero version on re-registration. Constant buffers, placed buffer views and samplers keep the global resource epoch because they have no single resource key. UAVs with a nonzero counter also keep it because either resource can invalidate the descriptor. The scan compares record bytes and pool generation first, then the saved global epoch; only when that epoch moved does it look up the stored key's version. An unchanged version refreshes the saved epoch without decoding the descriptor or writing the backend entry. `NativeHost::mirror` uses the same check for repeated device writes and returns success immediately for an already current entry. A buffer view whose address is still unmapped gets a zero-length null view, and any entry whose mirror attempt could not complete yet (`NativeHeap::pending_mirror`) is retried only once the record, the pool table's generation, or the registered-resource epoch changes (rather than re-encoding the null view at every draw). Root SRV/UAV lookups (`NativeHost::root_view`) likewise query `PoolTable::mapping_at` directly in `O(log n)` without rebuilding the full mapping snapshot when streaming updates the pool table between draws. The scan extends past 16 entries when shader metadata requires it. Views of resources the host has not realized yet are not made there.
* **Views of memory in no pool.** A buffer view whose address the pool table cannot resolve now writes the null view (size 0) into its host heap entry, and `mirror` still returns the error; it used to leave the entry as it was, so a descriptor the title reused for such a buffer kept showing the buffer it named before, and shaders read and wrote that memory, possibly given to something else since (a cause of writes landing elsewhere, issue #15). The entry is not marked mirrored by `mirror`. Image and sampler views the host cannot make still leave the entry as it was: a buffer is not something to put in a texture or sampler entry. A buffer view of address 0, which is what D3D12 writes for a null view, is the null view for good, whatever its size, and is marked mirrored: nothing can be mapped at 0 in this process (`__PAGEZERO` keeps page 0) and no buffer object is at 0, so no pool or wrap can ever resolve it. As memory in no pool it was tried again after every change to the pool table, which streaming makes between almost every submission in the world. Measured on one Mac (M4 Pro), on a branch that also checks whole heaps for shaders that index them (main checks only the bound tables' entries): 21,000 to 23,000 such tries a frame in the world in two runs without it, none in two runs with it, and the world at about 2.0 fps instead of 0.9 to 1.1. The gain on main has not been measured and is likely smaller.
* **Null buffer views of no resource (#14).** D3D12's other null descriptor, a buffer SRV or UAV created with no resource (`Unordered(0, ..)` with a buffer description), did not decode (`descriptors::decode` looked the resource up and found none), so `mirror` returned before writing the host entry, and the entry kept the view its slot held before. The title rewrites its shader-visible heap as a ring, so that was any recent view. Compute `eee76bf6265f33bb` stores 100 zero bytes per record through such an entry (table slot 1, entry 2; on the console the stores are dropped by `NUM_RECORDS` 0). Here they landed in the stale view: in a roll with one dispatch per command buffer, the 400-byte head of a 2.6 MB `6f5cfe32` mesh slot turned zero at the completion of the command buffer holding only that dispatch, and that frame its entry held the slot's own GPU address and size (32 of 66 traced frames held some stale view, the others an empty entry). Such a view now decodes as the null view, as a view of address 0 does. Tests: `tests::a_null_buffer_uav_replaces_the_view_the_slot_held` (the host entry), and on Metal `heap_tests::stores_through_a_null_buffer_uav_in_a_table_are_dropped` (the stores land neither in the buffer the entry showed before nor in the host's null view: the zero-length entry drops them).
* Ruled out on the way: the pool view of the constant buffer equals the title's bytes (no aliasing problem for the low, sub-4 GiB linear allocator), no mirror errors for it, the table's heap is the heap bound, residency (`BAREMETAL_METAL_RESIDENCY_SETS=1` changes nothing there).

Metal view reuse: each Rust `Buffer` caches up to 8192 texture-buffer views by byte offset, fitted element width, raw pixel format and writable usage. Each parent `Texture` caches up to 64 texture views by raw pixel format, texture type and the fitted mip/slice ranges. At the limit the cache clears before inserting the new view; heap entries retain their own references, so existing entries remain valid. These caches die with their Rust owner. Metal views retain the underlying buffer or parent texture, but those Metal objects do not retain the views, so there is no retain cycle. `Buffer::drop` clears its views before leaving its pool residency set. `Metal::heap_entry` skips both the descriptor write and residency bookkeeping when the resource pointer, optional texture-buffer view pointer and all three descriptor words already match.

Residency itself: what a descriptor heap names is resident through its own `MTLResidencySet`, given to every command buffer that uses the heap; after deferred entry-level adds/removes preceded an IOGPUGroupMemory kernel panic ("Memory object not found in fMemoryCountedSet or fPendingMemorySet"), the set is now reconciled from `alloc_counts` against committed membership only at `use_heap_cb` or when more than 512 retired allocation/view objects accumulate, with the rule "one add or one remove per allocation per commit". Entry edits issue no Metal set calls, retired allocations and texture-buffer views keep addresses alive until reconciliation completes, and retirement followed by renaming costs no calls or commit if membership is unchanged (creation still commits the heap buffer). Destruction removes all allocations and commits once before releasing objects; without sets, removed entries release immediately. Before, every allocation was named to every encoder with `useResource`: the world's heap names about 37,000 allocations, the kernel took about 155 ms per drawing render pass for that list whatever the pass's shaders, and a world frame with 35 such passes in one submission took over 5 s with the GPU idle (0.07 fps on an M5 Pro; 0.47 with the sets). The sets are the default only on a Mac with 32 GiB or more (a guess: the world's heap set holds 17 to 18 GB and no smaller Mac has run it); a smaller Mac keeps the per-encoder naming unless `BAREMETAL_METAL_RESIDENCY_SETS=heap` asks for the sets, and the choice is logged once at start-up. `BAREMETAL_METAL_RESIDENCY_SETS=0` gives the per-encoder naming back on any Mac. `BAREMETAL_METAL_RESIDENCY_SETS=1` also keeps the title's pool buffers in a set on every queue, which holds all of title memory (about 6.7 GB on a Series S profile) resident for the whole process and on an 18 GB Mac ended in `kIOGPUCommandBufferCallbackErrorTimeout` after the world load; by default the encoders name the pool buffers they use. A texture the title releases for good (its object's last reference, or the pool it was placed in) has its heap entries cleared (`NativeHost::release_resource`, counted as `heap_cleared` on the frame line): left alone they kept the host texture alive and resident until the title happened to write another view there. A cleared entry reads as one never written. It is written again when the title writes another record there, or makes a texture at the released object's address again (`register_texture`: the record is then checked against the new texture, as the title's record for it may equal the old one's). The old record alone is not mirrored again: in a run it named the next object at that address, an RGBA8 texture under a stale R8 view, and Metal asserts on such a view (the backend now refuses a view format Metal cannot cast the texture to, `gfx::castable`). A texture only replaced by another description at its address keeps its entries (the title may still read them; that release is a guess). The frame line logs the heap set's size (`heap_set_mb`). Not checked on a 16 or 18 GB Mac. Details in `docs/metal-backend.md`, "Residency (what a heap needs)".

Residency itself: what a descriptor heap names is resident through the heap's own `MTLResidencySet` (the heap buffer plus each allocation its entries name, added when first named and removed when the last entry naming it is overwritten), given to every command buffer that uses the heap, so residency follows the frame. Before, every allocation was named to every encoder with `useResource`: the world's heap names about 37,000 allocations, the kernel took about 155 ms per drawing render pass for that list whatever the pass's shaders, and a world frame with 35 such passes in one submission took over 5 s with the GPU idle (0.07 fps on an M5 Pro; 0.47 with the sets). The sets are the default only on a Mac with 32 GiB or more (a guess: the world's heap set holds 17 to 18 GB and no smaller Mac has run it); a smaller Mac keeps the per-encoder naming unless `BAREMETAL_METAL_RESIDENCY_SETS=heap` asks for the sets, and the choice is logged once at start-up. `BAREMETAL_METAL_RESIDENCY_SETS=0` gives the per-encoder naming back on any Mac. `BAREMETAL_METAL_RESIDENCY_SETS=1` also keeps the title's pool buffers in a set on every queue, which holds all of title memory (about 6.7 GB on a Series S profile) resident for the whole process and on an 18 GB Mac ended in `kIOGPUCommandBufferCallbackErrorTimeout` after the world load; by default the encoders name the pool buffers they use. A texture the title releases for good (its object's last reference, or the pool it was placed in) has its heap entries cleared (`NativeHost::release_resource`, counted as `heap_cleared` on the frame line): left alone they kept the host texture alive and resident until the title happened to write another view there. A cleared entry reads as one never written. It is written again when the title writes another record there, or makes a texture at the released object's address again (`register_texture`: the record is then checked against the new texture, as the title's record for it may equal the old one's). The old record alone is not mirrored again: in a run it named the next object at that address, an RGBA8 texture under a stale R8 view, and Metal asserts on such a view (the backend now refuses a view format Metal cannot cast the texture to, `gfx::castable`). A texture only replaced by another description at its address keeps its entries (the title may still read them; that release is a guess). The frame line logs the heap set's size (`heap_set_mb`). Not checked on a 16 or 18 GB Mac. Details in `docs/metal-backend.md`, "Residency (what a heap needs)".

Why the wired memory flips (#79, 48 GB M5 Pro, `BAREMETAL_METAL_REQUEST_RESIDENCY=1`, `BAREMETAL_TRACE_RESIDENCY=1`, memory sampled every 2 s): in a 220 s run the heap set grew to 18 to 19 GB (81,000 allocations) and the wired memory stayed at 22 to 23 GB for over 100 s of world frames at about one frame a second. It fell once, to 4.5 GB, with the IOAccelerator's "In use system memory" at 1.3 GB (all GPU memory, not only the set), in a 3.6 s window where the host committed one command buffer; it was back at 22 GB 4 s later when submissions resumed. In that window the frame was creating render pipelines one after another, 0.2 s each (about 30 `first bind` lines in frame 2262); the earlier 4.3 s stall (t = 79) had 1,400 `first bind` lines in 5 s. No residency call took over 0.28 s (removals: up to 6,500 commits a second, 30 ms in all); the slow ones (0.14 and 0.22 s) came right after the fall, when the set was made resident again. So the system un-wires an idle device's memory whatever `requestResidency` asked: the fall is a sign of a stall, not its cause, and shrinking the set or keeping it requested does not stop it. `recommendedMaxWorkingSetSize` on that Mac is 38 GB, twice the set, so the set's size is not over the driver's limit either. The stalls are on the CPU: pipeline creation, and the title (the earlier run's last 30 s had no command buffer in flight and no host call logged before the title's own watchdog fault at image+0x55e56f8, which this run hit too at t = 218). Not checked: what the title waits on in that last silence; whether the 0.2 s pipelines are misses of the binary archive (that run's cache was filled by another branch).
* With both, a normal run (no debug switch) draws the content target: a dark (32, 32, 44) background and the white button prompts "ACCOUNT PICKER (Y)  SCREEN NARRATION (OFF) (X)  PLAYER (A)" at the bottom right, placed and scaled by the real matrix (the "logo" under `BAREMETAL_DEBUG_VS_POS=1` was these glyphs at 1/32768 scale). With static samplers in the layout the presented buffer shows the same frames (scratchpad `presented-finish-setup.png`).
* Texture formats added for the menus: DXGI 2 (`R32G32B32A32_FLOAT`), 56 (`R16_UNORM`), 61 (`R8_UNORM`) and 65 (`A8_UNORM`, a 2048x2048 UI atlas). Views of them had no host texture before. With them, runs reach the legal-notices menu (about 90 s with `BAREMETAL_KEYS`). Still open: the body font's x-height-only letters (a c e m n o r s u v w x z) draw as filled boxes, while letters with ascenders or descenders are right. The title never calls `ClearDepthStencilView`, and stencil-only clears would be dropped anyway (`glue::clear_dsv` acts on flag 1 only), so stencil-then-cover text was the first suspect; ruled out since: no pipeline enables stencil (`BAREMETAL_TRACE_PIPES=1` logs each guessed pipeline's depth, stencil and blend state), and the atlas reaches the host (below). The cause was the blend state (below).
* Debug runs: the content draws start about 5 s before the boot-wait breakpoint, so dump every second (`BAREMETAL_DUMP_TARGETS=<dir>,30,1` with `BAREMETAL_TRACE_TARGETS=1`, which the dumps need) and check that the target was drawn before the last dump. `BAREMETAL_DEBUG_PS=in<N>` reads the original input row, which a split input may have moved: a black result does not mean the vertex shader wrote 0.

#### Green movie frames: textures written after their first upload (resolved)

* The boot movie (Bink, about 40 to 55 s with `BAREMETAL_KEYS`) is one draw a frame into a 3840x2160 sRGB target (DXGI 29), sampling three `R8_UNORM` planes (Y 3840x2160, U and V 1920x1080), three sets of them in turn. Each plane was realized and uploaded blank (all zero) about 3 s before the title decoded into it; the scanner then saw the change one round later, and by then a round over every watched texture took about 2 s (900 textures, 2.4 GB). So the first frames of each set showed zero planes, which convert to solid (0, 193, 0), and later frames an old set: the green screens and flicker.
* Fix: a texture whose memory changed after its first upload, or that was blank at it, is hot for the next 600 submissions: each submission probes 8 pages spread over its memory (`textures::probe`) and syncs it when they changed. A movie's planes, rewritten whole, are caught at the submission that samples them. A hot texture of at most 4 MiB that changed more than once (a glyph cache) is probed whole instead, so a few new glyphs are seen at the next submission too; one written once after a blank upload (streaming) is sampled, as probing all of those whole cost frames. Shortcut: a small write into a sampled texture still waits for the scanner's round. The probes of one submission are bounded by time (`PROBE_BUDGET`, 2 ms, at least 32 textures, the cursor resuming where the last submission stopped), not by a count: a limit of 32 probes a submission came back as green flicker, because the boot movie runs with 500 to 700 hot textures (blank uploads of textures the title streams in), so a plane written after its blank upload waited 16 to 20 submissions to be seen; thousands of hot textures later in the load are what the bound is for. With it, no dump from 36 to 55 s has a green pixel and the movie plays (scratchpad `movie_t3_41_c655e0000.png`).
* Glyph caches stay hot and are probed whole once per frame (#229): a single-mip 2D texture of at most 4 MiB with `GLYPH_CACHE_REWRITES` (2) missed-sample rewrites, or a single-mip 2D `A8_UNORM` atlas of `256 KiB..=4 MiB` (`MIN_ALPHA_ATLAS..=PROBE_WHOLE`, guesses), renews its hot window (`Tracked::stay_hot`), sits in `Title::glyph_keys` (`glyph_cursor`), and is probed whole at most once per frame (`MAX_GLYPH_PROBES = 16`, `GLYPH_PROBE_BUDGET = 16 MiB`) outside `hot_keys`/`blank_keys`'s `PROBE_BUDGET` (`probe_nonzero_whole` while blank). Periodic `sampled_sees_writes` backoff left 5,379 glyph pixels missing in world traces; with once-per-frame whole probes, mid-world glyph additions match the host texture with 0 missing pixels ([native-host-2.md](native-host-2.md), "UI glyph atlases"). Tests: `a_glyph_cache_stays_hot_after_its_window`, `glyph_probes_run_once_per_frame_rotate_cursor_and_leave_round_budgets_intact`, `a_glyph_written_into_a_4_mib_atlas_long_after_its_last_change_uploads_next_submission`.
* Tests: the `native::texture_tests` share one `Title`, and two things in it broke the hot-texture tests' "at once" and "at the next submission" asserts now and then (8% of full-suite runs under a parallel build for `a_texture_rewritten_whole_is_read_whole_only_now_and_then`, 1.5% for `a_texture_uploaded_blank_is_probed_at_each_submission`). First, hot textures outlive the test that made them (the 200 of `a_hot_texture_is_probed_at_each_submission_among_hundreds` stay hot for `HOT` submissions after it releases `AGING`): under load a round cut short by `PROBE_BUDGET` after 32 probes skipped the test's texture (traced: 215 hot keys, 61 probed, 154 not, that one among them). Second, other tests' submissions run between a test's own `with_title` calls and probe its texture too: one uploaded the write the samples missed, the test's next submission spent the follow-up whole read on it (unchanged, so back to `WHOLE_EVERY`), and the next write then waited. A test that asserts what its next submission sees holds the title lock from its first write to its last assert and syncs with `sync_dirty_without_probe_deadline`; holding `AGING` longer would not help, since the textures stay hot after it and the tests that submit in between do not take it.
* Came back (Series S, 2026-11): the planes are realized and uploaded blank 25 to 40 s before the movie decodes into them (the movie starts anywhere from 34 to 65 s, and in some runs not within 2 minutes), so by then they had spent their 600 hot submissions and gone cold, and the first frames waited for the scanner again: 35 green frames counted at the movie's start (`BAREMETAL_COUNT_GREEN=1`), with the planes' first content in memory 1.5 and 2.5 s before it was uploaded (a plane trace comparing memory changes with uploads). Fix: a texture uploaded blank is kept in a list of its own (`Title::blank_keys`) until it is written, however long that takes, and probed at every submission after the hot ones with a budget of its own (2 ms, at least 32), by one 256-byte read in its middle (`probe_nonzero`), so a few hundred blank textures are all reached in one submission. Shortcut: a first write that misses the middle of a blank texture waits for the scanner.
* Cooling by submission serial (`Title::sync_serial`, `Tracked::hot_until`): when world streaming puts thousands of textures into `Title::hot_keys` (18,900 observed), decrementing a per-texture counter only when `probe_round` reached it kept each texture hot for `600 * (hot_keys / probed)` submissions (minutes to over an hour). Each non-blank re-upload now records `sync_serial + HOT`, and `probe_round` evicts entries whose `hot_until < sync_serial` without reading memory or spending a probe while keeping wrapped removals inside the unvisited prefix (`native::texture_tests::hot_textures_cool_by_submissions_even_when_probe_round_is_capped`).
* That last part also fixed the flake of `a_texture_blank_for_thousands_of_submissions_is_still_probed` (#344). Before it, a key leaving the round after the wrap was swapped for the list's last key, which the round had often probed already. Probing that key again used up the round's last step, so the key just before the round's start was not probed in that submission. In the tests, another test running in parallel writes its own blank texture into the same round. Traced with a diagnostic on the assert: the test's texture was still blank and still in `blank_keys` after a submission with no probe deadline, while the list shrank from 204 to 203 entries in the same round. About 1% of `texture_tests` runs failed under load. Test: `a_blank_texture_leaving_after_the_wrap_does_not_skip_another` writes two, then three, of four blank textures in one round that starts at the last. Without the wrapped removal both cases fail; a fix that only moves the cursor past the swapped-in key fails the second.
* The movie also ran at 12 to 20 presents a second (30 before and after it): probing the six 2 MiB chroma planes whole at every submission took about 15 ms a submission, on top of the uploads (about 0.4 s a second for 250 MiB of planes). A hot texture whose writes show in its samples (a movie's planes, rewritten whole) is now read whole only every `WHOLE_EVERY` (8) probes; a change found then that the samples missed (a glyph) turns whole reads at every probe back on, as does a change only the scanner saw. (Since then the choice is made at each upload and covers streamed textures: "Texture sync without the host's lock" below.) Its whole hash is compared with the hash of its last upload. Headless Series S, both slots taken, during the movie's 16 s: gaps over 50 ms between presents went from 72 to 5 (longest 134 to 112 ms), green frames from 1 to 0 (that run's movie started at 30 s, before its planes cooled).
* The UI atlas (A8 2048x2048) is not affected: it is blank until the title draws its first text, and is uploaded within 0.1 s of that.
* `BAREMETAL_TRACE_CONTENT=<dir>,<seconds>,<format>` traces only the draws into render targets of that title format, boot passes included (the movie's draws are skipped otherwise), and writes 8-bit textures (A8, R8) as grey PPMs: the title's memory once (`<key>_title_<draw>.ppm`) and the host texture at each draw (`<key>_host.ppm`).
* Dumps of the presented image are read without waiting for the GPU: some show the top of the frame black in 1024-pixel steps while the movie target is complete. That is the read racing the draw, not a rendering fault.

#### Texture sync without the host's lock (27 November, Series S, headless)

* In the world a submission (`ExecuteCommandLists`, some 30 a frame) spent nearly all its time bringing textures in step with title memory, under the host's `TITLE` lock that every other title thread's call waits for. `BAREMETAL_TRACE_TEXTURE_SYNC=1` showed about 1,000 textures and 500 MiB a second read whole, hashed and detiled there for minutes, 25 to 70% of them unchanged.
* A submission now lists the textures it must read under the lock (`Title::sync_jobs`: those never uploaded, and those the scanner or a probe found changed), reads, hashes and detiles them without it on up to 6 threads (`textures::prepare`), and takes the lock again only to upload them (`Title::sync_apply`) and to run its lists. `glue::submit` keeps submissions in order with a lock of its own, taken before `TITLE` and never inside it. A texture released while it was read is told by a serial number (its key, an object's address or a placement, names another texture later) and its reading is dropped. The unit tests share one title and count their own uploads, so there the lock is kept throughout (`cfg!(test)`).
* What a submission read is what the scanner compares with (`Watch::seen`). The scanner used to report every new texture and every write a probe had caught already, and each report was the whole texture read once more. A texture made anew under a released key starts over there, so a render target's first sight is its baseline again.
* A hot texture's whole check (the read that catches a write its 8 sampled pages miss) is one of those reads without the lock, not a hash under it. Whether a texture's samples showed its last write is decided at each upload, whoever found the write. If they did (a movie's planes, a streamed texture written whole after its blank upload), it is read whole once in `WHOLE_EVERY` (8) probes, and only within `WHOLE_SPARE` (1 MiB a submission; one that is due and not read stays due). If they did not (a glyph, or a streamed GFX10 mipmapped texture whose coarse mip tail at the start of the allocation has unused padding at offset 0 and unmapped fine mips across the upper 75%), it is read whole at the very next probe to catch an immediate burst; once a follow-up whole read finds nothing changed, `sampled_sees_writes` returns to periodic `WHOLE_EVERY` checks within `WHOLE_SPARE`, doubling after each further unchanged whole check up to `WHOLE_EVERY << WHOLE_BACKOFF_MAX` (256 probes) while the scanner continues watching every texture. Until now every texture written once after a blank upload was read whole at every probe, and then every texture whose write missed the samples stayed on every-probe whole reads across all 600 hot probes even when unchanged.
* A texture whose whole read met an unmapped or protected range (`Tracked::partial`, `Watch::partial`) skips the initial whole-span `mach_vm_read_overwrite` on later whole reads and scanner rounds, walking readable `mach_vm_region` spans directly and zeroing only the unmapped gaps instead of failing the full-range read, zeroing the whole buffer, and reading the mapped prefix a second time; once every page in its range is readable again, `partial` clears.
* Shortcut: an atlas whose first glyphs reach a sampled page gets its next ones up to 8 probes late, once (per-sample hashes would tell a partial write from a whole one); after repeated unchanged whole checks, a solitary write that misses every sampled page waits for the backed-off periodic check or the scanner round. Guesses, marked in the code: `WHOLE_BUDGET` (8 MiB) and `WHOLE_SPARE` (1 MiB) of whole reads a submission, `WHOLE_BACKOFF_MAX` (5 doubling steps, up to 256 probes), `SYNC_THREADS` (6), `SYNC_BATCH` (256 MiB read and detiled at a time).
* Measured on warm runs with the init watchdog's flag held (a byte hold of the Rosetta host, removed in #196): world frames presented from 30 to 150 s after the world starts (its first indirect rectangle-list draw). 0.38 a second before (46 frames), 1.17 with the reads off the lock (140), 1.73 with the whole-check rule and the scanner's baseline as well (208; that build also has main's G-buffer and upscale fixes). A second of world in the last one's trace: 45 submissions read 1,670 textures and 840 MiB (290 for the first time, 680 unchanged, 780 with memory that could not be read at once) in 0.41 s without the lock (the reading threads: 0.5 s reading, 0.44 s hashing, 0.24 s detiling); under the lock, 28 ms probing the hot textures (18,900 of them at most), 81 ms probing the blank ones, 94 ms uploading. Whole checks: 790 and 410 MiB a second, 1,630 and 330 MiB before the rule (17 and 9 MiB a submission, 44 and 9 MiB before). `WHOLE_BUDGET` bounds both: the rule halved their number, not their bytes, and what is still read at every probe are textures whose last write their samples did not show.
* `baremetal_formats::texture::Layout::walk` precomputes column block offsets and low-bit contiguous micro-runs (`1` to `32` bytes) for XOR swizzle modes (`_X`, `_T`) and hoists the per-slice and per-row address/XOR terms out of the inner column loop, cutting a `2048x2048` `SW_64KB_S_X` detile to ~1.3 ms at 4 B/element and ~5.6 ms at 16 B/element (`texture::xor_tests::walk_matches_per_element_xor_address_across_modes`, `texture::xor_tests::partial_xor_runs_with_pipe_bank_xor_round_trip_every_element_size`).
* The suspect that two descriptions placed at one address release each other in turn ("Placed textures are released" below): the trace counts the placements that replace another at their address, and those of them that had been at that address before. In 260 s of world, 32,291 were replaced and 5,715 of them (18%) were returns, against 62,656 first uploads. It happens, but it is under a tenth of the first uploads and not what makes the world slow.
* Still open: whole checks of textures whose writes the samples miss fill `WHOLE_BUDGET` at every submission and mostly find nothing (the scanner reads the same textures on its own thread); nearly half the textures read have memory that cannot be read at once and are read page by page; the submitting thread waits for its reads; the probes are budgets a submission (2 ms for the hot textures, 2 ms for the blank ones, at least 32 of each), which at 30 submissions a frame is over 100 ms a frame; hot textures cool one probe at a time, so thousands stay hot for minutes; `mach_vm_read_overwrite` on 6 threads reads about twice as fast as on one, not six times.

#### Text drawn as boxes: blend from the 0x1c8 register image (resolved)

* The text pixel shaders (`ac967781...` and the body font's) write the vertex colour unmultiplied and the atlas coverage in alpha, so they need blending: guessed pipelines had none, and every glyph quad wrote a solid box into the UI target's colour while its alpha held the right glyph. The glyphs that looked right were the ones whose quads later draws covered. The title draws text with the base pipeline 0x1c8 made, not one of the variants 0x1b8 makes (43,000 of those at boot, few ever bound), so the state is in the base's register image.
* Pair 0 of a description slot is the register image (0x17c to 0x208 bytes). Decoded from 23,000 images: word 1 is 4 or 6, and the eight `CB_BLEND<n>_CONTROL` registers start at byte 0xd0 or 0x124 (every image has DISABLE_ROP3, bit 31, in all eight, and 0xffffffff after them; then three words and the eight `SX_MRT<n>_BLEND_OPT`, which agree: 0x06000600 is "blend disabled"). The text pipeline's is `e5010504`, straight alpha. Common values: `80000000` (off), `e5010504`, `f1010f01` (dual source), `e5040504`, `e0010161` (max). `Graphics::guess_from` reads them into the guessed state (hardware factors are D3D12's less one; combine functions add, subtract, min, max, reverse subtract), and variants' blend records apply over it.
* With it the legal-notices screen is right: text, the purple gradient background and the faded art behind it (scratchpad `legal-notices-blend.png`); the white block and stepped black areas were opaque quads too. Still guessed: culling, depth, stencil and the write mask (the word before the blend registers is not the target mask: it is 0 for the text pipeline).
* **Dual-source blending** (`f1010f01` above, 27 November). Target 0's blend can name `SRC1_*` / `INV_SRC1_*` factors: the pixel shader then gives the target two outputs, the second (`SV_Target1`) a blend source only, so it writes one more output than the pipeline has targets. Metal writes that as `[[color(0) index(1)]]`, which its converter only emits when `IRCompilerSetDualSourceBlendingConfiguration` enables it; without that, Metal refuses the pipeline with "Fragment shader does not write to render target color(0), index(1) that is required for blending" and every draw with it is dropped (two such pipelines, every run, before the fix; their pixel shaders write targets 0 and 1 into one `Rgba16Float` target). `state::dual_source` decides per pipeline (one more shader output than targets, in order, and target 0's blend reads it), and the converter's cache is keyed by the answer: the same shader converts differently for the two cases.
* Two fixes found on the way: title threads get at least 8 MiB of stack (`host_posix::MIN_STACK`; the title's 1 MiB overflowed while the host built a Metal pipeline at the first guessed draw), and a released pipeline object's host pipelines are forgotten (`glue::pipeline_released`), as a new object at a freed one's address got the old one's pipeline.
* `BAREMETAL_DUMP_DESC_DIR=<dir>` (with `BAREMETAL_GUESS_GRAPHICS=1`) writes each guessed pipeline's register image as `regs_<vs>_<ps>_<address>.bin`.

#### Method tables checked against the GDK reference (#40)

Moved to [native-host-2.md](native-host-platform.md#method-tables-checked-against-the-gdk-reference-40).

#### Kit gaps the title may hit (`BAREMETAL_TRACE_KIT=1`)

A comparison with the console kit's headers listed things the kit defines that we skip or guess.
`BAREMETAL_TRACE_KIT=1` (off by default) logs each one the title actually uses, so we fix only those.
Each distinct line is logged once, then again at 10, 100, 1000, ... sightings, as
`kit: <what> <detail> (seen N)` (warn level). The `<what>`s:

| Line | Where | What it tells |
|---|---|---|
| `strided typed buffer view:` | `descriptor::record` | a buffer view with flag 2 (strided and typed: the kit makes its element count a byte offset and allows a stride with a real format); its format, stride, count, first element |
| `placed view image format:` | `descriptor::record` | a placed shader-resource view whose own hardware image format (word 12) is set; which wins over the DXGI format is unknown |
| `texture layout:` | `resource::texture_layout`, `xg::texture` | a layout with a bank rotation (bits 12-15) or D3D12's 2 or 3 (64 KiB undefined or standard swizzle, tiled resources), all refused today |
| `pipeline subobject skipped:` | `pipeline::read_stream` | a stream subobject we ignore (9 sample mask, 13 strip cut) or cannot size (25-29 console options and limits, 100-102 newer depth and rasterizer descriptions: the stream walk stops there) |
| `indirect signature not run:` | `list::execute_indirect` | a signature the host cannot run, by its argument types (100-109 are the console's: padding, topology, descriptor table, pipeline, `DispatchX`, single dispatch, batch break, `DispatchMeshX`, pipeline flush, launch parameters) |
| `cull value 3 (both faces):` | `Graphics::guess_from` | a register image culling both faces |
| `back-face stencil masks differ:` | `Graphics::guess_from` | `DB_STENCILREFMASK_BF` (0xc before the blend block) masks unlike the front's, with stencil on |
| `DispatchMeshX refused:` | `native_mesh_x` | a call the host refuses: flags, a payload, or an argument address (an amplification output) |
| `graphics stages not read:` | `pipeline::create_unread_1c8` | a deserialized graphics pipeline with ES, HS, LS or FS pieces, which are never read (HS or LS: tessellated, drawn without hull and domain work) |

#### Indirect mesh dispatches (`DispatchMeshX`)

`DispatchMeshX(x, flags, indirect, payload)` (list method 0x310). Checked against the GDK
reference (#40); this replaces an earlier guess that read `indirect` as a 12-byte
`D3D12_DISPATCH_MESH_ARGUMENTS` record and ran it as a one-record `ExecuteIndirect`:

* Every console mesh launch is one-dimensional: `x` groups.
* `flags` 0 launches the bound pipeline's mesh stage, `flags` 1 its amplification stage. No other
  value is named.
* `indirect` is an OUTPUT: where an amplification launch writes one `DISPATCH_MESH_X` record per
  group (indirect argument type 107, 16 bytes, laid out below),
  for a later `ExecuteIndirect` to run the mesh stage from. It is 0 for a
  mesh launch. Reading it as group counts read memory the GPU had not written yet, or a record
  in a different layout.
* `payload` is where an amplification launch writes its per-group payload, or where a mesh
  launch reads one.

`list::mesh_x` sorts the four cases. A plain mesh launch (`flags`, `indirect` and `payload` all 0)
runs `[x, 1, 1]` groups on both hosts. The native host refuses the rest, each kind logged once
("native host drops work: an amplification launch ...") and counted in `mesh=`; the D3D12 host drops
amplification launches and argument addresses ("mesh dispatches the host cannot run dropped") and
still ignores a mesh launch's payload, as it did. Indirect argument type 107 itself is not decoded
(the signature is refused). The one playable runtime of this title's lineage also runs only `x`
groups and drops `DispatchMeshX` with an argument address. Running amplification launches would
need the console's amplification ABI (where the stage finds the two addresses, shifted right 8
bits); not attempted. Tests: `list::tests::dispatch_mesh_x_launches_follow_the_reference`,
`a_dispatch_mesh_x_with_an_argument_address_draws_nothing`.

The record itself (type 107, written by an amplification launch) is 16 bytes, per the GDK
reference: the group count X, a reserved word, the parent group id with bits 39 to 36 of the
payload address, then its bits 35 to 4. Only X is a count. The gate kernel reads such a record
when asked for `DrawCall::Mesh { groups: [0, 1, 1] }` (gate kind 4, from #51); no list method
asks for it yet, since `ExecuteIndirect` type 107 is still refused. Test:
`a_dispatch_mesh_x_record_draws_the_groups_its_first_word_holds`. With `BAREMETAL_TRACE_KIT=1`
each refused `DispatchMeshX` is noted with its flags, payload and whether it had an address.

Direct mesh dispatches run too (#353): `DispatchMesh(x, y, z)` (method 0x3f8) and `DispatchMeshX` with `indirect` 0 go to `glue::dispatch_mesh`, which checks the bound pipeline as the indirect path does (`graphics(.., mesh = true)`) and encodes `NativeList::dispatch_mesh`. `DispatchMeshX` runs `[x, 1, 1]` groups (see above for `flags`, `indirect` and `payload`). Without a mesh pipeline the dispatch is dropped for the reason `graphics` logs and counted in the frame line's `mesh=`. Before this, every direct one was dropped: a tester's prologue run (#343, Series S) counted `mesh=5` by frame 2048. Tests: `a_direct_dispatch_mesh_x_draws_its_groups`, `a_direct_dispatch_mesh_draws_its_groups`.

#### Dropped work is logged loudly

Every kind of work the native host drops now logs one `warn!` the first time it
happens ("native host drops work: ..."), and each drop still counts in the
periodic "native draws so far" line. The kinds are: a draw or dispatch with no
host pipeline, a topology the host does not draw,
an indexed rectangle list, an undecoded guessed mesh pipeline, refused mesh dispatches,
texture copies and resolves, and unsupported indirect executions (one warning
per signature). A texture in a format the host cannot realize warns once per
format value, with its size and flags. No switch is needed; `RUST_LOG` filters
them as usual. A draw or dispatch with no host pipeline also says why
(`title::why`): put off until its shaders are translated or until Metal has
compiled it (a later draw makes it; `put_off` in the line counts these, mesh
dispatches too, and they are also in `no_pipeline`), or refused by the
translator, the host, the converter or Metal (the details logged once with the
pipeline's name). After each "native draws so far" line, "dropped work by
reason so far" gives the count of each kind and reason.

Two more kinds are dropped one command at a time when a piece is submitted
(`NativeHost::execute`), where the whole piece used to be refused: a draw or
dispatch that reads a root parameter the title never set, and a draw or clear
none of whose targets has a host texture (Metal opens no render pass without
an attachment). The rest of the piece still runs, and so do its value writes
and fence signals: a queue waiting for one of those values used to be held for
good. A dropped command still ends the pass it would have ended. Two draws
into the same targets with a dropped dispatch between them stay two render
passes (likewise two dispatches around a dropped draw, and blits), so the
backend still orders their pool-buffer accesses; a dropped command of the same
kind as both its neighbours parts nothing, as before. These two are counted
per host (`NativeHost::unset_roots`, `NativeHost::no_targets`). The unset-root
drops are in the "native draws so far" line as `dropped_unset_root` (with
`dropped_unmapped` and `dropped_failed` for the kinds below) and warn without
a switch, once per root parameter. Unknown: what the console gives a shader in
a root slot the title set nothing in.

Root parameter 255 was not such a slot. It is the translator's own view-stride
table (`baremetal_shader::emit::VIEW_STRIDES`, root SRV `t255`): a shader that
takes a buffer view from the resource heap itself looks up the entry's stride
there before it reads the entry, and reads the host's null buffer view where
the table holds 0 (`emit`, "Buffer views at computed heap indices"). The
native host bound no such table, so every draw and dispatch of such a shader
was dropped at submission, counted only in `unset_roots` and warned about only
with `BAREMETAL_TRACE_TARGETS=1`. Those shaders include the title's six culling
shaders (first pass `fc5e66f8f873d3bb`, `0452fc2d2e2fc4c3`; later
`3b471c122be79b3e`, `9f017d9011377efa`, `764ca63daec9c616`, `87bf9e3f2bf2f052`)
and the per-frame record writer `4fb416369fc50b6e` (the `guess` example on
their dumped containers prints `srvs [255]`), while the record reset
`9146291b38ea9ce1` has no such read and ran. So the mesh records the cullers
write stayed empty (every GPU-ordered snapshot of a persistent record page:
`with_groups=0`) although the cullers counted as encoded when recorded. Now
each resource heap has a stride table (`NativeHost::view_strides`: a dword per
heap index up to `HEAP_VIEWS`, from `descriptors::stride_word`, made at first
use from the title's records and kept current by `NativeHost::mirror`), bound
where the shader's layout has `t255`. A resource heap is as long as the
translator's index clamp (`HEAP_VIEWS` entries, 48 MiB of descriptors), with
null buffer views at `NULL_BUFFER_VIEW` and below it. Limit: as for the view
addresses, an entry the title copies as bytes outside a bound table keeps its
old stride until it is mirrored. Tests:
`heap_tests::a_heap_entry_outside_every_table_shows_pages_mapped_after_the_view_was_made`
(a compute program stores through a buffer view it loads from the heap by
index) and `descriptors::tests::stride_words_of_buffer_views`.
a switch, the first time for each root parameter (at most 16); the no-target
drops warn once with `BAREMETAL_TRACE_TARGETS=1`. Unknown: what the console
gives a shader in a root slot the title set nothing in; the host draws nothing
for it, which is a fallback, not the console's behaviour.

Root parameter 255 was not such a slot (#258). It is the translator's own
view-stride table (`baremetal_shader::emit::VIEW_STRIDES`, root SRV `t255`): a
shader that takes a buffer view from the resource heap itself looks up the
entry's stride there before it reads the entry, and reads the host's null
buffer view where the table holds 0 (`emit`, "Buffer views at computed heap
indices"). The native host bound no such table, so every draw and dispatch of
such a shader was dropped at submission, counted only in `unset_roots` and
warned about only with `BAREMETAL_TRACE_TARGETS=1`; the title's culling shaders
are among them. Now each resource heap has a stride table
(`NativeHost::view_strides`: a dword per heap index up to `HEAP_VIEWS`, 8 MiB,
from `descriptors::stride_word`, made the first time such a shader is bound
with the heap, from the title's records, and kept current by
`NativeHost::mirror`), bound where the shader's layout has `t255`. A resource
heap is as long as the translator's index clamp (`HEAP_VIEWS` entries of 24
bytes, 48 MiB of zeroed host memory a heap, as the D3D12 host's heaps are),
with null buffer views at `NULL_BUFFER_VIEW` and below it: a shader's clamped
index and its null view must be entries the heap has. shortcut: an entry the
title copies as bytes outside a bound table keeps its old stride until it is
mirrored, and a record the title zeroes keeps its stride (the table check
skips empty records). Not measured: how much of the longer heap and of the
table becomes resident. Tests:
`heap_tests::a_compute_shader_stores_through_a_buffer_view_it_takes_from_the_heap`
(a compute program stores through a buffer view it loads from the heap by
index, on Metal) and `descriptors::tests::stride_words_of_buffer_views`.

A third kind is dropped the same way: any command (draw, dispatch, copy, fill
or value write) that names title memory outside every mapped pool ("title
address ... is not in a mapped pool"). The GPU cannot reach that memory, so
the command is still not encoded and causes no GPU fault, but the rest of the
piece runs. Refusing the whole piece also dropped its valid dispatches, copies
and value writes, so the title read their buffers stale (issue #15: 229 such
refusals in one story load). These are counted per host
(`NativeHost::unmapped`). The first one warns without any switch, as the
refused piece did, and each one is logged at debug level with its address.
With `BAREMETAL_TRACE_TARGETS=1` the frame log adds "commands dropped at
unmapped title memory so far, by kind": the twelve most frequent of them by
command kind and address (`NativeHost::unmapped_kinds`).

Most of those commands (about 99,000 a run of the title) named committed
resources: their memory came from the host heap, which no pool backs. Committed
resources ask the title's allocator (`XMemAlloc`, the title's hook) with the GPU's own
allocator id (128), and the title's hook hands that on to `XMemAllocDefault`, which
used the host heap for it; heaps from `CreateHeap` used the host heap directly
(`resource::Memory::new`). On macOS both now take committed `XMemVirtualAlloc`
graphics memory (`xmem::graphics_alloc`, a pool of its own below 2^40;
`resource::use_graphics_memory` for the heaps), so the title's exposure read-back
(texture-to-buffer copies of 0x10 and 0x50 bytes and value writes into four buffers
in turn) and its three buffer-to-texture uploads a frame are encoded (`dropped_unmapped`
went from about 99,000 a run to 0). "resource memory origin=..." logs the first 48
allocations of each origin at debug level. Test:
`xmem_posix::tests::the_gpu_allocators_memory_is_pool_backed`.

Every other error the host meets preparing one command (root arguments that are not what the
shader reads them as, a resource heap with no room for the view pairs, a buffer or page table
the backend did not make) now drops that command alone as well, counted in
`NativeHost::failed`, with a warning the first time and each at debug level. It used to refuse
the whole piece, with its value writes, and a queue waiting for one of those values was held.

#### Title memory view pairs of released pools are reused

The pool-offset contract (`native/addr.rs`) has 255 view pairs per resource heap, one per
`(pool, 2 GiB chunk)`. They used to be handed out for good: once 255 were taken, pages of every
later pool read as the null view (zeros, writes dropped), and a released pool kept its pair, whose
buffer a heap that wrote its pairs later tried to wrap over the freed mapping. Now a released
pool's pairs are freed (`Pairs::release`, when the host next takes the pool table's released
pools) and the next pool takes the first free one. The pairs carry an epoch that changes whenever
an existing pair changes; a heap whose pairs were written in another epoch writes them all again
(a freed one as the null view). When all are taken the host warns once.

#### Placed textures are released

A texture the title places in its own memory (`CreateShaderResourceViewPlaced`) has no resource
object, so nothing released it: its host texture and its entry in the scanner's watch list stayed
for the whole run. The host now keeps the key it placed at each address
(`Title::texture_placed`). When a view places another description at the same address, the old
texture is released (guess: the title is done with it once it places another there; a view of the
old description still in a heap would name a released texture). Every texture placed in a pool is
released at the first submission after the pool is (`NativeHost::released_pools`).

#### A placed view at a GPU-written texture's address

A placed shader or unordered-access view can name the memory of a texture object the GPU
writes. It now aliases that object's host texture instead of uploading a separate texture from
title memory, which does not contain the GPU's writes. This covers the lighting carriers written
through R32_UINT objects and read through R9G9B9E5 placed views at the same address.

The owner must be a texture object with RENDER_TARGET or UNORDERED_ACCESS, without depth,
at exactly the same memory address, with the same width, height, depth or layer count and
dimension. Both host formats must be uncompressed colour formats of the same texel size;
`Format::color_castable` is shared with Metal's view check. The most recently realized
compatible object wins, otherwise a pending object is realized. Mip counts may differ: the
existing Metal view path cuts the requested range to the owner's levels.

`Title::realize` handles both orders. A new placement finds its owner before allocating storage.
An object realized later replaces the placement's independent texture with an alias, removing
its watch entry and sync work. Registering the owner's texture under the placed key advances
the host's resource generation, so existing heap entries are mirrored again even if their title
records are unchanged. The alias has no upload or write-back of its own. The owner's existing
CPU write tracking stays in place; creating an alias schedules no additional owner uploads.

Releasing the owner forgets its aliases and their address records. Replacing an alias or
releasing its pool removes only the alias. The next placed view can find another owner or make
an independent texture. The first 64 alias creations log the address, keys, formats, dimensions
and creation order; the existing texture-sync trace also counts live aliases.

This does not unify two texture objects of different formats at one address, block-compressed
textures, depth textures, or mips beyond the owner's levels. Placements without a qualifying
object, including static assets, retain their existing storage and uploads. Buffers are unchanged.
#### A byte budget on host texture copies (#294)

Every host texture copy of a title texture is made when a view first names it (`Title::realize`,
from `glue::mirror` for every view the device writes, staging heaps included) and stayed until the
title released the texture. Nothing bounded their total: on a 16 GB M4, Series S (#8), the host made
about 13,000 copies during the first load after the menus while the footprint grew about 7.6 GB,
and Metal then failed ordinary command buffers with `kIOGPUCommandBufferCallbackErrorOutOfMemory`.

* **The budget.** Off by default, until there are runs on more machines:
  `BAREMETAL_METAL_TEXTURE_BUDGET_MB=<n>` turns it on at `n` MiB (`0` or anything not a number: off;
  `texture_budget_mib` on the `native host: Metal` startup line). The figure to try is logged next
  to it as `suggested_texture_budget_mib`: Metal's `recommendedMaxWorkingSetSize` less the title's
  memory, at least 1536 MiB (`MIN_TEXTURE_BUDGET`; guess: about what a world frame samples). 4348
  MiB on that M4 with Series S; Series X on 16 GB gets the floor. A copy counts its size in title
  memory.
* **What may go.** At each submission over the budget (`Title::keep_to_budget`), before its
  textures are synced, the least recently used copies that may go are given up until under it.
  A copy may go when it is a sampled texture filled only from title memory (not a render target,
  depth or GPU-copied texture, nor one ever shown through an unordered access view, whose host
  texture may hold what title memory does not), no heap entry shows it, and no recorded or
  submitted list holds it (the host's own two references are all there are). Shaders index the
  heaps themselves (#79), so a copy an entry shows counts as used however long no bound table
  named it; D3D12 forbids rewriting an entry that submitted work still reads, so a copy no entry
  shows is not reached by work in flight, and Metal retains what a committed command buffer names
  directly. A check that cannot get under the budget waits 64 submissions before the next
  (`RECHECK`). "Least recently used" is the last submission a view, a copy or a check saw it
  shown at.
* **Coming back.** A given-up copy goes the way a released one does (`NativeHost::evict_texture`,
  through `release_resource`), so it leaves the heap residency sets with its last reference and
  does not work against `BAREMETAL_METAL_RESIDENCY_SETS=heap`. Its description goes back to
  `Title::pending`: the next view the device writes makes it again and it is uploaded at the next
  submission. A record the title copies into a heap with plain stores is mirrored only when a
  list binding its table is encoded (`remirror_tables`, which makes no texture), after the sync.
  An entry naming a copy not made then is cleared, and a shader samples a cleared entry as
  transparent black: `(0, 0, 0, 0)` on an M2 Pro, macOS 26.6
  (`sampling_a_cleared_entry_reads_transparent_black` in `baremetal-metal/tests/resources.rs`; a
  measurement, not a documented Metal guarantee). So before a submission's sync, when over the
  budget or with any copy given up, the host reads the records of every table the submission's
  draws and dispatches bind, and those of work held behind fences (`Title::keep_named`,
  `NativeHost::resources_named`, the same entries `remirror_tables` checks): a given-up copy they
  name is made again and uploaded at that sync, and none they name is given up at it. A draw then
  samples it in the same submission, at the cost of that upload. The names read stay out of the
  budget's reach until the submission is with its queue (`Title::let_named_go` after
  `submit_synced`; counted per submission, so one submission letting go does not release what
  another still names): `glue::submit` lets the title lock go while it reads textures between the
  two. Today `glue::submit` also runs one submission at a time (`ORDER`), so no other sync could
  come in between; the title no longer depends on that
  (`a_texture_named_by_a_submission_in_flight_is_not_given_up_by_another`). The lists that
  `keep_named` reads are snapshots (`TitleList::segments`), and a snapshot clones thousands of
  `Rc`s (heaps, pipelines, textures) that the recording threads clone and drop under the title
  lock. `Rc` counts are not atomic, so a snapshot taken or dropped without that lock corrupts them
  (a double free or use after free: the menus crashed in 43-54 s with a malloc abort or a SIGSEGV
  when an earlier version of this change took the snapshot before the lock). Each snapshot is now
  taken and dropped under the lock: once for `keep_named`, once for the submission.
  `TitleList::segments` takes a `&Title`, which exists only inside `glue::with_title`, so taking
  one without the lock does not compile. The tests cannot show the race: the `cfg(test)` submit
  keeps the lock throughout, and nothing stops a snapshot made under the lock from being moved out
  through a captured variable and dropped later. Under the budget with
  nothing given up, nothing is read (except at the submission the trace logs at, once a second,
  so its figures match a run with the budget on). Left: a record the title changes after that read (between submit and
  encoding, for work held behind a fence) and an entry mirrored outside a submission. Those entries
  ask for the copy (`NativeHost::take_wanted`) and are cleared until the next submission makes it.
* **Trace.** With `BAREMETAL_TRACE_TEXTURE_SYNC=1`, once a second: `host texture copies: <MiB>,
  budget <MiB>; <MiB> shown by heap entries, named by the submission's tables or viewed for
  unordered access, <MiB> could be given up; given up in the last second <n> (<MiB>), made again <n>;
  <MiB> of distinct title memory under the copies, <MiB> of copies outside the title's pools; in
  the last second <n> textures shared an identical copy (<n> share one now), <n> placed copies
  another placement covered were given up (<MiB>), <n> covered still in use` ("One copy per
  range" below). If
  the copies are mostly shown by heap entries, the budget frees little and the levers are the ones
  #79 names (one copy instead of two, fewer top mips).
* **What the count counts, and why it can pass the title's memory.** One copy per title texture,
  by its layout's size in title memory (all mips, slices and planes; never more than the
  footprint the title allocated, so untiling, format expansion and Metal's padding do not enter
  it). A title texture is a resource object (its address) or, for a view of memory the title
  placed itself, its address and resource description (`placed_key`; the view's own description,
  format or mip range, is not part of it). Views of one object, or of one placed description, so
  share one host texture and are counted once; the entry a view writes is a Metal texture view
  (`create_texture_view`), with no storage of its own. But the host keeps no map from memory to copies:
  two objects over the same memory (placed resources aliasing one heap offset), or a placed
  description starting inside another texture's memory, each get a host texture of their own and
  each are counted. A placed copy goes only when another description is placed at its exact
  address (the texture sync line's "replaced" counts) or with its pool, so memory the title
  streams something else into at other addresses keeps the old copy too, and an entry still
  holding the old record keeps it shown. So the copies can add up to more than the title's
  memory (10.1 GB against 7.8 GB on a 24 GB M5 Pro, Series S, #301) without a counting error: the
  host then holds those bytes more than once. The last two trace figures tell which: distinct
  memory well below the copies means overlapping copies; copies outside the pools are textures
  in memory the host allocated itself. Copies in a pool are placed by their pool offset
  (`Title::memory_under_copies`), so pages the title maps at two addresses count once.
* Tests (`texture_tests`): `the_least_recently_used_textures_go_first_until_the_excess_is_freed`,
  `the_texture_budget_is_the_working_set_the_title_leaves`,
  `over_budget_only_textures_nothing_uses_are_given_up_and_come_back` (a copy a heap entry shows,
  one a recorded list holds, a render target and one viewed for unordered access stay; the held one
  goes once the list is gone; the one given up comes back with its texels),
  `an_entry_copied_with_plain_stores_gets_an_evicted_texture_back` (the fallback),
  `a_texture_given_up_is_back_for_the_draw_whose_table_names_it` and
  `a_texture_the_submission_names_is_not_given_up_under_its_draw` (a draw through a record stored
  with plain stores reads the texture, not black, in the same submission),
  `views_of_one_texture_share_one_copy_counted_once`,
  `placed_views_of_one_description_share_one_key`,
  `textures_over_one_memory_each_hold_a_copy_of_their_own`, `distinct_bytes_counts_overlaps_once`,
  `a_copy_outside_the_titles_pools_is_logged_so`,
  and `a_textures_counted_size_is_never_more_than_its_footprint` (in `resource.rs`).

#### One copy per range of title memory (#356)

The copies held the same title memory several times over: during a world load on a 24 GB M4 Pro
(Series S, budget off), 8.5 GB of copies over 1.7 GB of distinct title memory, about 11 bytes of
copies per new byte in the last 12 s, until macOS ran out of memory (#301). Two changes:

* **Identical copies share one texture** (`Title::realize`, `identical_copy`). A title texture
  laid out exactly as a live copy that starts at the same memory (same size, layout, dimensions,
  unordered-access flag and host format; neither or both B4G4R4A4, which is converted on upload;
  not a render target, depth or GPU-written) registers that copy's texture under its own key
  (`Title::copies_of`) instead of making one. Both would have been detiled from the same bytes into
  the same format, so a draw samples the same texels either way. It is not counted again. A GPU
  write through either key makes the shared copy the GPU's (`gpu_written` goes to the owner), as
  the R9G9B9E5 view of an R32_UINT object already did; before, the other key's own copy went on
  being filled from title memory. When the owner's title texture goes, the first key that shared
  it takes the copy over (`texture_released`): its entries already show that texture, so nothing
  is cleared, made or uploaded again, and the others share the new owner's. An owner that others
  share is never given up by the budget (the extra references make `evictable` false). Sharing
  goes by title address: a copy left over memory the title freed and mapped again would be shared
  too. The title releases its objects before their memory, and placed copies go with their pool;
  the tests, whose pools reuse addresses under one host, release what earlier tests left there
  (`texture_tests::pool`).
* **A placed copy goes when another placement covers it at another start, once nothing uses it**
  (`Title::give_up_overlapped` marks it from `texture_placed`; `give_up_covered` gives it up at a
  sync). Before, it went only when a description was placed at its exact address, or with its
  pool, so memory the title streamed something else into kept the old copies. Guess: the title is
  done with a placed view once it places another over its memory; for resource objects D3D12
  makes an older alias's contents undefined once another is used, but for views of raw memory
  the console's rule is not known. A covered copy is given up only under the budget's own rule
  (`evictable`: no heap entry shows it, no recorded or submitted list holds it) and when no
  submission in flight names it. Giving up a copy an entry shows would clear that entry (and drop
  the Metal reference it holds) under work the GPU may still be running; so one still shown waits
  until the title writes another record over the entry. A view or table that names a copy given
  up gets it made again (one late upload; the draw in the same submission reads it through
  `keep_named`), and a view written again at the copy's own address is not a new placement, so
  two placements in use do not keep covering each other. Never marked: copies that hold what
  title memory does not (render targets, depth, GPU-written, ever viewed for unordered access).
  Placements are the only trigger: an object created over placed copies does not cover them. The
  trace's "covered still in use" counts those waiting on an entry.
  Default-on `BAREMETAL_COVERED_CLEAR` (see "The opening cutscene's outfit" and "Interior
  lighting after the merge", cause 2, for what it gets wrong) also gives up a covered memory-only copy whose only
  remaining use is stale heap entries, clearing those entries and their mirror/pending stamps
  through the existing release path (Metal retires their allocations at `Heap::commit_set`),
  while keeping copies named by a submission or retained by recorded/submitted lists; `=0`
  restores the wait described above.
  A covered copy is distinct from a budget eviction: its stale records stay null on table
  checks, and `realize` cannot recreate it. A new placed-view creation call from the title
  reclaims its memory, and so does a `CopyDescriptors` of its record (the title uses the view:
  "Interior lighting after the merge", cause 2). If that placement covers the copy
  that displaced it, the pair is exempt from then on (4096 recent displacements; the
  exemptions have no cap since "Interior lighting after the merge", cause 2: a pair left out
  was cleared by turns). Keys hash the resource description and
  address, not the view's mip/slice description, so another view of one resource adds no pair.
  The existing texture-sync trace adds copies/MiB released by clearing entries and a
  cumulative count of reverse displacements detected at title placement calls.
  On the coordinator's 24 GB M4 Pro Series S run with the budget off, world entry reported
  9856 MiB of copies, 9198 MiB retained, 658 MiB evictable and 2997 MiB of distinct title memory,
  with only 402 covered copies (89 MiB) released and 10549 still held, followed by 19 GB GPU
  memory and the first `kIOGPUCommandBufferCallbackErrorOutOfMemory` four minutes in.
  The earlier clearing rule released 75,334 copies (19.3 GB) in ten minutes, kept placed copies
  at 6.15 GB and preserved the picture without a GPU error; validation of this integration on
  Metal and in the game remains with the coordinator.
* What it cannot share: copies at other starts (separately placed mips or slices of one chain)
  and copies of one memory in other layouts or formats still hold it once each; the trace's
  distinct figure shows what is left.
* Tests (`texture_tests`): `an_identical_texture_over_the_same_memory_shares_its_copy`,
  `a_texture_sharing_a_released_copy_takes_it_over`,
  `a_placed_copy_another_placement_covers_is_given_up_once_unused`.

#### A view's component mapping

A shader-resource view's `Shader4ComponentMapping` (description word 2: three bits per output
component, 0-3 a source component, 4 zero, 5 one, then bit 12, set on every valid mapping) was
ignored: every view read its components unchanged. `descriptors::swizzle` now decodes it, for
object and placed views (a word without bit 12, as in a zeroed record, is the identity), and the
host makes a Metal texture view with that swizzle (`ViewDesc::swizzle`; a view that names no mip
range is made over the whole texture). shortcut: views of depth textures stay unswizzled (which
plane a mapping names there is not modelled); a title mapping one would read the depth as is.
Tests: `a_texture_views_component_mapping_is_its_swizzle` (`descriptors.rs`) and
`a_view_samples_through_its_component_mapping` (`baremetal-metal/tests/resources.rs`). The pass trace
writes a non-default mapping after the view (`:map<hex>`). Whether the title uses any is not
known yet (no run has had the trace field).

#### BCPack index order in BC1 three-colour and BC4 six-value blocks

The BCPack decoder (`baremetal-formats/src/bcpack.rs`) turns each block's indices, stored in order
along the endpoint line, into BC codes with one table per format (`BC1_CODE`, `BC4_CODE`),
whatever the block's mode. Guess: that the encoder used the same order in BC1's three-colour mode
(colour0 <= colour1: codes c0, c1, midpoint, transparent) and BC4's six-value mode (e0 <= e1:
codes e0, e1, four steps, 0, 255). Either order is lossless, so nothing in the format's tables
settles it (the dictionaries' blocks do not discriminate even in the plain modes), and there are
no reference decodes on this machine (`reference_chunks` wants a console's output beside each
packed chunk). A wrong order would swap transparent and colour1 texels in BC1 cut-outs, and 0,
255 and e1 in BC4-family alpha. `BAREMETAL_DUMP_BCPACK=<dir>` (off by default) writes the first 400
BC1, BC3, BC4 and BC5 chunks a run unpacks, packed (`<n>.bc<k>`) and as decoded (`<n>.out`):
game data, outside the repository. A check outside the repository compares in-block smoothness
of those modes' blocks under each order, calibrated on the plain modes.
Result (tex2 run, 400 chunks): the plain modes calibrate it (BC1 four-colour: the decoder's order
smoother in 563,156 blocks, the mode-aware one in 159,977; BC4-family eight-value: 514,950 to
321,607), and the special modes back the decoder's single order (BC1 three-colour: 13,020 to 93
of 68,039 blocks; six-value: 11,476 to 14 of 23,572; the rest tie). The order stays as it is.

#### A view's minimum LOD clamp

A shader-resource view's `ResourceMinLODClamp` (D3D12: no sample reads a mip finer than it; in
the resource's mips) was dropped: `descriptors::decode` kept the first mip and mip count, and the
host wrote every texture entry with a clamp of 0. Two things were missing. The view's clamp is now
decoded (`descriptors::min_lod`, by view dimension, made relative to the host view's first mip; a
clamp at or below it clamps nothing) and written into the entry (`IRDescriptorTableSetTexture`'s
`minLODClamp`). And the converter honours an entry's clamp only when compiled with
`IRCompatibilityFlagTextureMinLODClamp`, which no conversion set: a sample with a clamp of 1 read
mip 0 without it and mip 1 with it (`an_entrys_min_lod_clamp_keeps_samples_off_finer_mips` in
`baremetal-metal/tests/resources.rs`). Every conversion now sets it; the library cache key has a
`min-lod-clamp lod-bias` part, so libraries converted without it are converted again once.
Test: `a_texture_views_min_lod_clamp_is_kept_in_its_own_mips` (`descriptors.rs`). The pass trace
writes a view's clamp after its texture (`:clamp<n>`).

* **Samples at an explicit level.** Metal applies an entry's clamp only to samples that pick
  their own level: a `SampleLevel` (GFX10 `image_sample_l`, `image_sample_lz`) read mip 0 at any
  clamp, flag or not (Metal's `level()` sample takes no clamp; M-series, macOS 26). So the host
  also writes the clamp into the view-stride table (`t255`), in a second half after the
  strides: dword `HEAP_VIEWS + i` holds entry `i`'s clamp in 256ths of a mip
  (`VIEW_MIN_LOD_STEPS`; 0 for none; the table grew from 8 to 16 MiB a heap). The translator
  raises such a sample's level to it (`Lower::view_min_lod`, for handles whose heap index it
  knows). The strides are as before, so the buffer guard's code is unchanged. Both hosts size
  the table at `2 * HEAP_VIEWS` dwords and write strides only below `HEAP_VIEWS` (shaders
  clamp indices there); the D3D12 host leaves its clamp half 0: no clamp. Test: `a_sample_at_level_zero_reads_no_finer_mip_than_the_views_clamp`
  (`heap_tests.rs`, a translated `image_sample_lz` on Metal: mip 0 before, the clamped mip now).
  Left: comparison samples at level 0 (`image_sample_c_lz`), gathers at a level, and the cube
  gradient path, which samples at a level it works out itself.
* **Sampler LOD bias.** The same holds for a sampler entry's bias (`IRDescriptorTableSetSampler`'s
  `lodBias`, the console sampler's `MipLODBias`, which the host already wrote): the converter
  applies it only with `IRCompatibilityFlagSamplerLODBias`, now set on every conversion. Measured:
  with it a `SampleLevel` at level 0 and bias 1 reads mip 1, without it mip 0; a `SampleGrad`
  reads mip 0 whatever the bias (Metal's gradient sample takes no bias). Test:
  `a_sampler_entrys_lod_bias_moves_samples_to_coarser_mips` (`baremetal-metal/tests/resources.rs`).
* **Memory unreadable at the first upload.** A texture read with an unmapped or protected page
  holds zeros there. Once the page can be read, the scanner's next hash of the texture differs
  (it hashed zeros before) and the texture is read again at the next submission, though no byte
  changed. Test: `a_page_that_becomes_readable_after_the_upload_is_uploaded` (`texture_tests.rs`).
  How soon depends on the scanner's round over every watched texture (seconds in the world).

#### Texture views over 2D arrays

Object and placed `TEXTURE2DARRAY` SRVs select the requested mip levels and array slices.
UAVs select one mip and the requested slices. Level 0 and slice 0 of the Metal view refer to
the first mip and slice in the descriptor. A count of `UINT_MAX` includes the remaining mips
or slices from that starting index. The host refuses an array view with an empty range.

A shader resource view created with a null description binds the registered texture itself,
including its native format, all mips and all slices. This also preserves the format chosen
when a typeless texture is realized as a depth target. Reusing a slot for such a view replaces
the previous texture.

A 2D shader resource view with `MipLevels = UINT_MAX` exposes every mip from
`MostDetailedMip` onward. The native decoder preserves that count for ordinary and placed
views so Metal clamps it to the remaining levels. Previously the decoder returned zero and
the host bound the whole texture, so a shader reading level 0 saw the base mip even when
the view started farther down the chain.

#### Earlier eager typed-buffer implementation (historical)

The following records the earlier implementation. The current lazy implementation follows it.

`baremetal-shader` lowers MUBUF `buffer_load_format_*`, `buffer_store_format_*`, and their
`getDimensions` size queries to DXIL `TypedBuffer` (`bufferLoad.f32` / `bufferStore.f32`), which the
Metal Shader Converter compiles to `air.read_texture_buffer_1d.v4f32`,
`air.write_texture_buffer_1d.v4f32`, and `air.get_width_texture_buffer_1d` reading `textureViewID`
(word 1) of the 24-byte `IRDescriptorTableEntry`. `Metal::write_buffer` previously left word 1 at
`0` (null `MTLResourceID`) for every buffer view, so formatted buffer stores wrote nothing and
formatted buffer loads and size queries returned `0` (`#255`). `descriptors::decode` and
`Metal::write_typed_buffer` now attach a zero-copy `MTLTextureTypeTextureBuffer` (`ShaderRead`, plus
`ShaderWrite` for UAVs) in word 1 alongside `gpuVA` in word 0 and `size` in word 2 for typed buffer
SRVs/UAVs and for 4-, 8-, and 16-byte structured buffer SRVs/UAVs (guess, marked in
`descriptors.rs`: on RDNA2 a structured `V#` of 4-, 8-, or 16-byte elements carries a 1-, 2-, or
4-dword 32-bit data format, so shaders may access the same descriptor with both
`buffer_store_format_*` / `buffer_load_format_*` and `buffer_store_dword*` / `buffer_load_dword*`).
The `MTLTexture` view is retained per heap entry while only the backing pool `MTLBuffer` is counted
in `alloc_counts` and `MTLResidencySet`, so `heap_set_mb` and per-encoder `useResource` counts do
not grow with buffer views. Tested on the GPU in
`native::tests::heap_tests::formatted_buffer_stores_and_loads_through_structured_and_typed_uavs` and
`baremetal-metal` `gfx::heap_set_tests::a_heaps_set_follows_its_entries`.
#### Typed and structured buffer views lazily carry a Metal `texture_buffer`

`baremetal-shader` lowers MUBUF `buffer_load_format_*`, `buffer_store_format_*`, and their
`getDimensions` size queries to DXIL `TypedBuffer` (`bufferLoad.f32` / `bufferStore.f32`), which the
Metal Shader Converter compiles (tested on a small synthetic DXIL shader) to
`air.read_texture_buffer_1d.v4f32`, `air.write_texture_buffer_1d.v4f32`, and
`air.get_width_texture_buffer_1d` reading `textureViewID` (word 1) of the 24-byte
`IRDescriptorTableEntry`. `Metal::write_buffer` previously left word 1 at `0` (null
`MTLResourceID`) for every buffer view, so formatted buffer stores wrote nothing and formatted
buffer loads and size queries returned `0` (`#255`).

To keep `NativeHost::mirror` free of Metal texture allocations across ~40,000-entry world heaps,
`mirror` continues to write `[gpu, 0, size]` via `write_buffer` and marks two pending bits per
entry (`list::PendingTyped`, ~10 KiB for 40,000 entries, `descriptors::typed_buffer`) for typed
buffer SRVs/UAVs and for 4-, 8-, and 16-byte structured buffer SRVs/UAVs (guess, marked in
`descriptors.rs`: on RDNA2 a structured `V#` of 4-, 8-, or 16-byte elements carries a 1-, 2-, or
4-dword 32-bit data format, so shaders may access the same descriptor with both
`buffer_store_format_*` / `buffer_load_format_*` and `buffer_store_dword*` / `buffer_load_dword*`).
`Binding::of` scans the module's DXIL symbol and constant tables once
(`list::analyze_dxil`, whose bitcode reader is `baremetal_backend::dxil`'s) to flag shaders that use `bufferLoad`, `bufferStore`, or
`TypedBuffer` `getDimensions`. At draw/dispatch submission, `NativeHost::materialize_typed_buffers`
is a no-op unless a bound stage sets `typed_buffers`; when set, it calls `Metal::write_typed_buffer`
only for pending bits inside the draw or dispatch's bound `Root::Table` ranges (plus explicit
`stride == 0` typed buffer views in the bound heap if the shader also indexes
`ResourceDescriptorHeap` directly), leaving unbound structured buffers unmaterialized. If a view's pool offset is not a multiple of
`minimumTextureBufferAlignmentForPixelFormat` (16 bytes on Apple Silicon), `write_typed_buffer`
makes the texture buffer from the multiple below it and writes the view's element offset into the
entry's metadata (bits 32-39, `IRDescriptorTableSetBufferView`'s `textureViewOffsetInElements`,
at most 255); word 0 stays the view's own address for raw accesses. The converter only adds that
offset to a typed index when it is told to: `IRCompilerSupportUnAlignedTypedBuffers(compiler,
true)`, a C++ symbol of the converter (`_Z38IRCompilerSupportUnAlignedTypedBuffersP10IRCompilerb`,
present in D3DMetal 4.0b3's copy, not in Apple's public header). Without it (the default) a typed
load or store indexes the texture buffer from its aligned start, the elements before the view's
(checked on the GPU: with the offset in the metadata, with or without the typed bit 63, the
shader still read and wrote the elements from the aligned start). `Msc` turns it on for the
modules that use typed buffers (`baremetal_backend::dxil::dxil_uses_typed_buffers`, which finds
the same typed buffer use as `Binding`; `heap_tests` checks they agree) when the converter has it; those get a library cache key of their own
(`unaligned typed buffers`), so their cached libraries convert again once, and the others keep
theirs. `BAREMETAL_MSC_UNALIGNED_TYPED=0` leaves it off (the A/B). Only a view that starts inside an element (or more than 255 elements in) still
falls back to `write_buffer`. Both are counted by format and byte past the aligned start and
logged with the running count at the 1st, 2nd, 4th, ... and every 4096th view of each (info when
taken, warn when it falls back; the message starts `typed buffer view offset is not aligned`).
**The size of such a view (#203).** `getDimensions` of a typed buffer is the texture buffer's
width, and the converter does not take the entry's element offset off it, so a program that read
its view's `NUM_RECORDS` (dword 2, as the console compiler sizes a loop) got `NumElements` plus the
skipped elements. DXIL cannot read the entry's metadata. On this host (`zero_copy_memory`) the
translator instead reads a typed buffer's dword 2, where the program reads it as a number, from
the view addresses (`Lower::typed_records`): there it is the view's own element count
(`descriptors::buffer_words`). It keeps `getDimensions` where the table holds 0 (a null view, an
entry the host did not describe), for a descriptor that does not start a heap record, and for one
from neither a table nor the heap. A view that fell back to `write_buffer`, whose `get_width()`
reads 0, now reads its count too. Raw and structured views keep `getDimensions`, which is right
for them, and so do typed loads whose size the program never reads. D3D12's typed views start at
the view, so its options keep `getDimensions`. Tests: `heap_tests::formatted_buffer_stores_and_loads_through_structured_and_typed_uavs`
(views at +4, +8 and +12 bytes read 16, not 16 + the skip),
`gfx_refusal_tests::a_typed_buffers_record_count_on_the_metal_host_comes_from_the_view_addresses`.
Before (27 November), every such view fell back to a raw entry with no texture
(word 1 = 0), so its typed loads read 0 and its typed stores were lost: world runs had an `Rg32Float`
view 8 bytes into a unit and an `R16Uint` view 2 bytes into one (`typed_views_that_start_inside_a_16_byte_unit_read_and_write_the_titles_elements`,
which read 0 and lost the stores before the change; `buffer_atomic_*` went through word 0 and
worked). They need no `ShaderAtomic` usage on the texture buffer either (Metal leaves a texture
If `Binding`'s DXIL scan ever missed a `TypedBuffer` operation (or a view fell
back to `write_buffer`), `write_buffer` leaves word 1 (`textureViewID`) at `0` (also zeroing it and
dropping the `MTLTexture` whenever an entry is re-mirrored), so `texture_buffer` loads and
`get_width()` read `0` and `texture_buffer` stores are no-ops without faulting (`wrong_typed_buffer_scan_reads_zero_without_crashing`).
`NativeHost::live_typed_views` (`Metal::heap_typed_views`) counts the entries currently holding a
`texture_buffer` view alongside cumulative promotions (`NativeHost::typed_views`), logged together
in `native typed buffer views`. 32-bit `SINT` views (`4`, `18`, `43`) map to `Uint` because `baremetal-shader`
passes raw 32-bit lane bits through `TypedBuffer<float4>` (`bitcast i32 <-> float`) while Metal's
texture unit unpacks/packs by the view's `MTLPixelFormat` with no sub-32-bit extension; 8- and
16-bit `SINT` stay unmapped so `Uint` does not zero-extend signed channels. Tested on the GPU in
`native::tests::heap_tests::formatted_buffer_stores_and_loads_through_structured_and_typed_uavs`,
`native::tests::heap_tests::wrong_typed_buffer_scan_reads_zero_without_crashing`, and
`baremetal-metal` `gfx::heap_set_tests::a_heaps_set_follows_its_entries`.
**Out-of-range indices on a view that starts inside a 16-byte unit.** The converter (`IRCompilerSupportUnAlignedTypedBuffers`) adds the view's element offset to the index in 32 bits before the texture buffer's bounds check, so index 0xffffffff (-1, "past the end" on the console) of a view `skip` elements into its unit would become element `skip - 1`: inside the bounds, the element just before the view, another object's bytes. A store there would overwrite them and a load would read them, where the console drops the store and reads 0. The translator therefore holds every typed buffer load and store index of 2^31 and up at 2^31 - 1 (`Lower::typed_index`, one compare and select per access), still past the end of any view (the host's are at most 2^26 elements). Test: `heap_tests::typed_views_of_every_format_and_offset_keep_to_their_own_elements`.

The "native draws so far" line counts the promotions so far as `typed_views`
(an entry mirrored again and promoted again counts twice) and the title's
resource heaps as `resource_heaps`, to weigh what the typed views and the
longer heaps cost.

#### Stage-in vertex buffers, index buffers, and blits across non-linear title pages (`#442`)

`IASetVertexBuffers` (`glue::vertex_buffers`) and `IASetIndexBuffer` (`list::state::index_buffer`)
carry each view's `SizeInBytes` through `NativeList` to `NativeHost::prep`. Instead of resolving
only byte `0` (`resolve(addr, 1)`), `NativeHost::resolve_span` checks the mapped prefix of
`[addr, addr + size)` (`PoolTable::resolve_prefix`): spans whose mapped pages follow linearly in one
pool still bind the pool buffer directly, while spans whose 64 KiB pages are mapped in descending or
scattered pool order wrap the title's contiguous virtual pages via `NativeHost::title_alias` (even
when a reserved buffer's `SizeInBytes` extends past its mapped tail), preventing Metal's stage-in
vertex fetcher and hardware index fetcher from reading past the first 64 KiB page into unrelated
pool memory. `prep` resolves `index` only for indexed draws and skips both `vertex` and `index` on
`DrawCall::Mesh`, so stale IA bindings to later-unmapped pages do not drop non-indexed draws or mesh
dispatches. `Copy`, `Fill`, `CopyBufferToTexture`, `CopyTextureToBuffer`, and `ExecuteIndirect`
records/counts likewise fall back to `title_alias` (`NativeHost::resolve_or_alias`) over gapless
non-linear title ranges, and `title_alias` caches `PoolTable::generation()` alongside the mapping
signature (keeping up to 1024 small `< 16 MiB` wraps and 64 large `>= 16 MiB` wraps). Tested on the
GPU in `native::tests::descending_pool_page_vertex_index_and_blit_spans_render_and_follow_remaps`
and `native::memory::tests::resolve_prefix_handles_linear_descending_and_partially_mapped_spans`.

The title writes the same records into its heaps again and again (#43), and each record mirrored
again is a raw view first and is promoted again at the next draw that reads it typed. Each
promotion made a new `MTLTexture` with `newTextureWithDescriptor`. On main 4cf84c83 (M4 Pro, Series
S, one run), the world made 6,100-6,400 of them a frame against 145,000-149,000 live typed views,
on the submitting thread under the host's lock. The Metal backend now keeps the texture it makes
for a typed view, keyed by buffer, offset, width, pixel format and writability, and names it again
when the same view is written back: 0.44-0.48 µs instead of 1.58-1.64 µs under Rosetta
(`typed_view_cost`, x86_64; the Rosetta host was removed in #196), about 7 ms of a world frame at that rate. The entry's words are the
same either way. On dev the cache is main's, per wrapped buffer (`buffer.views`, `BUFFER_VIEWS`
entries), so a buffer let go takes its textures with it and there is no
switch for it. Heap residency is unchanged: an entry's last let-go still
removes its allocation from the heap's set. Tested in
`gfx::typed_view_tests`; the cost in `typed_view_cost` (ignored, a benchmark).

#### A command buffer the GPU fails still pays its signals and value writes

Observed: the GPU failed a command buffer (`kIOGPUCommandBufferCallbackErrorHang`), and the buffers
after it with `...InnocentVictim`. A failed buffer runs none of its encoded tail, so the queue's
order event, the title's fence signals and the bottom-of-pipe value writes (blit fills of title
memory) never happened. The queue's next buffer waited for the order event for good, the title's
fences never reached their values, other queues stayed held on the barrier words the fills would
have written, and 30 s later the title's own watchdog killed the process.

Now: `submit_passes` records what the submission owes (`gfx::Owed`: the order event and its value,
each `(fence, value)` signal, each fill's buffer, offset, length and byte). When the completed
handler sees an error it writes the fills on the CPU, in order, then raises those events (never
lowers one; the order event is an `MTLSharedEvent` for this), so a waiter that sees its fence
reached also sees the fills before it, and warns for the first few
times. Draws and dispatches of the failed buffer are lost, and its copies are not replayed (one may
have partly run, and its source may have changed since). Guess: the console has no equivalent of a
discarded command buffer, so finishing the signals and barrier writes on the CPU is our recovery
policy, not console behaviour.

#### A command buffer the GPU never reports on is paid too

Observed, with memory running out (two games in the world at once on a 48 GB Mac: 41 GB wired, 5%
free; one game alone wires about 22.5 GB in either residency mode): after 30 to 60 world frames one
game stops for good with no crash. Metal fails some command buffers of the graphics queue with
`kIOGPUCommandBufferCallbackErrorTimeout` 5 and 10 s after they were committed, and never calls the
completed handler of others committed before them: in one run #11485, #11486, #11489 and #11490
failed while #11483, #11484, #11487 and #11488 were neither completed nor failed for the remaining
minute. The unreported ones' value writes never land (one held the fills of three barrier words),
so every title queue stays held on its barrier word, no fence moves, and the title spins in `Sleep`
with no graphics call at all. The queue's order event is not what is stuck (it had reached every
value encoded). The same error is what an 18 GB Mac got with the pool's set on the queues.

Now: every submission is listed until Metal reports on it (`gfx::Flight`). While work stays held
(`refresh`, at most every 5 s) `gfx::recover_lost` pays what the lost ones owe, as for a failed
command buffer: a command buffer is lost when one committed after it on the same queue failed 5 s
ago or more, or when it has gone unreported for 30 s. It logs an error the first time and a
warning with the count each time. Guess: such a command buffer never runs. If one does, its draws
land late and its signals and writes repeat what was paid. Lost draws are missing from the
picture; the title goes on, and recovers when memory is there again.

Two runs with `BAREMETAL_METAL_RESIDENCY_SETS=0` under the same pressure (40.5 GB wired, 6% free,
four minutes, 21 world frames each) had no failed command buffer. That is fewer frames than the
set-mode runs reached before stalling (31 and 54), so it does not show that per-encoder naming
survives pressure better.

#### A held wait is broken after `BAREMETAL_HOLD_LIMIT`

Moved to [native-host-2.md](native-host-gpu.md#a-held-wait-is-broken-after-baremetal_hold_limit) (#10: the hold trace, the last-resort break, and why it is off by default).

#### A refused submission still pays its value writes

Observed on 16 GB Macs (tester reports #265 and #280): after Metal failed command buffers with
`kIOGPUCommandBufferCallbackErrorOutOfMemory`, queues stayed held on their per-frame barrier words
(`work held for a wait that does not hold`, now `pending queue work or incomplete fence`: `0x18437f9d8 cmp 7 ref 0x883 ... now Some(2178)`), the
frame rate decayed to 0.4 fps and the title's watchdog ended the run (`0xc0000005` at
`image+0x55e56f8`). A pass `submit_passes` cannot encode is dropped while the command buffer still
commits, so the fills of the dropped pass never run and nothing paid them; a piece refused before a
command buffer exists at all loses them the same way.

Now: `submit_passes` reports what it lost (`baremetal_backend::resources::SubmitFailure`): whether the
command buffer committed, and which pass indices were dropped from it. A committed submission's
refused fills are re-encoded by the backend as a blit pass of the same command buffer (`gfx.rs`),
so they land in the GPU's order — after the passes that ran, before the fence signals a waiter
reads — where paying them on the CPU at submit time would let a waiting queue go on before this
command buffer's earlier GPU passes have run, and a kept pass's own GPU fill could then overwrite
a newer value the title wrote after seeing the CPU write. A blit fill needs no attachments or
pipeline, so only a command buffer that refuses a blit encoder fails the re-encode (#478); copies
are not re-encoded (a copy may have
partly run, and its source may have changed since). When a piece boundary stops later passes from
ever being encoded (`next_piece` failed), their fills are attached to the last committed piece's
`Owed` and paid from its completion handler — after that piece's GPU passes have run, whether it
failed or not (`Owed::attach_refund`, `Owed::pay_refund`). A submission that never committed lost
every pass and has no GPU work in flight: the host pays all of its fills on the CPU, in order,
with a release fence after them (`crates/baremetal-gpu/src/native/host.rs`), and warns the first
time (`native host pays a lost submission's value writes on the CPU`). The fills still come after
the fence values the submission waited for (#484): while one is not reached, the host holds them
and pays them once it is (`NativeHost::pay_held_fills`, called by each submission and by
`Title::pump`, so by the timer too). A later lost submission is held behind held fills, so the
fills keep their queue order. A held fill resolves its title address again when it is paid, and
one whose memory the title unmapped meanwhile is dropped with a warning. The title path passes
no fence waits to `execute` today (fence waits stay on the CPU in the held FIFO), so this guards
callers that do. What a waiting queue can
read early from a paid fill is nothing harmful: the fill is a plain store of the word range into
coherent title memory plus a release fence, so a queue polling the barrier word reads the old
value (keeps waiting) or the filled one; a partial multi-word fill just means it waits on the next
word. The hazard closed is the opposite: the word staying 0 forever after a refused submission,
which held the queue for good. Host policy, not console behaviour, like the recoveries above: the
console has no refused submissions. Tests:
`vertex_tests::a_submission_that_never_committed_pays_its_value_writes_on_the_cpu`,
`vertex_tests::a_committed_failure_leaves_the_fills_to_the_backend`,
`vertex_tests::an_uncommitted_failure_pays_every_fill_on_the_cpu`,
`vertex_tests::an_uncommitted_failure_holds_its_fills_until_its_waits_are_reached`,
`vertex_tests::a_later_uncommitted_failure_waits_behind_held_fills`,
`vertex_tests::the_next_submission_pays_fills_whose_waits_are_reached`,
`vertex_tests::a_submitted_piece_leaves_its_value_writes_to_the_gpu` and
`owed_tests::fills_attached_after_a_piece_commit_are_paid_by_the_completion`.

#### A split submission still pays its fence signals

Moved to [native-host-2.md](native-host-gpu.md#a-split-submission-still-pays-its-fence-signals) (#10: what a refused submission still signals, and the split-path fixes).

#### A pass refused mid-encoding ends its encoder

`submit_passes` refuses a pass it cannot encode and still encodes the passes after it. A refusal after the pass's encoder was opened (a counted record whose gate fails, an indexed indirect draw without an index buffer) now ends that encoder first; it used to leave it open, and Metal aborted the process (`A command encoder is already encoding to this command buffer`) when the next pass opened its own.

#### Heap samplers live as long as the backend

A sampler heap entry holds only the sampler's resource ID. The host used to drop its `MTLSamplerState` right after writing the entry, and Metal gives a freed sampler's ID to the next sampler made, so an older entry then sampled with a newer descriptor's filter and address modes. `create_sampler` now keeps every sampler it makes, one per distinct `SamplerDesc` (few exist), and hands the same one back for the same descriptor.

Dynamic `CreateSamplerX` descriptors preserve minification and magnification independently. Changing either filter selects a different cached Metal sampler. These descriptors use Metal's border mode for transparent black, opaque black, and opaque white. Other border colors retain edge clamp, since Metal offers three fixed colors.

#### CPU texture transfers are bounds-checked

Texture uploads, the background scanner and submit-time probes first try one Mach read per chunk (up to 1 MiB). If a read spanning multiple pages fails, the host walks the VM regions that overlap the chunk. It leaves unmapped gaps and regions without read permission zero-filled and copies each readable span in one read. If that read also fails, for example because the title changed the mapping after the query, the host retries just that span at page boundaries. A 1 MiB chunk entirely inside a hole or a single no-access region costs one failed read and one region query. A failed probe contained in one page needs only its original read.

`upload_texture` and `read_texture` compute what the mip needs from the texture's format (blocks wide times bytes per block, rows, slice pitch) and skip the Metal call, with a warning naming the format, region, pitches and buffer length (and a backtrace the first time), when the row pitch, slice pitch or buffer is too small. Metal's `AGX: Texture read/write assertion failed: bytes_per_row >= used_bytes_per_row` was seen 0.6-2 s before a burst of title-heap corruption, so a short pitch is suspected to let the driver run past the buffer; the check keeps that out of host memory (hypothesis, not yet proven).

#### Rectangle-list corners and the Brightness logo (resolved, #16)

* The right-angle corner is no longer assumed to be v1: the first two-channel-or-wider float fetch (the position) picks it as the corner opposite the longest side, and the strip is p, r, p + q - r, q (r the right angle). With the title's data (top-left, bottom-left, bottom-right) this is the old rule. A value two corners share is copied to the fourth exactly, not through float arithmetic (packed or NaN bits survive).
* At this point, described rectangle-list draws still lacked their fourth corner. They now replay the vertex program and complete its outputs; see "Described pipeline rectangle-list draws complete their outputs" below.
* `BAREMETAL_TRACE_RECTS=1` logs the first three rectangle-list draws of each pipeline with the first three vertices as floats. It also logs the first 16 indexed rectangle-list draws the host drops ("dropped indexed rectangle list"): shaders, targets, draw arguments and the first 12 indices read from title memory.
* **Checked in game (28 November, M5 Pro 48 GB, Series S, #16).** The title saves completed setup choices via `XGameSave` under `<data>/7952987A/saves` (next to `storage`), so a fresh `BAREMETAL_DATA_DIR` is needed to re-enter the setup flow (`58:Down,60:Enter,68:Enter,71:Down,73:Enter` after `"PLAYER (A)"`). On the Brightness screen, the calibration box and publisher logo are drawn into the 1920x1080 UI plane by described stage-in rectangle-list pipeline `vertex f272259e344bd8d9` / `pixel 87141c47c3443436` (`rect_strip=true`, `depth=Some((true, Less))`, 24-byte vertices at `(+-0.2, +-0.325)` with corners top-left, bottom-left, bottom-right). With stage-in rectangle strip expansion, both triangles draw identically on `BAREMETAL_CONSOLE_PIPELINES=1` and `BAREMETAL_CONSOLE_PIPELINES=0` (100 % box coverage across all four quadrants and both diagonals).

#### Raster, depth, stencil and write mask from the register image

In all 23,022 images the registers just before the eight `CB_BLEND<n>_CONTROL` sit at the same
offsets back from them (the field layouts below match the values seen):

| Bytes before the blend block | Register | Seen |
|---|---|---|
| 0x30 | `PA_SU_SC_MODE_CNTL` | 0x201a40 no cull (11,341), 0x201a42 cull back (11,621), 0x201a41 cull front (58), 0x201a46 cull back with clockwise front (2) |
| 0x2c, 0x28 | constant 0x8, 0x1000 (probably `PA_SU_LINE_CNTL` and `PA_SC_LINE_CNTL`, whose bit 12 is DX10_DIAMOND_TEST_ENA) | |
| 0x24, 0x20, 0x1c | floats, polygon offset: `PA_SU_POLY_OFFSET_CLAMP`, `_FRONT_SCALE`, `_FRONT_OFFSET` (order guessed, below) | 0.003, 29.0, 16.0, 1.0 |
| 0x18 | `DB_DEPTH_CONTROL` | 0x7007f0 depth off (6,895), 0x7007e2 test GREATER_EQUAL without writes (4,999), 0x7007e7 GREATER_EQUAL with writes and stencil (3,325), 0x700796 LESS with writes, 0x7007b6 LESS_EQUAL with writes, 0x2002f1 stencil EQUAL only |
| 0x14 | `DB_STENCIL_CONTROL` | 0 (keep), 0x30030 pass REPLACE, 0x80080 pass increment-wrap |
| 0x10, 0xc | `DB_STENCILREFMASK`, `_BF` | 0x100ff00 (read mask 0xff, write mask 0), 0x1ffff00 (both 0xff) |
| 0x4 | `CB_TARGET_MASK` | 0xffffffff, 0 (depth only), 0xf, 0x3ffff |

`Graphics::guess_from` now reads all of these over the guessed defaults: cull (FACE 0 = counter-clockwise front), depth enable, write and function (hardware + 1 = D3D12), stencil enable, read and write masks, front and back ops and functions (the back face's only with BACKFACE_ENABLE), and each target's write mask. Two fixes from GFX10's register fields (2026-11-28): cull mode 3 sets both CULL_FRONT and CULL_BACK, so it is `Cull::All` and Metal encodes none of its draws (it was read as no culling; shortcut: their vertex or mesh program does not run either); with BACKFACE_ENABLE the back face takes its read and write masks from `DB_STENCILREFMASK_BF` (0xc), Metal's back-face stencil descriptor gets them. Most depth tests are GREATER_EQUAL (reversed Z), where the guess was LESS_EQUAL with writes. The polygon offset is read too (below). `BAREMETAL_GUESS_BLEND_ONLY=1` keeps the earlier blend-only reading, for comparison. A run past setup to the loading screen gave the same presented images, byte for byte, as without this change. The setup screens were not checked: runs now skip them, probably because the profile is saved.

**Polygon offset ([#18](https://github.com/LakshanSivakumar/Native-Baremetal-macOS/issues/18)), a guess.** Which of the three floats is which was not checked against the images. They are taken in register order (`PA_SU_POLY_OFFSET_CLAMP` at 0x28b7c, then `_FRONT_SCALE`, `_FRONT_OFFSET`), and read the way AMD's PAL writes them (`CmdSetDepthBiasState`): the clamp as it is, the slope scale times 16 (the hardware takes Z gradients in 1/16ths), D3D12's integer bias as a float with no scaling for the depth format, and the back face the same as the front. So `guess_from` sets `DepthBias` to the offset, `SlopeScaledDepthBias` to the scale / 16 and `DepthBiasClamp` to the clamp, when `POLY_OFFSET_FRONT_ENABLE` (bit 11 of `PA_SU_SC_MODE_CNTL`) is set. Every value seen sets it, with the back face's (bit 12). A variant's rasterizer record replaces them. To check the guess in images dumped with `BAREMETAL_DUMP_DESC_DIR`: the word at 0x1c back should hold only whole numbers, and 16.0 (a slope scale of 1) should sit at 0x20 back.

Metal binds the pipeline's depth-stencil state on every draw. When both tests are disabled, the
draw must not keep the previous draw's comparison and depth writes within the same render pass.
Metal's validation forbids `nil`, so such a draw after one with a state binds a default state, made
once with the device (`Metal::new`): encoding allocates none. When Metal returns no state for a
pipeline (rare, not documented when), the pipeline is not made: its "title shader refused" warning
gives `conversion: Metal made no depth-stencil state for the pipeline`. It was a host panic before
(#501).

#### The first world frame is black (27 November, Series S, headless)

In each of five runs the prologue presented exactly one world frame (about 80 targets drawn or cleared; the game renders at 1280x720 there) before the crash, or none when the first-frame stall tripped the watchdog. With `BAREMETAL_TRACE_TARGETS=1` and `BAREMETAL_DUMP_TARGETS` at that frame:

* Every colour target of the 3D passes reads zero: the G-buffer (three 1280x720 RGBA8 targets and an RG16F, cleared, no draw encoded), the HDR scene colour (1280x720 RGBA16F, 3 draws encoded, 209 dropped), the 1920x1080 R10G10B10A2 target after it, and the presented 3840x2160 image. Only small targets written by compute (two 256x256 lookup tables) hold data. So the image is black from its first link, the geometry, not at tonemap or present.
* Dropped in that frame: about 5,200 indirect executions of the title's mesh signature (stride 12, argument type 10), 960 to 1,140 dispatches without a host compute pipeline, about 300 draws without a host render pipeline, 25 indirect rectangle-list draws, and about 270 texture copies.
* The type-10 executions run under graphics pipelines described by the console's register image whose "vertex" stage is an NGG program (`s_sendmsg MSG_GS_ALLOC_REQ`, `exp prim`, the group id read from LDS): the world's opaque geometry is mesh shading in console pipelines, which the native host has no path for (no mesh pipelines in `baremetal-metal`, and the translator is never asked for a mesh program from a guessed pipeline). Apple's converter does convert the translator's mesh output (the synthetic `triangle_mesh` of `emit` tests: stage 5, loads).
* The draws without a pipeline, by refusal (one run): 117 "a cross-lane operation outside compute" (pixel shaders into RGBA16F + R32_UINT), 43 "a descriptor changed after loading", 60 "indexes the descriptor heap itself" (34 of them G-buffer draws, 21 a D16 shadow pass), 47 lane-mask joins, 19 `v_ldexp_f32` (now lowered). "A cross-lane operation outside compute" now names the operation and the stage after its prefix (for example `...: ds_bpermute_b32 in a pixel program`, `...: DPP row_shl, row_shr or row_ror in a pixel program`), since which one the title uses decides how to lower it: 127 of the 639 refusals in the M5 Ultra log of [#147](https://github.com/LakshanSivakumar/Native-Baremetal-macOS/issues/147), all in graphics pipelines. That log is from 57b7ebd, before the names, and at that commit a constant-lane `v_readlane_b32` of an SGPR spill (a VGPR lane that only `v_writelane_b32` fills, on two paths into a join) counted under this cause. `Lower::spill_slot` (269e7d5) now makes that read a phi of the spilled SGPRs in a pixel program too, so part of the 127 may already translate on main. A tally on #4 (27 November, c1b9587 plus #253, #267 and #264, none of which touch graphics cross-lane lowering; Series S, one cold and one warm run to frame 2560) found no pixel refusal of this cause left: the only cross-lane refusals were 10 "between host waves in divergent code", all compute. So nothing in the pixel shape is lowered for now. Tests: `emit::gfx_refusal_tests::a_pixel_program_reads_back_an_sgpr_spilled_on_two_paths` (fails with the old refusal when the spill rule is off) and `a_pixel_program_with_dpp8_is_refused_by_name`.
* With mesh pipelines (guessed vertex programs that export primitives run as mesh shaders, type-10 records as `drawMeshThreadgroupsWithIndirectBuffer`; 27 November, one run that reached the world frame and one that tripped the watchdog): no type-10 execution drops as an unrun signature any more, but the world frame is still black (G-buffer and HDR targets read zero, 0 draws encoded into the G-buffer). Every type-10 record now drops at its pipeline instead: of the frame's 5,178 draws without a host pipeline, 4,924 are mesh pipelines, refused because the mesh program indexes the descriptor heap itself (2,962, the D16 and D32 depth passes), reads a lane mask as data (944, the G-buffer passes: a VALU compare of a uniform SGPR ANDed with EXEC and kept in an SGPR) or reads a hardware SGPR input (824). Those three are the next blockers.
* With heap-indexing graphics shaders accepted (`heap_tests`, 27 November, Series S headless, `BAREMETAL_TRACE_TARGETS=1`, one run each before and after, both reaching the world frame): "indexes the descriptor heap itself" refusals went from 62 shaders to 0, and the world frame's draws without a host render pipeline from 5,143 to 2,238. The 22 D16 shadow targets (DXGI 53, 256x256 to 640x2560) went from 326 draws encoded and 2,725 dropped to 2,633 encoded and 456 dropped; the 1280x720 D32S8 scene depth (DXGI 19) from 8 encoded and 2,229 dropped to 675 and 1,593; two G-buffer targets now get 52 draws each and an RG16F one 54 (were 0 and 2), still with about 1,500 dropped each. The G-buffer colour and the presented image still read zero: what remains dropped there is the lane-mask and hardware-SGPR mesh refusals.

* With the mesh refusal fixes (uniform lane masks, root constants up to the heap, compares with DPP, `s_sext`; 27 November, branch `fix/mesh-refusals`, headless): of the world frame's ~5,150 dropped draws, those refused for a lane mask read as data fell from 951 to 78 and those refused for a hardware SGPR input from 824 to 0. The G-buffer passes' mesh programs now translate, and the passes are refused one step later, by their pixel programs: they interpolate 16-bit attributes (`v_interp_p1ll_f16`/`v_interp_p2_f16`, `high` halves; 766 draws "the high half of an input not marked 16-bit", 181 "an f16 interpolation ..."), which the guessed signatures cannot carry: the mesh program packs those parameters itself (`v_fma_mixlo_f16`/`v_fma_mixhi_f16` into one dword, but also moves a packed dword from a `v_cndmask_b32`), so neither stage alone says which channels hold two halves. The G-buffer still gets no draw; the depth-only passes (2,769 draws) are refused because their programs index the descriptor heap. With the first world frame now compiling about 2,000 more Metal pipelines, one cold-cache run crashed (at the same title address as the usual post-frame crash) 32 s after the last present, before presenting it; the next two, with the Metal library cache warm, presented it.
* With the 16-bit parameter convention ("16-bit parameters of guessed pipelines"; 27 November, branch `feat/f16-interp`, Series S headless, `BAREMETAL_TRACE_TARGETS=1`, `BAREMETAL_DUMP_TARGETS`): no pipeline is refused for a 16-bit read any more (947 draws in the world frame before: 181 "an f16 interpolation ...", 766 "the high half ..."), nor for a half its vertex side does not export. Six runs with the translator changing in between tripped the first-frame watchdog with a cold Metal cache; the seventh, warm, ran the full 320 s and presented 17 world frames. In the first, the G-buffer targets (1280x720) got draws for the first time: three RGBA8 targets 1,348 to 1,367 draws each (55 to 151 dropped), the RGBA8 sRGB one 1,367 (151 dropped), the RG16F one 1,361 (144 dropped), the D32S8 scene depth 1,990 (243 dropped); the RGBA16F HDR scene colour 8 (224 dropped). Dumps: one RGBA8 G-buffer target holds content over 15 to 39% of the image in later frames (red and blue channels, means up to about 50 of 255), the others mostly zero, a fourth with traces; the HDR target is lit over about 1% (maximum 2,360); the presented 3840x2160 image is still black. The world frame's remaining drops are about 900 dispatches without a host compute pipeline and about 570 draws without a host render pipeline (top refusals: lane-mask joins of untracked masks, descriptors outside the heaps, lane masks read as data).
* Compares with DPP (`v_cmp_*` / `v_cmpx_*`, `#258`): full-mask 16-bit compares (`f16`, `i16`, `u16`, `v_cmp_class_f16`, `v_cmpx_*`) now lower with DPP through `Lower::half_src` (`self.src0`), 64-bit compares with DPP are explicitly refused (`"a 64-bit compare with DPP"`), and partial `row_mask`/`bank_mask` or unguarded `bound_ctrl:0` DPP compares stay refused (`"a compare with DPP row masks or bounds"`, matching LLVM `GCNDPPCombine.cpp`'s `MaskAllLanes` constraint; tests: `emit::graphics::tests::pixel_compares_with_16bit_dpp_and_64bit_or_partial_mask_refusals`, `native::addr_tests::compares_with_16bit_dpp_vcmpx_and_class_run_on_the_gpu`).

#### Render targets of different sizes

At the story load the title draws a 1920x1080 colour target with its 3840x2160 depth target bound. The console draws into the area all bound targets cover; the Metal pass used to be refused instead ("render targets of different sizes"), which dropped the whole piece of title work around it, three pieces at the switch into the world. The pass now sets `renderTargetWidth`/`renderTargetHeight` to the smallest attachment and bounds each draw's scissor by it (`gfx.rs`, `encode_render`); only differing sample counts are still refused. Test: `state_tests::a_depth_target_larger_than_the_colour_target_still_draws`.

#### Independent depth and stencil clears

The native `ClearDepthStencilView` path now carries the stencil value and both clear flags
through the recorded command to Metal. Depth-only clears preserve stencil; stencil-only
clears preserve depth; a combined clear sets both to the requested values. Previously the
native bridge dropped stencil-only clears and the stencil value, while Metal reset stencil
to zero whenever depth was cleared. The backend's `DepthTarget` has independent depth and
stencil clear values (`None` means load/preserve), including passes that only draw.

Synthetic Metal tests draw into a `D32FloatS8` target and read back color selected by depth
and stencil comparisons. They cover depth-only preservation after a stencil-writing draw,
stencil-only and combined clears to 0, 173 and 255, command snapshots, and rejection of
mismatched depth/stencil. No title run is needed. This does not establish the cause of the
brightness-screen problem. The native bridge skips rectangle-limited clears and views it
cannot represent: explicit views must be TEXTURE1D or TEXTURE2D at mip 0, and the resource must be a
single-layer, single-sampled 1D or 2D texture (also for default/null descriptions).
1D textures use height-one Metal backing. Sample count is checked on the original
resource description because the native texture description does not retain it. These guards apply to all
clear flags, so unsupported requests cannot wipe the entire base depth/stencil attachment.
Bridge regression coverage calls the title-facing clear ABI with real descriptor records,
checks rectangle and mip-1 clears record no command, and verifies full base-view clears
still record commands for depth-only, stencil-only and combined flags. Array/unknown views
and default views of multisampled resources are also rejected; explicit and default
single-layer 1D views still record full mip-0 clears. Rectangle and subresource clear support remains unimplemented.

#### Large sampled textures without their top mips (`BAREMETAL_TEXTURE_DROP_TOP_MIP=1` or `2`)

For Macs whose unified memory cannot hold the title's texture set (#8: 16 GB, out of GPU memory at the world load). Off by default. A sampled-only 2D or array texture whose larger side is at least 1024 texels, with a level below its top, is made on the host without that level: half the width and height, one level fewer, about 75% of its memory saved. With `=2`, one whose larger side is at least 4096 texels and that has two levels below its top loses both: a quarter of the width and height, about 94% saved. A texture always keeps at least one level. `detile` skips the top level (title level `m` becomes host level `m - 1`) and `host_mip_range` maps each view's levels onto the host texture. Render targets, UAV and 3D textures are left as they are. Not console behaviour: implicit-LOD sampling uses the next level (a little blurrier up close), explicit-LOD samples come out one level blurrier, and integer loads and `GetDimensions` see the smaller texture. It complements #301 (a byte budget on how many copies are kept) by making each large copy smaller. Details in [metal-backend.md](metal-backend.md); tests `drop_top_mip_tests` and `a_texture_made_without_its_top_level_gets_the_lower_levels`.

#### GPU-written textures copied back into title memory (`BAREMETAL_TEXTURE_BACK=1`)

Host textures have Metal's layout. Copying their contents back in the console layout lets CPU physics read the ocean height, displacement, and min/max maps ([#22](../../../issues/22)). Set `BAREMETAL_TEXTURE_BACK=1` (or `water`) to copy the four 2D UAV kinds identified by the [Windows fix](https://github.com/fxceless/victory-fork/pull/999): 256×256 R32_FLOAT (DXGI 41), 256×256 and 64×64 R32G32_FLOAT (16), and 128×128 R16G16_UINT (36). Readback is off by default. `BAREMETAL_TEXTURE_BACK=all` runs the previous broad diagnostic.

* **Which textures.** At each dispatch, the textures named by unordered access views in the descriptor tables it binds (`NativeHost::note_written`): more than the shader writes, which costs time but changes nothing (the read-back equals what is there). The tables are read as `remirror_tables` reads them (`table_records`: `safe_read`, never plain loads, as part of a table's span can be unreadable; #445). Eligible textures have the unordered access flag, have neither render nor depth target flags, and occupy up to 4 MiB of title memory backed by contiguous pages of one pool. Each successful copy is logged on first sight with its format, size and layout.
* **When.** Each piece of title work also signals a fence of the host's own, in the same command buffer; the title's signals go in later ones. The copy happens once that fence is reached, before the title is shown any fence value (`Title::completed`, `Title::fence_value`: read the values, then copy back, so the work a value covers is already in memory). No page protection and no read faults: the native host has none, and Rosetta, the host before #196, could not resume some faults (`watch.rs`). Guess: the title waits on a fence, or reads a frame late; a title polling a label the GPU writes into memory, or another queue that waits on such a label and then signals a fence, could get there before the copy.
* **Layout.** The reverse of the upload: `read_texture` per mip and array slice (a 3D mip is read with all its depth), `Layout::tile` into the current title bytes (the same address walk as `detile`, so every layout the upload handles, including the XOR modes; padding between subresources stays), then written through the pool's own mapping. B4G4R4A4 (115) is rotated back by 4 bits. Layouts `detile` refuses never had a host copy to read. `read_texture` gives no error: a transfer the host texture cannot take (its texel size is not the layout's) is logged and skipped, and the buffer keeps what it held. So `download` fills the buffer with a marker byte first, and with a second one if the read left only the first (`read_checked`). A buffer that comes back unchanged is a refused read: nothing is written to title memory, and the texture is logged as not copied back. Before, those bytes (zeros) went into title memory as the GPU's result.
* **The title's own writes win.** If the memory no longer holds what the host texture was filled from (or last copied back as), nothing is written and the next submission uploads the title's bytes. The hash of the bytes written back is recorded as the last upload, so the scanner's sighting of them uploads nothing.
* **Not seen:** UAVs a shader reaches by indexing the descriptor heap itself, pixel shader UAV writes, and GPU copies into textures.
* **Cost.** CPU read, retile and two hashes per written texture per submission, under the title lock. The frame log's `textures copied back so far` line gives, from the start of the run, the textures copied, the checks (a written texture read back and compared, copied or not), the KiB copied and the microseconds spent. A texture bound for writing is checked after every submission that binds it, so the checks, not the copies, are most of the time: in a headless run that only reached the loading screen (M5 Pro, 27 November, stalled by GPU out-of-memory errors that runs without copy-back hit too), one 33x33x33 3D texture was copied once and its checks took 256 ms over 600 s. In the world it is far more: a Series X run into the world (M5 Pro, 27 November, 480 s) copied 220 textures 9,320 times, 5.1 GiB in 44.9 s, almost all of it after the world loaded (about 170 ms a frame, under the title lock). 183 of the 220 are over 8 KiB, mostly screen-sized intermediates (2560x1440 R16 and R8, 1280x720 R32_UINT, R32_FLOAT and R16G16) the title is unlikely to read on the CPU. None of the copies wrote over memory of another texture or a buffer the host knows, and none caused an upload. Those timings were measured with the broad diagnostic now selected by `=all`.
* **Allocation lifetime.** A pending copy records the texture's serial and the version of its mapped range. Completion skips a released or replaced texture and a range unmapped or remapped since submission, even when it maps to the same pool and offset. Mapping changes elsewhere leave the copy eligible. The write holds the pool mapping stable and also skips freed ranges tracked by `BAREMETAL_TRACE_FREED=1`.
* **Which memory the title can read (#22).** The console gives the CPU cached memory where a title means to read what the GPU writes, and write-combined memory, which the CPU reads slowly and uncached, for the GPU's own data (the GDK reference, features/graphics/graphics-memory-overview.md). While the switch is on (`1`, `water` or `all`), the host keeps the CPU kind of each range the title asks for (`native::cpu_kind`: the protection given to `XMemVirtualAlloc`, `PAGE_NOCACHE` 0x200 and `PAGE_WRITECOMBINE` 0x400, and the memory type in `XMemAlloc`'s graphics attributes, bits 29-32; physical pages take the kind of the reservation they are mapped into). Each texture's once-only copy-back line names it (`cpu=`), and `textures copied back so far` adds `cached_kib`, the bytes copied into cached memory. Meant to find out whether copying back only textures in cached memory would keep the ones the title reads and drop the screen-sized intermediates. It does not: in an interior run with `=1` (M5 Pro, 29 November, 360 s) all 302 textures copied, and the 10 too large, were in write-combined memory, the ocean's 256x256 R32G32_FLOAT displacement maps (format 16, the ones the title reads, #83) among them. So the title reads write-combined memory on the CPU, and the memory kind cannot pick what to copy. Ranges are not forgotten when freed, so a reused range can name an old kind.

Tested with our own shader (`tex_fill.hlsl`) on an M2 Pro: a 64x64 RGBA8 2D texture in `LINEAR`, `SW_4KB_S` and `SW_64KB_D_X`. A second test sends tiled bytes up into a host texture and back down for 1D, 2D with 5 and 9 mips, a 2D array with mips, and 3D with and without mips (element sizes 1, 4 and 8, the same three modes plus `SW_64KB_S`): every mip, array slice and depth slice comes back where it was. It shows nothing is dropped, not that the console's layout equations are right (both directions use them). Not tested: a dispatch writing those shapes.

The native GPU readback test also dispatches synthetic writes to the four selected water-map shapes in `SW_64KB_D_X`. After the title fence signals, it detiles title memory and checks every texel, including both channels of the displacement and min/max textures.

A world run on an M5 Pro (Series S, windowed, reported on [#151](https://github.com/LakshanSivakumar/Native-Baremetal-macOS/pull/151)) named 22 textures as copied back (15 2D, 4 3D, 3 1D; the largest 256x256x16, 4 MiB), none too large, with no frame rate change beyond run-to-run noise up to the first world frame. The run then crashed (image+0x55e56f8, also without the switch), so whether boats float is still unknown. That count may be low: a texture skipped on its first completion was not logged then (fixed since).

#### A pool link with a garbage offset (image+0x4dac5bf, #339)

Nine world-load runs on an M4 Pro faulted 1 to 8 threads at one instruction, `image+0x4dac5bf`, reading an unmapped address. In every run `r8 = rcx + 0x0000ffff00000000`: the top 16 bits up by one, the next 16 down by one, which reads as a lock-free pool head (a tag, a count and a 32-bit offset in one word). The low 32 bits are the offset, and the faulting read address ends in the offset's low 12 bits, so the offset forms the address. The offsets are garbage (`0xfffefffe`, a float bit pattern, ...), so the link read was already overwritten: the reading is of a freed block's link while it sat on the title's free list, and the next pop followed it ([#339](https://github.com/LakshanSivakumar/Native-Baremetal-macOS/issues/339)).

Two host-side suspects, indistinguishable from the crash alone: GPU work still writing title memory after the title was told the work was done (a fence signalled early), and host copies written back over memory the title had reused (the #301 trace shows copy-backs at 3 to 5 times the distinct title memory under them at the same point in the load).

What the host can see decides what is checkable. On native the GPU writes are zero-copy into the pool's own mapping, and the host hears only pool create/release and map/unmap (`native::pool_observer`), not the title's block-level free list, so there is no block-level write-watch on this path (the Wine path's `watch.rs` page protection does not exist here, and Rosetta, the host before #196, could not resume some faults). Closed here: a copy-back into a range the title unmapped and remapped into another pool (the bullet above; also skipped when the range is unmapped at all, as before), and — under `BAREMETAL_TRACE_FREED=1` — a copy-back into a range the allocator freed, which is logged via `native::freed::check` and skipped. Still open: a GPU write landing in a range after the title freed and reused it — the host cannot see the free, and the copy-back ordering (copy before the title is shown any fence value) only orders host copies against fence waits, not against the title's own reuse of freed blocks. A switch that catches either would need the title's allocator to report frees, which no interface today provides.

#### Size queries of writable images read 0 (fixed)

A program that asks a writable image (a UAV) for its size got 0x0. The translator wrote the level of
the query as DXIL's undefined value for a UAV, as DXC does (an `RWTexture` query has no level), and
Metal through the Shader Converter answers that with 0. Sizes the host rebuilds into an image
descriptor's own dwords, when a program reads its width or height from the descriptor's bits instead
of querying them (`Lower::descriptor_data`), came from the same query and read 0 too (height - 1
read as 16383).

Under Wine the same answer from D3DMetal gave the title's sun-shadow min/max program
(`cascadeshadows_processing:CS_ComputeMinMax`, `07f451a14b13fecb`) a 0x0 image, so its tile
classifier lit or shadowed whole 16x16 tiles ([halfwave50/VIctory-macOS-halfwave50
0f3ed38](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/0f3ed38), opt-in per program
there).

* **`image_get_resinfo`** now queries the level in the program's first address for every image, as
  for shader resource views. Level 0 is the view's own size.
* **guess:** a level past a writable view's single one reads 0 on the console, as it does here.
  Forcing level 0 in every program under Wine changed the TAA disocclusion mask and put speckles on
  skin, which suggests some programs ask about another level. Those keep reading 0, as before.
* **Descriptor fields** of an image come from level 0, writable or not. A buffer's record count
  keeps the undefined level, which a buffer ignores.
* **Tested** (`heap_tests::a_size_query_of_a_writable_image_reads_its_size`, M1 Pro, macOS 27.2,
  MSC 4.0.3): a 16x8 texture UAV declared in a table. Upstream read `[0, 0, 16383]` for the width,
  height and descriptor height - 1, the query fix alone `[16, 8, 16383]`, and both fixes
  `[16, 8, 7]`. **Not tested:** a game run; the shadow edges themselves.

#### Stencil-plane views read the stencil, in green

A shader-resource view of a depth-stencil texture in a stencil format (DXGI 22
`X32_TYPELESS_G8X24_UINT`, 47 `X24_TYPELESS_G8_UINT`, the console's 120, which `pc_format`
renames to 22) had no host format: `descriptors::format` returned `None`, `twin_plane` gave up, and
the heap entry showed the `Depth32Float_Stencil8` texture itself, so a shader reading the stencil
read the depth there (0.5, the cleared depth, in the test below). It is now `Format::X32Stencil8`, a
Metal `X32_Stencil8` view of the depth texture whose swizzle puts the stencil in green, where D3D
and the console give it (`baremetal-metal` `create_texture_view`). shortcut: a texture with a
writable twin (`native/twin.rs`) still shows its own stencil plane to these views, not the twin's;
upgrade if a title writes the stencil through unordered access and reads it back through a stencil
view.

What it changed in the prologue (28 November, Series S, windowed): the screen-probe temporal resolve
(compute `34fb51b8a0312e82`) takes a material class from the stencil of the scene depth (bits 0-2
and 6) and rejects its history where the class differs from the one it stored. With depth bits in
place of the stencil, the stored class was spatially random (27% of pixels shared their right
neighbour's class, 28% by chance alone), the accumulation counter stayed at 1 on 38% to 88% of the
pixels, and the indirect light showed as grain over the whole picture. Same build and trace window
(`BAREMETAL_TRACE_PASSES=<dir>,80,2`) before and after: pixels whose history was thrown away
(counter 1) went from 68% and 88% to 22% and 17% on the two history textures, pixels with eight or
more frames accumulated from 0% to about 40%, and the stored class agrees with its neighbour on 97%
of the pixels (51% by chance); the windowed shots of the prologue lost their grain. Test:
`stencil_view_tests::a_stencil_view_reads_the_stencil_in_green` (a synthetic GFX10 program reads
green through views of formats 120 and 22 of a texture cleared to stencil 0x5A).

#### A loop left lane by lane before a null export is no discard

The GPU hang at the first world frame of the prologue came from the light-proxy draw (vertex
`022926508d7aa8ba`, pixel `c3f65a5eb6b8cbb3`): with that pixel shader skipped
(`BAREMETAL_SKIP_PIPELINES`) no command buffer failed, and with `BAREMETAL_SHADER_LOOP_LIMIT=64` (a
`diagnostics` build) none failed either, but the world ran at 0.5 to 0.7 fps. So a loop was running to
its limit. The program walks depth slices in two loops of at most 32 passes, each lane its own count:
the lanes that are done leave EXEC with `v_cmpx` and the mask of lanes left with
`s_andn2_b64 left, left, exec`, and `s_cbranch_scc1` goes back while some are left. The second loop
falls through into `exp null … done vm; s_endpgm`.

The structurisation took that loop end for a pixel's discard (`s_andn2 live, live, exec`, then an
exit to a null export once no lane is live: `structure.rs`, `kill_exit` and `discard_def`). Read
that way, the lanes done were discarded, and the exit was never taken by a lane (a discard's exit
needs a wave with no lane live). On the host, a discarded lane runs on as a helper, so every lane went
round the loop to `LOOP_LIMIT` (16384 passes, each with up to five atomic ORs into the light-tile
masks), and Metal ended the command buffer. The Metal IR of the translation showed it:
`irconverter_discard(done)` in the loop, with no branch out.

A discard's exit is taken once no lane is live, while the live lanes go on forward: the console
compiler puts its early exit in a block of its own at the end of the program, reached by
`s_cbranch_scc0`. A branch back to the code before it while lanes are left is a loop, so a branch
whose way on is backwards is no longer read as a discard. Tests: `structure::tests::
a_loop_left_lane_by_lane_before_a_null_export_is_no_discard` (one discard found before), and
`loop_exit_tests::pixels_that_leave_a_loop_through_a_null_export_write_depth` on Metal (a pixel
program with this loop and a null export writes depth; before, every pixel was discarded and a red
triangle drawn behind it covered the 8x8 target).

Measured (28 November, Series S, windowed, 300 s, cold shader cache): with the draw on, the run that
hung at its first world frame every time now binds the program at that frame and goes on to the end
(frame 1910) with no GPU error, at 3.2 fps over its last 40 s, against 3.1 for a run with the program
skipped and 2.0 for the `LOOP_LIMIT=64` run. Of 19,103 shaders of a world run, only this one's
translation changed.

What it is not, ruled out on the way: the number of passes (a NaN bound gives 0 passes on Metal, as
on the console), the bounds of the image writes, the loop in compute or in a pixel program that
exports colour after it (`loop_exit_tests`, both pass before and after).

#### Texture formats the host lacked

The title's texture formats are DXGI numbers (`resource::pc_format` only renames the console's depth views 118 to 120). The first warnings ("a title texture format the host does not represent") named ten of them; once those were mapped, the run reached more textures and named fifteen more. All of them but two now map to a Metal format of the same element size (`descriptors::format`, tested against `resource::element` in `host_formats_have_the_title_formats_element_size`):

| DXGI | Format | First texture seen (flags: 1 render target, 2 depth, 4 unordered access) | Metal |
|---|---|---|---|
| 42 | R32_UINT | 1280x720, unordered access (a compute output) | R32Uint |
| 26 | R11G11B10_FLOAT | 1280x720, unordered access (a compute output) | RG11B10Float |
| 67 | R9G9B9E5_SHAREDEXP | 1280x720, read only | RGB9E5Float |
| 16 | R32G32_FLOAT | 160x90, unordered access | RG32Float |
| 62 | R8_UINT | 640x360, render target and unordered access | R8Uint |
| 34, 35 | R16G16_FLOAT, R16G16_UNORM | 256x256, 127x128, render targets | RG16Float, RG16Unorm |
| 24 | R10G10B10A2_UNORM | 32x32 | RGB10A2Unorm |
| 30 | R8G8B8A8_UINT | 1x1 | RGBA8Uint |
| 99, 72, 78 | BC7, BC1, BC3 UNORM_SRGB | 512x512, 32x32, 512x512 | the `_sRGB` BC formats |
| 53 | R16_TYPELESS | 2048x8192 depth (a shadow map) | Depth16Unorm (R16Unorm when not depth) |
| 55 | D16_UNORM | (its depth views) | Depth16Unorm |
| 3, 17, 36, 57 | R32G32B32A32, R32G32, R16G16, R16 UINT | 128x128 to 2560x1440 | the matching Uint formats |
| 11, 13 | R16G16B16A16_UNORM, _SNORM | 128x4, 256x256 | RGBA16Unorm, RGBA16Snorm |
| 49 | R8G8_UNORM | 16x16 | RG8Unorm |
| 50 | R8G8_UINT | 64x64 | RG8Uint |
| 51 | R8G8_SNORM | 1024x1024 | RG8Snorm |
| 54 | R16_FLOAT | 512x512 | R16Float |
| 91 | B8G8R8A8_UNORM_SRGB | 1024x512, sampled (named once a windowed run reached the world load) | BGRA8Unorm_sRGB |
| 95, 96 | BC6H_UF16, BC6H_SF16 | 96: 512x512 (tester log #123) | BC6H_RGBUfloat, BC6H_RGBFloat. Metal's `RGBFloat` is the signed one: 95 used to map to it, so unsigned BC6H textures decoded with the wrong sign (test: `baremetal-metal` `sample_bc6h_unsigned_and_signed`) |

Integer render targets never blend (Metal refuses a pipeline that blends one), whatever the state says. B5G5R5A1_UNORM (86, a 1024x4096 render target) and B4G4R4A4_UNORM (115, a 2560x1440 render target) map to Metal's packed formats. A GPU test (`baremetal-metal` `packed_16_bit_channel_order`) pins their bit order. `BGR5A1Unorm` matches DXGI: blue in bits 0-4, green in 5-9, red in 10-14, alpha in bit 15. `ABGR4Unorm` holds alpha in bits 0-3, blue in 4-7, green in 8-11 and red in 12-15, where DXGI has blue, green, red, alpha from the low nibble up. So title bytes of format 115 are rotated left by 4 bits as they are uploaded (`textures::to_host`). The host's own render writes and samples agree with each other, and uploads need the conversion, as does the copy-back of GPU-written textures (above). Before the story loads, no draw or dispatch binds any of these textures (the targets traced are formats 28, 29 and 19), so which shaders write and read them is still to be seen. With the mapping, the presented images up to the loading screen look the same.

A render target view whose host texture cannot be made keeps its attachment slot: `glue::targets` binds nothing for that pass and refuses the draws that follow, instead of moving the later targets into earlier slots.

A render target view's format says how its writes are stored, so a view that names the other format of its texture's sRGB pair (R8G8B8A8 or B8G8R8A8, UNORM against UNORM_SRGB) is drawn and cleared through a host view of the texture in that format (`Title::target_of`). The title draws its boot movie through a plain view (28) of an sRGB texture (29): drawn into the texture itself, the picture was encoded a second time and shown too bright. A described single-sampled 1D or 2D view selects one mip and one array slice. Both the draw binding and the clear use a cached Metal view narrowed to that subresource, so the render pass uses the selected mip's size and distinct attachments do not merge into one pass. Invalid ranges, nonzero planes, and unsupported explicit layered 1D/2D or multisampled views are refused. A null description or a 3D view based at mip 0 and W slice 0 keeps the existing base attachment. Rectangles in a clear remain unsupported.

#### Cube, cube-array, 3D and 1D texture views, UAV mip words and heap samplers (#16)

Moved to [`native-host-2.md`](native-host-2.md) ("Cube, cube-array, 3D and 1D texture views, UAV mip words and heap samplers (#16)").

### Scaled byte vertex fetches

The shared shader translator supports GFX10 `8`, `8_8`, and `8_8_8_8` USCALED/SSCALED
vertex fetches, including partial channel loads. The existing unsigned/signed integer
stage-in formats supply zero/sign-extended values, which the shader converts to float
before rectangle reconstruction. Scaling here is numeric conversion, not normalization:
unsigned 255 becomes 255.0 and signed byte 0x80 becomes -128.0. The GFX10 encodings were
checked with LLVM's `gfx1030` assembler; the conversion also follows the existing
`Numeric::Uscaled`/`Sscaled` buffer decoding in `emit/lower.rs`.

Synthetic tests cover translation in wave32/wave64 and rectangle modes, all 256 byte
values in every loaded channel through Metal readback, preserved registers after partial
loads, and reconstructed rectangles compared with explicit floating-point quads. 16-bit
and packed scaled formats remain unsupported by vertex fetches. No game shaders were
used, so this does not establish which of issue #4's reported title shaders now translate.

## G-buffer and upscale pipelines refused (guessed path)

A census of the world's frames found the G-buffer (1280x720, DXGI 29/28/34, six and three targets
with D32S8) 1-11% non-black, with about 700 of its 1,600-1,900 draws a frame dropped. Three causes
are fixed here:

- **Extra parameters beside a `HALF` of their index.** A pixel shader that reads a `TEXCOORD<n>` its
  vertex shader does not write gets the vertex shader translated again with that parameter added
  (`Options::extra_params`, undefined values). The check for one already there matched any element
  of index n, so a `HALF<n>` (the low or high half of parameter n / 2, "16-bit parameters of guessed
  pipelines") hid it, the parameter was never added, and the converter refused the pipeline:
  "Fragment input(s) `user(texcoord8)` ... not written by vertex shader" (five pipelines, about 219
  dropped draws a frame). The check is by name now.
- **Root constants of a guessed pixel program.** The metadata record of root constants names only
  their first user SGPR. Like compute's (`constants_to_the_end`), root constants that are a pixel
  program's last user data reach its user SGPR count, which the register image gives ("Pixel user
  SGPRs" above). Without an image that gives it, the guess: they take the SGPRs after them that
  it reads on entry, up to one that only reaches M0
  (the primitive mask, which follows the user SGPRs). Observed: the upscale program (pixel
  `41e09588771fe7a0`, which writes the 1920x1080 DXGI 10 target that tonemapping and present read)
  reads b500 as s9 to s12 and interpolates nothing; s10 to s12 were refused as "a hardware SGPR
  input". When the program reads a primitive mask, the constants reach up to it, also past
  SGPRs the program writes before reading (two G-buffer programs read b500 as s10 to s14, the mask in
  s15, s13 read on entry). That guess stops at an SGPR the program leaves unread: the Series X
  upscale program (`effdd754ccbf3efd`) reads its b500 as s9, s10 and s12, so s12 stayed "a
  hardware SGPR input" until the image's count (13) was used.
- **Descriptor dwords swapped by XORs.** The title's compiler swaps SGPRs in three XORs (`a ^= b;
  b ^= a; a ^= b`, in 32 and 64 bits, `vcc` as the other register too), descriptor dwords included.
  The tracer follows a value through `s_xor_b32/b64 d, x, y` when `x` is an XOR of `a` and `b` and
  `y` holds what one of them does: `d` is the other (`Tracer::xor_undone`). Four vertex programs
  refused as "a descriptor neither loaded nor built" or "outside the heaps" get past their
  descriptors; three now stop at "a lane mask read as data", one at a lane-mask join.

### The G-buffer's mesh draws dispatch no groups: their culling shaders were refused (#182)

Measured on a warm Series S run (M5 Pro), with `BAREMETAL_TRACE_CONTENT=<dir>,<s>,29` (the draws into
the G-buffer's sRGB target): of 600 G-buffer draws traced, 578 were `ExecuteIndirect` mesh dispatches
and 22 indexed indirect draws, and every record read, when it was encoded, a group count of
`[0, 1, 1]` (an instance count of 0 for the indexed ones). The G-buffer stayed 0.000 non-black in
every dump, also with `BAREMETAL_DEBUG_NO_DEPTH=1`: the draws were encoded, but no mesh group ran.

The records (32 bytes each, 32 KiB) are written on the GPU. One compute shader (`e85d0ba6846a5b5e`)
starts each frame's records as `[0, 1, 1]`, and six culling shaders then count the visible groups
into them, in three pairs over the same buffers: `b30937e9de066fa9` with `4e2edbd69fe414f1`,
`5833c0c20c5bec9b` with `f44473ebe75e0047`, `ff826810673a0198` with `898d9c1a5605ad81`. All six
were refused, so their dispatches were dropped and every count stayed 0.

- The first of each pair (an occlusion test: `image_gather4_l` of a depth pyramid) was refused as "a
  gather at a level that may not be whole". The level is whole: `ceil(log2(...)) - 1`, clamped at 0,
  minus 1, clamped at 0, then `v_cmpx_le_i32` and a `v_mov_b32` of another whole level. But those
  writes are guarded, and `Lower::whole` also asked the value each one keeps where it is skipped to be
  whole: here an unrelated product, kept only in lanes that never reach the gathers. `whole` now takes
  the gather's site and looks at a guarded write's kept value only when a lane that runs the gather may
  have skipped the write (`avoids`). Every step it follows is the lane's own, and a lane that reads
  the value at the gather went through the write's block. All three translate. In game they run, and
  the first non-zero group counts appear (`[1, 1, 1]`, `[5, 1, 1]`, `[24, 1, 1]`). Test:
  `sample_tests::gathers_at_a_level_whole_in_the_lanes_that_gather_translate`.
- The second of each pair was refused as "a cross-lane operation between host waves in divergent
  code". Each is a group of 128 threads (two console waves, so not the lockstep fallback) that ORs a
  flag over its wave (a whole-wave section: `s_or_saveexec_b64 -1`, DPP, `v_permlanex16_b32`,
  `v_readlane_b32` of lane 0). It then reads lane 63 with EXEC set to lane 0 alone, ORs the result
  into LDS word 0, and reads it back after the title's own `s_barrier`. Those reads cross the host
  waves, so they need group barriers, which went only in blocks every thread runs once. This block
  is reached by uniform branches, and a culled wave ends early (`s_cbranch_scc1` to `s_endpgm`). But
  the title's barrier in the same block already needs every live wave there together (the console's
  waits for each wave that has not ended, and the host's group barrier for it relies on the same).
  So a block outside any loop that holds one of the title's `s_barrier`s is now an exchange site too
  (`barrier_blocks`). All three translate. Over the same 3,338 dumped containers, four more compute
  shaders translate and no other outcome changes. Test, on the GPU:
  `split_wave_tests::a_whole_wave_or_one_lane_puts_in_lds_reaches_the_group_at_its_barrier` (a
  synthetic program of the culler's shape, the second console wave ending early, flags in both host
  halves). Not a block reached past a branch on an SCC computed from a `v_readfirstlane`
  (`split_scc`), which `wave_blocks` already excludes: the console wave takes such a branch whole,
  so a title may put one before its barrier, but each host wave reads its own first lane, so one
  half could skip the block while the other waits at the exchange's group barrier, a hang (test
  `wave32_tests::a_barrier_block_behind_a_first_lane_branch_is_no_exchange_site`). Once the first
  lane read is the console wave's (#254), the exclusion is only conservative for compute. But the
  culling shaders branch exactly this way: after the title's barrier, every lane reads LDS word 0
  (the group flag) and the branch is on its first lane. A first lane read of a `ds_read_b32`
  therefore splits nothing when its address is a constant, it runs in one known barrier phase n ≥ 1
  (after the title's n-th `s_barrier` on every path: `barrier_phases`, a bit set per block, any
  where a loop holds a barrier), and no LDS write of the program that can run in phase n, on any
  path, can touch the word. Atomics, `ds_append` and `ds_consume` count as writes (the last two at
  no known address; a split wave refuses them first anyway), and one at constant bytes elsewhere is
  fine. A group barrier's k-th instance pairs every live wave's k-th `s_barrier`, whichever
  instruction it is, so a write of another phase is ordered against the read, and a wave that leaves
  the read's path (or passes a barrier instruction of its own) still has its phase-n writes checked.
  A wave that ends early writes nothing more, and the console's barrier does not wait for it;
  whatever it wrote before ending is in some phase and checked the same way (`barrier_reads`; test
  `wave32_tests::a_barrier_block_behind_a_branch_on_an_lds_word_read_after_a_barrier`: accepted with
  a write to another word or in an earlier phase; refused for same-phase writes to the read word).
  The scheduler also refuses a sibling exit that skips the second barrier, even if `barrier_reads`
  proves the LDS word stable. Over
  the 4,129 refused compute and graphics containers of a boot run (Series S, offline, both with and
  without thread counts), `4e2edbd69fe414f1` and `f44473ebe75e0047` now translate and nothing else
  changes; `898d9c1a5605ad81` stays refused, as two LDS writes at computed addresses can run in its
  read's phase.

`BAREMETAL_TRACE_TARGETS=1` cannot show this: an indirect draw counts as drawn when it is encoded,
whatever the GPU later reads as its count.

## Interior lighting after the merge: three causes (27 November 2026)

Found from the flow trace of runs L1 to L3 against the pre-merge run n61 (same camera).

**1. Placed R9G9B9E5 views that did not share their R32_UINT object.** The title writes its
indirect light as integers through R32_UINT objects (compute UAVs) and samples it through
R9G9B9E5 views placed at the same address. `Title::alias_placed` shared the object's host texture
only when the two descriptions had the same size and layout, and only at the view's first
sighting. Six 853x480 views are described with another tile mode and size than their object
(object 1,835,008 bytes, swizzle 0x1b; view 1,658,880 bytes, swizzle 0x5): they got a copy of
their own, which only title memory fills and the GPU never writes, and read zero. Among them the
view the tiled lighting's pixel shaders read for indirect diffuse and the history its temporal
resolve reads back (`indirect_diffuse_lighting` `CS_ScreenProbes_TemporalResolve`,
`sr_denoising`), so the room had no bounced light. Now a view shares an object of the same
memory and extent (`TextureInfo::shows_placed`: dimension, width, height, layers, samples)
whatever levels or tile mode the descriptions give (the texture is the GPU's either way, and a
view's levels are cut to the object's); the newest object wins; and a view met before its object
exists, or sharing an older object there, moves when the object is made
(`Title::alias_placed_late`, from `texture_created`). `Title::shared` holds every view of an
object with its description. The log line "a placed R9G9B9E5 view shares an R32_UINT texture"
gives the order and, where the descriptions differ, how. Tests: `texture_tests`
`a_placed_view_described_with_other_levels_or_tiling_shares_the_objects_texture`,
`a_placed_view_moves_to_an_object_made_after_it`.

**2. Covered copies cleared while in use: the exemptions had a cap.** `BAREMETAL_COVERED_CLEAR`
(default on) gives up a placed copy another placement covers by clearing the heap entries that
show it, on the guess that they are stale, and keeps its records null until the title places the
view again. The title places both views of very many overlapping pairs again and again (10,795
reverse displacements within five minutes of the prologue), which is the evidence that both are
in use; but only 4,096 pairs could be exempt, and every pair left out was cleared by turns, one
of two live textures null at any time. Materials read null textures: the G-buffer's albedo lost
the colour of painted and tinted surfaces (walls and window frame black; runs n80, L1).
Now every reverse displacement exempts its pair (`CoveredHistory`: no cap; the pairs of views
released with their pool are dropped, `CoveredHistory::forget` from `release_placed`), and the
evidence is taken as early as it comes: a view placed again while it is covered and its copy
still resident exempts the pair before either is cleared (`Title::texture_placed`), and so does
a `CopyDescriptors` of its record (`Title::copied_while_covered`, from `glue::mirror_in`; one
already given up is made again, `Title::placed_view`). Internal revival (table checks,
`realize`, `keep_named`) still brings nothing back, so the feedback loop described under
"Replaying descriptor content" (upstream-integrations.md) stays closed. Run L4: 13,939 pairs exempt, walls and door frames
right again. The texture trace line gives the pairs exempt now, the copies kept or made again in
the last second, and the pairs exempt that way.

What is still wrong, either way of the switch (runs L4 and L5, same build but for the switch):

| | on (default; L4) | `=0` (L5, L2) | console |
|---|---|---|---|
| character in the opening cutscene | the cutscene's outfit (dark red top), ponytail drawn | the inmate shirt's texels (stale), no ponytail | cutscene outfit (user) |
| dormitory bunks | untinted (white) | blue | blue |
| dormitory walls, ceiling | right; one view with ceiling and a wall black (L4 +408 s) | right | off-white |
| copies / GPU memory at +8 min | 7,584 MiB / 13.4 GB | 10,055 MiB / 15.1 GB | |

So with the switch on some views the title still samples are nulled (never placed or copied
again, so nothing the host sees says they are in use), and with it off some views show texels
older than the title's memory. Not established: which mechanism keeps the stale texels. The
facts found: a covered copy that waits (switch off) stays in `textures` and in the scanner's
watch, so its content does follow title memory; but a description replaced AT ITS OWN ADDRESS by
another (`Title::texture_placed`, 17,502 times in run L5, 1,568 of them by a description that
was there before) is forgotten with its heap entries retained: they keep the old Metal texture,
which nothing watches or uploads any more. Before the merge those entries were cleared at forget
time and a record met again got a new copy from current memory. The rule to aim for: a view an
entry still shows is neither nulled nor frozen: its copy lives and is filled from title memory
(as the console's view reads whatever the memory holds now) until no entry shows it; the storage
that costs is what sharing one host texture among the descriptions of one chain would save (the
copies stand over 3,462 MiB of distinct title memory). Not written yet.
Tests: `mirror_tests`
`covered_clear_exempts_views_the_title_keeps_placing_before_either_is_cleared`,
`covered_clear_makes_a_copy_again_when_the_title_copies_its_record`,
`covered_clear_keeps_a_copy_whose_record_the_title_copies_first`;
`textures::tests::covered_clear_history_is_bounded_and_keeps_exemptions`.

**3. Draws with no render target were dropped: no local light was ever found.** Older than the
merge. `deferred_tiled:TiledPixelTechnique` rasterizes the light volumes (point, spot, capsule
and quad proxies; the title picks the `_conservative` pair when the device reports conservative
rasterization) with no colour and no depth target, into a viewport of the lighting's tile grid
(27x15 at 853x480). The pixel shader (`ps_light_proxy_conservative`) ORs each light's bit into the
light cluster buffer with `buffer_atomic_or` (27x15 tiles, 32 depth slices, 13 words a cluster)
and keeps screen bounds with atomic minima and maxima. `CS_ComputeDerivedLightClusters` and
`CS_PrescalarizeLightLoop` read that buffer, and every tiled lighting pixel shader reads the
prescalarized mask. The host dropped a draw without a target at submission, and Metal's
`encode_render` skipped a pass without attachments as writing nothing, so the buffer stayed as
`CS_ResetTilesMask` left it and the mask said "no lights" (0xffffffff in slice 0) for every tile.
Now a draw whose pipeline was made for no target (`GraphicsBackend::render_pipeline_targetless`)
is kept (`NativeHost` submission), and Metal encodes its pass without attachments: the extent is
what the draws' viewports cover (D3D12 has no other bound either), and a draw whose pipeline and
pass disagree about having targets is dropped alone. A draw with no target of a pipeline that has
target formats (targets the host cannot represent) is dropped as before.
Metal has no conservative rasterization. Such pipelines and passes use four raster samples
(`gfx::targetless_samples`): the pixel shader runs once for a pixel any sample covers.
// shortcut: a primitive crossing a tile between all four sample positions is missed.
Test: `heap_tests::a_draw_with_no_render_target_runs_and_writes_through_its_unordered_view`.

## World geometry drawn as shards (open)

The world's G-buffer base colour (1280x720, sRGB) is right for most meshes, but some are long
triangles fanning from a point, and thin streaks run to the horizon. Offline findings (27 November,
traced run of 3 world frames, `BAREMETAL_TRACE_PASSES`, Series S, M5 Pro):

- The pass trace dumps targets once a present, so it cannot say which draw made the shards. The
  G-buffer's 869 draws of those frames are 840 `ExecuteIndirect` mesh draws (one record each) and 29
  vertex draws, from 41 vertex and pixel program pairs; every dispatch of the window ran, and 135
  G-buffer mesh draws were dropped for want of a pipeline (`b94321581f232286` 126 times): missing
  meshes, not shards.
- The mesh programs are NGG groups of 128 lanes (two console waves). They read meshlet headers and
  16-bit local indices from heap views, quantised positions (24, 24 and 16 bits) from a buffer built
  around a root address, and pack small meshlets several to a group. Their vertex and primitive
  limits (128) are the host's. Nothing in the common program (`35d5616385a0a8f8`) was found wrong.
- Candidates, unproven: heap buffer views with a gap stay the null view and read zeros (40 logged in
  that run, 13 KB to 130 KB, at title addresses of streamed data); a 64 KiB title page not wholly in
  one mapping is a null page in the page table, which every vertex and mesh program now reads root
  views through ("Bring-up diagnostics", `BAREMETAL_TRACE_ROOT_SPAN`); and one access is one lookup,
  so an access's later dwords past a page boundary are read from the pool, not the title's next page.
- Next run: `BAREMETAL_DEBUG_PS=id` with the pass trace names the pixel program, so the draws and the
  vertex program, of each shard.

### Loads whose dwords cross a title page (fixed)

A root view of a vertex or mesh program is title memory, one page-table lookup an access, at its
first byte. The view that lookup names is the pool from that page on, but the title maps its next
64 KiB page anywhere in the pool (vertex buffers in descending pool order). So a load whose later
dwords lie on the next title page read them from the wrong memory. The mesh programs read each
vertex's position as two dwords (`buffer_load_dwordx2 ... offen`, x in 24 bits of the first, y and z
in the second) at a stride that need not divide 64 KiB, so about once a page a vertex took a garbage
y and z, and every triangle sharing it became a long shard fanning from one point. Raw buffer loads
of more than one dword through a root view now look up the page of their last dword too, in the
lanes whose access crosses a page, and take each dword after the boundary from that page's own
view (`Lower::title_load_tail`). Test, on the GPU:
`addr_tests::a_vertex_fetch_straddling_title_pages_apart_in_the_pool_reads_each_dword_where_the_title_has_it`
(a triangle whose second vertex's x ends one page and y starts the next, mapped apart in the pool:
the target stayed empty before, covered now; with the pages next to each other in the pool it passed
either way).

The same holds for every other access of more than one dword that can cross a page, and is fixed
the same way: global loads (`global_load_dwordx2..4`), scalar loads from memory (`s_load_dwordx2..16`)
and through root views (`s_buffer_load_*`), typed-format loads (`tbuffer_load_format_*` of 8 bytes or
more), and stores (`global_store_dwordx2..4`, `buffer_store_dwordx2..4` through a root UAV). A loaded
dword on the next page is read through that page's own view (`Lower::tail_pick`). A store writes
each dword once: through the first page's view or the next page's, the other one sent out of bounds
(dropped by its bounds check), so nothing lands in the pool after the first page, which is another
title page or none (`Lower::tail_store`). Accesses that cannot cross keep one lookup: single dwords
and the bytes and halves in one, atomics (aligned to their size, 4 or 8 bytes), and BVH nodes (node
addresses are multiples of 64; a node is read as 64 bytes and the box tail as 48 from the next
64-byte boundary). Tests, on the GPU, each with the two pages apart in the pool and failing before:
`addr_tests::a_{global_load,global_store,scalar_load,scalar_buffer_load,typed_format_load,buffer_store}_straddling_title_pages_apart_in_the_pool_*`.
A compute program that uses no title memory itself keeps host root views (`root_memory`), which run
on linearly in the pool past their first page: a store through one crossing a page writes into the
pool after it. No case is known; not changed.
Whether this was the bunk bed's shards is not proven: two headless runs with the change (28 November,
pass trace at the 9th world present, one with `BAREMETAL_DEBUG_PS=id`) showed no shards in their
G-buffer, and no "with a gap" view, but each run's camera showed another scene (a character close
up, a garden wall), not the cell.

## Ray-tracing structure builder defaults off

The native host suppresses the title's BVH builder unless `BAREMETAL_BVH_BUILDER=1`.
Any non-zero number turns it on; unset, empty and `0` leave it off, and any other value leaves it off with one warning on stderr (see "On/off switches").
The policy is read once per process, shared by dispatch recording and translation.
It logs once: `ray-tracing structure builder off (BAREMETAL_BVH_BUILDER=1 runs it)`.

The detector ports the 7900XTX fork's `spill::is_spilled` rule: a compute program
has at least two hardware user SGPRs, and the first nonempty root parameter past
those registers starts at user-data index 16. This is a title-specific identification
of the structure builder, not a general test for ray-tracing shaders. The GDK reference
fits it (#40): the console's own ray-tracing root signatures (an internal flag set) force a
second spill area for compute programs, so the title's root parameters are kept. That is
the arrangement the detector finds. The reference does not give the index 16. Both DXIL/XDAT
containers and native ACCC/FSPX pieces go through the existing native-program parser.
The shader is classified on registration, before prewarm workers can translate it
and release its container; each single-compute-stage pipeline retains the flag.

`Dispatch`, `DispatchX`, and single-command indirect compute dispatches (types 2 and
105, with or without a count buffer) return before host pipeline creation or native
command recording when their builder pipeline is off. The periodic `native draws
so far` line adds `bvh_builder_skipped`: one per direct request, or the maximum
record count for an indirect request. This is a count of suppressed requests, not
GPU-executed work; the CPU does not read the indirect count buffer.

While off, native translation sets `Options::bvh_no_hit`. Both BVH node-test
instructions emit the console miss encoding without forming or reading a node
address: `(+infinity, 1.0, 0, 0)` for triangle types and four `0xffffffff` children
for other types. The option is included in the existing shader-cache settings key,
so opting in cannot reuse a no-hit translation and opting out cannot reuse node
reads. Generic/D3D12 translation keeps its existing full-intersection default.

This mitigates the reported empty-AABB overwrite of title memory by preventing
builder stores; the suspected relationship to the native pointer crash remains
unverified without a game run. `BAREMETAL_BVH_BUILDER=1` restores the existing native
builder/intersection path and its per-pipeline translation/conversion refusals.
It does not port the Wine fork's separate whole-builder readiness/rest scheduler
or establish that all builder stages can run safely on Metal.

CPU regressions cover the detector's boundary cases, native pipeline tagging after
prewarm releases the source, exact opt-in parsing, and both node-test instructions
for all eight node types with and without no-hit lowering. The switch/translation
agreement test runs in separate processes with the environment unset and set to `1`.
No GPU or game was run for this change.


### With the builder on: its pipelines are never put off (#54)

The detector above finds exactly the builder: on a dump of the shaders a run to the world
registers (2,763 compute programs), the 52 programs it tags are the 52 compute containers in
the builder DLL's image, matched by their containers' digests, and no other program.

With `BAREMETAL_BVH_BUILDER=1` the builder's pipelines used to be put off like any other once a
frame had spent its budget for new pipelines (`glue::pipe`, `glue::thread_pipe`, and a compile
still running past `compile_wait`), and a put-off pipeline's dispatch is dropped. The builder's
stages run one after another on what the previous ones wrote, and many run only while a level
streams in: what they build then is not built again. On an earlier branch (M4 Pro, Series S,
27 November) about 7,700 of its dispatches across 28 of its 52 programs were dropped during the
world load (the largest counts were `3b90165a77d95cdf` 2,653 and `5e68767498c57eb6` 1,018), the
node writers among them logged "a dispatch of thread counts without a host compute pipeline",
and the structures stayed half built for the run: probe rays walking them found nothing useful.

Now (`glue::builder_made`) a builder pipeline is translated and compiled at its first dispatch
however long that takes (`BUILDER_WAIT`, 120 s), for group counts and for thread counts, never
put off. If one of them is not made (its translation or conversion refused, or its compile
still running after the wait), every dispatch of the builder is dropped from then on, counted
in `bvh_builder_skipped`, so that no stage runs on what a missing one never wrote; the
structures keep what they held. Logged: `BVH builder pipelines made at their first dispatch
(never put off)` at the 1st, 2nd, 4th, ... made, and once `a BVH builder pipeline was not made:
every dispatch of the builder is dropped from now on` with the pipeline's hashes. Cost: the
frames that make them wait for them. On that branch at least 32 were made at once during the world
load, with no refusal and none held back.

On the empty-AABB overwrite the switch was meant to keep off: the public repository's story-load
issue put one cause of builder writes landing past their range on `DispatchX` dispatches of
thread counts run as group counts, fixed by 0ae6cfcd (in `dev`). Whether the builder is safe to
run by default is left to a game run; until then it stays off.

Tests (Metal; `bvh_tests`): `the_bvh_builders_pipelines_are_made_past_the_frames_budget_or_held_back_together`
(with the frame's budget spent an ordinary pipeline is put off; the builder's are made, by
thread counts too; one whose translation is refused holds all of them back; it fails without
the fix), `node_tests_find_the_hits_of_a_structure_in_title_memory_on_the_gpu` (the probe
tracers' node-test form: a descriptor of base 0 made in code, 64-bit node pointers whose high
dword is 2, a box32 root over two triangle nodes and a box16 node in title memory; six rays
with known hits, misses, an extent before the boxes and a slanted ray, walked two levels) and
`with_no_hit_the_probe_rays_find_nothing_on_the_gpu` (the same with `Options::bvh_no_hit`).

### `BAREMETAL_TRACE_IC`: what the irradiance cache's verify pass checks (#54)

Indoors, indirect light comes from a world-space irradiance cache. Its shading
(`CS_IrradianceCache_Shade` `a53a7977`) and integration (`IntegrateIrradianceSH` `0a5d4f90`)
take their group counts from counters 18 and 20 of a typed counter buffer, and only
`CS_IrradianceCache_ShadeVerify` (`5a51983c`) raises counter 18. Read from its machine code:
one lane per scheduled probe (lane < counter 19); the item `(x, y)` (entry 0 of the table in
user SGPR 5) names record A (entry 22 of the table in s4, element x) and record B (entry 2,
element y), which must both not be `0xffffffff` and have bit 29 clear, and the dword at +0x54 of
the constant buffer in entry 18 of s5 must be non-negative. It then shades one of the probe's 64
ray records again (entry 7 of s5, 6 elements a ray, at `((B & 0x1ffff) << 6 | ray) * 6`; a
record of all zeros is dropped) and compares the change in luminance, times the exposure (entry
59 of s4, a 1x1 image), with the threshold at +0x21c. A lane that passes adds to counter 18,
writes its item to the shade list (entry 14 of s5) and `0xffffffff` to entry 13 of s5 at its
lane. Which of these fails in a run is not known.

`BAREMETAL_TRACE_IC[=<every>]` (default 16; unset or `0`: off, one `OnceLock` load per compute
dispatch; `native::ic_trace`): in one frame of every `<every>` that runs ShadeVerify, right
after its dispatch and after `CS_IrradianceCache_GatherCopy` (`c519f7a7`, which copies the ray
records ShadeVerify reads), the first 64 KiB of the views those conditions read are copied on
the GPU, in queue order, into a texture of the host's own (counters 13-20, the scheduled list,
the shade list and the marks, the constant buffers, GatherCopy's source rays), and the exposure
image into another. Two presents later they are read back with the probes' records and ray
records in title memory, and one line is written to stderr a snapshot: `BAREMETAL_TRACE_IC verify
... c19 c18 c18_before ... A_ff B_ff bit29 valid rays_by_B[zero,bit0,other] cb54 cb21c exposure
marked shade_head` and `BAREMETAL_TRACE_IC gathercopy ... src_zero dst_zero src_eq_dst`, with
every view's address, size, element and format. `not_landed` names copies whose rows still hold
the fill (`0xA5A5A5A5`: the copy did not run). At most 400 lines; `BAREMETAL_TRACE_IC: no tables
in user SGPRs 4 and 5` (once) if the binding differs. The hashes and entries are this title's.
Test: `heap_tests::the_irradiance_cache_trace_copies_a_view_after_the_dispatch_that_writes_it`.

`BAREMETAL_TRACE_INDIRECT_GPU=<hash>[,<hash>...]` (or `1` for every pipeline; off unless set;
`baremetal_metal::gfx::IndirectTally`): the group count `x` of each indirect dispatch as the GPU
left it, read from its record in title memory when its command buffer completes, counted by
pipeline name (runs, runs with `x` 0, groups). With hashes (8 to 16 hex digits, matched in the
name `compute <hash>`) only those pipelines are followed, and every 64 of their runs one line
`BAREMETAL_TRACE_INDIRECT_GPU: followed indirect dispatches at <s>: <name> runs zero groups (last:
runs zero groups max)` gives the totals and the window since the line before; with `1`, a line
of every pipeline every 4,096 runs. For the irradiance cache:
`BAREMETAL_TRACE_INDIRECT_GPU=a53a7977,0a5d4f90,5a51983c,29cb081b,b58eb3ca,3a3c2b3f`. Compute
pipeline names are kept for it. Test:
`gfx::indirect_tally_tests::a_followed_indirect_trace_counts_the_programs_it_names`.

Caution: the record is read once the whole command buffer is done, so a record that a later pass
in the same buffer writes again shows that later value for every dispatch that used it. This
title does that for the irradiance cache: `e127e346` writes counter 18 into a record and Shade
(`a53a7977`) runs from it, then `ca7946cd` writes counter 20 into the same record and Shade and
IntegrateSH run again. So "Shade ran 0 groups" in this trace only said that counter 20 was 0; the
first Shade run had counter 18's groups.

#### November 26 story-load corruption investigation (offline)

The n2/n3/n4 crashes are reads through corrupted pointer fields, with several
workers failing together. The n4 fault obtains its pointer from an object field
before attempting a vector byte read; the pointer contains plausible float
words. This identifies the damaged field, not its writer. The logs do not map
shader UAVs or DirectStorage page destinations to that field. No game or GPU
execution was available for this investigation; crash resolution remains unverified.

Two independently reproducible native memory bugs were fixed. Descriptor mirror
receipts now include mapping and resource generations, and only successful mirrors
are cached. Otherwise a UAV whose title record did not change could keep writing
its previous physical pool slice after a remap. Page-table memory now belongs to
the backend buffer, rather than a host allocation freed after eight replacements.
Metal command buffers explicitly name these host buffers even when pool residency
sets are enabled, retaining their allocations through completion. The CPU-only
`native::host::mirror_tests` cover remap/retry and more than eight table replacements.
Title pool mappings still use shared, no-copy Metal storage; no speculative flush
or extra CPU/GPU memory copy was added.

The reported constant-mask increase predates the console-flow changes: n3 already
contains these refusals after mesh dispatch began reaching pipeline translation.
The sampled programs have mesh allocation, barriers and LDS, while the native
piece path guesses their stage as VS. Arbitrary mesh lane partitions remain
refused until stage/register and mesh-output information is decoded. Enabling
those masks in an ordinary vertex shader would hide the missing stage contract.

Shader resource tracking now folds both words of constant `s_bfm_b64` sampler
construction and cancels identical SSA terms in XOR-encoded descriptor spills.
Real descriptor edits and runtime-built samplers remain refused. Graphics lowering
can read any lane of a proven whole-wave reduction after EXEC restoration because
the result is uniform; partial reductions remain refused. Synthetic GFX10 tests
cover each boundary. The reference translator was compared, but its existing wave
simulator does not itself solve the post-restore readlane case.

`cargo run --release -p baremetal --example native_pack -- /outside/repo/shaders.rpf`
reconstructs the native guessed graphics containers, with optional comma-separated
container hashes as the second argument. It only translates on the CPU and prints
identities/outcomes. The November 26 corpus went from 3,873 to 4,273 translated
pieces out of 18,837; all previous successes still translated. Of the 475 n4
graphics refusal records, 127 pairs now translate both stages independently.
This is not proof that Metal accepts the linked pipeline or that its rendering is
correct. The separate 25,889 archived-container scan was unchanged at 25,619
successes. Runtime compute-piece containers have different hashes and root blobs;
those archive counts must not be used to claim their runtime refusals disappeared.

Next live evidence needs the writer of the corrupt object field: correlate GPU
UAV/page-table pool offsets and DirectStorage destination pages at completion.
The n4 tail also contains a 2.2-second held queue wait and a Metal texture row-pitch
assertion. Neither is proof of which writer damaged the field. Detailed log times,
reason counts and limitations are recorded in the external investigation report.
Most pixel programs refused with these reasons (and with "a descriptor read only as data") read no
descriptor word at all (27 November, offline corpus). The console compiler reuses a register that
last held a descriptor dword (often a sampler's, loaded from the sampler heap) for a constant it
loads in an `if`; at the join after it, the skip edge brings the stale dword together with a flag
mask set to 0 (`s_mov_b64 s, 0`), and the code that reads the register sits behind
`s_and_b64 vcc, cond, flag; s_and_b64 s, vcc, exec; s_cbranch_scc0`, which those lanes never
enter. `Lower::dead_on_edge` could not show that: a branch on a joined mask (`Atom::Phi`) known 0
or every lane on the path now goes one way (`Lower::joined_mask`), `konst` knows `s_mov_b64` of
an integer inline constant and `s_and` with a zero dword (and its SCC), a `v_cmp_*` into SGPRs
passes the stale value on as scalar arithmetic does, and a result the path fixes (an AND with 0)
holds nothing of it. Corpus: 651 programs gained (493 pixel, 158 vertex), 0 lost, 0 changed; of
the world run's 14,508 pixel draws dropped for these two reasons, 12,156 were of pipelines whose
every stage now translates. Tests (`baremetal-gpu`, Metal): `stale_tests`. Still refused, rightly
for now (null tests of dword 1 were fixed later, "Null tests of image dword 1"): buffer dwords 2-3 and image dwords 5-7, which no host table holds.

**Null tests of image dword 1.** Before it sizes an image from its descriptor the console
compiler tests dword 1 against 0 (`s_cmp_eq_i32 d1, 0; s_cselect_b32 size, 0, size`): a null
descriptor is all zeros, and a view's dword 1 is never 0, since its format field (bits 20-28) is
nonzero for every image format (RDNA2 `IMG_FORMAT` 0 is invalid). The rebuilt dword 1 of
`Lower::descriptor_data` held only the width bits (30-31, width - 1), so a view of width 4k + 1
read as null and was sized 0, and a null view (host size 0) read as one of width 65,536. When the
code tests the dword against 0 and otherwise reads only its width bits (`s_bfe_u32` or
`s_lshr_b32` from bit 30) or passes it to an image instruction as the descriptor, and no join
takes it (`Lower::width_bits_or_null_test`), dword 1 is now 0 for a view of size 0 and has
format bit 20 set otherwise: exact for such code, which sees no other bit. Anything else that
reads it keeps the old dword. The view-address table path (`view_addresses`, a whole image
loaded only to read its size fields) does the same from the table's four dwords: dword 1 is 0
when the entry's dword 3 is 0 and has bit 20 set otherwise. The host writes dword 3 of every
texture entry with the identity swizzle (`descriptor::image_words`, 0xFAC), and a null, never
written or buffer entry as 0. Test (`baremetal-gpu`, Metal):
`heap_tests::a_null_test_of_view_addresses_tells_a_view_from_an_empty_entry` (a 5x8 placed view
read as null before; corpus: 0 outputs changed, no program reaches it today). Test (`baremetal-gpu`,
Metal): `heap_tests::an_image_whose_width_bits_in_dword_1_are_0_is_no_null_descriptor` (a 5x8 image
read as null before). Corpus (tmi-agent, 21,600): 0 newly translated, 0 regressed, 2,739 outputs
changed (94 compute, 589 pixel, 2,056 vertex), each a program whose rebuilt dword 1 is tested
against 0.

**A size-only waterfall loop over a shifted heap index.** Many world compute programs (light and
volume passes) size a 1D image in one waterfall loop and read it in a second: each loop reads the
first lane's heap index (`v_readfirstlane_b32`), shifts it left by 5 to the byte offset of whole
descriptors (`s_lshl_b32 s, s, 5`) and loads the descriptor at that offset, the sizing loop only
its first four dwords. A load read only as data takes its view kind from another load of the
same descriptor; the two were the same only when the offset was the first-lane read itself, so
the sizing load fell to the view-address table, which holds no dword 2 or 3 for a four-dword
load, and the program was refused ("a descriptor read only as data", 705 compute programs). Two
offsets are now the same also when each is the first-lane read of one VGPR value shifted left by
one constant: every lane of both loops then names the same heap entry. Test:
`lower::tests::a_waterfall_loop_that_sizes_by_a_shifted_index_takes_the_kind_of_the_sampled_one`.
Corpus against the null-test commit: 358 newly translated (355 compute, 3 pixel), 0 regressed, 6
compute outputs changed (sizes now from the view itself, not the view-address table), 350 refused
for another reason (153 "a lane-mask join of an untracked mask: data, at a join of several
edges", 93 "a lane mask holding lanes elsewhere read as data: a program input", 74 "an image's
dwords N to N", 28 "a value the translation could not make", 2 others). Of the windowed world
run's 677 dropped compute dispatches a frame (20261127-235056), the 85 programs now translated
made 181.

**What the host reports as a null image's size.** A texture entry of a resource heap that no
view was written to is the zeroed entry the backend made the heap with (`create_heap`), as is
one whose texture was released or evicted (`clear_entry`); a size query of it reads 0 by 0 on
Metal, which is what the null test above takes for a null view. A view of no resource
(`create_srv` with a null resource, D3D12's null descriptor) used to leave the entry as it was,
so a size query read the size of the texture shown there before; `NativeHost::mirror` now clears
the entry for it. Test (Metal): `heap_tests::a_texture_entry_never_written_or_null_has_size_0`
(0 by 0 never written, 5 by 8 for a view, 0 by 0 again after a null view; the last refused to
mirror before). Still not 0: a record the title zeroes with plain stores keeps its old entry
(as for buffers, see the stride table), so a size query there reads the old view's size.

**Descriptors spilled on several paths.** The console compiler spills descriptor dwords to lanes
of a VGPR (`v_writelane_b32`) and reads them back (`v_readlane_b32`) after joins where the arms
spilled different descriptors to the same lanes (a register allocator's spill slots: one VGPR
holds hundreds). `restored` takes a read-back only when every edge brings one SGPR value, so
these were "a descriptor neither loaded nor built" (305 compute programs, 111 of the world's,
210 dispatches a frame). `Tracer::phi` now takes a read-back whose VGPR, past writes to other
lanes, is a phi (`spill_phi`) as a phi of that block too: on each edge the dword is the SGPR
written to that lane on the edge's path (`slot`; a further join must agree on it, else "a
spilled descriptor joined twice"), and the descriptor is classified per edge as for SGPR phis,
which lowering then joins as a heap index at the join. Not a guess: `v_writelane_b32` writes the
lane whatever EXEC is and `v_readlane_b32` reads it, so the dword read back is the SGPR the path
taken spilled there, as for SGPR joins. Tests:
`lower::tests::a_descriptor_spilled_on_two_paths_is_the_one_of_the_path_taken` (refused without
the rule) and `a_descriptor_spilled_on_only_one_path_stays_refused`. Corpus against the
shifted-index commit: 4 vertex programs newly translated, 0 regressed, 0 outputs changed, and
the 305 compute programs now stop later: 123 "an image's dwords N to N", 114 "a lane mask
holding lanes elsewhere read as data: a program input", 65 "a buffer's dword 1", 3 "a register
joining a lane mask and data".

**Spilled dwords the host has no value for.** World compute programs that size an image from its
descriptor (so `Lower::descriptor_data` rebuilds dwords 1-4) also spill the whole descriptor to
VGPR lanes and reload it before the image instruction. Dwords 5-7 (and a buffer's address) have
no host value, so the `v_writelane_b32` of them failed and took the whole spill VGPR, read for
its other lanes, with it: refused as "an image's dwords 5 to 7". The lane now keeps its old value
when nothing reads it but `v_readlane_b32` that the structure pass restores to the spilled SGPR
(`Lower::spill_of_missing`: through joins and writes of other lanes; any other read of the VGPR,
a per-lane copy say, keeps the refusal), and such a reload is that SGPR, still with no value, so
reading it as data stays refused and only the image instruction (whose descriptor the host binds)
uses it. Tests: `lower::tests::a_descriptor_dword_with_no_host_value_spilled_and_restored_is_no_data_read`
(refused without the rule) and `a_descriptor_dword_with_no_host_value_spilled_and_read_per_lane_stays_refused`.

**Null tests of image dword 1.** Before it sizes an image from its descriptor the console
compiler tests dword 1 against 0 (`s_cmp_eq_i32 d1, 0; s_cselect_b32 size, 0, size`): a null
descriptor is all zeros, and a view's dword 1 is never 0, since its format field (bits 20-28) is
nonzero for every image format (RDNA2 `IMG_FORMAT` 0 is invalid). The rebuilt dword 1 of
`Lower::descriptor_data` held only the width bits (30-31, width - 1), so a view of width 4k + 1
read as null and was sized 0, and a null view (host size 0) read as one of width 65,536. When the
code tests the dword against 0 and otherwise reads only its width bits (`s_bfe_u32` or
`s_lshr_b32` from bit 30) or passes it to an image instruction as the descriptor, and no join
takes it (`Lower::width_bits_or_null_test`), dword 1 is now 0 for a view of size 0 and has
format bit 20 set otherwise: exact for such code, which sees no other bit. Anything else that
reads it keeps the old dword. The view-address table path (`view_addresses`, a size read with no
use of the view) is unchanged. Test (`baremetal-gpu`, Metal):
`heap_tests::an_image_whose_width_bits_in_dword_1_are_0_is_no_null_descriptor` (a 5x8 image
read as null before). Corpus (tmi-agent, 21,600): 0 newly translated, 0 regressed, 2,739 outputs
changed (94 compute, 589 pixel, 2,056 vertex), each a program whose rebuilt dword 1 is tested
against 0.

**A size-only waterfall loop over a shifted heap index.** Many world compute programs (light and
volume passes) size a 1D image in one waterfall loop and read it in a second: each loop reads the
first lane's heap index (`v_readfirstlane_b32`), shifts it left by 5 to the byte offset of whole
descriptors (`s_lshl_b32 s, s, 5`) and loads the descriptor at that offset, the sizing loop only
its first four dwords. A load read only as data takes its view kind from another load of the
same descriptor; the two were the same only when the offset was the first-lane read itself, so
the sizing load fell to the view-address table, which holds no dword 2 or 3 for a four-dword
load, and the program was refused ("a descriptor read only as data", 705 compute programs). Two
offsets are now the same also when each is the first-lane read of one VGPR value shifted left by
one constant: every lane of both loops then names the same heap entry. Test:
`lower::tests::a_waterfall_loop_that_sizes_by_a_shifted_index_takes_the_kind_of_the_sampled_one`.
Corpus against the null-test commit: 358 newly translated (355 compute, 3 pixel), 0 regressed, 6
compute outputs changed (sizes now from the view itself, not the view-address table), 350 refused
for another reason (153 "a lane-mask join of an untracked mask: data, at a join of several
edges", 93 "a lane mask holding lanes elsewhere read as data: a program input", 74 "an image's
dwords N to N", 28 "a value the translation could not make", 2 others). Of the windowed world
run's 677 dropped compute dispatches a frame (20261127-235056), the 85 programs now translated
made 181.

## The title's wall meshes over Metal's 32 KiB limit (#3)

The interior walls of the first story scene (issue #3) are mesh programs whose outputs, as
linked, are over Metal's 32 KiB limit (fitted as native-host.md's mesh section says). On a tree that
checked each mesh program's size before linking it (`lit-world/base-3`) they were refused,
and the walls had holes. Linked and fitted (our dump of 6,685 mesh programs and the 341 pairs
our run logs name: 330 fit as linked, 9 reordered, 2 split, none over the limit), they are:
`1c451759513efb4c` with pixel program `43fba4644854c38e` (38,400 bytes as linked) and with
`64d9a8c65c927eaf` (36,864), each split into four passes of 124 vertices (32,736 and 32,240
bytes a pass: 264 and 260 bytes a vertex, four clip distances kept); `a9184e594aae6932` and
`b68376181e9c8b2f` (33,792 each) are reordered to 29,696 and 28,160. A split pass is 32 bytes
under the limit, so the measure must be exact on the title's programs as well as ours:
`baremetal-gpu` `mesh_tests::title_pairs::the_titles_mesh_programs_over_metals_limit_are_built_once_fitted`
links and fits these pairs, checks that every pass is within the limit and keeps its clip
distances, and has Metal build each pipeline with all its passes. It runs on your own dump of
the title's containers (`BAREMETAL_TITLE_SHADERS=<folder>` of `<stage>_<hash>.bin`; other pairs
with `BAREMETAL_TITLE_MESH_PAIRS=<file>`, one `mesh pixel` pair of hashes a line). It is skipped
without the folder or the converter, and fails if the folder holds none of the pairs.

## HDR coverage in the pass trace (#67)

With `BAREMETAL_TRACE_PASSES`, `PASSTEX` reports two RGB coverage counts for DXGI formats 2, 10,
24 and 26. `finite_nonzero_texels` counts texels with all RGB channels finite and at least one
nonzero. `nonfinite_texels` counts texels with any NaN or infinity in RGB. Both counts cover the
whole readback, including every dumped slice. This separates useful RGB coverage from invalid
values when comparing lighting inputs. The existing `nonzero` ratio counts any nonzero raw byte,
including alpha, and `notfinite` counts individual RGB channels.
