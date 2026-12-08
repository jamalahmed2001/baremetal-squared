# Native textures and descriptors

Frozen notes from the [native host diary](native-host.md) and its [continuation](native-host-2.md).

## Descriptors changed after loading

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

## Heap buffer views not linear in one pool (#258)

A buffer view in a descriptor heap is written as a view of the pool buffer that holds its range
(`NativeHost::mirror`, through `PoolTable::resolve`), which needs the range to be one linear run
of one pool. The title maps its physical pages one 64 KiB page at a time, often in descending pool
order, so a large buffer is seldom one run. Such a view used to be written as the null view, and
the shader read zeros through it (the "a descriptor was not mirrored ... is not in a mapped pool"
lines, about 500 to 3,000 a run).

The culling shaders of the world's G-buffer read their instances that way. With
a local diagnostic on culler `ff826810673a0198`, its root constants
`[32, 17]` name heap entry 17, a buffer of 182,452,224 bytes (174 MB) the title had filled (a third
of its first 64 KiB non-zero). The host nulled it, so the culler read all-zero instances. Heap entry
9936 (52 MB) was nulled too.

Title memory is mapped at its own addresses in this process. A view whose range the title maps
without a gap, but not as one run of a pool, now wraps those addresses (`NativeHost::title_alias`:
the backend's `wrap_title_memory` over whole 16 KiB host pages, the alignment the no-copy wrap
needs). The wrap is an allocation the heap entry names, so it is resident as the pool buffers are,
with residency sets or by per-encoder naming (`heap_entry`). A wrap is reused while the mappings
under it are the same (`PoolTable::signature`, a hash of the mappings the range crosses), made
again when they change. Every wrap a heap entry shows stays in that cache, with 64 others at most,
and the wraps over a released pool's pages are dropped from it (the heap entries that show one keep
it alive themselves). Dropping the whole cache at each pool release, as the first version did, made
a new wrap of the same range each time the entry was mirrored again, while the old ones stayed
alive in heap entries and work in flight: in the 80 s after the world loaded, the 174 MiB view was
wrapped 5 times with the same signature, the 50 MiB one 10 times and a 24 MiB one 17 times (the
log stops at 32), and that run ended in GPU timeouts and an out-of-memory error. A view with a real gap (part of its range not
mapped) stays the null view, logged at info level (`a buffer view over title memory with a gap
stays the null view`, first 64). Test: `tests::a_buffer_view_across_title_pages_out_of_pool_order_reads_the_title_mapping`.
Two title pages, mapped for real at a title address from pool pages 2 then 1, hold 64 words across
the page boundary. A compute shader reads them through a heap view: it now gets them, and was
refused the view before.

When the GPU observer holds a released pool, XMem places its mapping in the held-pool table
before notifying the observer (#528). If the GPU has already finished with the pool, its
acknowledgement can remove the mapping as soon as the notification arrives. Recording the hold
after notification could leave an acknowledged pool mapped for the rest of the run.

What a wrap costs: it shows the title's own physical pages, so it adds no memory to the process
and takes no process address space (Metal gives it a GPU address range of its size). Measured on a
174 MiB view of title pages mapped in descending pool order (a local test): the process footprint
(`phys_footprint`) stayed at 241 MiB through the wrap and two dispatches that read through it.
Metal's `currentAllocatedSize` counts the wrap once more (+174 MiB), as it counts each pool buffer
over the same pages. In game (M5 Pro, Series S), each large wrap is logged with both numbers
before and after (`a large buffer view wraps the title's own pages`, views from 16 MiB, first 32):
the 174 MiB view (entry 17) at +4 s, footprint 769,473,040 bytes before and after, Metal's count
+182,452,224; the 50 MiB view (entry 9936) at +29 s, footprint 4,156,533,456 before and after,
Metal's count +52,428,800.

What a wrap reads once the title changes its pages: the no-copy wrap keeps the physical pages it
was made over. After the title maps other pool pages at those addresses, or unmaps them, the GPU
still reads and writes the old pages through it, with no fault and no zeros (M5 Pro, macOS 27).
So the host follows the title's pages (`NativeHost::follow_title_pages`): at each submission, if the
pool table changed since it last looked (one comparison otherwise), every heap entry that shows a
wrap, or that was left null for a gap, is mirrored again when the signature of the mappings under
it has changed (`NativeHeap::title_views` keeps each one's range and signature). A remapped range
gets a new wrap, a range with a page unmapped becomes the null view, and a gap the title maps later
is wrapped then (logged: `a heap buffer view's title pages changed: mirrored again`, the first 64
of views from 16 MiB and of smaller ones each). An entry the title has since filled with another
record (plain stores) is dropped from the list. It
matters for entries a shader loads from the heap itself, which no bound table brings back to
`remirror_tables` (the cullers' entry 17), and for an entry the title writes once while it keeps
mapping pages into the range (Ketan-Kapse's fork saw that, #258). Here the title does not remap
entry 17: in a 300 s world run its signature was the same at the 1st, 10th, 100th and 1,000th look
(`following the title's pages under heap buffer views`, logged at those looks with the views from
16 MiB; pool-table generation 6,742 to 321,276), and each of the three large views was wrapped once.
The pool table changed about 2,600 times a second in that run, so a look runs at most once per
submission. The title copies one view into many entries (54 copies of the 174 MiB view, 12 of the 50
MiB one at the 1,000th look), so a look walks the pool table once for each distinct range, not
once an entry: a look like that one took 2.7-3.1 ms with the pool table locked, and 60-90 us now
(about 12 looks a second in that run; measured by `memory::signature_timing`, an ignored test run
by hand). Tests: `tests::copies_of_a_wrapped_view_are_followed_with_one_walk`;
`tests::a_wrapped_view_follows_title_pages_remapped_or_unmapped_under_it` maps a view's second
page to another pool page, then unmaps it: the view reads the new page, then zeros. Without the
step it read the old page both times. Limits: work submitted before the change still reads the old
pages; a range partly unmapped reads zeros as a whole, where a reserved resource reads zeros only
at its unmapped tiles (marked shortcut in `title_alias`).

A view one pool run holds is followed the same way (2026-11-28). Its heap entry points into the
pool's buffer at the pages the title had under the view when the entry was written. The title frees
memory and takes it again at the same addresses, with other pool pages under them, and writes the
same record for its view (a view of memory without a resource object is its address and
description, nothing else), so `remirror_tables` left the entry alone and `mirror` had dropped it
from `title_views`: shaders read whatever the old pages held by then, and wrote into it. Measured in
300 s world runs with the Series S profile: 2,048 such views moved in their pool under the same
title address in one run (112-byte views at heap entries 28,000 to 36,000, about 1,000 of them at
once); in another, a check of the bound tables' entries at each draw and dispatch found the host
entry pointing away from its view's memory more than 1,000 times (a 1,872-byte view whose memory
had gone from one pool address to another, for one), and 3 times with the views followed (an
unordered view of 793,296 bytes whose own address had changed under the same record: not this, and
not explained). Buffers that held foreign data were how it showed: the records of indirect
dispatches read as millions of groups (`ExecuteIndirect on the native host`). Following the views
does not stop those records: headless, none was past the limits in three runs with the views
followed (0 to 43 a run in seven without), but a windowed run of the same build had 15. Cost: the title's tables
advance through its heap and the entries behind them stay followed, 572,863 views after 300 s, and
a look walks the pool table once for each distinct range: 4.7 ms a look on average over 1,000
looks (1.6 % of the run; frames in 300 s 2,331 and 2,441, against 2,304 to 2,368 before).
shortcut: every followed view's range is walked at each look; keep the title ranges the pool table
changed since the last look and walk only the views over those if the looks get slow.
On this branch the quick mirror of a plain buffer view follows such a view too: it takes the
signature kept with the pool mapping it resolved (one walk a mapping and pool-table generation,
`NativeHost::resolve_pool_followed`), which is the view's own where its 16 KiB pages are all in
that mapping. A view shown through a span is followed by `refresh_spans`, not here.
`BAREMETAL_FOLLOW_POOL_VIEWS=0` turns the following off. Test (CPU):
`mirror_tests::a_pool_run_view_is_followed_by_the_quick_and_the_general_mirror_alike`.
Test: `tests::a_view_one_pool_run_holds_follows_title_pages_remapped_under_it` (a read through a
view whose page the title mapped from another pool page, then a store: it went to the old pool page
before).

In game, the G-buffer's mesh records stayed zero after the GPU ran the frame with this change
alone, as read from the CPU (a read the reset pass makes meaningless, #258). With #253 and the
view-stride table (#264) as well, the G-buffer's targets are 11 to 15 % covered in a warm world
run, against 0 to 8 % before.

## View addresses on the native host (#306)

A shader that reads a buffer view's title address from its descriptor (dwords 0-1, the start of a
BVH walk), or a texture view's size fields, gets them from the view addresses, the translator's
root SRV `t1` of the memory space (`baremetal_shader::emit`, "View addresses"; `HostShader::
view_addresses`). The native host bound no such table and refused every such program ("needs view
addresses or write marks"; write marks stay refused, as "needs write marks"). Each resource heap now
has one (`NativeHost::view_addresses`, `NativeHeap::addresses`): four dwords per title entry, a
buffer view's title address (dword 0, and the low 16 bits of dword 1; its stride, record count and
type word since, below), a texture view's size fields
(`descriptor::texture_words`, the D3D12 path's, now shared), zeros for anything else. It is made
the first time a shader reads it, from the heap's records as they are then, and kept current by
every mirrored write (`NativeHost::mirror`). It follows the page table in the argument buffer
(`Binding::view_addresses`). Cost: 16 bytes an entry of each resource heap a shader reads it
through (16 MiB for 2^20 entries), made only for those heaps. shortcut: an entry the title copies
as bytes outside a bound table keeps its old words until it is mirrored, as for the view-stride
table. Measured offline (27 November): the 7 compute programs of the boot-dumped corpus that #304
lets translate but the host refused for view addresses now make their Metal pipelines (not run;
six walk title memory from a view's address, one reads the heap only). In the all-shaders boot set
(4,921 containers) 44 translated programs read the table: 42 compute, 2 pixel, no vertex. Test:
`heap_tests::a_compute_shader_reads_title_memory_at_a_heap_views_address` (a raw SRV's address read
from its descriptor, the word there stored to the output; refused before, and with only the
refusal lifted the converter refused the pipeline: "Resource SRV in space 2 register 1 ... is not
referenced by the root signature").

A shader can need both per-heap tables: the view-stride table (#264) and the view addresses. The
argument buffer then holds, in order:
1. the user-data block;
2. the root views, the stride table among them (root SRV 255 of the root-view space);
3. the page table (`t0` of the memory space);
4. the view addresses (`t1`).

`Binding::layout` gives the converter that order, and `NativeHost::translated_args`,
`memory_args` and `view_address_args` fill the buffer in that same order. Test:
`heap_tests::a_compute_shader_reads_both_the_view_strides_and_the_view_addresses`. Its compute
program stores through a buffer it takes from the heap itself, and loads the word at an SRV's
title address. Swapping the two memory-space tables, in the layout or in the fill, makes it read
a decoy view's word instead.

The table gives every field it doesn't hold as 0. The translator refuses a program that can see a
bit of one of them, rather than let it read 0 (`Lower::view_addresses`, `Lower::seen_bits`).
Refused fields:
- a buffer's stride and swizzle (dword 1 bits 16-31) and its dwords 2-3;
- an image's base address, minimum level and format (dword 0, dword 1 bits 0-29);
- an image's dword 2 bits 30-31, its tiling (dword 3 bits 20-27) and its dwords 4-7.

The message is "a view address field the table gives as 0: " and the field.

The bits a program can see are followed through its readers:
- `s_and_b32` intersects the observable result with its constant mask, including a mask
  held in an SGPR by up to four `s_mov_b32` definitions;
- `s_pack_ll_b32_b16` keeps the low half;
- scalar moves, bitwise AND/OR, 32-bit logical shifts and unsigned bit-field extraction
  propagate the result's observed bits back to the source, four readers deep;
- a live SCC zero test observes all surviving result bits, even if later data masks discard
  them; 64-bit right shifts of the high dword retain the existing SCC-unread restriction;
- any other reader, or a phi, conservatively sees every bit.

This includes size queries written as shifts and extractions, without treating the discarded
address/format bits as reads. It does not authorize any additional table fields.

Measured offline (27 November, the 4,921-container all-shaders boot set, main 465db23b + #304):
- 44 translated programs read the table: 42 compute, 2 pixel, no vertex.
- 40 of them read a buffer's dword 1. 23 keep its low 16 bits with `s_and_b32`, 12 pack them with
  `s_pack_ll_b32_b16`, and 5 shift the address pair right with `s_lshr_b64` before masking.
- None reads an image's dwords through the table.
- With the check, all 44 still translate:
  - 40 have the same output;
  - 3 no longer load a dword whose readers are never lowered;
  - 1 is changed only in its refusal message.
- 11 programs that were already refused now name the field (10 a buffer's stride or swizzle, 1 its
  record count or format).

Test: `gfx_refusal_tests::view_address_fields_the_table_gives_as_0_are_refused`. It runs one
refusal per field class, plus accepted reads of a buffer's address (whole dword 0, dword 1 masked
to 16 bits, or shifted with `s_lshr_b64` and masked) and of an image's size fields. Without the
check, a read of a buffer's whole dword 1 translated.

shortcut: the kind of view is the load's (eight dwords at a whole descriptor are an image), and the
swizzle reads as the identity.

**A buffer's stride, record count and type word (27 November).** The view addresses now hold the
first three dwords of the console's buffer descriptor and a nominal fourth, and the translator's
per-dword masks (`seen_bits`) take a buffer's dword 1 bits 0-29 and dwords 0, 2 and 3 as held
(`descriptors::buffer_words`): the base address (dword 0, dword 1 bits 0-15), the stride (dword 1
bits 16-29: the element size, 0 for a raw view), `NUM_RECORDS` (dword 2: elements, or bytes for a
raw view) and dword 3 (identity channel selects, a 32-bit float format, RESOURCE_LEVEL 1, OOB_SELECT
3 for a raw view or 0),. The
console compiler reads these to size a loop (`GetDimensions`) or to make a raw view of a structured
one: keep dword 0, clear dword 1's stride (`and 0xc000ffff`), multiply the record count by the stride
for the size in bytes, and set OOB_SELECT to raw in dword 3 (`and 0xcfffffff`, `or 0x30000000`).
Programs doing either were refused, "a descriptor read only as data". Guesses, marked in the code:
the console's driver writes a structured view's stride and element count, a typed view's element
size and count, and a raw view's stride 0 and size in bytes; dword 3's format field is not the
view's own (programs read it to rebuild a descriptor, not to choose a format). Measured on a corpus
of the 19,173 shaders one run registered (Series S, through the story load), against main
b998bb65: 53 more translate (52 vertex, 1 compute: reads of a buffer's record count), 0 regress, 54
that translated before change output (they load a buffer descriptor's dwords 2-3, now read from the
view addresses, and leave them unused). A buffer's swizzle bits (dword 1 bits 30-31) stay refused:
four dwords at a per-lane heap index can be a texture's first four (#407), whose dword 1 the table
holds as the width's low bits only, so a test of the whole dword against 0 would take a texture of
some widths for a null view. Tests: `descriptors::tests::buffer_views_give_the_console_descriptor_words`,
`gfx_refusal_tests::a_buffer_descriptors_record_count_and_type_word_read_as_numbers_translate`.

## Descriptor dwords read as data

The console compiler computes sizes from descriptor bits instead of querying them; those fields
are rebuilt from the host view (`Lower::descriptor_data`). Other dwords have no host value and
were refused as "a descriptor's address or format read as data". That text is now followed by a
colon and the dword: "a buffer's base address (dword 0)", "a buffer's dword 1 (address high
bits, stride, swizzle)", "a buffer's dword 3 (format and type)" (now served, see
docs/native-host-2.md, issue #1), "an image's base address (dword
0)", "an image's dwords 5 to 7" or "a dword outside the descriptor". Nothing is lowered: the
native Metal host serves view addresses (see "View addresses on the native host") but no formats, and would have to first.
`pipeline::pieces_tests::the_host_refuses_a_descriptor_dword_read_as_data_naming_it`
(`baremetal-gpu`) checks the refusal on the native host's own path: the container made from the
title's pieces, the host's options. The story-load log of issue #110 (Series S) has three
compute programs refused with the old message.

## Depth-stencil textures are not watched or uploaded from CPU memory

Depth and depth-stencil textures (`Format::D32Float`, `Format::D32FloatS8`, `Format::D16Unorm`,
including placed or typeless depth resources such as DXGI formats `19`/`20`/`45` and `118..=120`)
are GPU targets whose CPU tile layout in `resource::native_info` describes plane 0 alone (4 or
2 bytes per texel), whereas Metal backs combined depth-stencil formats as `MTLPixelFormat(260)`
(`Depth32Float_Stencil8`, 8 bytes per texel). Watching or uploading CPU memory for those textures
previously caused `baremetal_metal::gfx: upload_texture skipped: D32FloatS8` warnings in
`transfer_fits` (`row_pitch` smaller than Metal's combined depth-stencil row bytes) and wasted
CPU hashing/detiling work. `Title::realize` and `Title::sync_keys` now exclude `desc.format.is_depth()`
from `watch`, `BAREMETAL_MAGENTA`, `unloaded`, and CPU detile/upload (test: `baremetal-gpu`
`native::texture_tests::depth_textures_are_not_watched_or_uploaded_from_cpu_memory`).

## Depth textures compute writes: colour twins (#258)

The tiled light draws test equal against a 1280x720 depth target of DXGI format 118, the console's `D16_UNORM_S8_UINT` (119 and 120 are its `R16_UNORM_X8` and `X16_G8_UINT` reads; the host keeps it as 32-bit float depth with stencil). Compute programs write that material depth through unordered views: `R16_UNORM` views of its depth plane and `R8_UINT` views of its stencil plane (`BAREMETAL_TRACE_TARGETS=1` lists it among the UAVs of `f0c91b4d2578f5bf`, 160x90 groups, `570f1473f4641b30` and `bad01f53f53248e5`). A colour view of a depth texture is the depth texture itself (`create_texture_view` keeps its own format), so compute wrote the depth texture directly. Metal does not support shader writes to a depth texture, and on an M4 Pro the result is this: a blit copy of the depth plane reads what compute wrote, but a later render pass's depth test does not see it. A full-screen draw tested `LessEqual` against compute-written depths failed at every pixel, where it should have passed at 10 of 16 columns (the test below, run on main).

Now a depth texture gets a colour twin (`TexDim::D2` or `TexDim::D2Array`, with all of its host mip levels and array slices) at the first unordered view of its depth plane, whether object or placed (`NativeHost::depth_twin`; `BAREMETAL_DEPTH_TWINS=0` turns it off): `R16Unorm` for a 16-bit depth texture (the shadow maps, DXGI 53 as a depth target), `R32Float` for a 32-bit one. An `R16_UNORM` view of a 32-bit depth plane writes the twin as 32-bit floats, and depth-plane shader views (including DXGI 21 `R32_FLOAT_X8X24_TYPELESS`, console 119 `R16_UNORM_X8_TYPELESS` mapped to 21, and DXGI 46 `R24_UNORM_X8_TYPELESS`) read the twin too; entries mirrored before the twin existed (including bindless entries outside `Root::Table` spans and placed-view aliases sharing the same host texture) are re-mirrored onto the twin immediately. The newer contents (`Depth`, `Twin` or `Both`) move between the two where the use changes (`NativeHost::twin_copies`), as baremetal's `twin.rs` does on the D3D12 path: into the twin before a compute pass (`Twin`) or a render pass that may sample it (`Both`), and into the depth texture before a render pass whose depth target it is (`Depth`) or a copy to or from it (`Depth` when written, `Both` when only read). Each copy transfers every `(slice, mip)` subresource once per change through the twin's staging buffer (`DepthFromDepthStencil`). A depth clear makes the depth texture the newer side without a copy; a stencil-only clear leaves the depth plane's side unchanged.

Guesses:
* The title writes `k / 65535` through an `R16_UNORM` view of the 32-bit plane, the very float its draws rasterise for that depth. baremetal's D3D12 path converts `k` to `k * 0x37800080`; the host writes the float the shader stores.
* The stencil plane's unordered views (`R8_UINT`) still reach nothing.

Cost: one twin and one buffer of its size for each depth texture compute writes. One world run made 108 twins: the material depth, 3 other depth targets of 1280x720 to 1920x1080, and 104 shadow maps of 512x384 to 1536x1536. Had they all been alive at once, that would be about 97 MB of twins and as much in buffers.

Measured on one Mac (M4 Pro, 48 GB, Series S, warm cache), on a working branch (main of 27 November morning, plus a placed-view alias like the one main has now, and other changes of ours), not on this main:
* Before the twin of the material depth (r162), the prologue's window scene was washed out: in the screen captures from 199 s to 423 s, the mean luminance was 164 to 174 of 255, and no pixel was dark (below 16). With it (r163, r164), the scene was lit at sunset, close to the Wine route's picture of the same scene: a mean of 26 to 29, with 67 to 72% of pixels dark. We did not measure why the scene was washed out without the twin; the light draws then tested against a depth plane compute had not written.
* With twins both ways (r164): 480 s with no GPU error, 1.8 to 1.9 world frames a second.

Tests: `tests::a_draw_tests_against_the_depth_compute_wrote_through_an_unordered_view` (needs the Shader Converter: in one list, a depth clear, a `tex_fill` dispatch that writes x / 255 through an `R32_FLOAT` unordered view of a `D32_FLOAT` texture, then a full-screen draw at depth 0.02 tested `LessEqual`; it passes at columns 6 and up, and on main it passes nowhere), `texture_tests::an_unordered_view_of_a_depth_texture_writes_a_colour_twin`, and `texture_tests::a_depth_twin_and_its_depth_plane_hold_the_same_texels` (DXGI 118 and a 16-bit depth texture: what the twin holds goes into the depth plane and back bit for bit).

## Texture copies on the native Metal host

`CopyResource` between textures and `CopyTextureRegion` (subresource-to-subresource, buffer
footprint-to-subresource, and subresource-to-buffer footprint) now record `BlitOp::CopyTexture`,
`BlitOp::CopyBufferToTexture`, and `BlitOp::CopyTextureToBuffer` on `Pass::Blit` and encode them
into `MTLBlitCommandEncoder` in order with adjacent GPU work (format casting via
`newTextureViewWithPixelFormat` where formats differ within a castable family; depth/stencil and
`B4G4R4A4_UNORM` buffer transfers still fall back to `dropped_op` rather than tripping Metal
validation). Previously all texture copy calls incremented `texture_copies` (`DROPPED_KINDS[3]`)
and left destination textures empty (tests: `baremetal-metal`
`texture_blit_ops_copy_between_textures_and_buffers` and `baremetal-gpu`
`native::texture_tests::copy_resource_and_copy_texture_region_run_on_the_gpu`).

What the world needs on top of that (`fix/texture-copies-port`):

* **Formats no view joins** but D3D12 copies between go through a scratch buffer of the host's
  own, texture to buffer to texture: plain texels against compressed blocks of the same byte size
  (one texel a 4x4 block; the world copies `R32G32B32A32_UINT` into BC3 and `R32G32_UINT` into
  BC1, a GPU encoder's output), and a depth plane against a plain 4-byte format
  (`baremetal_metal::gfx::direct_copy` decides; the region given is in source texels, the
  destination's is scaled). The checks sit in `glue::copy_formats` and `glue::dest_size` too, so a
  copy the host cannot do is refused at record time and counted, not skipped silently by the
  encoder.
* **Depth and stencil to and from buffer rows.** A `D32FloatS8` texture moves its 4-byte depth
  plane (`MTLBlitOptionDepthFromDepthStencil`); `D32Float` and `D16Unorm` copy as they are. A
  footprint naming both planes in one element (`D32_FLOAT_S8X24`) is still refused; the rows of
  a depth plane come as `R32_TYPELESS` and the like. Rows and texture must have texels of one
  size (`glue::rows_match`).
* **`ResolveSubresource`.** Host textures have one sample, so a resolve copies what both
  subresources hold (the console clips a larger source to the destination, as the D3D12 host
  does).
* **The destination is the GPU's** (`Title::gpu_written`), as a render target's is: the CPU-side
  sync (`sync_keys`, fed by the scanner and the hot and blank probes) never fills it from title
  memory again, which holds none of what the copy wrote. A sampled texture not uploaded yet still
  takes its first upload at that submission, before the copy runs, so a region copy keeps the
  rest. Guess, marked in `textures.rs`: a title does not refill a copy's destination from the CPU
  later; if one does, that write is not seen.
* **Counters.** "native draws so far" has `copies_recorded` next to `texture_copies` (refused);
  with `BAREMETAL_TRACE_TARGETS=1` the frame line has `copies=` (since the last present) and each
  kind is logged once ("a texture copy (first of its kind)"). A refused copy warns once per
  operation and pair of title formats ("a texture copy refused (first of this kind)").

Tests (`baremetal-gpu`, `native::texture_tests`, each failing before): `copy_resource_copies_a_texture_on_the_gpu`
(and its destination keeps the copy when its title memory changes),
`copy_texture_region_moves_plain_texels_into_compressed_blocks`,
`resolve_subresource_copies_what_both_hold`, `depth_stencil_rows_go_in_and_out_as_the_depth_plane`.

## Depth textures written through unordered access: the writable twin (native host)

The title writes some depth textures from compute shaders and then uses them as depth: its
material depth (`tiled_lighting:CS_GenerateMaterialMasks` stores `float(material) * 0x37800080`
per texel into the depth plane of a 16-bit depth with stencil texture, console format 118, and
the tiled lighting draws - `VS_TiledLighting` with one `TL_PS_PBR_MATERIAL_*` pixel shader per
material - rasterise at that same depth with the test EQUAL and no depth write, into the HDR
target), its shadow-map copies (`shadowSmartBlit:CS_DepthCopy`, 16-bit depth) and its upscaled
depth (`postfx:CS_DepthUpscale`, 32-bit). Metal's depth textures take no shader writes, so on the
native host those stores were lost: the material depth stayed as cleared, no lighting draw passed
its depth test, and the HDR target held emissive pixels only (a black window with a full
G-buffer). The D3D12 host has had the fix since decision 0007 (`crates/baremetal-gpu/src/twin.rs`);
`native/twin.rs` is the same design on the native host:

- `Textures::realize` tells the host which textures are depth (`NativeHost::register_depth`).
- The first unordered access view of one (`NativeHost::mirror`, `twin_plane`) makes its twin: a
  colour texture per plane (depth, then stencil), and the view's heap entry shows the plane the
  view names (word 3 of a 2D view) instead of the depth texture.
- At submission (`NativeHost::twin_copies_before`) each command's uses are found: the depth
  side as its depth target, as a texture copy's source or destination, or through a shader
  resource view in a table it binds; the twin side through an unordered access view in one.
  Where the side a command needs is the stale one, a blit pass before it copies each plane
  through a host buffer (`BlitOp::CopyDepthPlane` names the plane of a combined format).
  `twin_copies` in the "native draws so far" line counts them.

Differences from the D3D12 twin, and shortcuts, are listed at the top of `native/twin.rs`: the
twin's depth plane is the host plane's own texel (32-bit floats for console format 118), so a
value stored through a 16-bit view is not rounded to 16 bits; level 0 of slice 0 only; shaders
that index the heap themselves move nothing. Test: `baremetal-gpu`
`native::tests::state_tests::depth_a_compute_shader_writes_is_what_draws_test_equal_against`.

The tiled lighting draws are rectangle lists (topology 17) of a described pipeline whose vertex
shader takes everything from the vertex id, executed indirectly. These measurements preceded
output expansion and showed only half of each tile. See "Described pipeline rectangle-list draws
complete their outputs" for the implementation now awaiting Metal and game verification.

`BAREMETAL_TRACE_FLOW_DRAWS=1` (with `BAREMETAL_TRACE_FLOW`) adds a "flow: draw" line for every
captured draw into a set of targets with an HDR colour target (DXGI 10 or 26): shaders, the
call (an indirect record's values as title memory has them), targets and views, and once per
pipeline its depth, stencil, cull and colour state ("flow: draw pipeline state"); after the
capture, "flow: late draw texture" gives level 0 of up to 400 distinct textures those draws
named, including placed views (share of texels not zero, distinct texels, the OR of all texels,
the largest value of an HDR format). Placed views include their host key in the trace:
`sN.M placed tex 0x<key> at 0x<address> fmt F WxH mip m` (or `uN.M` for unordered access).
Their late statistics follow texture aliases and use the placed format, with the view's
level-0 extent when there is no resource object. The R32_FLOAT-only "flow: late texture" trace
also accepts placed keys; extra mip statistics still require a resource description.

### What the tiled lighting still lacks (state of 2026-11-27)

Found with the flow trace, in order (runs n45 to n47 of the port's notes):

1. The material depth: fixed by the twin above. Its plane then holds 1.0 where there is no
   geometry and `material * 0x37800080` elsewhere, and the 7x4 tile masks
   `tiled_lighting:CS_MaterialTiles` makes from it are filled.
2. The sun: `VS_TiledLighting` draws a material's sunlit pipeline (`TL_PS_PBR_MATERIAL_*`) only
   in tiles where its third mask (R8, 7x4, from `tiled_lighting:CS_ShadowRevealTiles`) is above
   zero, and the `TL_PS_NoDir_*` pipeline where it is zero. That mask is reduced from the sun
   shadow mask (R8, the size of the view), whose only writers seen are the tiled cascade shadow
   shaders (`cascadeshadows_rendering:CS_ShadowRenderTiled*`, fed by
   `cascadeshadows_classify:CS_ShadowUnifiedClearRaster`, `CS_CalcRasterClassificationListCounts`
   and `CS_WriteRasterClassificationResults`). Their thread groups are 16x16 or larger, four or
   more console waves, and the translator refuses them on a 32-lane host ("a cross-lane
   operation between host waves in divergent code"; the D3D12 host's translator refuses the
   same ones, "console wave64 lanes in a group of more than 64 threads"). So the mask stays
   zero: no sunlit pipeline draws anywhere. The title makes no `ClearUnorderedAccessView*` call
   in these frames (those calls are now run, see `glue::clear_unordered`, but were not the
   cause). `BAREMETAL_DEBUG_FILL_INPUT=5741294cf872ffb9:0.95:255` fills the shadow mask with "lit"
   before `CS_ShadowRevealTilesInitial` each frame, to stand in for the refused pass.
3. The no-sun pipelines do draw, and add next to nothing (values around 1e-4 in 0.02% of the
   HDR target): why the ambient and local light they should give is missing is not known.
4. The half-tile coverage observed here now has an implementation fix, pending GPU validation:
   described rectangle variants replay the vertex body for all three IDs, complete the outputs,
   and expand direct and GPU-written indirect draw arguments. See "Described pipeline
   rectangle-list draws complete their outputs". This does not address the missing lighting
   contributions in the other items.

`ClearUnorderedAccessViewUint` / `...Float` on the native host (`glue::clear_unordered`,
`NativeHost::unordered_clear_target`): a texture view's level is cleared as a render pass's
load action if the texture is a render target too, a depth texture's on its twin's plane, a
buffer view is filled when the value is one byte repeated. A texture that is unordered access
alone is not cleared (warned once). Test: `baremetal-gpu`
`native::tests::state_tests::unordered_access_clears_write_the_view`.

`list::tests::unordered_access_clears_have_the_same_slots_in_both_layouts` also checks the
unchanged clear/discard slots in old and new list tables. Its release-build failure at
DiscardResource was a function-address comparison, not a slot mismatch: the native test binary
contained two codegen copies of the empty `ignored_state` function. The assertion now compares
the stored discard entry with the same table's ignored root-signature entry, avoiding a fresh
function-pointer coercion in the test's codegen unit. The runtime tables are unchanged.

More trace switches (all with `BAREMETAL_TRACE_FLOW`): `BAREMETAL_TRACE_FLOW_SNAP=<hash>,...`
copies the first colour target on the GPU after the 1st, 30th, 60th, 90th and 120th captured
indirect draw of a pipeline with one of these stage hashes ("flow: target as the GPU had it";
`BAREMETAL_TRACE_FLOW_SNAP_AT=<n>,<n>,...` names other draws, at most 16, and with pixel shader
hashes the count is of those pipelines' draws alone). Compute hashes instead copy up to four
distinct table UAV textures immediately before and after the first captured dispatch per hash,
including direct, thread-count and indirect dispatches. An indirect execution snapshots its
first recorded dispatch, with any count-buffer decision still made by the GPU. Copies use
level 0 / slice 0, accept at most `1 << 21` texels per texture, and skip depth, block formats
and textures that cannot be copied. Separate blit passes split compute batches in command
order. The late "flow: target as the GPU had it" lines name `before compute <hash> uN.M` and
`after compute <hash> uN.M`, with texel statistics, HDR maximum and grid. A dropped or refused
first dispatch logs "flow: snapshot dispatch was not encoded" with its hash and state instead
(a zero-sized direct dispatch is also reported this way). Compute dispatches do not advance
the draw counter or use `_SNAP_AT`.
`BAREMETAL_TRACE_FLOW_IMAGES=<dir>` (a folder that exists) writes slice 0 of every texture the late
statistics read as a picture, `late_<address>_f<format>_<w>x<h>.ppm`: R9G9B9E5 (also the R32_UINT
objects the title samples as such) and the HDR formats tone-mapped (`v / (1 + v)`, gamma 2),
single channels as grey; textures under 16 texels a side are left out. With it the inputs of the
lighting draws and the outputs of the compute passes named can be looked at, not only counted.
`BAREMETAL_TRACE_FLOW_TEXTURES=<hash>,...` adds every texture those compute shaders name to the
same late statistics, including placed views, sharing the 400-texture cap with draws;
"flow: late twin plane" gives each twin plane (a material depth's most common
values are its material numbers); `BAREMETAL_TRACE_TWIN=1` logs each twin copy and the kind of
command it precedes.

## The opening cutscene's outfit: placed copies that are nulled or late (27 November 2026)

The fault: in the opening cutscene the character's top is the wrong colour, and which wrong
colour depends on `BAREMETAL_COVERED_CLEAR`. NOT FIXED. Runs O1 to O5 (same scene, G-buffer
albedo dumps and window shots). It is a texture fault, not a mesh one: the top has the same cut
and the same pale double seams in the cutscene and at the dormitory window; only the albedo
under the seams differs between runs.

| | covered-clear on (O1; the default) | `=0` (L5, O3, O4, O5) |
|---|---|---|
| cutscene top | exactly black (0, 0, 0) over the whole cloth; a second character's face black too | orange, textured |
| shirt at the window | dark red-brown with the print | orange with the print |
| dormitory walls, bunks | one wall black, bunks white in some views | off-white, blue |

Neither top is what the console shows (the user's word; what it does show is not known here).

What was measured (`BAREMETAL_TRACE_STALE`):

* Exact zero in the albedo is a null heap entry: with covered-clear on, a placed copy another
  placement covers has its entries cleared although the title samples it. The exemptions
  (pairs the title places again) do not catch every such view. The earlier reading that the
  switch gave the cutscene its right outfit was most likely this nulled look.
* Entries do not freeze on a copy replaced at its own address: of 16,196 copies forgotten that
  way in a run (6,904 while an entry showed them) at most 4 stayed shown, by 4 entries; the
  title writes those entries again.
* Live copies follow their memory, but late: the scanner's round over a world's watched copies
  takes 6 to 10 s (1 s in the menu).
* A placed texture's key is its address and description, not the texture. The title's
  allocator gives a freed block to the next texture of the same size, and the description
  placed there is the same key: 67,656 placements of a description whose copy was live in 480 s,
  12,750 of them over other bytes than the copy held. Until the scanner comes round the host
  shows the texture that was in the block before.
* The colour of tinted materials goes through small colour tables (R8G8B8A8 sRGB, 13x1 to
  2051x1, placed in ordinary heap memory) that the title packs on the GPU into 64-wide targets
  (one row an instance; 64x128 and 64x150 in the target dumps).
* The title compresses textures on the GPU while the cutscene starts: `CopyTextureRegion` from
  RGBA32_UINT (and RG32_UINT) textures into BC7 sRGB, BC3 and BC1 ones (the `BAREMETAL_TRACE_TARGETS`
  line "a texture copy (first of its kind)"), the first into BC7 sRGB a second before the
  cutscene's first frames. The destination is a resource object whose host texture is the
  GPU's from then on. NOT CHECKED, the next thing to look at: whether the title samples those
  results through placed views of the same memory. A placed view has a key and a copy of its
  own, filled from title memory, which on the host never receives what the GPU wrote (the
  case `Title::alias_placed` solves for R9G9B9E5 views over R32_UINT objects only): it would
  show what the memory held before, which fits an outfit composed at run time coming out as
  the plain texture.
* The title wrote no shader-resource view with a minimum LOD clamp above 0 in these runs (run
  O2, with upstream's 64288c97 ported for the measurement and taken out again), so that clamp
  is not part of this fault.

What changed: nothing by default. Two things were tried and are behind switches.

* `BAREMETAL_COVERED_CLEAR=0` as the default (upstream's rule: no entry of a view the title may
  sample is cleared; a covered copy stays, filled from title memory, until no entry shows it).
  The albedo is then right wherever it was looked at (shirt orange with the print, bunks and
  frames blue, walls off-white: O2 +125 s, O3 +97 / +108 s), at about 3 GiB more copies
  (10.7 GiB over 4.5 GiB of title memory at +8 min, against 7.6 to 8.3 GiB; GPU "in use" peak
  14.8 GiB against 14.1). TAKEN BACK: on this build all three warm runs with it (O3, O4, O5)
  had 5 failed command buffers ("Caused GPU Hang Error") within four seconds as the opening
  cutscene's first frames were drawn (+93 to +108 s), and the cutscene then stayed on one
  camera for the rest of the run: the prison never came. The same switch ran clean before the
  mesh-fit change (L5) and on a cold cache (O2), and the default ran clean in n87 and with one
  failure in O1. Why the hang comes is not established (more memory in use at that moment is
  the one known difference: 14.1 against 13.0 GiB at +105 s); the first failure follows the
  title's first `CopyTextureRegion` into a BC7 sRGB texture by about a second in O4.
* `Title::placed_again` (from `Title::texture_placed`), only with `BAREMETAL_PLACED_AGAIN=1`: a
  placement of a description whose copy is live compares the copy with memory at once (whole
  up to 64 KiB, by its probe samples above), has it read again at the next submission if the
  bytes differ, and keeps it probed for the next `HOT` submissions. Off by default: it was on
  in O3 and O4 only, together with `BAREMETAL_COVERED_CLEAR=0`, so no run shows what it does to
  the picture on its own; and it writes new contents into host textures that command buffers
  in flight may still use (the safe form gives new contents a new host texture and writes the
  entries again). Test (of the rule, with the switch on):
  `mirror_tests::a_description_placed_again_over_other_bytes_is_read_again_at_once`.
* `BAREMETAL_TRACE_STALE=<seconds>` (above).

Still open besides the outfit: the storage. The copies stand over less than half their size in
title memory (descriptions of one texture at several sizes, placed over each other); sharing
one host texture among the descriptions of one chain would take the cost of keeping covered
copies away.

## Bindless G-buffer and material textures at submission sync (#230)

In the prison-cell scene, objects drawn by G-buffer and character material passes (`111c1918f26146c4`, `a30d2697f0a0f0b7`, `bdf0551e0727b5fb`, `c724e24cf665192f`) were textured in one run or earlier in a run and `(0, 0, 0)` black in G-buffer albedo in another. Tracing post-`execute` bindless heap indices with `BAREMETAL_TRACE_HEAP_DRAWS` across 555 sampled world frames (521,524 bindless texture references) isolated three causes (`bad = 6,803`):

1. **Covered placed copies cleared outside bound tables (`covered = 4,770`):** world G-buffer materials pass bindless resource-heap indices in bound-table constant buffers (`t1.11`, `t1.5`, `t2.0`) and small fragment parameter SRV buffers (`sbuf1.1` = 68 B, `sbuf1.3` = 288 B, e.g. `sbuf1.3+0x11c -> idx=67270`, a 1024x1024 BC7 sRGB blanket/frame texture), outside any `Root::Table` range. Once streaming placed an overlapping view, default-on `BAREMETAL_COVERED_CLEAR` (`Title::give_up_covered`) cleared `ResourceDescriptorHeap[67270]` to null (`cov=true, sh=false`). `BAREMETAL_BAKE_SOURCES` was off by default, ran at draw-recording time (forcing `list_local` fast recording to miss and missing textures covered between recording and `ExecuteCommandLists`), skipped mesh dispatches and draws where `b.ps` was filtered to `None` (`b.ps_heap_access.unbounded == true`), and only scanned root constants and root views.
2. **Stale bindless mirrors (`mir_stale = 1,404`):** `BAREMETAL_REMIRROR` was off by default, `NativeHost::register_texture` drained `NativeHeap::take_gone(key)` before `Title::realize` called `remirror_shown(key)` (so cleared bindless entries were never rewritten when a texture was made again), and creating a depth texture's first writable twin (`NativeHost::twin_plane`, e.g. `sbuf1.1+0x14 -> idx=2441`) bumped `resource_version` without re-mirroring bindless colour SRVs outside bound tables.
3. **Unmirrored CPU-copied heap records (`unmirrored = 310`):** descriptors byte-copied by the title into `ResourceDescriptorHeap` outside bound table spans stayed `mir=none` until visited.

**Fix (`textures/bake.rs`, `textures.rs`, `host.rs`, `glue.rs`, `title.rs`, `list.rs`, `list_local.rs`):**
- `BAREMETAL_BAKE_SOURCES` and `BAREMETAL_REMIRROR` are now on by default (`=0` disables either).
- `Title::keep_heap_draw_sources` runs at submission sync (`HoldSync` in `glue::submit` and `Title::submit`, right beside `keep_named` before `probe_jobs` / `sync_dirty`) over incoming and held segments, leaving `list_local` recording lock-free. It checks `b.heap || b.ps.is_some_and(|p| p.heap) || b.ps_heap_access.is_some_and(|a| a.unbounded)` and scans root constants, `View::Cbv` root views (`<= 4096` B), bound-table `View::Constant` CBVs (`<= 4096` B), and read-only `ps_heap_access.bounded` `StageHeapElem::Table` SRV buffers (`<= 512` B), deduplicating table spans and buffer ranges per submission. Missing, unmirrored, or stale (`mir != "mir=ok"`) mapped texture entries are realized, mirrored, stamped in `Title::heap_read` for 64 submissions, and queued in `Title::unloaded` so their texels upload before the draw encodes. Guess (marked): 32-bit words below `heap.count` in those buffers are treated as candidate indices.
- `NativeHost::register_texture` preserves `gone` via `NativeHeap::gone_of` until `remirror_shown` runs after depth/mip setup, and `NativeHost::execute` flushes `twin_remirror` so bindless depth SRVs follow newly created writable twins.
- **Diagnostics (off unless set):** `BAREMETAL_TRACE_HEAP_DRAWS=<hash>[,<hash>...][,+all]` logs post-`execute` bindless texture state for matching shader hashes and/or a 15-frame summary (`heap draw scan summary (#230)`).
- **Measured (420 s headless Series S runs to the prison cell, M5 Pro):** `covered` fell from `4,770` to `0`, `mir_stale` from `1,404` to `4`, and `111c1918f26146c4` / `a30d2697f0a0f0b7` draw traces went from `830 / 3,833` lines with a covered or stale source to `0 / 3,055` (`15.2 s` total scan time across `1,048,779` heap draws, `0` GPU errors).
- **Tests:** `texture_tests::submission_sync_revives_and_uploads_bindless_textures_from_table_cbvs_and_sbufs`, `mirror_tests::register_texture_keeps_gone_entries_until_remirror_shown_rewrites_them`, `mirror_tests::execute_remirrors_bindless_depth_srv_after_first_twin`.
- **Cost, and the names path (#268 follow-up):** the bake stamps the covered copies it revives heap-read, and `Title::covered` stayed non-empty, so `names_wanted()` sent every submission down the names path (materialized segments and `keep_named`), although `give_up_covered` skips a heap-read copy whatever the lists name. `Title::covered_needs_names` now counts only covered copies that are not heap-read lately (`BAREMETAL_NAMES_SKIP_PROTECTED=0` restores the old test), and the scan's seen sets use an Fx-style hasher in place of SipHash. Measured on an M5 Max, Series S, arm64 lifted build, prison cell, in one session with the switch flipped every 20 s (three 80 s ABBA/BAAB units): 18.6 ± 15.2 ms a frame faster (-12 %), -15.1 ± 4.8 ms over frames of matched draw count; the names path went from about 17 submissions and 24 to 45 ms a frame to about 2 and 3 ms.
- **Cost, the shader-view check (#345):** for each candidate index, `NativeHost::entry_texture` asked `texture_info_of` whether a `View::Shader` record's resource is a texture the host describes, which builds the resource's whole console layout (`resource::texture_layout`) only to test `is_some`. Under Rosetta (the host before #196) that was about 80 us a view; a world frame names about 330 such views, so 26.7 of the scan's 28.5 ms `ensure_heap_draw_sources` step (dev `1bdb9cf2`, headless Series S, M4 Pro, counters around each step). The answer depends on the resource description alone, which never changes, so `resource::is_texture_described` keeps it per description (a map cleared at 65,536 descriptions) and `entry_texture` asks that, after the same `is_resource` check. Nothing else changes: the same indices are checked and every heap-read and budget stamp is made as before. Placed views (`View::Placed`) never built a layout here. Test: `texture_tests::entry_texture_of_a_shader_view_builds_its_layout_once` (8 layouts built on dev for 8 questions, 0 with the change) and `resource::tests::is_texture_described_agrees_with_texture_info`.
- **Cost, the table records (#345):** with the shader-view check fixed, most of the scan is its loop over the records of the bound tables the heap-indexed draws use: about 133k records in 7.2k tables a world frame, 11 ms at 82 ns a record (local diagnostic build on #351, headless Series S, M4 Pro, counters around the loop and timed side passes over one table in eight). Each record took and released the view table's lock and copied its view out (`descriptor::view_record`, 28 ns against 9 ns for the same records under one lock), looked up its mirror stamp only to drop it (`entry_mirror_status`), and for a non-constant-buffer view searched the fragment stage's bounded accesses for its offset (10 ns); a parameter buffer's record was then read and decoded again, under another lock (`entry_buffer`, about 110 ns, 12k a frame). Now `HeapDrawScan::visit_draw` reads a span's records (`NativeHost::entry_record`, no stamp lookup), decodes them under one `descriptor::view_records` lock as `NativeHost::classify` does, copies out only a parameter buffer's view, and decodes that after the lock is dropped (`NativeHost::view_buffer`, from the record already read); the offset test is a bit of the span's mask (`ps_sbuf_mask_for_slot`, kept for the dedup key) below 64. Buffers are read after the lock, in the records' order. The same records are read, the same buffers scanned and the same indices checked, so every heap-read and budget stamp is made as before. Tests: `texture_tests::the_bake_scan_decodes_a_tables_records_under_one_lock` (the buffers found equal the record-by-record reading's; 10 view-table locks for a 16-entry table before, 1 after) and `bake::tests::the_sbuf_mask_answers_as_the_bounded_accesses_do`.

## Cube, cube-array, 3D and 1D texture views, UAV mip words and heap samplers (#16)

* **View dimensions (`ViewDim`).** `native::descriptors::decode` routes `TEXTURE_1D`..`TEXTURE_CUBE_ARRAY` (`2..=10` for SRVs, `2..=8` for UAVs) through `texture_view` with explicit `ViewDim` (`D2`, `D2Array`, `D3`, `Cube`, `CubeArray`), mip ranges (`MostDetailedMip`, `MipLevels` / `MipSlice`), and slice/face ranges (`(0, 6)` for `TEXTURE_CUBE`, `(First2DArrayFace, 6 * NumCubes)` for `TEXTURE_CUBE_ARRAY`). Metal Shader Converter lowers DXIL `Texture1D` / `Texture1DArray` to height-1 `texture2d` / `texture2d_array` so mipmapped 1D views and `SampleLevel` work; binding `MTLTextureType::Type1D` reads 0 through MSC's `texture2d` descriptor, so 1D views bind as `Type2D` / `Type2DArray` over height-1 backing textures. `Metal::create_texture_view` reinterprets 2D/array backing textures to `TypeCube`, `TypeCubeArray`, `Type2D` or `Type2DArray` (and `Type3D` mip ranges) while checking square dimensions and slice counts before `newTextureView`. Views with `Format = 0` (`DXGI_FORMAT_UNKNOWN`) inherit the resource's format without losing their dimension, mip range, slice range or swizzle.
* **UAV `MipSlice` in `descriptor::image_words`.** In `D3D12_UNORDERED_ACCESS_VIEW_DESC`, `MipSlice` is at word 2 (`d[4]` holds `ArraySize` / `WSize` / 0). `image_words` now encodes `d[2]` so descriptor-word size queries on `RWTexture2D` (`mip > 0`), `RWTexture2DArray` and `RWTexture3D` read the view's mip level.
* **Heap comparison samplers, LOD clamps and `D3D12_SAMPLER_DESC`.** `SamplerDesc` and `dynamic_sampler_descriptor` carry `compare` (`MTLSamplerDescriptor` defaults to `Never`), `lod_min`, `lod_max` (clamping `lod_max = lod_min` when `mip == 0`), and `Address::MirrorOnce` (`MirrorClampToEdge`), and `descriptors::decode` decodes 13-dword `View::Sampler` (`sampler::d3d12_fields`) alongside 27-word `View::ConsoleSampler`. The host hands the shader a sampler object and keeps none of the console's sampler words, so a dword read only as data has no host value: `Lower::view_addresses` refuses it by name ("a descriptor read only as data: a sampler heap's dword"), which is what lets the stale-join retry of #914 (native-host-shaders.md, "A sampler heap's dword joined with data") take its join with data and nothing else's.
* **Checked on the GPU and in game (28 November, M5 Pro 48 GB, #16).** `native::tests::cube_tests` runs end-to-end GFX10 -> MSC -> Metal shaders sampling all six faces of a `TextureCube` with a `D3D12_SAMPLER_DESC`, sampling a mip-1 `Texture3D` view and a mip-1 `Texture1D` view, and evaluating `image_sample_c_lz` shadow comparisons with both `ConsoleSampler` and `D3D12_SAMPLER_DESC`. `gfx::heap_usage_tests::texture_views_reinterpret_cube_and_array_dimensions_and_refuse_invalid_shapes` and `descriptor::tests::image_words_encode_uav_mip_slice_from_word_two` cover view validation and UAV mip words. In game (Series S, headless), a 70 s world-entry run (`BAREMETAL_CONSOLE_PIPELINES=0`, 1,434 frames, 1,865 first binds) had 0 refused shaders and 0 GPU errors, and fresh-profile runs (`BAREMETAL_DATA_DIR`) on both `BAREMETAL_CONSOLE_PIPELINES=1` and `BAREMETAL_CONSOLE_PIPELINES=0` draw the full Brightness calibration box and publisher logo (`vertex f272259e344bd8d9` / `pixel 87141c47c3443436`) with bit-for-bit identical 1920x1080 targets covering all four quadrants and both diagonal triangles.

## Atomics on a texture need Metal's `ShaderAtomic` usage (#54)

The lighting's light-volume draw (no render target, see "Draws with no render target were
dropped" in native-host.md) ORs each light's bit into a 27x15x192 R32_UINT 3D texture with
`image_atomic_or` (dim 3D) and keeps tile bounds in two 27x15 2D textures. In the prison cell, on
`dev`, the 3D grid held only its reset slice (`PASSTEX ... depth=192 slices_nonzero=1`, nonzero
0.0052) after draws of 7 light volumes with a good index buffer and current views, and the room
stayed dark. The host made UAV textures with `ShaderRead | ShaderWrite` only. Metal enables
atomic operations on a texture through `MTLTextureUsageShaderAtomic`. Without it, an atomic on a
3D R32_UINT texture took effect at depth slice 0 whatever slice it named, while an `image_store`
through the same view reached the slice. `Metal::create_texture` (`ResourceBackend`) now adds `ShaderAtomic`
to unordered-access R32_UINT textures. Other formats are left as they were: 64-bit atomics on
R32G32_UINT (the alpha prepasses' `InterlockedMax`) go through their own path, and this was not
checked for them. Test: `heap_tests::a_targetless_draw_ors_into_a_3d_unordered_view` (the bit
landed at texel 28, (1, 1, 0), instead of 2053, (1, 1, 5), without the usage).

## Why table entries are mirrored again (#15)

`BAREMETAL_TRACE_DESCRIPTORS=1` has always counted as changed the entries `NativeHost::remirror_tables` mirrors again, and those are not only records the title rewrote. An entry is current when its 12 bytes are its stamp's (what it last mirrored) and the stamp still holds (`stamp_current`): the title memory's mappings are the ones it was made under, and the resource its view names has not changed. Any pool or mapping change (`PoolTable::generation`) makes every stamp stale at its next check, and a resource change anywhere (`resources_epoch`) makes stale the stamps of views that name no single resource (address-only views, UAVs with a counter, samplers); a view of one texture or buffer is checked against that resource's version alone. So the same bytes can be mirrored again many times, and "all 16 records of a table changed" between two draws of one submission does not show a rewrite by itself.

The trace now says why (`descriptor_trace::Why`), one cause an entry, the first that holds: `unreadable` (the record could not be read: the check saw zeros), `after unreadable` (the next attempt after an unreadable one, when it finds the entry as that attempt left it: compared with the zeros that check saw, as its attempt put off or as its stamp, so whether the title wrote meanwhile is not known; without it, such an entry counted as `bytes` once its page was readable again, written or not; what the unreadable attempt left is kept by the heap, one an entry, until that next attempt or until the heap goes), `bytes` (they differ from the last attempt put off or, with none pending, from the stamp), `first` (no stamp and no attempt pending at this check: never mirrored, or the stamp was dropped), `retry` (the same bytes as an attempt put off), `mapping`, `resource`, `epoch` (a view that names no single resource, after a resource change elsewhere) and `unknown` (the stamp looks current; not seen on the paths here). The `descriptor remirror` line gives the causes of all the entries mirrored again (`why: ..`), how the attempts ended (`mirrors: .. made, .. put off, .. failed`), the records that could not be read (`reads failed`, mirrored again or not: an unreadable record of an entry never mirrored reads as zeros and is passed over), and, among the tables a submission checked again, those it skipped as clean (no record read) and the causes and outcomes of their entries. Each attempt has one cause and one outcome, and the causes add up to the changed count. They count attempts, not title writes: the general mirror drops the stamp before it works, so an entry whose mirror fails is attempted again at later checks as `first`, or as `retry` when an unmapped buffer left an attempt pending; the failed count says how many attempts failed. A summary taken while a submission is being prepared keeps that submission's tables, so a table it checks again after the summary is still a repeat. Off, nothing more is done: the causes are worked out only with the switch on, for the entries found changed, before they are mirrored. Tests: `descriptor_trace::tests::why_names_the_first_cause_that_holds`, `every_entry_mirrored_again_has_one_cause_and_the_causes_add_up`, `a_summary_taken_during_a_submission_keeps_its_tables`, `a_capture_counts_the_hooks_of_its_own_thread` (the counts a test captures on its thread, on every target), `what_an_unreadable_attempt_left_is_known_at_the_next_attempt`, `host::mirror_tests::an_entry_mirrored_again_is_counted_by_what_moved`, `the_trace_counts_each_attempt_once_with_its_cause_and_its_outcome` (through `remirror_tables`: first, mapping, a failed attempt and its retry, a repeat skipped as clean and one after a remap), `record_loads_follow_the_heaps_memory` (an unreadable record), and `the_check_after_an_unreadable_record_is_not_taken_for_new_bytes` (a page taken away and given back, its record not written: `unreadable`, then `after unreadable`, not `bytes`).

**Past the shaders' bound (#15).** A check covers `max(16, n)` entries of each bound table (`table_span`), `n` the translator's `table_entries` for its root slot; the 16 is a floor older than that metadata. To measure what checking only as far as the shaders can read would save, the same line also gives `past the shaders' bound: .. tables, .. entries checked, .. mirror attempts, .. needed by nothing else in their submission, .. undetermined (.. of them only for descriptors read as data)`. Only resource tables whose shader stages are all known count (`descriptor_trace::known_reach`): each stage's resource-heap reads statically bounded (`StageHeapAccess::unbounded` false for `Binding::heap_access` and the pixel stage's; `Binding::heap` is not the test, since a view taken from the heap at a fixed index sets it too), none reading descriptors as data (the view addresses, whose entries the metadata doesn't place), and not a mesh program split into passes the binding doesn't describe (`Binding::split_mesh`). Their bound is one past the furthest entry of the table a stage takes a view from or the translator counted, 0 for a table no stage reads. After the clean skip, the line counts those tables, their entries checked past the bound and the mirror attempts among them (made, put off or failed). At the end of each submission (`NativeHost::execute`), each such attempt is needed if a table bound in that submission needs its entry (up to its bound when its stages are known, even past what its check covers, else all it checks; skipped as clean or not) or a stage takes a view at that fixed heap index. Otherwise, on a heap bound at a draw or dispatch whose stages are not all known, or that has no binding, it is undetermined: such a shader may read any entry, even one past its own table's checked range at an index it computes, which another table's check may be what keeps current. Otherwise it is needed by nothing else in its submission. The figure in brackets counts the undetermined attempts on heaps whose only stages not known read descriptors as data, their reads otherwise bounded: what placing the view-address reads in the shaders' metadata would settle. A summary taken during a preparation keeps the submission's needs. Needs of later submissions are not seen: an entry mirrored past a bound stays current, so part of `needed by nothing else` can be work a narrower check would only move to a later submission. A low count says there is little to save (with few undetermined); a high one has to be checked against the mirrors made with and without a narrower check over the same work. The other users of the same span (typed views, depth twins, the pass trace's notes) are not measured either. Nothing changes what is checked or mirrored. Off, nothing is kept: one more read of the switch per draw or dispatch. Tests: `descriptor_trace::tests::the_reach_of_a_table_is_known_only_when_every_stage_is`, `an_attempt_past_a_bound_is_unneeded_unless_its_submission_needs_it`, `a_summary_taken_during_a_submission_keeps_what_it_needs`, `the_hooks_keep_nothing_with_the_trace_off`, `host::mirror_tests::entries_past_the_shaders_bound_are_counted_with_what_else_needs_them` (through `remirror_tables`: a table alone, 14 entries past a bound of 2, all unneeded; a table that needs its last four, 10, before or after it; a table whose shader reads further than its check, 7 of 12; a draw whose shader computes its indices, the 6 it doesn't cover undetermined; a covering table and a draw reading descriptors as data, 10 undetermined, all for that; another heap's table, no cover), `a_table_skipped_as_clean_still_needs_its_entries`, `prepared_dispatches_and_draws_feed_the_trace_their_tables_and_heap_reads` (through `prep`, with the dispatch or the draw as the unknown one), `the_trace_off_keeps_nothing_of_what_a_submission_needs`, the split-mesh pipelines of `mesh_tests` (`Binding::split_mesh` as built), and `native::tests::heap_tests::a_view_taken_from_the_heap_at_a_fixed_index_is_needed_and_leaves_its_reads_bounded` (the metadata of a translated program that takes a view from the heap at index 1).

## A command list's upload memory is graphics memory (#54, #23)

Command list method 0x4a0 (`list::allocate_upload`) hands the title memory the CPU writes and the GPU reads at
the same address. The title's ray-tracing structure builder puts its geometry descriptions there (32 bytes a
geometry: vertex and index buffer addresses, stride, format), and its update pass, compute `5062bc7a48e842f8`,
reads them through a root view. On macOS that memory was a `Vec` of the host heap: at `0x7f…`, above 2^40 and in
no pool, where the native host's GPU reads zeros (a root view's view pair falls back to the null view, with no
count or log). So every update pass computed from zeros: it left each structure's primitive count at 3 and its
box empty, nothing rebuilt it (0 rebuilds in a run where 32 structures were followed pass by pass), and the
builder's later programs (3df629ff, 5552dac6, f6e47efa, b0fc38d3) wrote over neighbouring structures from those
counts. The copy program `c42a31951201f9a0` then read a node's child pointer as its count and ran every lane to
the loop limit: 81 % of the GPU's time with `BAREMETAL_BVH_BUILDER=1`, and the title's access violations on
pointers overwritten with floats came only in that mode (3 of 25 runs, none of 48 without it).

Upload memory now comes from small graphics blocks (`hle::modules::xmem_blocks`, registered with
`resource::use_graphics_blocks`): size classes over 64 MiB chunks of `xmem::graphics_alloc`, below 2^40 and
pool-backed; blocks over 1 MiB get graphics memory of their own; free lists are kept outside the blocks. A list's
reset or release gives its blocks to the command allocator it recorded with, and that allocator's reset or
release frees them, as D3D12 frees a list's memory (the title resets an allocator only once the GPU has run what
was recorded with it). Freed at the list's own reset, a block was reused while held work still read it, and a
late write into it broke the free list (a host segmentation fault in the first world frame). Without graphics
blocks (no runtime registered them, or graphics memory ran out) upload memory is a host-heap `Vec` as before.

Measured on an M5 Pro, Series S, builder on, nothing skipped: world frame 614 ms to 266 ms, GPU 530 ms to 119 ms a
frame, `c42a31951201f9a0` out of the twelve longest passes, no GPU error. Tests:
`list::tests::upload_memory_is_a_graphics_block_and_is_zeroed`, `xmem_blocks::tests`.

## Movie planes made over old bytes

A write to a sampled texture is seen at the next submission, within the probes' time budget, only
if its last upload was blank (`blank_keys`) or it is hot (`hot_keys`), which takes a second upload.
One made over old bytes (memory the title uses again) was neither after its first upload: its first
write waited for the texture scanner, which reads at most 300 MiB a second
(`BAREMETAL_TEXTURE_SCAN_MBPS`), and until then the host showed the old bytes. Now such a texture is
hot until its first write if it has one mip of one or two bytes a texel and no unordered-access flag
(`textures::awaits_first_write`). Guess: that tells a movie's planes from the textures a world
streams. The scanner's limit stays. shortcuts: one that is never written is probed for as long as it
lives; and over 2 KiB a probe reads only samples (whole reads start at the second upload), so a
small first write that misses them, as a glyph cache's can, still waits for the scanner.

Checked in game (24 GB M5, Series S, 1280x720, windowed, 29 November; one run of each, seen in the
window). Some of the opening's title cards were coloured noise, in places with the text showing
through. A pass trace found it in the interface plane, drawn from a 2560x1440 target made from three
R8 textures (2560x1440 and twice 1280x720).

| `textures.rs` | scan limit | title cards |
| --- | --- | --- |
| `dev` 01ac164f | 300 (default) | noise |
| with this change | 300 (default) | all clean |

Those two builds differ only in `textures.rs`. Before, with another build without this change, the
cards were all clean with `BAREMETAL_TEXTURE_SCAN_MBPS=0` and noise again with the limit back. Not
traced: that these planes' first uploads held old bytes, and when their first write was seen.

Cost, with `BAREMETAL_TRACE_TEXTURE_SYNC=1`, over the 64 frames (1216 to 1280) where the opening
starts: hot textures 280 with the change and 159 without (medians of one line a second; all of them,
not only these), their off-lock probes 1.5 and 1.0 ms a submission, the 64 frames 16.5 and 15.8 s.
One run of each, so neither a cost in frame time nor its absence is shown. A lit world was not
measured.

Tests: `texture_tests::planes_made_over_old_bytes_are_probed_until_each_is_written` and
`texture_tests::other_textures_made_over_old_bytes_are_left_to_the_scanner`.

## The textures a dispatch may write, read with plain loads (#23)

`NativeHost::note_written` reads the records of every resource table a prepared dispatch binds, to note the
textures it holds unordered access views of. It read them with `table_records`: one `safe_read`, a
`mach_vm_read_overwrite` system call, a table and dispatch, under Rosetta (the host before #196), under the `TITLE` lock, and outside
the frame-time counters (`safe_reads` stayed at 0 for it). It now reads them with plain volatile loads when
`records_readable` holds for the heap, the guarantee `remirror_tables` already loads under (memory the heap
object owns, or title memory the kernel reported readable over the heap's whole range in this preparation
scope). Otherwise it keeps `table_records`, now counted in `safe_reads`/`safe_read`. In the world runs
`record_loads` equals `table_scan`, so the plain loads serve nearly every table. Expected: 2 to 5 ms a world
frame (a dispatch's preparation costs about 1.7 µs more than a draw's, about 3,800 dispatches a world frame;
the system call is most of that). `BAREMETAL_RECORD_LOADS=0` puts these reads back in the kernel with the
others. Test: `host::mirror_tests::written_views_are_the_same_with_plain_loads_and_kernel_reads` (an unordered
view, a placed unordered view of several mips and a read-only view: the same keys with plain loads, with loads
off, and on a released heap).

## Following the title's pages through an address index (#23)

`NativeHost::follow_title_pages` mirrors again the heap buffer views over title memory whose pages changed. Since `BAREMETAL_FOLLOW_CHANGED` it tested only the views over the ranges the pool table changed since the last look, but it still walked every followed view to find them: 570,000 to 800,000 views, 5 to 6 looks a world frame. In two world runs the `follow` field of `frame time:` was 19.2 and 30.2 ms a world frame at the median (43 and 62 at the 90th percentile), and it did not follow the number of executes.

`NativeHeap::title_views` is now a `TitleViews` (`native/list.rs`): the same entries, read through `Entries`, plus an index by address. Views shorter than 1 MiB are indexed by the MiB their address is in. The others, and views without a range (null address or length), are in a short list visited at every look (a few dozen in a world run: the 54 copies of the 174 MiB view). For each changed range `(a, b)` a look visits the short views whose address lies in `[a - 1 MiB - 16 KiB, b + 16 KiB)` (a wrap is rounded out to 16 KiB host pages) and all the long ones, each once and in entry order, then applies the same exact test and signature comparison as before. Which views are mirrored again, and when, does not change: only how they are found. When the change log no longer reaches back to the last look, or with `BAREMETAL_FOLLOW_CHANGED=0`, every view is walked as before.

The index is brought up to date by the looks, not by the writes. The mirror path writes `title_views` for nearly every remirror, and the first version of this index (ordered sets kept by every `insert` and `remove`) made remirrors slower: in 8 alternating lit-world runs `follow` fell from 9.5-20.8 to 2.7-6.0 ms a frame, but a remirror went from 4.6-6.6 to 6.3-9.9 us, 8 to 19 ms more a frame, so no gain. Now `insert` only notes the entry when its range changed (a new signature over the same range, most writes, notes nothing) and `remove` touches only the entries. The next look indexes the noted entries under their current view, and drops the indices it meets whose entry was removed or moved since. Indices it does not meet stay until the index holds more than twice the entries plus 4,096, when the look rebuilds it from the entries; so does a look after more noted writes than entries plus 4,096 (writes with no look between). `title_view_cost` (an ignored timing test: `cargo test --release -p baremetal-gpu title_view_cost -- --ignored --nocapture`, arm64) writes 4 million times into a heap of 1 Mi entries holding ~900,000 views, nearly every write at another address or a remove: 12 ns a write for a bare `Entries`, 416 ns with the ordered index kept by every write, 18 ns now. With a look every 1,000 writes it is 404 ns a write with the old index and 130 ns now (a look then indexes the ~900 entries noted since the last).

`follow_visited` in `frame time:` (`BAREMETAL_TRACE_FRAME_TIME=1`) counts the views the looks tested; before this change that was the followed views times the looks. Measured with the first version of the index (above): `follow` 9.5-20.8 ms a world frame before, 2.7-6.0 after. The lazy index is not measured in a run yet; expected: the same `follow`, and remirrors back to their cost before the index.

Tests: `title_view_tests::the_address_index_finds_only_live_views_near_a_change`, `title_view_tests::writes_between_looks_are_indexed_by_the_next_look` (a removed view written again, more writes than are noted, the index's size bounded) and `mirror_tests::following_through_the_address_index_mirrors_the_views_a_full_walk_does`: ~2,000 views, some of 16 MiB or more, 300 looks over random one-page mappings and unmappings, with up to 40 views written again at random addresses before each look (they reach the index only at that look). The entries mirrored again are exactly those whose signature differs (the full walk's rule), and the index tests under a quarter of the views a full walk would. Every mapping there is one page: cutting a longer mapping also changes the signature of views over its untouched part, which only the full walk sees (as since `BAREMETAL_FOLLOW_CHANGED`, by design).

## 64-bit image atomics under locks on Apple7 GPUs (#117)

The alpha prepasses' `InterlockedMax` on R32G32_UINT views becomes a 64-bit image atomic in the DXIL. Apple7 GPUs (M1) don't have those, so the Metal Shader Converter's pipelines failed at creation with "Unsupported i64 atomic operation" (9 mesh+pixel pairs). On such a GPU the native host now translates with `Options::atomic_locks`, the lock form the D3D12 path uses under Wine (`docs/macos.md`, the module notes' "Atomic locks"):
- **When:** `baremetal_metal::metal::image_atomics_64()` is false, that is, the GPU is not in the Apple8 family. shortcut: the family stands in for the feature, as Apple's feature tables give it; Metal has no query for the atomics themselves. `BAREMETAL_ATOMIC_LOCKS=0` or `1` overrides it. The option is part of the shader cache key.
- **Binding:** such a shader's `view_marks` is its lock words, because the native host translates without write marks. `Binding::atomic_locks` adds `u1` of the memory space (`VIEW_WRITES`) as the last root parameter, after the view addresses. The host binds one zeroed buffer of `VIEW_WRITES_BYTES` (`NativeHost::lock_words`), shared by every such shader. Each lock is freed before its shader ends, so the words are 0 again between uses.
- **Refusal:** "needs write marks" now applies only when the locks are off.
- **Ordered views instead, for a pixel's own texel (#7):** a pixel program's 64-bit image atomic at the pixel's own position is a load and a store through a rasterizer-ordered view (Metal's raster order groups), with no lock word to spin on (`emit/ordered.rs`; the module notes' "Ordered atomics"). All others keep the locks, compute programs among them. The order holds within one render pass. `BAREMETAL_NO_ORDERED_ATOMICS=1` gives every atomic its lock back; it is in the shader cache key.

## Ray-tracing structure views read as data (#54)

Lead from bulbulogludemir's VIctory-Metal notes (https://github.com/bulbulogludemir/VIctory-Metal): the native decoder did not give an address for the acceleration-structure SRVs, so the tracers found none.

The screen-probe tracer that bins its hits by material (with `BAREMETAL_CONSOLE_COMPUTE=1`, the console piece of `CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar`) does not use the SRV as a view. It loads the descriptor's words as data (`s_load_dwordx2` from table entry 1) and takes the structure's address from them. The translator serves such loads from the view-address table (`NativeHost::address_words`, `descriptors::buffer_words`). An SRV with `ViewDimension` 11 (`RAYTRACING_ACCELERATION_STRUCTURE`) has no resource: its address is the description's `Location` (dwords 4-5). `buffer_words` returned nothing for it, so the table held 0 and every ray missed, with or without the BVH builder. The hit counts went only into the miss bin, the bin-offset pass wrote zero groups for every per-material resolve, and those resolves ran with no work.

- **Change:** `buffer_words` maps a dimension-11 SRV with a non-zero `Location` to a raw view at that address (length `u32::MAX`, as the title's own descriptor gives no size). A null `Location` still gives nothing.
- **Runs** (all headless, `BAREMETAL_CONSOLE_COMPUTE=1 BAREMETAL_PAIRED_WAVES=1`, the builder on and coherent): before, the probe tracer's 8,193-word count buffer had only its last word (the miss bin, ~35,000) non-zero at every sample. After, 41 of 42 samples (the first came before any hit) had 60 to 315 material bins counted, the bin-offset pass wrote non-zero group counts, and the programs whose indirect dispatches all ran with no groups fell from 254 to 149 of about 360 in the last `BAREMETAL_TRACE_INDIRECT_GPU` tally.
- **Not checked:** the picture. Hits still depend on the builder (`BAREMETAL_BVH_BUILDER=1`, off by default), and the fork notes refit and bottom-level problems that may still drop some.
- **Tests:** `descriptors::tests::an_acceleration_structure_view_gives_its_location_as_the_address` (null or real resource, null `Location`, a `Location` above 48 bits loses its top 16 bits) and `mirror_tests::an_acceleration_structure_view_has_its_location_in_the_view_addresses` (through `address_words` into the table).
- **Not handled:** a placed view of dimension 11. shortcut: `texture_words` takes a placed view first, so it needs a check in `address_words`; added if a title places one.

## 16 GB texture budget, pool-alias deduplication, and unmapped mip trimming (#305)

Extending "A byte budget on host texture copies" (`docs/native-host.md`):

- **Host-byte accounting (`host_bytes`):** copies are counted by actual Metal allocation size (`backend.texture_bytes`, falling back to `host_texture_bytes`) rather than raw title layout size, so dropped and trimmed mips are reflected accurately.
- **Physical pool-alias deduplication (`at_pool`):** `Title::identical_copy` also matches live copies at the same contiguous physical `(pool_id, pool_offset)` via `PoolTable::pool_ranges`, sharing one host texture across virtual aliases. `Title::refresh_pool_aliases` re-checks on `PoolTable::generation` changes and splits any alias whose VA was remapped onto different pages. It re-checks only the textures over title ranges whose mappings changed since its last look (`PoolTable::changed_since`, as `NativeHost::follow_title_pages`), plus the shares whose owner it checked; all of them when the change log no longer reaches back to the last look (#357). A texture's pool origin depends only on the mappings over its own range, so nothing else can have moved. Before this change, every generation change (nearly every submission in the world) asked `pool_ranges` again for every live texture with a pool origin and for every share: 11.1 ms of the 82.5 ms `hold_sync` median a world frame (dev `079c41ed` + #351, headless Series S, M4 Pro, sub-timers inside `hold_sync`). Test: `pool_alias_refresh_checks_only_textures_over_changed_ranges` (`textures.rs`). On dev a remap that no texture is over asks 6 questions; with the change it asks none, and a share whose owner, not the share itself, was remapped is still split.
- **Unmapped leading mip trimming (`unmapped_leading_mips` / `upgrade_trimmed_textures`):** sampled-only 2D/2DArray textures whose leading fine mips have no mapped pool pages (`PoolTable::any_mapped`) omit those levels on creation and recreate/re-mirror automatically once `PoolTable::generation` advances and those pages are mapped (checked in batches of `TRIMMED_CHECKS = 64` per sync).
- **Cold-heap eviction (`BAREMETAL_COLD_HEAP_EVICT=1`, off by default, guess):** when enabled and unshown evictions do not bring `budget.live` down to the 90% low-water mark (`limit * 9 / 10`), `Title::keep_to_budget` also evicts memory-only textures still referenced by descriptor heap entries once their `last_named_epoch` (stamped at piece execution in `Title::pump`) has retired on all per-queue GPU epoch fences (`Title::retire_gpu_epochs`), `!heap_read_lately`, and at least `COLD_HEAP_IDLE` (128) submissions have elapsed since last use. Off by default because compute dispatches or missed bindless reads can sample an unchanged heap entry after it is cleared.
- **Tests:** `pool_ranges_and_any_mapped_handle_coalescing_and_gaps` (`memory.rs`), `unmapped_leading_mips_trims_and_upgrades_when_mapped`, `identical_copy_deduplicates_across_virtual_aliases_of_same_pool_chunk`, `keep_to_budget_evicts_cold_heap_textures_after_retired_epoch`, `names_wanted_fires_on_the_same_submission_as_keep_to_budget_recheck`, `pending_epochs_retires_under_budget_without_unbounded_growth`, `held_piece_stamps_last_named_epoch_at_execution_not_submission`, `pool_alias_share_splits_when_remapped_to_different_pages` and `pool_alias_refresh_checks_only_textures_over_changed_ranges` (`textures.rs`).

## UI glyph atlases: once-per-frame whole probes (#229)

In a 420 s Series S world trace (`BAREMETAL_BVH_BUILDER=0`, `BAREMETAL_TRACE_CONTENT`), the UI text atlas (single-mip 2D `A8_UNORM`, DXGI 65, `2048x2048`, 4 MiB, `0` copies recorded into it) held 284,437 non-zero texels in title memory while its host texture held 279,058: 5,379 newly rasterised glyph pixels (`x=815..1033, y=241..287`) were missing from the host texture, while one background scanner round took 22 to 25 s (`~23,500` watched textures, `~5.9 GiB`). Keeping partial-rewrite caches in `hot_keys` under `sampled_sees_writes` (#233) still left those glyphs missing for four reasons:

- `stay_hot` set `sampled_sees_writes = true`, backing whole checks off to `WHOLE_EVERY << WHOLE_BACKOFF_MAX` (256 visits) across `1,500..3,500` hot keys and gating them on `*spare < WHOLE_SPARE` (1 MiB, spent by the first few streamed textures in a round).
- An `A8_UNORM` atlas with fewer than two missed-sample rewrites (its earlier glyphs hit one of the 8 sampled pages, or were already present at its first upload) never reached `GLYPH_CACHE_REWRITES`.
- `probe_nonzero` checked only one 256-byte window in the middle of a blank single-mip texture, missing a first glyph shelf packed near the top (`y = 0..47`).
- At boot, 26 small static single-mip `A8_UNORM` UI masks (`< 0.6 MiB` total across all 64 non-atlas boot textures) upload non-blank; under #258 (`awaits_first_write`) they stay sampled in `hot_keys` until a first write, so treating every single-mip `A8_UNORM` as a whole-probed glyph cache filled a small glyph-probe cap ahead of the `2048x2048` atlas.

`TextureInfo::is_alpha_atlas` matches single-mip 2D non-target non-UAV `A8_UNORM` textures of `MIN_ALPHA_ATLAS..=PROBE_WHOLE` (`256 KiB..=4 MiB`, a guess: `512x512` up to `2048x2048`; first-upload non-blank atlases enter `hot_keys` via #258's `awaits_first_write`), and `Tracked::is_glyph_cache` restricts `GLYPH_CACHE_REWRITES` (2, a guess) and uploaded alpha atlases to single-mip 2D non-target non-UAV textures of at most `PROBE_WHOLE` so mip-streamed world textures never pin `hot_keys`. Live glyph and blank-alpha atlases sit in their own `Title::glyph_keys` list with a rotating `glyph_cursor` (avoiding any scan of `hot_keys`/`blank_keys` under `TITLE`) and are probed whole at most once per frame (`glyph_probe_frame`, bounded by `MAX_GLYPH_PROBES = 16` and `GLYPH_PROBE_BUDGET = 16 MiB`, guesses) before `hot_keys` and `blank_keys` start their own `PROBE_BUDGET` timers (`probe_nonzero_whole` while blank), while accounting their elapsed time and `WHOLE_PROBES` bytes in `BAREMETAL_TRACE_TEXTURE_SYNC`.

Measured on an M5 Pro (48 GB, Series S, 420 s warm runs, `BAREMETAL_TRACE_TEXTURE_SYNC=1`, `BAREMETAL_TRACE_CONTENT` at 230 s): probing every submission read 508.6 MiB/s whole in the steady world (`off-lock hot` 122.3 ms/s, boot `blank` 62.1 ms/s); probing `glyph_keys` once per frame on top of #258 brought steady-world whole reads down to 112.0 MiB/s (`off-lock hot` 94.2 ms/s, boot `blank` 30.5 ms/s, `0` ms under the lock; pre-#258 `dev` was 60.5 MiB/s and 65.5 ms/s), and when title memory added 2,270 glyph pixels mid-world (`279,058 -> 281,328`), `<key>_host.ppm` held all 281,328 non-zero pixels (0 missing, 0 lost), reaching frame 3034 with 0 GPU errors. Tests: `native::tests::texture_tests::a_glyph_written_into_a_4_mib_atlas_long_after_its_last_change_uploads_next_submission`, `native::textures::offlock_probe_tests::a_glyph_cache_stays_hot_after_its_window`, `native::textures::offlock_probe_tests::glyph_probes_run_once_per_frame_rotate_cursor_and_leave_round_budgets_intact`.

## Span refresh: null views and span entries only where something changed

`NativeHost::refresh_spans` runs at the start of every submission and does its work once per change of the pool table, which the world makes before nearly every submission. Two of its steps did the same work at every such change, whatever had changed:

- **Null views.** Every heap entry left with the null view because its buffer view's memory was not mapped (`NativeHeap::unmapped`, at most 4,096 a heap) was mirrored again, and almost all of them failed again. `NativeHeap::unmapped` now keeps each entry's view range, and an entry is tried again only when the pool table's change log (`PoolTable::changed_since`, as `follow_title_pages` and the pool-alias refresh use it) has a change over that range, rounded out to the title's 64 KiB pages (what `span` and `title_alias` look at). All of them are still tried when the log does not reach back to the last look, at the first look, and after the host registered a buffer in its own memory (`register_own_buffer`), which `own_buffer` may now resolve such a range through. A null-view entry resolves through the mappings over its own range and the host's own buffers only, so an entry with neither changed fails again as it did.
- **Span entries.** Finding the entries that show an old span buffer went through every entry in `NativeHeap::spanned` (dense pages over the whole heap). An entry names the span buffer it was given, so it can name an old one only after a span was made again (`span`, counted by `spans_made`) or after a span's layout went stale in this look. The last look already wrote again every entry that named an older buffer. With neither, the entries are not gone through (`spans_looked`, which is taken before the mirrors of a look because those can make spans again).

Measured before, on a diagnostic build of `dev` (M4 Pro 48 GB, Series S, 1280x720, upscaler 6, headless on the newgame2 route, `BAREMETAL_TRACE_FRAME_TIME=1 BAREMETAL_PROBE_PER_FRAME=1`, 889 world frames of 2,500 draws or more): `refresh_spans` took 7.4 ms median and 10.5 ms mean a world frame, in about 2 looks a frame. Of that, the null-view retries took 2.0 ms median and 5.4 ms mean (411 entries a frame on average; 98% failed again, and about 1% were over a range the log had changed), and going through about 8,600 span entries took 3.4 ms median and 3.2 ms mean, with about 6 entries a frame written again. The rest is the mirror cache check (0.9 ms) and span layouts (0.7 ms).

Test: `mirror_tests::null_view_entries_are_tried_again_only_where_their_memory_changed`. A remap elsewhere tries no null view and goes through no span entry. A page mapped under three of four null views tries those three, and they resolve. A buffer registered in the host's own memory tries the one left, and it resolves. A page remapped under a span writes its entry again.

## Page-straddling root-view loads into pool chunk offset 0 (#14, #5)

`Lower::title_load_tail` (`crates/baremetal-shader/src/emit/lower.rs`) handles multi-dword raw buffer loads (`buffer_load_dwordx2`/`x3`/`x4`) through root views that cross a 64 KiB title page boundary. It looked up the last dword's page and pool-chunk offset `o2`, subtracted `last = 4 * (count - 1)` to form `base = o2 - last`, and issued a single multi-channel `rawBufferLoad.f32(h2, base, ...)` with mask `(1 << count) - 1`. Whenever the second 64 KiB page sat at offset 0 of its 2 GiB pool chunk (`pool_at % 0x8000_0000 == 0`), `o2 < last`, so `base` wrapped in 32-bit unsigned arithmetic to `0xFFFF_FFF4..0xFFFF_FFFC`. Apple's Metal Shader Converter lowers `rawBufferLoad` with 64-bit unsigned address bounds checking (`uint64_t(base) + 4 * k >= buf_size`), so every channel on the second page was rejected as out of bounds and silently read `0.0` (the other straddling helpers, `tail_pick` and `tail_store`, already add `4 * k` in 32-bit before scalar single-dword accesses, so their addresses wrap back to `0` safely).

In live headless Series S runs, multi-page mesh root views hit this boundary on pool 19's 2 GiB chunk starts: 17 hits in one run (`0xc3b510000 -> 0xc3b520000` at `pool_at=0x100000000`, 4 GiB chunk 2; `0x863f48000 -> 0x863fa0000` at `pool_at=0x180000000`, 6 GiB chunk 3) and 19 hits across 6 mesh roots in a second run (`0xdbcd60000` at `pool_at=0x80000000`, 2 GiB chunk 1).

`Lower::title_load_tail` now emits one scalar single-dword `rawBufferLoad.f32(h2, off2, ...)` per channel `k in 1..count`, with `off2 = o2 - 4 * (count - 1 - k)` (or `o2` for the last channel `k == count - 1`), and keeps channel 0 directly from the first-page load. For every channel that lies on the second page, `o2 >= 4 * (count - 1 - k)` so `off2` never underflows; channels still on the first page wrap out of range and are discarded by the select.

Verified:
- Full corpus sweep (40,649 distinct containers, `BAREMETAL_PAIRED_WAVES=1 BAREMETAL_CONSOLE_COMPUTE=1`, against `dev` `33606891`): `39,720 ok`, `929 refused`; **0 newly translated**, **0 regressions**, **0 refusal changes**, **14,751 changed outputs** (all 14,751 are shaders emitting `title_load_tail`: `7,581` guessed `FSPG` vertex/mesh programs, `6,606` `FSSM` mesh programs, `527` `FSSM` vertex programs, and `37` `FSSM` compute programs; `0` pixel programs; `0` unexplained). Sampled `97/97` changed outputs across all stages (`37 Cs`, `39 Ms`, `21 Vs`, including `3ca7b326a71d3c52`, `6eedbc0771df10ab`, `494c5beee0ff082b`, `882797cbb4999358`) convert cleanly through Apple's Metal Shader Converter.
- Tests (real Apple Silicon Metal GPU execution in `crates/baremetal-gpu/src/native/addr_tests.rs`, both failed before the fix reading `0` from page 2 and pass after): `a_vertex_fetch_straddling_into_pool_offset_zero_reads_each_dword_where_the_title_has_it` (`buffer_load_dwordx2`) and `a_root_buffer_load_dwordx4_straddling_into_pool_offset_zero_reads_each_dword` (`buffer_load_dwordx4` across all three straddle alignments `on_first = 1, 2, 3`).

## Mip-aware texture probes and pool-coalesced partial reads (#179)

In GFX10 `Addr2` layouts (`Layout::tiled` and `Layout::linear`), mips are packed smallest-first:
`[0..64 KiB)` holds the mip tail (with bytes `0..1024` left as zero padding for 2D surfaces),
followed by coarse-to-fine standard mips, with mip 0 occupying the top ~75% of the range. When
world streaming maps physical pages for coarse mips while fine mips stay unmapped (`NO_ACCESS`):

* `probe_nonzero` previously checked only `(size / 2) & !4095` (inside mip 0), missing coarse-mip
  writes into blank textures until the scanner's round; `probe_read` sampled `0..256` (zero tail
  padding) and seven offsets mostly inside mip 1 and mip 0, so coarse-mip updates left
  `sampled_sees_writes = false` and forced immediate whole-texture re-reads (`every = 1`, up to
  `WHOLE_BUDGET = 8 MiB` per submission). `probe_nonzero` now also checks the coarsest and
  first-tail mip centers on multi-mip layouts, and `probe_read` adds one `256`-byte center sample
  per mip level (`Layout::offset` with XOR and pipe-bank XOR applied), while resetting `skipped`
  whenever a whole read runs.
* `PoolTable::read_mapped_with` coalesces adjacent mapped title-address pages across pools and
  out-of-order 64 KiB physical pages into one `safe_read` per contiguous resident span and zeroes
  unmapped fine-mip gaps without `mach_vm_region` traps (`read_texture_chunk` also coalesces
  adjacent readable VM regions for non-pool ranges).
* `detile_changed` (`Tracked::uploaded_mips`) skips staging allocations, CPU detiling, and
  `replaceRegion` uploads for never-uploaded blank textures and all-zero non-tail mips (guess:
  fresh `MTLStorageMode::Shared` textures start zeroed; Metal does not document it), and sampled textures enter `WATCH` once their
  first submission read populates `seen` rather than being hashed twice at realization.

Tests (`baremetal-gpu`): `native::memory::tests::read_mapped_with_coalesces_adjacent_pages_across_pools_and_zeroes_gaps`,
`native::textures::tests::mip_aware_probes_catch_tail_and_coarse_mips_in_reverse_mip_layout`,
`native::textures::tests::read_texture_chunk_coalesces_adjacent_readable_regions`, and
`native::tests::texture_tests::streamed_mips_across_scattered_pool_pages_upload_each_step_without_whole_rereads`.

## Trace readbacks of textures made without their top levels

With `BAREMETAL_TEXTURE_DROP_TOP_MIP`, a large sampled texture's host texture has no title level 0
(or levels 0 and 1, or more where the title has not mapped its top levels). Its level 0 holds
title level `dropped` at that level's size (`NativeHost::dropped_count`). The trace readbacks read
host textures by the title's level numbers and sizes, so on such a texture:

- `PASSTEX ... mips_nonzero=[..]` read host level `n` for title level `n`. Each level came back
  about a quarter filled (`0.250`: the next smaller level, read into a buffer of the title level's
  size), and the last title level was past the host texture's levels. Metal logged "Specified
  mipmap level OOB" once for each such texture (14 times in one window of a world run on `dev`
  079c41ed).
- The `PASSTEX` image, "flow: late texture" and "flow: late draw texture" and the content trace's
  host image read host level 0 at the title's level 0 size: the image filled a quarter of the
  buffer, and the statistics counted the rest as zero.

Now each readback maps title level `n` to host level `n - dropped` and reads it at its own size.
Two functions do this mapping, and no readback does it by itself: `NativeHost::host_level` (title
level to host level) and `NativeHost::top_level` (host level 0's title level and size). Callers pass
the title's size (`Title::title_desc` gives it). The first version of this fix passed the flow
trace a host size (from `TextureInfo::host_desc`, now removed) and `top_level` halved it again, so a
1024x1024 texture's 512x512 level 0 was read as 256x256. `host_desc` also counted only the
setting's dropped levels, not top levels the title had not mapped.

`mips_nonzero` shows a level the host texture lacks as `-`. A `PASSTEX` line of a texture with an
image gets ` dropped=<n> image=<W>x<H>`: the image is title level `n`, the host texture's level 0.
The flow lines get `dropped`, and "flow: late texture levels" names title levels.

Tests (`baremetal-gpu`): `native::tests::texture_tests::the_pass_trace_reads_each_title_level_where_the_host_texture_has_it`,
`native::tests::texture_tests::the_pass_trace_image_of_a_texture_without_its_top_level_is_its_level_1`
and `native::tests::texture_tests::the_flow_trace_reads_a_texture_without_its_top_level_at_its_host_size`.

## Pool-release, `title_alias`, and `wrap_title_span` Metal lifetime holes (#7)

Four pool- and alias-lifetime gaps allowed Metal to observe freed or unmapped buffers across pool releases and alias evictions:

1. **Transient `title_alias` and `wrap_title_span` buffers joined `Metal::pool_set`:** both `Metal::wrap_title_memory` (called by `NativeHost::title_alias`) and `Metal::wrap_title_span` set `Buffer::pool = true`. When `BAREMETAL_METAL_RESIDENCY_SETS=1`, `make_resident` placed these short-lived wraps in `Metal::pool_set` (which does not retain allocations) and encoders skipped `useResource`; synchronous drops in `prune_aliases`, `forget_released`, and `title_alias` then mutated `pool_set` and freed the `MTLBuffer` while in-flight command buffers still relied on the previous residency-set snapshot. `ComputeBackend::wrap_title_alias` and `Metal::wrap_title_span` now construct `Buffer` with `pool: false` so every command buffer retains them directly, and `forget_released` moves invalidated `title_alias` buffers into `held_pools` rather than dropping them immediately.
2. **Stale `mirror_cache` entries and reserved `heap.pairs` on pool release:** `forget_released` did not purge `mirror_cache` (only `refresh_spans` inside `execute` did) and `Pairs::release` left released pool `MTLBuffer`s in existing heaps' reserved pair slots until `write_pairs` ran again. `forget_released` now purges `!c.current_memory(generation)` entries from `mirror_cache` and immediately overwrites the released 1-based pair indices (returned by `Pairs::release`) with `null_view` across every heap that already wrote pairs.
3. **Zeroed/overwritten `title_views` records stranded released pool buffers:** in `follow_title_pages`, when `mirror(handle)` returned `Ok(false)` (e.g. the title zeroed or overwrote a descriptor slot after pool release), the entry was removed from `title_views` without clearing the backend descriptor slot, permanently leaving the released pool or alias `MTLBuffer` in `heap.dense` and `heap.set`. `follow_title_pages` now calls `clear_entry` on that slot before removing it from `title_views`.
4. **`let_go_of_pools` unmapped released pools before heap follow/flush/reclaim:** `execute` ran `let_go_of_pools` before `follow_title_pages`, and `forget_released` called `let_go_of_pools` from `resolve`/`mirror` before `follow_title_pages` ran at all, calling `memory::let_go_of_pool` (`vm_deallocate`) while `heap.dense`, `heap.retired`, and `Metal::kept_until_done` still held the pool's `MTLBuffer`. `execute` now runs `follow_title_pages` before `let_go_of_pools`, and `let_go_of_pools` waits until `followed >= release_gen`, flushes dirty heaps (`ResourceBackend::flush_heap`), waits for the post-flush work mark, and drains `ComputeBackend::reclaim_completed` before dropping buffers and calling `memory::let_go_of_pool`.

Tests:
- `baremetal-metal`: `gfx::heap_set_tests::title_aliases_and_stitched_spans_stay_off_pool_set`.
- `baremetal-gpu`: `native::host::mirror_tests::pool_release_clears_pairs_mirror_cache_and_zeroed_title_views_before_unmap`, `invalidated_title_aliases_stay_held_in_held_pools_until_gpu_work_completes`, and real Metal hardware `native::tests::addr_tests::released_pool_leaves_metal_heap_residency_set_before_unmap`.

## Deferred `own_buffer` backing-memory teardown and `Res::Buffer` heap clearing (#7)

Host-owned committed and placed buffers outside the physical-page pool table (`NativeHost::own_buffer`) are wrapped with Metal's `newBufferWithBytesNoCopy`. Two lifetime gaps allowed the host to free backing pages out from under active Metal GPU work:

1. **Untracked heap entries and `mirror_cache` retention for `Res::Buffer`:** `NativeHost::release_resource_inner` removed the resource from `self.own` and returned early when `!texture`, leaving descriptor-heap slots, `MTLResidencySet` entries, and `mirror_cache` snapshots retaining the no-copy `MTLBuffer` (and any promoted `MTLTexture` buffer view).
2. **Synchronous `Memory::drop` while Metal still holds the wrap:** `resource_release` and `heap_release` dropped `Backing::Committed(Memory)` and `Heap.memory` synchronously immediately after `glue::resource_released`, freeing backing pages (`XMemFree`, `graphics_free`, or `dealloc`) while in-flight `MTLCommandBuffer`s, `heap.retired`, or `Metal::kept_until_done` still referenced the `MTLBuffer`. Furthermore, `wrap_title_memory` marked `Buffer::pool = true`, letting short-lived `own_buffer` wraps enter `Metal::pool_set` where `Buffer::drop` mutated the queue residency set synchronously.

Fix:
- **Wait-free Metal deallocator & encoder-named wraps (`crates/baremetal-backend`, `crates/baremetal-metal`):** `ComputeBackend::wrap_title_memory_tracked` wraps short-lived `own_buffer` ranges with `pool: false` (never entering `pool_set`, so every command buffer retains the allocation directly) and installs a `block2::RcBlock` deallocator that stores `true` into an `Arc<AtomicBool>` (`Ordering::Release`) with no locks or title calls on Metal GCD threads. `ComputeBackend::reclaim_completed` drains `Metal::kept_until_done`, and `ResourceBackend::flush_heap` reconciles dirty heap residency sets without waiting for another submission on that heap.
- **`Res::Buffer` heap tracking & clearing (`crates/baremetal-gpu/src/native/list.rs`, `host.rs`):** `NativeHeap::own_buffers` (`OwnShown`) tracks entries showing `own_buffer` keys separately from `images`; `mirror_record` and `promote_typed_buffer` bypass `mirror_cache` for `own_buffer` entries; `release_resource_inner` clears every heap slot showing the released buffer, flushes affected heaps into `kept_until_done`, and retires the wrap into `NativeHost::pending_own`.
- **Deferred host-thread `Memory::drop` (`crates/baremetal-gpu/src/resource.rs`, `native/host.rs`, `native/glue.rs`):** splits `Memory` into `RawMemory` + `Memory(Option<RawMemory>)`. On macOS, `Memory::drop` checks an atomic live-wrap counter (`OWN_WRAPS_LIVE`) fast path and, when any wrap is live or pending, calls `glue::release_memory(raw)` -> `NativeHost::defer_or_return_memory(raw)`, parking allocations whose `[address, address + len)` overlaps a live or pending `own_buffer` wrap in `NativeHost::held_memory` (the last field of `NativeHost` so caches, `own`, and heaps drop first) until both every overlapping wrap's `released` flag is `true` and its work mark has completed. `TitleGuard::drop` drains `take_ready_memory()` and drops `RawMemory` strictly *after* unlocking `TITLE` and only on title D3D12 threads (never on the background timer thread or Cocoa UI thread), keeping `XMemFree` title hooks deadlock- and TEB-safe.

Tests:
- `baremetal-metal`: `gfx::heap_set_tests::tracked_title_wrap_stays_off_pool_set_and_signals_deallocator_after_heap_and_gpu_finish`.
- `baremetal-gpu`: `native::host::mirror_tests::releasing_an_own_buffer_clears_its_heap_entries_and_bypasses_mirror_cache`, `own_buffer_backing_memory_waits_for_in_flight_work_and_idle_heap_flush`, `heap_memory_backing_multiple_placed_own_buffers_waits_for_every_wrap`, real Metal GPU execution `native::tests::heap_tests::own_buffer_released_while_metal_cb_is_in_flight_stays_mapped_and_clears_heap`, and lock-ordering `native::glue::deferred_memory_reclaim_runs_outside_title_lock_on_title_thread`.

## `=heap` residency-set lifetime fixes for typed buffer views and dropped heaps (#7)

Two use-after-free paths existed under per-heap residency sets (`BAREMETAL_METAL_RESIDENCY_SETS=heap`, the default on Macs with >= 32 GiB RAM), where encoders do not call `useResource` on heap-referenced objects and `MTLResidencySet` does not retain allocations:

1. **Replaced/cleared `MTLTextureTypeTextureBuffer` views while the parent pool buffer stays in the heap:** `Metal::write_typed_buffer` shares the parent pool `MTLBuffer` across thousands of buffer-backed texture views and clears `buffer.views` once it reaches `BUFFER_VIEWS` (8192), leaving the heap slot as the view's sole strong owner. Because `Dense::set` (`crates/baremetal-metal/src/dense.rs`) and non-dense `Metal::heap_entry` (`crates/baremetal-metal/src/gfx.rs`) deferred `old_view` only when `change.retired` was true (the parent pool buffer lost its last entry in the heap), overwriting or clearing a typed-buffer slot while another slot still named the same pool buffer dropped the `MTLTexture` immediately on the CPU while queued command buffers could still read or write its `gpuResourceID`. Both paths (and `Metal::write_buffer`) now queue every overwritten or cleared view in `retired_views` and track them via a separate `heap.views_dirty` flag (leaving `heap.dirty` strictly for allocation membership changes). When only views retired (`!heap.dirty && heap.views_dirty`), `use_heap_cb` and the `RETIRED_OBJECTS` bound take a views-only fast path (`Heap::flush_retired_views` / `Dense::take_retired_views`) that moves the views straight to `Metal::keep_until_done` without running `Dense::reconcile`, `MTLResidencySet::commit()`, `requestResidency()`, or `allocatedSize()`.
2. **Synchronous `Heap::drop` teardown while command buffers referencing the set are in flight:** `Heap::drop` (`crates/baremetal-metal/src/gfx.rs`) previously called `endResidency()`, `removeAllAllocations()`, `commit()`, and dropped `heap.buf` alongside live allocations and typed views as soon as the last host reference to `Heap` dropped after submission, before queued command buffers using `heap.set` had completed. `Heap` now holds a `Weak` handle to `Metal::kept_until_done`; when `Heap` drops in `=heap` mode while `!work_done(work_mark())` and residency changes are active, its `MTLResidencySet`, descriptor buffer, and live allocations/views move into a `RetiredHeap` queued until `work_done` (popped by `Metal::let_go_of_done`). When `Metal` itself is dropped at exit, dropping its `KeptQueue` `Rc` tears down any remaining `RetiredHeap` entries immediately without waiting for the GPU (`stop_gpu` independently empties all tracked sets via `SETS`). `RetiredHeap::drop` commits the empty set directly without incrementing per-heap `set_commits` (intended, as teardown is not a live residency publication).

Tests:
- `baremetal-metal`: `dense::tests::overwritten_or_cleared_view_waits_for_commit_even_when_allocation_stays_live`, `gfx::heap_set_tests::overwritten_typed_view_outlives_in_flight_cb_while_pool_stays_in_heap` (dense and reference-map paths), `gfx::heap_set_tests::dropped_heap_keeps_residency_set_and_allocations_until_in_flight_cb_finishes`, and `gfx::heap_set_tests::dropping_metal_drains_kept_heaps_and_empties_residency_sets`.
