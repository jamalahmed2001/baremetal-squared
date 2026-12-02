# BAREMETAL_SHADER_OPT

`BAREMETAL_SHADER_OPT` is a bitmask of exact translator speed-ups, decimal or `0x` hex. It is an experiment, off by default, and part of the shader cache key: the first run with a new value translates every program again, so warm the cache before you time it.

| Bit | What changes | Source |
|---|---|---|
| 64 | The dwords of one console load (`s_buffer_load_dwordx2` to `x16` from a raw view, `global_load_dwordx2` to `x4`) are read by one `rawBufferLoad` for every four, where the offset is a constant whose bytes lie below 2^32. Elsewhere each dword is one call, as before. Each dword still comes from the next title page where it lies there (`tail_pick`). | 64bitMango `759c4d6b`, carried by the Halfwave fork line (0xjohnnydev/VIctory-macOS-halfwave50, `VICTORY_SHADER_OPT=64` in its launcher). |
| 128 | A constant quad permutation in a pixel or mesh program (DPP `quad_perm`, `ds_swizzle_b32` in its quad mode or in a bit-mask mode that stays in the quad) is one quad operation when it is the identity (no read), a broadcast (one `QuadReadLaneAt`) or a swap across X, Y or the diagonal (one `QuadReadAcross*`). Other patterns keep the four `QuadReadLaneAt`s and selects. | notmytempo's `quad_pick` (credit ryriiiigh), carried by the same fork as `VICTORY_QUAD_SWAP=1`. |
| 256 | Try the existing paired wave64 lowering first for two profiled compute programs. The paired program holds both halves in one host thread. It avoids exchange barriers and can use more registers. The original translation remains the fallback. | `emit_kept` and `prefer_paired_hot`. |
| 8192 | A wave64 compute group of one console wave (33 to 64 threads) that uses LDS and no atomic is translated both in lockstep and as before, and the lockstep program is kept where it writes strictly fewer group barriers. On a 32-lane host the fast path runs the wave as two host waves that meet at group barriers with UAV fences; lockstep, already the translation of such programs when the fast path refuses them, needs fewer for some programs and more for others. On a 21,571-program corpus it is kept for 47 programs: group barriers 2,769 → 1,794, fences 1,571 → 586, branches +1.5%. Where lockstep refuses or has as many barriers or more, the output is as before. | #745 (B3.3). |
| 1024 | Simplify min/max and legacy multiply using known operands. Keep the ordinary behavior for signed-zero ties and values whose treatment depends on the host's denormal mode. | Halfwave's `fast_math`, restricted to the semantics of this lowering. |
| 2048 | Fold a constant flush and bypass a second flush on a value already known to have no denormals. | Halfwave's `fast_flush`. |
| 32768 | Saturate float-to-i32 and float-to-u32 conversions. Check the range before casting so an exceptional input cannot make a later store disappear. | #679 |
| 16384 | Group aligned dynamic-offset scalar raw loads in wave32 compute when the full range lies inside the bound view. Partial views and wrapping offsets keep the individual dword reads. | #745 (B3.2/B3.3, expires 2026-12-16). |
| 65536 | Correct signed zero once after a floating-point min3 or max3 with dynamic operands. Keep the existing input denormal handling and the order of the two host min/max operations. | #745 (B3.3) |
| 131072 | Order consecutive plain 32-bit LDS reads with one barrier in split console-flow lowering. Retain barriers at changes of block and on any write or atomic. | #745 (B3.3) |
| 262144 | A wave64 compute program proven not to need 64-lane waves runs as 32-lane host waves, each a wave of its own, on the per-lane path. The proof refuses a program that reads other lanes or a lane mask as a number, branches on VCC or on a mask-made SCC, writes scalar memory, sends messages, reads the group info, keeps a scalar from a loop lanes leave apart, has a title barrier some thread skips, or passes LDS between lanes of one console wave. A first-lane read must read a value the same in both halves. Elsewhere the output is as before. On a 21,579-program corpus 65 compute programs change, all from console flow taken only for their first-lane reads. | #745 (C3.1) |

These bits preserve the ordinary lowering's inputs, outputs, and lane selection. Code: `crates/baremetal-shader/src/emit/lower/shader_opt.rs`.

## How to judge it

The world frame is CPU-bound, so a GPU saving does not show in FPS. Compare the median of the frame line's `gpu` field (`BAREMETAL_TRACE_FRAME_TIME=1`) between runs with the switch unset and set, each on its own warm cache. `BAREMETAL_PASS_TIMING=1` shows which passes changed.

The fork line measured 19 to 29 ms less GPU time a frame for bit 64 on its Wine and D3DMetal route. No measurement exists for this host yet. The experiment ends on 2026-12-15 with a bench verdict in #627.
