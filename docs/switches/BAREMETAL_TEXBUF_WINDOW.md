# `BAREMETAL_TEXBUF_WINDOW`

Read-only typed buffer views that start in the same window of 256 elements share one Metal
texture buffer.

## Default

Off.

## Values

`1` turns it on.

A typed buffer view needs a `MTLTextureTypeTextureBuffer` of its own start and width
(`Metal::write_typed_buffer`). The title allocates most of its typed views from a ring (in the
70 % save's street, 78 % of them in one 194 MB buffer, 77 % `R32Float`, median 80 bytes), so they
start somewhere new every frame and the host made about 2,300 texture objects a frame, about
2 µs each under Rosetta (the host removed in #196), on the submission thread under the host lock. The cache bound (8,192 a
buffer) is not the cause: an unbounded cache keyed the same way still makes about 2,100 a frame.

With the switch, a read-only view's texture starts at its window of 256 elements (a multiple of
the texture-buffer alignment) and is a power of two of elements wide, at least a window, and at
least to the view's end. The entry's metadata gives the view's element offset in it (bits 32-39,
at most 255), as for a view that starts inside a 16-byte unit. Views in one window then name one
texture. Writable views, views that start inside an element and views the buffer's end cuts keep
their exact texture.

The element offset needs the converter's unaligned typed buffers. When the converter lacks the
`MSC_UNALIGNED_TYPED` symbol, or `BAREMETAL_MSC_UNALIGNED_TYPED=0`, the switch stays off and
the host logs one warning at start-up (`texbuf_window_on` in `metal.rs`).

Guess, not checked against the console: the shared texture is wider than the view, so a typed
load past the view's end, inside the texture, reads the bytes there instead of 0, and a
`getDimensions` the translator kept (a table entry the host did not describe, a descriptor from
neither a table nor the heap) reports the texture's width. On this host the translator reads a
typed view's record count from the view addresses where the program reads it, so the size the
title computes with stays the view's own.

Measured on the Rosetta host before #196 (M5 Pro 48 GB, 70 % save, windowed, warm cache,
`BAREMETAL_METAL_RESIDENCY_SETS=1`, 270 s runs, frames 150-265 s, medians a frame, A B B A):
texture objects made 2,255 / 124 / 122 / 2,333, `typed` 8.4 / 4.8 / 4.8 / 8.8 ms, `execute`
124.5 / 116.0 / 117.4 / 126.9 ms, `wall` 258.8 / 253.2 / 253.2 / 266.0 ms.

## Origin

#23 (CPU-bound world frames).
