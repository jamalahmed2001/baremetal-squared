# `BAREMETAL_TRACE_BVH_COPIES`

Traces the copies between ray-tracing structures that the title's BVH builder runs, and the sizes it reports after a build.

## Default

Off. It has no effect unless `BAREMETAL_BVH_BUILDER=1`.

## Values

`1` turns it on. It also turns off fast command recording, as the other dispatch traces do, so run timing changes a little.

## What it logs

Six of the builder's 52 compute programs take a root SRV in parameter 0, a root UAV in parameter 1 and root constants. That is the shape of a structure copy and of a post-build size write. After each dispatch of one of them, the host records a barrier, then copies the first 16 bytes of the source and of the destination on the GPU, in queue order. From two presents later it reads them back (a snapshot that has not landed yet is tried again for up to 30 presents) and logs one line:

- `in-place`: the source and the destination are one address. No size and no overlap check.
- `record`: the source is not 256-byte aligned, so it is not a structure. Both heads are logged.
- `copy`: between two 256-byte aligned addresses, and the destination starts with the source's header. The line gives the source, the copied size (header dword 1 times 64, plus 64), the destination range, the size the title last reported for that source, and every known structure the range meets.
- `info`: a post-build size. The first qword of the destination is the reported size. It is kept for later copies of the same source.
- `overflow` (a warning): a copy larger than the size last reported for its source, or a copy that meets another known structure. Each structure it meets is `intact` (its header reads as before) or `changed`.
- `unread`: a snapshot copy did not land within 30 presents.

Known structures are the sources and destinations seen so far. A summary line every 300 presents counts each kind, the overflows and the snapshots not taken or not read.

Done for #496 when a few world loads show no `overflow` line.

## Origin

#496, from the #227 world-load crash. Another port traced a similar crash to compaction: the title read a compacted size one or two frames late, and the copy ran past its destination. The technique is described in our own words.
