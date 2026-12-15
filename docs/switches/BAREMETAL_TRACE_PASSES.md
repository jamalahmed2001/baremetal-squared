# `BAREMETAL_TRACE_PASSES`

Trace the passes of a few presents: each draw, dispatch, copy and title barrier as a `PASS` line.

## Default

Unset: off.

## Values

`<dir>,<skip>,<presents>`: after `<skip>` world presents (100), trace `<presents>` presents (4) into `<dir>` (`.`).

## Title barriers

Inside the window, each barrier the title records is a `PASS` line of its own, `kind=title-barrier`,
in recording order between the draws and dispatches around it. Its `ci` is the command it comes
before.

- `api=ResourceBarrier b=[..]` lists each barrier as `t<before>><after>` (a transition), `uav` or
  `alias`, then `:f<flags>` (1 begin only, 2 end only) and the resource (0 for all).
- `api=Barrier g=[..]` lists each group (`global`, `texture`, `buffer`) with each barrier's
  `s<sync before>><after>`, `a<access before>><after>` (a texture's `l<layout before>><after>` too)
  and resource.
- `api=Sync` is a console pipeline sync.
- `kept=` says whether the host records an ordering barrier for it. A begin-only transition, a
  texture barrier that waits for nothing, and (with `BAREMETAL_BARRIER_LEGACY_READ_ONLY`) a
  read-only to read-only transition do not.

Two dispatches with no `title-barrier` line between them have no title barrier between them. Test:
`list::tests::the_pass_trace_describes_each_title_barrier_and_whether_it_is_kept`.

## Origin

Title barrier lines: #329 (is there a title barrier between the exposure histogram's clear and its
atomic adds? No), roadmap item B1.2 (#745).
