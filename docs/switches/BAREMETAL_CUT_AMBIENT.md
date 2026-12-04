# `BAREMETAL_CUT_AMBIENT`

Skip host ambient stand-in commands and the title ambient-hash draws/dispatches they follow,
before prep (s337/s339).

## Default

Unset / `0`: off.

## Values

`1`: at record time, drop the title draw/dispatch that would get a stand-in and skip the
stand-in itself. Also skips any remaining cmd whose pipeline name contains a hash from the
`BAREMETAL_AMBIENT_*_PASS` defaults (console + stream resolve/reflect/sky/radiance/air and
alpha-light). Their descriptor mirrors are skipped with them.
