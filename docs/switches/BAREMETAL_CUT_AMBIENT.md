# `BAREMETAL_CUT_AMBIENT`

Skip host ambient stand-in commands and title ambient-hash draws/dispatches before prep (s337).

## Default

Unset / `0`: off.

## Values

`1`: drop `Cmd::Ambient` and any draw/dispatch whose pipeline name contains a known ambient /
sky / alpha-light hash. Their descriptor mirrors are skipped with them.
