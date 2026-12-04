# `BAREMETAL_CUT_HASHES`

Skip draws and dispatches whose pipeline binding name contains one of the listed 16-digit
shader hashes, before prep/remirror (s339). Compute that feeds the G-buffer/lighting main path
is only cut this way (never by automatic ambient/shadow/small predicates).

## Default

Unset: off.

## Values

Comma list of 16-digit hex hashes. Also see `BAREMETAL_CUT_HASHES_FILE`.
