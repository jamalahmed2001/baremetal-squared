# `BAREMETAL_AMBIENT_KEEP_CAP`

Limit the luminance of the existing indirect light that keep mode preserves.

## Default

`0`.

## Values

A finite multiple of ambient light at least zero. Zero leaves the existing light uncapped.

See [BAREMETAL_AMBIENT](BAREMETAL_AMBIENT.md) for the measurement.

## Origin

The native ambient port extends the dispatch hooks from #246. See #54.
