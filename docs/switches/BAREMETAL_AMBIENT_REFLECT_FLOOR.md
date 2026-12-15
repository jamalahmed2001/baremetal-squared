# `BAREMETAL_AMBIENT_REFLECT_FLOOR`

Give surfaces a minimum reflection when the ray-tracing structure builder is off.

## Default

`0.15`.

## Values

A finite multiple of ambient light at least zero. The host caps it at `BAREMETAL_AMBIENT_REFLECT`.

See [BAREMETAL_AMBIENT](BAREMETAL_AMBIENT.md) for the measurement.

## Origin

The native ambient port extends the dispatch hooks from #246. See #54.
