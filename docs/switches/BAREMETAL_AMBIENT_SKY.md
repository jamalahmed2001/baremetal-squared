# `BAREMETAL_AMBIENT_SKY`

Follow light sampled from the sky reflection image.

## Default

`0.36,0.05,0.4`.

## Values

`gain,minimum,power`. Use `off` to use the fixed level. The sampled brightness follows `gain * mean^power + minimum`.

The host uses the fixed level until it sees the sky image.

See [BAREMETAL_AMBIENT](BAREMETAL_AMBIENT.md) for the measurement.

## Origin

The native ambient port extends the dispatch hooks from #246. See #54.
