# `BAREMETAL_AMBIENT_PASS`

Select the compute pass that writes indirect diffuse light and the table entry it uses.

## Default

Unset. Match the resolve program by name and use its expected root table entry.

## Values

`<16-digit shader hash>:<user SGPR>.<entry>` or `<16-digit shader hash>:r<root slot>.<entry>`. Use the dispatched hash from the first-bind log and the resource entry from the pass trace.

The default console pipeline path can construct containers with no program name. For the tested profile use `546300fd7f197dfe:5.22`. The hash can change with the pipeline profile. The output must expose a packed light texture. The depth input uses the resolve program’s expected table entry when present.

See [BAREMETAL_AMBIENT](BAREMETAL_AMBIENT.md) for the measurement.

## Origin

The native ambient port extends the dispatch hooks from #246. See #54.
