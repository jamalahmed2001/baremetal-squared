# `BAREMETAL_AMBIENT_SHADE`

Use the depth image to reduce ambient light near corners and creases.

## Default

`1,0.6,0.1,0.45`.

## Values

`strength,radius,near,tan_half_fov`. Each value is finite and at least zero. Set strength to zero to disable shading. The radius and near plane are in metres.

The near plane and field of view are approximations. Missing depth, an unsupported format or a size mismatch disables depth shading.

See [BAREMETAL_AMBIENT](BAREMETAL_AMBIENT.md) for the measurement.

## Origin

The native ambient port extends the dispatch hooks from #246. See #54.
