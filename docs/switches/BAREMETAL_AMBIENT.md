# `BAREMETAL_AMBIENT`

Use a stand-in for indirect light when the ray-tracing structure builder is off.

## Default

On (`1`, with the pass selectors below) while the ray-tracing structure builder is off.
Without the builder rooms render near black, the exposure rises to its clamp, and window
light washes the picture out. With `BAREMETAL_BVH_BUILDER=1` the default is off.
Set `BAREMETAL_AMBIENT=0` to turn it off.

## Values

`1` (the default) replaces the probe resolve output with warm ambient light. It can follow the sky and uses depth to shade creases. It also bounds reflections. `estimate` derives light from the radiance cache and bounds atmospheric scattering. Set the mode before launch. Unset or `0` disables it.

The host recognizes named shader containers. Supply the matching switches below for containers with stripped names. Check the log for `native ambient pass encoded` and the expected stages. The stand-in needs no shader-cache rebuild.

For the default console pipeline profile, these pass selectors are the defaults of mode `1`.
Each explicit switch replaces its default. Check the first-bind and ambient stage log entries
after changing the profile or build.

```sh
export BAREMETAL_AMBIENT=1
export BAREMETAL_AMBIENT_PASS=546300fd7f197dfe:5.22
export BAREMETAL_AMBIENT_REFLECT_PASS=2843d1ad7bad2a96:5.5
export BAREMETAL_AMBIENT_SKY_PASS=816c71f1835ba589
```

With `BAREMETAL_CONSOLE_PIPELINES=0` the title uses its stream pipelines, and mode `1` defaults to
their passes instead (measured on 1 December: with the console-profile selectors no ambient pass
was encoded in a run of the opening cutscene; with these, all three stages were):

```sh
export BAREMETAL_AMBIENT_PASS=34fb51b8a0312e82:5.22
export BAREMETAL_AMBIENT_REFLECT_PASS=6fad2980c2774c90:5.5
export BAREMETAL_AMBIENT_SKY_PASS=a7cfe758751c20aa
```

In estimate mode, the same profile can select the radiance and scattering passes explicitly.

```sh
export BAREMETAL_AMBIENT=estimate
export BAREMETAL_AMBIENT_RADIANCE_PASS=bbdaa9795ee289a6:5.2
export BAREMETAL_AMBIENT_AIR_PASS=7642806bb14db28e:5.4
```

## Measurement

Three 240-second bedroom runs used the RT-off profile, compute buffer barriers, and a warm cache.
Near-white coverage in the final drawable was 48.11% with ambient off and 6.18% with ambient on
before the depth-plane correction. With the correction, a view toward the doorway measured 0.09%.
A second doorway angle measured 0.47%. Camera pose varied between the runs.
Median FPS after world rendering began was 3.01 with the switch off and 3.21 with the final build.

The final 70% exterior run measured 8.45% near-white overall and 0.02% in the lower 60%
of the drawable. Road, vehicle and building details remained visible.

## Origin

The native ambient port extends the dispatch hooks from #246. See #54.
