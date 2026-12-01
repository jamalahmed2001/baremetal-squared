# `VICTORY_AMBIENT`

Use a stand-in for indirect light when the ray-tracing structure builder is off.

## Default

Off. Set `VICTORY_AMBIENT=1` (or `estimate`) to enable. Without the builder, rooms
render near black, the exposure rises to its clamp, and window light washes the
picture out. When enabled with mode `1`, the measured console pipeline pass
selectors below apply unless an explicit `VICTORY_AMBIENT_*_PASS` replaces them.

## Values

`1` replaces the probe resolve output with warm ambient light. It can follow the
sky and uses depth to shade creases. It also bounds reflections. `estimate`
derives light from the radiance cache and bounds atmospheric scattering. Set the
mode before launch. Unset or `0` disables it.

The host recognizes named shader containers. Supply the matching switches below
for containers with stripped names. Check the log for `native ambient pass encoded`
and the expected stage labels.

## Related switches

- `VICTORY_AMBIENT_PASS` — probe resolve selector (default when mode is `1`:
  `546300fd7f197dfe:5.22`)
- `VICTORY_AMBIENT_REFLECT_PASS` — reflection selector (default when mode is `1`:
  `2843d1ad7bad2a96:5.5`)
- `VICTORY_AMBIENT_SKY_PASS` — sky draw hash (default when mode is `1`:
  `816c71f1835ba589`)
- `VICTORY_AMBIENT_RADIANCE_PASS`, `VICTORY_AMBIENT_AIR_PASS`
- `VICTORY_AMBIENT_LEVEL`, `VICTORY_AMBIENT_SHADE`, `VICTORY_AMBIENT_SKY`,
  `VICTORY_AMBIENT_REFLECT`, `VICTORY_AMBIENT_REFLECT_FLOOR`, `VICTORY_AMBIENT_FLOOR`,
  `VICTORY_AMBIENT_AIR`, `VICTORY_AMBIENT_KEEP`, `VICTORY_AMBIENT_KEEP_CAP`
