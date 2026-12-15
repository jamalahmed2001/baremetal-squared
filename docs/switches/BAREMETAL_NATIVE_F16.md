# `BAREMETAL_NATIVE_F16`

Translate 16-bit float multiply-adds as one native half operation.

## Default

Off.

## Values

`1` turns it on. It is part of the shader cache key.

## What it changes

By default `v_fma_f16`, `v_fmac_f16`, `v_mad_f16` and `v_mac_f16` widen each half to f32 (`legacyF16ToF32`), multiply-add in f32 and narrow back (`narrow16`): two roundings, and several instructions where the console runs one. With the switch on, `Lower::fma16_native` takes the sources' 16 bits as `half` (`abs` clears and `neg` flips the sign bit), emits one `dx.op.tertiary.f16` FMad, `dx.op.unary.f16` Saturate for `clamp`, and writes the result's bits to the destination's half. `omod` is refused as before. A module that uses `half` or `i16` declares native 16-bit types: DXC's 16-bit data layout (`i16:16`, `f16:16`, `i8:8`), the `LowPrecisionPresent` and `UseNativeLowPrecision` flags and SFI0 bit 0x40000. Modules without 16-bit types are written exactly as before.

Metal runs the converter's half FMad fused, with half denormals kept in and out. `f16_fma_tests::native_half_multiply_adds_round_once_on_the_gpu` (baremetal-gpu) checks 20,480 results bit for bit against the exact sum rounded once, and `the_f32_path_double_rounds_where_native_halves_do_not` shows a tie (0x3C01) that the f32 path rounds to 0x3C00.

Guess (#708, marked in `Lower::fma16_native`): the console's MODE could flush f16 denormals. The translation keeps them, as RDNA2's default mode does and as the f32 path already did.

## Origin

#708 and #759. On an M1 Max (arm64, Series S) the three hottest f16 programs, about 31% of GPU time, are mostly these instructions. GPU time per frame fell about 10%.
