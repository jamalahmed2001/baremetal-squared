//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

/// The fields both forms share. Platform neutral: the host D3D12 description ([`Fields::host`]) and
/// the native backend's (`crate::native`) are both made from it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    pub(crate) mag: u32,
    pub(crate) min: u32,
    /// None 0, point 1, linear 2.
    pub(crate) mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    pub(crate) mode: u32,
    /// Host address modes.
    pub(crate) address: [u32; 3],
    pub(crate) anisotropy: u32,
    /// Host comparison function.
    pub(crate) compare: u32,
    pub(crate) min_lod: f32,
    pub(crate) max_lod: f32,
    pub(crate) bias: f32,
    pub(crate) border: [f32; 4],
}

/// The fields of a console sampler description.
pub(crate) fn console_fields(words: &[u32; 27]) -> Fields {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: if (2..=8).contains(&words[16]) { words[16] } else { 0 },
        border: [f(17), f(18), f(19), f(20)],
    }
}

/// The fields of a standard 13-dword `D3D12_SAMPLER_DESC` (`CreateSampler`).
pub(crate) fn d3d12_fields(words: &[u32; 13]) -> Fields {
    let f = |i: usize| f32::from_bits(words[i]);
    let filter = words[0];
    let aniso = (filter & 0x40) != 0;
    let reduction = (filter >> 7) & 3;
    Fields {
        mag: if aniso { 3 } else { (filter >> 2) & 1 },
        min: if aniso { 3 } else { (filter >> 4) & 1 },
        mip: if aniso || (filter & 1) != 0 { 2 } else { 1 },
        mode: match reduction {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        address: [words[1], words[2], words[3]],
        bias: f(4),
        anisotropy: words[5],
        compare: if reduction == 1 { words[6].clamp(1, 8) } else { 0 },
        border: [f(7), f(8), f(9), f(10)],
        min_lod: f(11),
        max_lod: f(12),
    }
}

/// Encodes host sampler [`Fields`] into the console's four GFX10 sampler words
/// (`SQ_IMG_SAMP_WORD0..3`), inverting `baremetal_shader::emit::sampler::StaticSampler::from_words`.
///
/// - Word 0: `addr_x/y/z` `[8:0]`, `max_aniso_ratio` `[11:9]`, `depth_compare_func` `[14:12]`,
///   `filter_mode` `[30:29]`.
/// - Word 1: `min_lod` `[11:0]` (4.8 unsigned), `max_lod` `[23:12]` (4.8 unsigned).
/// - Word 2: `lod_bias` `[13:0]` (5.8 signed), `xy_mag_filter` `[21:20]`,
///   `xy_min_filter` `[23:22]`, `mip_filter` `[27:26]`.
/// - Word 3: `border_color_type` `[31:30]`.
pub(crate) fn encode_gfx10_words(f: &Fields) -> [u32; 4] {
    let addr = |m: u32| match m {
        1 => 0u32, // Wrap
        2 => 1,    // Mirror
        3 => 2,    // Clamp
        4 => 6,    // Border
        5 => 3,    // MirrorOnce
        _ => 2,    // Clamp
    };
    let aniso_log2 = f.anisotropy.clamp(1, 16).ilog2().min(4);
    // The console encodes a comparison function in every sampler (D3D's default,
    // `LESS_EQUAL` = 4 -> code 3, when unused).
    let compare = if (1..=8).contains(&f.compare) {
        (f.compare - 1) & 7
    } else {
        3
    };
    let filter_mode = match f.mode {
        1 => 1u32,
        2 => 2,
        _ => 0,
    };
    let w0 = addr(f.address[0])
        | (addr(f.address[1]) << 3)
        | (addr(f.address[2]) << 6)
        | (aniso_log2 << 9)
        | (compare << 12)
        | (filter_mode << 29);

    let lod = |v: f32| -> u32 {
        if v.is_nan() {
            0
        } else {
            ((v.clamp(0.0, 4095.0 / 256.0) * 256.0).round() as u32).min(0xFFF)
        }
    };
    let w1 = lod(f.min_lod) | (lod(f.max_lod) << 12);

    let bias = if f.bias.is_nan() {
        0u32
    } else {
        let q = (f.bias * 256.0).round().clamp(-8192.0, 8191.0) as i32;
        (q as u32) & 0x3FFF
    };
    let w2 = bias | ((f.mag & 3) << 20) | ((f.min & 3) << 22) | ((f.mip.min(2) & 3) << 26);

    let border = match f.border {
        [0.0, 0.0, 0.0, 0.0] => 0u32,
        [0.0, 0.0, 0.0, 1.0] => 1,
        [1.0, 1.0, 1.0, 1.0] => 2,
        _ => 3,
    };
    let w3 = border << 30;

    [w0, w1, w2, w3]
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_shader::emit::StaticSampler;

    fn base_fields() -> Fields {
        Fields {
            mag: 1,
            min: 1,
            mip: 2,
            mode: 0,
            address: [1, 2, 3],
            anisotropy: 1,
            compare: 4,
            min_lod: 0.0,
            max_lod: 4095.0 / 256.0,
            bias: 0.0,
            border: [0.0, 0.0, 0.0, 0.0],
        }
    }

    #[test]
    fn encode_gfx10_words_round_trips_address_compare_aniso_and_border() {
        let addresses = [
            [1, 2, 3],
            [4, 5, 1],
            [3, 4, 5],
            [2, 2, 2],
        ];
        for address in addresses {
            for aniso in [1u32, 2, 4, 8, 16] {
                for compare in 1u32..=8 {
                    for (border_rgba, border_code) in [
                        ([0.0, 0.0, 0.0, 0.0], 0u32),
                        ([0.0, 0.0, 0.0, 1.0], 1),
                        ([1.0, 1.0, 1.0, 1.0], 2),
                        ([0.25, 0.5, 0.75, 1.0], 0), // custom (code 3) -> 3 % 3 = 0 in StaticSampler
                    ] {
                        let f = Fields {
                            address,
                            anisotropy: aniso,
                            compare,
                            border: border_rgba,
                            ..base_fields()
                        };
                        let w = encode_gfx10_words(&f);
                        let s = StaticSampler::from_words(w);
                        assert_eq!(s.address, address);
                        assert_eq!(s.max_anisotropy, aniso);
                        assert_eq!(s.comparison, compare);
                        assert_eq!(s.border, border_code);
                        if border_rgba == [0.25, 0.5, 0.75, 1.0] {
                            assert_eq!(w[3] >> 30, 3);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn encode_gfx10_words_round_trips_filters_and_reduction_modes() {
        for (mode, reduction_bits) in [(0u32, 0u32), (1, 0x100), (2, 0x180)] {
            for mip in [0u32, 1, 2] {
                let mip_bit = u32::from(mip == 2);
                // Non-anisotropic mag/min combinations.
                for mag in [0u32, 1] {
                    for min in [0u32, 1] {
                        let f = Fields {
                            mag,
                            min,
                            mip,
                            mode,
                            min_lod: 1.25,
                            max_lod: 7.5,
                            ..base_fields()
                        };
                        let s = StaticSampler::from_words(encode_gfx10_words(&f));
                        let want = (min << 4) | (mag << 2) | mip_bit | reduction_bits;
                        assert_eq!(s.filter, want, "mode={mode} mag={mag} min={min} mip={mip}");
                        if mip == 0 {
                            assert_eq!((s.min_lod, s.max_lod), (0.0, 0.0));
                        } else {
                            assert_eq!((s.min_lod, s.max_lod), (1.25, 7.5));
                        }
                    }
                }
                // Anisotropic mag/min combinations (2 or 3).
                for (mag, min) in [(2u32, 2u32), (3, 3), (2, 1), (1, 3)] {
                    let f = Fields {
                        mag,
                        min,
                        mip,
                        mode,
                        anisotropy: 8,
                        ..base_fields()
                    };
                    let s = StaticSampler::from_words(encode_gfx10_words(&f));
                    let want = 0x54 | mip_bit | reduction_bits;
                    assert_eq!(s.filter, want, "aniso mode={mode} mag={mag} min={min} mip={mip}");
                    assert_eq!(s.max_anisotropy, 8);
                }
            }
        }
    }

    #[test]
    fn encode_gfx10_words_round_trips_lod_bias_and_clamps_extremes() {
        for bias in [-32.0f32, -2.0, -0.5, 0.0, 0.5, 3.25, 15.0, 8191.0 / 256.0] {
            let f = Fields { bias, ..base_fields() };
            let s = StaticSampler::from_words(encode_gfx10_words(&f));
            assert_eq!(s.mip_lod_bias, bias, "bias={bias}");
        }
        // Extreme / NaN values clamp cleanly without wraparound or panic.
        let extreme = Fields {
            min_lod: -5.0,
            max_lod: f32::MAX,
            bias: -100.0,
            compare: 0, // unused -> D3D default LESS_EQUAL (4)
            anisotropy: 0,
            ..base_fields()
        };
        let s = StaticSampler::from_words(encode_gfx10_words(&extreme));
        assert_eq!(s.min_lod, 0.0);
        assert_eq!(s.max_lod, 4095.0 / 256.0);
        assert_eq!(s.mip_lod_bias, -32.0);
        assert_eq!(s.comparison, 4);
        assert_eq!(s.max_anisotropy, 1);

        let nan = Fields {
            min_lod: f32::NAN,
            max_lod: f32::NAN,
            bias: f32::NAN,
            ..base_fields()
        };
        let s_nan = StaticSampler::from_words(encode_gfx10_words(&nan));
        assert_eq!((s_nan.min_lod, s_nan.max_lod, s_nan.mip_lod_bias), (0.0, 0.0, 0.0));
    }

    #[test]
    fn console_and_d3d12_samplers_encode_expected_gfx10_words() {
        // Console CreateSamplerX matching `point` in `emit/sampler.rs`:
        // point/point/point, Wrap/Mirror/Clamp, aniso=1, compare=4 (LE), border=OpaqueWhite,
        // min_lod=1.0, max_lod=5.25, bias=0.5.
        let mut cw = [0u32; 27];
        cw[1] = 0; // mag point
        cw[2] = 0; // min point
        cw[3] = 1; // mip point
        cw[5] = 0; // mode plain
        cw[6..9].copy_from_slice(&[1, 2, 3]);
        cw[9] = 1.0f32.to_bits();
        cw[10] = 5.25f32.to_bits();
        cw[11] = 0.5f32.to_bits();
        cw[13] = 1;
        cw[16] = 4;
        cw[17..21].copy_from_slice(&[1.0f32; 4].map(f32::to_bits));
        let w = encode_gfx10_words(&console_fields(&cw));
        assert_eq!(w, [0x3088, 0x0054_0100, 0x0400_0080, 0x8000_0000]);
        assert_eq!(
            StaticSampler::from_words(w),
            StaticSampler {
                filter: 0,
                address: [1, 2, 3],
                mip_lod_bias: 0.5,
                max_anisotropy: 1,
                comparison: 4,
                border: 2,
                min_lod: 1.0,
                max_lod: 5.25,
            }
        );

        // Standard D3D12_SAMPLER_DESC: anisotropic (0x55), Border/MirrorOnce/Clamp, aniso=8,
        // bias=-2.0, min_lod=0.0, max_lod=f32::MAX, border=OpaqueWhite.
        let mut dw = [0u32; 13];
        dw[0] = 0x55;
        dw[1..4].copy_from_slice(&[4, 5, 3]);
        dw[4] = (-2.0f32).to_bits();
        dw[5] = 8;
        dw[6] = 4;
        dw[7..11].copy_from_slice(&[1.0f32; 4].map(f32::to_bits));
        dw[11] = 0.0f32.to_bits();
        dw[12] = f32::MAX.to_bits();
        let w_d3d = encode_gfx10_words(&d3d12_fields(&dw));
        assert_eq!(w_d3d, [0x369E, 0x00FF_F000, 0x08F0_3E00, 0x8000_0000]);
        let s_d3d = StaticSampler::from_words(w_d3d);
        assert_eq!((s_d3d.filter, s_d3d.address, s_d3d.max_anisotropy), (0x55, [4, 5, 3], 8));
        assert_eq!((s_d3d.mip_lod_bias, s_d3d.max_lod, s_d3d.border), (-2.0, 4095.0 / 256.0, 2));
    }
}
