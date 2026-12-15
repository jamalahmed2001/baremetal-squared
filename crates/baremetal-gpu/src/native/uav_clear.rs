//! The values an unordered access clear writes (`ClearUnorderedAccessViewUint` / `...Float`,
//! #528, was #488): the clear colour that leaves a uint clear's bits in a texture's channels, and
//! the byte a buffer fill takes. `glue::clear_unordered` encodes them.

/// How a host format's channels hold their values ([`clear_channels`]).
#[derive(Clone, Copy, PartialEq)]
enum Channels {
    Uint,
    Sint,
    Unorm,
    Snorm,
    Float,
}

/// The kind and bit widths (red to alpha, 0 for a channel the format lacks) of `format`'s
/// channels, for the formats whose channels a clear colour can set to any bits (a clear colour
/// is red to alpha whatever the order in memory, BGRA too); `None` for the rest (sRGB, alpha
/// only, 16-bit packed, packed and shared-exponent floats, depth, compressed).
fn clear_channels(format: baremetal_backend::resources::Format) -> Option<(Channels, [u32; 4])> {
    use Channels::*;
    use baremetal_backend::resources::Format::*;
    Some(match format {
        R8Uint => (Uint, [8, 0, 0, 0]),
        Rg8Uint => (Uint, [8, 8, 0, 0]),
        Rgba8Uint => (Uint, [8; 4]),
        R16Uint => (Uint, [16, 0, 0, 0]),
        Rg16Uint => (Uint, [16, 16, 0, 0]),
        Rgba16Uint => (Uint, [16; 4]),
        R32Uint => (Uint, [32, 0, 0, 0]),
        Rg32Uint => (Uint, [32, 32, 0, 0]),
        Rgba32Uint => (Uint, [32; 4]),
        Rgb10a2Uint => (Uint, [10, 10, 10, 2]),
        R8Sint => (Sint, [8, 0, 0, 0]),
        Rg8Sint => (Sint, [8, 8, 0, 0]),
        Rgba8Sint => (Sint, [8; 4]),
        R16Sint => (Sint, [16, 0, 0, 0]),
        Rg16Sint => (Sint, [16, 16, 0, 0]),
        Rgba16Sint => (Sint, [16; 4]),
        R32Sint => (Sint, [32, 0, 0, 0]),
        Rg32Sint => (Sint, [32, 32, 0, 0]),
        Rgba32Sint => (Sint, [32; 4]),
        R8Unorm => (Unorm, [8, 0, 0, 0]),
        Rg8Unorm => (Unorm, [8, 8, 0, 0]),
        Rgba8Unorm | Bgra8Unorm => (Unorm, [8; 4]),
        R16Unorm => (Unorm, [16, 0, 0, 0]),
        Rg16Unorm => (Unorm, [16, 16, 0, 0]),
        Rgba16Unorm => (Unorm, [16; 4]),
        Rgb10a2Unorm => (Unorm, [10, 10, 10, 2]),
        R8Snorm => (Snorm, [8, 0, 0, 0]),
        Rg8Snorm => (Snorm, [8, 8, 0, 0]),
        Rgba8Snorm => (Snorm, [8; 4]),
        R16Snorm => (Snorm, [16, 0, 0, 0]),
        Rg16Snorm => (Snorm, [16, 16, 0, 0]),
        Rgba16Snorm => (Snorm, [16; 4]),
        R16Float => (Float, [16, 0, 0, 0]),
        Rg16Float => (Float, [16, 16, 0, 0]),
        Rgba16Float => (Float, [16; 4]),
        R32Float => (Float, [32, 0, 0, 0]),
        Rg32Float => (Float, [32, 32, 0, 0]),
        Rgba32Float => (Float, [32; 4]),
        _ => return None,
    })
}

/// The clear colour that leaves the low bits of each of `values` in its channel of a `format`
/// texel, as `ClearUnorderedAccessViewUint` does (D3D12: the lowest n bits of each value, n the
/// channel's width, no format conversion): an integer channel's bits as an integer (a double
/// holds every 32-bit one), a normalized or float channel's as the value they encode, which
/// Metal's clear writes back as those bits. A format [`clear_channels`] does not know: a UNORM
/// one (sRGB, alpha only, 16-bit packed) whose values are each all zeros or all ones, which are
/// 0.0 and 1.0 whatever the channel's width and encoding (what the host wrote before for them,
/// saturating); `None` otherwise.
/// shortcut: a signed normalized channel's most negative pattern (0x80 for 8 bits) becomes the
/// next one, -1.0 either way through a normalized view; a NaN is as Metal's clear writes it
/// (seen on Apple GPUs: a quiet NaN's payload kept, a signalling one quieted, 0x7f800001 to
/// 0x7fc00001; half 0x7e01 to 0x7e00). Untested: this runs on the title's thread with its
/// floating-point state; under Rosetta, a title that sets denormals-are-zero or flush-to-zero
/// in MXCSR could turn a float channel's denormal bits (an integer like 1 cleared through an
/// R32_UINT view of a float texture or depth twin) into 0, and quiet a NaN on the way.
pub(crate) fn uint_clear_color(
    format: baremetal_backend::resources::Format,
    values: [u32; 4],
) -> Option<[f64; 4]> {
    use baremetal_backend::resources::Format::*;
    let Some((kind, widths)) = clear_channels(format) else {
        let unorm = matches!(
            format,
            Rgba8UnormSrgb | Bgra8UnormSrgb | A8Unorm | Bgr5a1Unorm | Abgr4Unorm
        );
        return (unorm && values.iter().all(|&v| v == 0 || v == u32::MAX))
            .then(|| values.map(|v| if v == 0 { 0.0 } else { 1.0 }));
    };
    let mut color = [0.0; 4];
    for ((c, v), n) in color.iter_mut().zip(values).zip(widths) {
        if n == 0 {
            continue;
        }
        let bits = low_bits(v, n);
        *c = match kind {
            Channels::Uint => f64::from(bits),
            Channels::Sint => f64::from(sign_extend(bits, n)),
            Channels::Unorm => f64::from(bits) / f64::from((1u32 << n) - 1),
            Channels::Snorm => {
                let max = (1i32 << (n - 1)) - 1;
                f64::from(sign_extend(bits, n).max(-max)) / f64::from(max)
            }
            Channels::Float if n == 32 => f64::from(f32::from_bits(bits)),
            Channels::Float => f64::from(super::ic_trace::half(bits as u16)),
        };
    }
    Some(color)
}

/// The low `n` bits of `v` (none for 0).
fn low_bits(v: u32, n: u32) -> u32 {
    if n >= 32 { v } else { v & ((1 << n) - 1) }
}

fn sign_extend(bits: u32, width: u32) -> i32 {
    let shift = 32 - width;
    ((bits << shift) as i32) >> shift
}

/// The byte an unordered access clear of buffer `view` writes to every byte of its range, when
/// its element is one byte repeated (what a fill can write). A raw or structured view, or one
/// without a description, takes the first value's 32 bits alone (D3D12); a typed view each
/// value's low bits in its channel of the view's format ([`dxgi_widths`], any type: the bits are
/// copied), or, for a format that table does not know, the first value if all four are equal;
/// a float clear of a typed view the float values' bits in 32-bit float channels, or zero in
/// any format. All zeros, or a uint clear's all ones, fill any view whatever its format.
/// guess: a typed view with a stride (the console's strided typed flag, bit 2 of the flags,
/// which `descriptor::kit_view` reports) is taken as structured, the first value alone; what
/// the console clears there is not known (#528).
pub(crate) fn buffer_clear_byte(
    view: &crate::descriptor::View,
    values: [u32; 4],
    float: bool,
) -> Option<u8> {
    use crate::descriptor::View;
    // D3D12_UAV_DIMENSION_BUFFER, and D3D12_BUFFER_UAV_FLAG_RAW.
    const BUFFER: u32 = 1;
    const RAW: u32 = 1;
    if values == [0; 4] {
        return Some(0);
    }
    if !float && values == [u32::MAX; 4] {
        return Some(0xff);
    }
    // The view description's dimension (word 1) for a placed view too, as `descriptor::kit_view`.
    let typed = match view {
        View::Unordered(_, _, Some(d))
            if d[1] == BUFFER && d[5] == 0 && d[8] & RAW == 0 && d[0] != 0 =>
        {
            Some(d[0])
        }
        View::Placed(true, _, d) if d[1] == BUFFER && d[5] == 0 && d[8] & RAW == 0 && d[0] != 0 => {
            Some(d[0])
        }
        _ => None,
    };
    let element: Vec<u8> = match typed {
        None => values[0].to_le_bytes().to_vec(),
        Some(dxgi) => {
            let Some(widths) = dxgi_widths(dxgi) else {
                // Equal values give one element whatever the channels' widths (whole bytes).
                return (!float && values.iter().all(|&v| v == values[0]))
                    .then(|| values[0].to_le_bytes())
                    .filter(|b| b.iter().all(|&x| x == b[0]))
                    .map(|b| b[0]);
            };
            let present = || {
                values
                    .iter()
                    .zip(widths)
                    .filter(|&(_, n)| n != 0)
                    .map(|(&v, _)| v)
            };
            // A float clear converts to the format: the bits are the value in 32-bit float
            // channels alone.
            let float32 = super::descriptors::format(dxgi)
                .and_then(clear_channels)
                .is_some_and(|(kind, widths)| {
                    kind == Channels::Float && widths.iter().all(|&n| n == 0 || n == 32)
                });
            let values = if !float || float32 {
                values
            } else if present().all(|v| f32::from_bits(v) == 0.0) {
                [0; 4]
            } else {
                return None;
            };
            // Each value's low bits, packed from red up, little-endian.
            let (mut packed, mut at) = (0u128, 0);
            for (v, n) in values.into_iter().zip(widths) {
                packed |= u128::from(low_bits(v, n)) << at;
                at += n;
            }
            packed.to_le_bytes()[..at as usize / 8].to_vec()
        }
    };
    element
        .iter()
        .all(|&b| b == element[0])
        .then_some(element[0])
}

/// The bit widths, red to alpha, of the channels of DXGI format `dxgi`, of every type
/// (`TYPELESS`, `FLOAT`, `UNORM`, `UINT`, `SNORM`, `SINT` share a layout), for the formats a typed
/// buffer view can have; `None` for the rest.
fn dxgi_widths(dxgi: u32) -> Option<[u32; 4]> {
    Some(match crate::resource::pc_format(dxgi) {
        1..=4 => [32; 4],
        5..=8 => [32, 32, 32, 0],
        9..=14 => [16; 4],
        15..=18 => [32, 32, 0, 0],
        23..=25 => [10, 10, 10, 2],
        26 => [11, 11, 10, 0],
        27..=32 => [8; 4],
        33..=38 => [16, 16, 0, 0],
        39..=43 => [32, 0, 0, 0],
        48..=52 => [8, 8, 0, 0],
        53..=59 => [16, 0, 0, 0],
        60..=64 => [8, 0, 0, 0],
        _ => return None,
    })
}

/// The clear colour and fill byte of a uint clear hold the values' low bits in every channel
/// kind (the GPU test reads a few back), and a buffer fill takes the values that matter.
#[cfg(test)]
#[test]
fn unordered_access_uint_clears_keep_the_low_bits() {
    use crate::descriptor::View;
    use baremetal_backend::resources::Format::*;
    let at = |f, v| uint_clear_color(f, v).unwrap();
    assert_eq!(
        at(R32Uint, [0x0100_0001, 9, 9, 9]),
        [16_777_217.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(at(Rgba32Uint, [u32::MAX; 4]), [4_294_967_295.0; 4]);
    assert_eq!(
        at(R32Sint, [0xf000_0001, 9, 9, 9]),
        [-268_435_455.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        at(Rgba8Sint, [0x17f, 0x180, 0x1ff, 0x100]),
        [127.0, -128.0, -1.0, 0.0]
    );
    assert_eq!(
        at(Rgb10a2Uint, [0x7ff, 3, 0x400, 7]),
        [1023.0, 3.0, 0.0, 3.0]
    );
    assert_eq!(
        at(Rgba8Unorm, [0x33, 0x1ff, 0, 0x100]),
        [0.2, 1.0, 0.0, 0.0]
    );
    assert_eq!(at(R16Unorm, [0x1_8000, 0, 0, 0])[0], 32768.0 / 65535.0);
    assert_eq!(
        at(Rgba8Snorm, [0x7f, 0x81, 0xff, 0x80]),
        [1.0, -1.0, -1.0 / 127.0, -1.0]
    );
    assert_eq!(
        at(Rgba16Float, [0x3c00, 0xc000, 0x0001, 0x7c00]),
        [1.0, -2.0, 2f64.powi(-24), f64::INFINITY]
    );
    assert_eq!(at(R32Float, [1.5f32.to_bits(), 0, 0, 0])[0], 1.5);
    assert!(at(Rg16Float, [0x7e00, 0, 0, 0])[0].is_nan());
    // BGRA: the colour is red to alpha whatever the order in memory.
    assert_eq!(
        at(Bgra8Unorm, [0x33, 0x1ff, 0, 0x100]),
        [0.2, 1.0, 0.0, 0.0]
    );
    // UNORM formats without known channels: all zeros or all ones per channel only.
    for unorm in [
        Rgba8UnormSrgb,
        Bgra8UnormSrgb,
        A8Unorm,
        Bgr5a1Unorm,
        Abgr4Unorm,
    ] {
        assert_eq!(
            uint_clear_color(unorm, [u32::MAX, 0, u32::MAX, u32::MAX]),
            Some([1.0, 0.0, 1.0, 1.0]),
            "{unorm:?}"
        );
        assert_eq!(uint_clear_color(unorm, [0xff, 0, 0, 0]), None, "{unorm:?}");
    }
    for refused in [Rg11b10Float, Rgb9e5Float, D32Float, Bc1] {
        assert_eq!(
            uint_clear_color(refused, [u32::MAX; 4]),
            None,
            "{refused:?}"
        );
    }
    // A raw buffer view (D3D12_BUFFER_UAV_FLAG_RAW): the first value alone.
    let raw = View::Unordered(0, 0, Some([0, 1, 0, 0, 64, 0, 0, 0, 1, 0]));
    assert_eq!(
        buffer_clear_byte(&raw, [0xabab_abab, 1, 2, 3], false),
        Some(0xab)
    );
    assert_eq!(buffer_clear_byte(&raw, [0x0000_00ab, 0, 0, 0], false), None);
    // A structured one (stride 16): the same.
    let structured = View::Unordered(0, 0, Some([0, 1, 0, 0, 4, 16, 0, 0, 0, 0]));
    assert_eq!(buffer_clear_byte(&structured, [0, 1, 2, 3], false), Some(0));
    // Typed R8G8B8A8_UINT (30): every channel's low byte counts.
    let typed = |dxgi| View::Unordered(0, 0, Some([dxgi, 1, 0, 0, 64, 0, 0, 0, 0, 0]));
    assert_eq!(
        buffer_clear_byte(&typed(30), [0x1ab, 0xab, 0x2ab, 0xab], false),
        Some(0xab)
    );
    assert_eq!(
        buffer_clear_byte(&typed(30), [0xab, 0xab, 0xab, 0xac], false),
        None
    );
    // Typed R32_UINT (42): one channel, so the others do not.
    assert_eq!(
        buffer_clear_byte(&typed(42), [0x0101_0101, 7, 7, 7], false),
        Some(1)
    );
    // Typed R8_UINT (62): the low byte of 0x101.
    assert_eq!(
        buffer_clear_byte(&typed(62), [0x101, 0, 0, 0], false),
        Some(1)
    );
    // A float clear: R32_FLOAT (41) takes the bits; R32_UINT zero only.
    assert_eq!(
        buffer_clear_byte(&typed(41), [0.0f32.to_bits(), 9, 9, 9], true),
        Some(0)
    );
    assert_eq!(
        buffer_clear_byte(&typed(42), [(-0.0f32).to_bits(), 9, 9, 9], true),
        Some(0)
    );
    assert_eq!(
        buffer_clear_byte(&typed(42), [1.0f32.to_bits(), 0, 0, 0], true),
        None
    );
    // All zeros, and a uint clear's all ones, whatever the format: R32G32B32_UINT (6) and
    // R32_SINT (43), which `descriptors::format` does not map, and a placed typed view.
    for dxgi in [6, 43] {
        assert_eq!(buffer_clear_byte(&typed(dxgi), [0; 4], false), Some(0));
        assert_eq!(buffer_clear_byte(&typed(dxgi), [0; 4], true), Some(0));
        assert_eq!(
            buffer_clear_byte(&typed(dxgi), [u32::MAX; 4], false),
            Some(0xff)
        );
        assert_eq!(
            buffer_clear_byte(&typed(dxgi), [u32::MAX; 4], true),
            None,
            "a NaN"
        );
        assert_eq!(
            buffer_clear_byte(&typed(dxgi), [0x0101_0101; 4], false),
            Some(1)
        );
    }
    // Formats `descriptors::format` does not map have their channels too: a one-channel SINT
    // format takes the first value alone, a 3-channel one three.
    assert_eq!(
        buffer_clear_byte(&typed(43), [u32::MAX, 0, 0, 0], false),
        Some(0xff),
        "R32_SINT -1"
    );
    assert_eq!(
        buffer_clear_byte(&typed(43), [0x0101_0101, 0, 0, 0], false),
        Some(1)
    );
    assert_eq!(
        buffer_clear_byte(&typed(59), [0x1_0202, 0, 0, 0], false),
        Some(2),
        "R16_SINT"
    );
    assert_eq!(
        buffer_clear_byte(&typed(64), [0x103, 9, 9, 9], false),
        Some(3),
        "R8_SINT"
    );
    assert_eq!(
        buffer_clear_byte(&typed(12), [0x0404, 0x10404, 0x0404, 0x0404], false),
        Some(4),
        "R16G16B16A16_UINT"
    );
    assert_eq!(
        buffer_clear_byte(&typed(6), [0x0505_0505, 0x0505_0505, 0x0505_0505, 7], false),
        Some(5),
        "R32G32B32_UINT"
    );
    assert_eq!(
        buffer_clear_byte(&typed(6), [0x0505_0505, 0x0505_0505, 6, 0], false),
        None
    );
    // A format with no table entry (A8_UNORM, 65): equal values only.
    assert_eq!(
        buffer_clear_byte(&typed(65), [0x0606_0606; 4], false),
        Some(6)
    );
    assert_eq!(
        buffer_clear_byte(&typed(65), [0x0606_0606, 0, 0, 0], false),
        None
    );
    let mut placed = [0u32; 16];
    (placed[0], placed[1], placed[4]) = (30, 1, 64);
    let placed = View::Placed(true, [0; 14], placed);
    assert_eq!(
        buffer_clear_byte(&placed, [0x1ab, 0xab, 0x2ab, 0xab], false),
        Some(0xab)
    );
    assert_eq!(
        buffer_clear_byte(&placed, [0xab, 0xab, 0xab, 0xac], false),
        None
    );
}
