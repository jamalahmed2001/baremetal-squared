//! Descriptor heaps, textures and samplers on Metal: compute shaders (our own HLSL, compiled by dxc
//! and converted by the Metal Shader Converter) reach buffers and textures only through descriptor
//! tables in a heap. Each test runs with `MTLResidencySet` residency and with `useResource` fallback.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use baremetal_metal::backend::{BarrierBefore, ComputeBackend, Dispatch, RootArgs};
use baremetal_metal::mem::page_size;
use baremetal_metal::metal::Metal;
use baremetal_metal::resources::*;

const N: usize = 4096;

#[test]
fn srv_and_uav_through_a_descriptor_table() {
    for m in backends() {
        let p = m.create_compute_pipeline(&fixture("heap_rw")).unwrap();
        // Two 16 KiB buffers = 32 KiB total; pages = ceil(32 KiB / page_size()).
        let pages = (2usize * 16 * 1024).div_ceil(page_size());
        let a = Arena::new(&m, pages);
        let half = a.region.len / 2;
        a.write(0, &(0..N as u32).collect::<Vec<_>>());
        let heap = m.create_heap(HeapKind::Resource, 16).unwrap();
        // Entries 5 and 6 are the table the root signature points at: SRV t0, UAV u0.
        m.write_buffer(&heap, 5, &a.buf, a.at(0), (N * 4) as u32);
        m.write_buffer(&heap, 6, &a.buf, a.at(half), (N * 4) as u32);
        let w = [Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[5, 7])
                .address(m.heap_address(&heap, 5)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps {
                resource: Some(&heap),
                sampler: None,
            },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 64, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }];
        run(&m, &w);
        let out: Vec<u32> = a.read(half, N);
        assert!(
            out.iter().enumerate().all(|(i, v)| *v == i as u32 * 5 + 7),
            "dst[i] must be src[i]*5+7"
        );
        // Re-pointing an entry takes effect: swap SRV and UAV roles' memory by rewriting entry 5.
        a.write(0, &vec![1u32; N]);
        m.write_buffer(&heap, 5, &a.buf, a.at(0), (N * 4) as u32);
        run(&m, &w);
        assert!(a.read::<u32>(half, N).iter().all(|v| *v == 12));
    }
}

/// A 2D/array/3D texture sampled at the cell centres of a `g` grid; one float4 per cell.
struct Grid<'a> {
    m: &'a Metal,
    dxil: &'a [u8],
    g: [u32; 2],
    z: usize,
    filter: Filter,
}

impl Grid<'_> {
    fn run(&self, tex: &<Metal as ResourceBackend>::Texture) -> Vec<[f32; 4]> {
        self.sample(tex, false)
    }

    /// [`Self::run`], with the texture's entry cleared (`clear_entry`) before the dispatch when
    /// `cleared`.
    fn sample(&self, tex: &<Metal as ResourceBackend>::Texture, cleared: bool) -> Vec<[f32; 4]> {
        self.sample_with(tex, cleared, 0.0, 0.0)
    }

    /// [`Self::sample`] through an entry written with minimum LOD clamp `min_lod`.
    fn sample_clamped(&self, tex: &<Metal as ResourceBackend>::Texture, cleared: bool, min_lod: f32) -> Vec<[f32; 4]> {
        self.sample_with(tex, cleared, min_lod, 0.0)
    }

    /// [`Self::sample`] with the texture's entry clamped at `min_lod` and the sampler's entry
    /// biased by `lod_bias`.
    fn sample_with(&self, tex: &<Metal as ResourceBackend>::Texture, cleared: bool, min_lod: f32, lod_bias: f32) -> Vec<[f32; 4]> {
        let m = self.m;
        let p = m.create_compute_pipeline(self.dxil).unwrap();
        let cells = self.g[0] as usize * self.g[1] as usize * self.z;
        let a = Arena::new(
            m,
            (cells * 16)
                .div_ceil(baremetal_metal::mem::page_size())
                .max(1),
        );
        a.write(0, &vec![0xdead_beefu32; cells * 4]);
        let res = m.create_heap(HeapKind::Resource, 4).unwrap();
        let smp = m.create_heap(HeapKind::Sampler, 2).unwrap();
        m.write_texture(&res, 0, tex, min_lod);
        if cleared {
            m.clear_entry(&res, 0);
        }
        m.write_buffer(&res, 1, &a.buf, a.at(0), (cells * 16) as u32);
        let s = m
            .create_sampler(&SamplerDesc {
                min: self.filter,
                mag: self.filter,
                ..SamplerDesc::default()
            })
            .unwrap();
        m.write_sampler(&smp, 0, &s, lod_bias);
        let w = [Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&self.g)
                .address(m.heap_address(&res, 0))
                .address(m.heap_address(&smp, 0)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps {
                resource: Some(&res),
                sampler: Some(&smp),
            },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [
                self.g[0].div_ceil(4) as usize,
                self.g[1].div_ceil(4) as usize,
                self.z,
            ],
            threads_per_group: [4, 4, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }];
        run(m, &w);
        let f: Vec<f32> = a.read(0, cells * 4);
        f.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
    }
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 0.01
}

fn d2(f: Format, w: usize, h: usize) -> TextureDesc {
    TextureDesc::d2(f, w, h)
}

#[test]
fn sample_rgba8_2d() {
    for m in backends() {
        let t = m.create_texture(&d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        let px: Vec<u8> = (0..16)
            .flat_map(|i| [(i % 4) as u8 * 60, (i / 4) as u8 * 60, 128, 255])
            .collect();
        m.upload_texture(&t, 0, 0, &px, 16, 0);
        let g = Grid {
            m: &m,
            dxil: &fixture("sample2d"),
            g: [4, 4],
            z: 1,
            filter: Filter::Nearest,
        };
        let out = g.run(&t);
        for (i, c) in out.iter().enumerate() {
            let want = [
                (i % 4) as f32 * 60.0 / 255.0,
                (i / 4) as f32 * 60.0 / 255.0,
                128.0 / 255.0,
                1.0,
            ];
            assert!(
                (0..4).all(|k| near(c[k], want[k])),
                "texel {i}: {c:?} != {want:?}"
            );
        }
    }
}

#[test]
fn sample_rgba16f_and_r32f() {
    let Some(m) = backend() else { return };
    // Exact half floats: 0 = 0x0000, 0.25 = 0x3400, 0.5 = 0x3800, 1 = 0x3C00.
    let h = [0x0000u16, 0x3400, 0x3800, 0x3c00];
    let t = m.create_texture(&d2(Format::Rgba16Float, 2, 2)).unwrap();
    let px: Vec<u16> = (0..4)
        .flat_map(|i| [h[i], h[(i + 1) % 4], h[(i + 2) % 4], 0x3c00])
        .collect();
    m.upload_texture(&t, 0, 0, bytes(&px), 16, 0);
    let g = Grid {
        m: &m,
        dxil: &fixture("sample2d"),
        g: [2, 2],
        z: 1,
        filter: Filter::Nearest,
    };
    let v = [0.0, 0.25, 0.5, 1.0];
    for (i, c) in g.run(&t).iter().enumerate() {
        assert_eq!(*c, [v[i], v[(i + 1) % 4], v[(i + 2) % 4], 1.0], "texel {i}");
    }

    let t = m.create_texture(&d2(Format::R32Float, 2, 2)).unwrap();
    m.upload_texture(&t, 0, 0, bytes(&[1.5f32, -2.0, 3.25, 4.0]), 8, 0);
    let out = g.run(&t);
    assert_eq!(
        out.iter().map(|c| c[0]).collect::<Vec<_>>(),
        [1.5, -2.0, 3.25, 4.0]
    );
}

fn bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices of ints and floats.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

#[test]
fn sample_bc1_and_create_every_bc_format() {
    let Some(m) = backend() else { return };
    // 8x8 BC1 = 2x2 blocks: red, green, blue, white (colour0 = RGB565, colour1 = 0, all indices 0).
    let blk = |c: u16| {
        let mut b = c.to_le_bytes().to_vec();
        b.extend([0u8; 6]);
        b
    };
    let data: Vec<u8> = [0xf800u16, 0x07e0, 0x001f, 0xffff]
        .iter()
        .flat_map(|c| blk(*c))
        .collect();
    let t = m.create_texture(&d2(Format::Bc1, 8, 8)).unwrap();
    m.upload_texture(&t, 0, 0, &data, Format::Bc1.row_bytes(8), 0);
    let g = Grid {
        m: &m,
        dxil: &fixture("sample2d"),
        g: [8, 8],
        z: 1,
        filter: Filter::Nearest,
    };
    let out = g.run(&t);
    let want = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    for (i, c) in out.iter().enumerate() {
        let w = want[(i / 8 / 4) * 2 + (i % 8) / 4];
        assert!(
            (0..3).all(|k| near(c[k], w[k])) && near(c[3], 1.0),
            "texel {i}: {c:?} != {w:?}"
        );
    }
    for f in [
        Format::Bc1,
        Format::Bc2,
        Format::Bc3,
        Format::Bc4,
        Format::Bc5,
        Format::Bc6h,
        Format::Bc6hSigned,
        Format::Bc7,
    ] {
        let t = m
            .create_texture(&d2(f, 16, 16))
            .unwrap_or_else(|e| panic!("{f:?}: {e}"));
        m.upload_texture(
            &t,
            0,
            0,
            &vec![0u8; f.row_bytes(16) * 4],
            f.row_bytes(16),
            0,
        );
    }
}

/// The alpha (and the one- and two-channel values) of block formats with it, one 4x4 block each:
/// BC1 in its three-colour mode (colour0 <= colour1) with every index 3 is transparent black;
/// BC3's alpha block with every index 0 is alpha0; BC4 and BC5 read their endpoint 0 (index 0),
/// with alpha 1 and absent channels 0.
#[test]
fn bc_formats_decode_their_alpha() {
    let Some(m) = backend() else { return };
    let cases: [(Format, Vec<u8>, [f32; 4]); 4] = [
        (Format::Bc1, vec![0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff], [0.0; 4]),
        (
            Format::Bc3,
            [&[0x40u8, 0, 0, 0, 0, 0, 0, 0][..], &[0xff, 0xff, 0, 0, 0, 0, 0, 0]].concat(),
            [1.0, 1.0, 1.0, 64.0 / 255.0],
        ),
        (Format::Bc4, vec![0x80, 0, 0, 0, 0, 0, 0, 0], [128.0 / 255.0, 0.0, 0.0, 1.0]),
        (
            Format::Bc5,
            [&[0x40u8, 0, 0, 0, 0, 0, 0, 0][..], &[0xc0, 0, 0, 0, 0, 0, 0, 0]].concat(),
            [64.0 / 255.0, 192.0 / 255.0, 0.0, 1.0],
        ),
    ];
    for (f, block, want) in cases {
        let t = m.create_texture(&d2(f, 4, 4)).unwrap();
        m.upload_texture(&t, 0, 0, &block, f.row_bytes(4), 0);
        let g = Grid { m: &m, dxil: &fixture("sample2d"), g: [4, 4], z: 1, filter: Filter::Nearest };
        for (i, c) in g.run(&t).iter().enumerate() {
            assert!((0..4).all(|k| near(c[k], want[k])), "{f:?} texel {i}: {c:?} != {want:?}");
        }
    }
}

/// One BC6H block, mode 11 (mode bits `00011`: one region, 10-bit endpoints, not transformed),
/// endpoint 0 = (0x100, 0x300, 0), every index 0, so every texel is endpoint 0. Decoded as
/// Microsoft's "BC6H Format" page and the reference decoder (DirectXTex `BC6HBC7.cpp`,
/// `Unquantize` and `FinishUnquantize`) say:
/// - unsigned (`BC6H_UF16`): `(x << 16 | 0x8000) >> 10`, then `* 31 >> 6`, as half bits:
///   0x100 -> 0x1F0F = 1807 / 2^18, 0x300 -> 0x5D0F = 323.75;
/// - signed (`BC6H_SF16`): endpoints are 10-bit two's complement, so 0x300 is -256;
///   `(|x| << 15 | 0x4000) >> 9`, then `* 31 >> 5`, sign kept: 0x100 -> 0x3E1F = 1567 / 1024,
///   0x300 -> 0xBE1F = -1567 / 1024.
///
/// Metal's `BC6H_RGBFloat` is the signed format and `BC6H_RGBUfloat` the unsigned one; the host
/// used the signed one for DXGI 95.
#[test]
fn sample_bc6h_unsigned_and_signed() {
    let Some(m) = backend() else { return };
    let block = (0b00011u128 | 0x100 << 5 | 0x300 << 15).to_le_bytes();
    let close = |a: f32, b: f32| (a - b).abs() <= 1e-3 * b.abs().max(1.0);
    for (format, want) in [
        (Format::Bc6h, [1807.0 / 262_144.0, 323.75, 0.0]),
        (Format::Bc6hSigned, [1567.0 / 1024.0, -1567.0 / 1024.0, 0.0]),
    ] {
        let t = m.create_texture(&d2(format, 4, 4)).unwrap();
        m.upload_texture(&t, 0, 0, &block, format.row_bytes(4), 0);
        let g = Grid {
            m: &m,
            dxil: &fixture("sample2d"),
            g: [4, 4],
            z: 1,
            filter: Filter::Nearest,
        };
        for (i, c) in g.run(&t).iter().enumerate() {
            assert!(
                (0..3).all(|k| close(c[k], want[k])) && near(c[3], 1.0),
                "{format:?} texel {i}: {c:?} != {want:?}"
            );
        }
    }
}

#[test]
fn sample_2d_array_and_3d() {
    let Some(m) = backend() else { return };
    let mut d = d2(Format::Rgba8Unorm, 4, 4);
    d.dim = TexDim::D2Array;
    d.depth_or_layers = 3;
    let t = m.create_texture(&d).unwrap();
    for s in 0..3u8 {
        let px: Vec<u8> = (0..16)
            .flat_map(|i| [s * 100, (i % 4) as u8 * 60, (i / 4) as u8 * 60, 255])
            .collect();
        m.upload_texture(&t, 0, s as usize, &px, 16, 0);
    }
    let g = Grid {
        m: &m,
        dxil: &fixture("sample2darray"),
        g: [4, 4],
        z: 3,
        filter: Filter::Nearest,
    };
    for (i, c) in g.run(&t).iter().enumerate() {
        let (s, x, y) = (i / 16, i % 4, (i / 4) % 4);
        let want = [
            s as f32 * 100.0 / 255.0,
            x as f32 * 60.0 / 255.0,
            y as f32 * 60.0 / 255.0,
        ];
        assert!(
            (0..3).all(|k| near(c[k], want[k])),
            "slice {s} texel {x},{y}: {c:?}"
        );
    }

    let mut d = d2(Format::Rgba8Unorm, 4, 4);
    d.dim = TexDim::D3;
    d.depth_or_layers = 4;
    let t = m.create_texture(&d).unwrap();
    let px: Vec<u8> = (0..64)
        .flat_map(|i| {
            [
                (i % 4) as u8 * 60,
                ((i / 4) % 4) as u8 * 60,
                (i / 16) as u8 * 60,
                255,
            ]
        })
        .collect();
    m.upload_texture(&t, 0, 0, &px, 16, 64);
    let g = Grid {
        m: &m,
        dxil: &fixture("sample3d"),
        g: [4, 4],
        z: 4,
        filter: Filter::Nearest,
    };
    for (i, c) in g.run(&t).iter().enumerate() {
        let (x, y, z) = (i % 4, (i / 4) % 4, i / 16);
        let want = [
            x as f32 * 60.0 / 255.0,
            y as f32 * 60.0 / 255.0,
            z as f32 * 60.0 / 255.0,
        ];
        assert!(
            (0..3).all(|k| near(c[k], want[k])),
            "voxel {x},{y},{z}: {c:?}"
        );
    }
}

/// What a shader samples through an entry `clear_entry` emptied (as the host does for a texture
/// given up under the texture budget, or released): zeros, a transparent black texel, not the
/// texture it showed and not a fault.
#[test]
fn sampling_a_cleared_entry_reads_transparent_black() {
    let Some(m) = backend() else { return };
    let t = m.create_texture(&d2(Format::Rgba8Unorm, 2, 2)).unwrap();
    m.upload_texture(&t, 0, 0, &[200u8; 16], 8, 0);
    let g = Grid {
        m: &m,
        dxil: &fixture("sample2d"),
        g: [2, 2],
        z: 1,
        filter: Filter::Nearest,
    };
    assert!(g.run(&t).iter().all(|c| near(c[0], 200.0 / 255.0)), "shown");
    assert_eq!(g.sample(&t, true), vec![[0.0; 4]; 4], "cleared");
}

/// An entry's minimum LOD clamp (`IRDescriptorTableSetTexture`'s `minLODClamp`, what the host
/// writes for a view's `ResourceMinLODClamp`) keeps a sample at LOD 0 off the finer mips. The
/// converter applies it only with `IRCompatibilityFlagTextureMinLODClamp`: without that flag the
/// gradient sample here read mip 0 at every clamp. Measured, not asserted: a `SampleLevel` (an
/// explicit LOD) reads mip 0 whatever the clamp, with or without the flag (M-series, macOS 26;
/// Metal's `level()` sample takes no clamp).
#[test]
fn an_entrys_min_lod_clamp_keeps_samples_off_finer_mips() {
    let Some(m) = backend() else { return };
    let mut d = d2(Format::Rgba8Unorm, 4, 4);
    d.mips = 3;
    let t = m.create_texture(&d).unwrap();
    for (mip, (w, v)) in [(4usize, 0u8), (2, 200), (1, 50)].into_iter().enumerate() {
        m.upload_texture(&t, mip, 0, &vec![v; w * w * 4], w * 4, 0);
    }
    let g = Grid { m: &m, dxil: &fixture("sample2d_grad"), g: [2, 2], z: 1, filter: Filter::Nearest };
    let at = |min_lod| g.sample_clamped(&t, false, min_lod);
    assert!(at(0.0).iter().all(|c| near(c[0], 0.0)), "no clamp: mip 0");
    assert!(at(1.0).iter().all(|c| near(c[0], 200.0 / 255.0)), "clamp 1: mip 1");
    assert!(at(2.0).iter().all(|c| near(c[0], 50.0 / 255.0)), "clamp 2: mip 2");
}

/// A sampler entry's LOD bias (`IRDescriptorTableSetSampler`'s `lodBias`, what the host writes
/// for a sampler's `MipLODBias`) moves a sample to a coarser mip. The converter applies it only
/// with `IRCompatibilityFlagSamplerLODBias`: without that flag the `SampleLevel` here read mip 0
/// at every bias. Measured, not asserted: a `SampleGrad` reads mip 0 whatever the bias, with or
/// without the flag (Metal's gradient sample takes no bias).
#[test]
fn a_sampler_entrys_lod_bias_moves_samples_to_coarser_mips() {
    let Some(m) = backend() else { return };
    let mut d = d2(Format::Rgba8Unorm, 4, 4);
    d.mips = 3;
    let t = m.create_texture(&d).unwrap();
    for (mip, (w, v)) in [(4usize, 0u8), (2, 200), (1, 50)].into_iter().enumerate() {
        m.upload_texture(&t, mip, 0, &vec![v; w * w * 4], w * 4, 0);
    }
    let g = Grid { m: &m, dxil: &fixture("sample2d"), g: [2, 2], z: 1, filter: Filter::Nearest };
    let at = |bias| g.sample_with(&t, false, 0.0, bias);
    assert!(at(0.0).iter().all(|c| near(c[0], 0.0)), "no bias: mip 0");
    assert!(at(1.0).iter().all(|c| near(c[0], 200.0 / 255.0)), "bias 1: mip 1");
    assert!(at(2.0).iter().all(|c| near(c[0], 50.0 / 255.0)), "bias 2: mip 2");
}

#[test]
fn texture_views_and_sampler_filters() {
    let Some(m) = backend() else { return };
    // A 4x4 texture with 3 mips: mip 0 all 0, mip 1 (2x2) all 200, mip 2 all 50. A view of mip 1 only.
    let mut d = d2(Format::Rgba8Unorm, 4, 4);
    d.mips = 3;
    let t = m.create_texture(&d).unwrap();
    for (mip, (w, v)) in [(4usize, 0u8), (2, 200), (1, 50)].into_iter().enumerate() {
        m.upload_texture(&t, mip, 0, &vec![v; w * w * 4], w * 4, 0);
    }
    let view = m
        .create_texture_view(
            &t,
            &ViewDesc {
                format: Format::Rgba8Unorm,
                dim: None,
                mips: (1, 1),
                slices: (0, 1),
                swizzle: ViewDesc::IDENTITY,
            },
        )
        .unwrap();
    let g = Grid {
        m: &m,
        dxil: &fixture("sample2d"),
        g: [2, 2],
        z: 1,
        filter: Filter::Nearest,
    };
    assert!(
        g.run(&view).iter().all(|c| near(c[0], 200.0 / 255.0)),
        "view of mip 1"
    );

    // The same bytes read as sRGB: 128 decodes to ~0.2158 instead of 0.502.
    let t = m.create_texture(&d2(Format::Rgba8Unorm, 2, 2)).unwrap();
    m.upload_texture(&t, 0, 0, &[128u8; 16], 8, 0);
    let srgb = m
        .create_texture_view(
            &t,
            &ViewDesc {
                format: Format::Rgba8UnormSrgb,
                dim: None,
                mips: (0, 1),
                slices: (0, 1),
                swizzle: ViewDesc::IDENTITY,
            },
        )
        .unwrap();
    assert!(g.run(&t).iter().all(|c| near(c[0], 0.502)));
    assert!(g.run(&srgb).iter().all(|c| near(c[0], 0.2158)));

    // A format Metal cannot cast the texture to is an error, not Metal's assertion (a title view
    // left over a resource object the title made anew); one of the same texel size is a view.
    let view = |format| m.create_texture_view(&t, &ViewDesc { format, dim: None, mips: (0, 1), slices: (0, 1), swizzle: ViewDesc::IDENTITY });
    for format in [Format::R8Unorm, Format::Bc1, Format::Rgba16Float, Format::D32Float] {
        assert!(view(format).is_err(), "{format:?}");
    }
    for format in [Format::R32Uint, Format::Rgb10a2Unorm, Format::Bgra8Unorm] {
        assert!(view(format).is_ok(), "{format:?}");
    }
    let bc = m.create_texture(&d2(Format::Bc7, 4, 4)).unwrap();
    let view = |format| m.create_texture_view(&bc, &ViewDesc { format, dim: None, mips: (0, 1), slices: (0, 1), swizzle: ViewDesc::IDENTITY });
    assert!(view(Format::Bc7Srgb).is_ok() && view(Format::Bc3).is_err() && view(Format::Rgba32Float).is_err());

    // Filters: a 2x2 texture, red 0 | 255 (both rows), sampled on a 4x4 grid. Nearest only ever
    // returns the two texel values; linear blends between the texel centres.
    let t = m.create_texture(&d2(Format::Rgba8Unorm, 2, 2)).unwrap();
    let px = [0u8, 0, 0, 255, 255, 0, 0, 255, 0, 0, 0, 255, 255, 0, 0, 255];
    m.upload_texture(&t, 0, 0, &px, 8, 0);
    let run = |filter| {
        Grid {
            m: &m,
            dxil: &fixture("sample2d"),
            g: [4, 4],
            z: 1,
            filter,
        }
        .run(&t)
    };
    assert!(
        run(Filter::Nearest)
            .iter()
            .all(|c| c[0] == 0.0 || c[0] == 1.0)
    );
    let lin = run(Filter::Linear);
    assert!(
        lin.iter().any(|c| c[0] > 0.1 && c[0] < 0.9),
        "linear must blend: {lin:?}"
    );
}

#[test]
fn texture_over_zero_copy_memory() {
    let Some(m) = backend() else { return };
    let a = Arena::new(&m, 2);
    let align = m.linear_alignment(Format::Rgba8Unorm);
    let pitch = 16usize.next_multiple_of(align);
    // The texture starts one alignment unit into the arena, like a title resource at an offset.
    let base = align;
    let px = |v: u8| -> Vec<u8> {
        (0..4)
            .flat_map(|r| {
                (0..pitch).map(move |c| {
                    if c < 16 {
                        v + r as u8 + (c / 4) as u8
                    } else {
                        0
                    }
                })
            })
            .collect()
    };
    a.write(base, &px(10));
    let t = m
        .create_texture_over_memory(&a.buf, a.at(base), &d2(Format::Rgba8Unorm, 4, 4), pitch)
        .unwrap();
    let g = Grid {
        m: &m,
        dxil: &fixture("sample2d"),
        g: [4, 4],
        z: 1,
        filter: Filter::Nearest,
    };
    let check = |v: u8| {
        for (i, c) in g.run(&t).iter().enumerate() {
            let want = (v as usize + i / 4 + i % 4) as f32 / 255.0;
            assert!(near(c[0], want), "texel {i}: {} != {want}", c[0]);
        }
    };
    check(10);
    // A CPU write into the title memory after the texture exists is seen by the next dispatch.
    a.write(base, &px(60));
    check(60);
}

/// The packed 16-bit formats' bit order: `BGR5A1Unorm` is DXGI's `B5G5R5A1_UNORM` (blue in the low
/// bits, alpha the top one); `ABGR4Unorm` has alpha in the low nibble and red in the top one, where
/// DXGI's `B4G4R4A4_UNORM` has blue low and alpha top.
#[test]
fn packed_16_bit_channel_order() {
    let Some(m) = backend() else { return };
    let rgba = [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    for (f, px, want) in [
        (Format::Bgr5a1Unorm, [0x001fu16, 0x03e0, 0x7c00, 0x8000], rgba),
        (Format::Abgr4Unorm, [0x00f0, 0x0f00, 0xf000, 0x000f], rgba),
    ] {
        let t = m.create_texture(&d2(f, 2, 2)).unwrap();
        m.upload_texture(&t, 0, 0, bytes(&px), 4, 0);
        let g = Grid { m: &m, dxil: &fixture("sample2d"), g: [2, 2], z: 1, filter: Filter::Nearest };
        assert_eq!(g.run(&t), want, "{f:?}");
    }
}

/// Overwriting heap entries (including sharing one texture across multiple slots) detaches
/// replaced allocations from the heap's residency set before dropping them, and dropping the
/// heap detaches all remaining allocations cleanly.
#[test]
fn heap_overwrite_detaches_replaced_residency_allocations() {
    for m in backends() {
        let heap = m.create_heap(HeapKind::Resource, 4).unwrap();
        let t1 = m.create_texture(&d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        let t2 = m.create_texture(&d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        // Bind t1 in two slots, then replace one (t1 still resident via slot 1), then the other.
        m.write_texture(&heap, 0, &t1, 0.0);
        m.write_texture(&heap, 1, &t1, 0.0);
        m.write_texture(&heap, 0, &t2, 0.0);
        m.write_texture(&heap, 1, &t2, 0.0);
        drop(t1);
        // Overwrite with a new texture and drop both heap and remaining textures.
        let t3 = m.create_texture(&d2(Format::Rgba8Unorm, 2, 2)).unwrap();
        m.write_texture(&heap, 0, &t3, 0.0);
        drop(t2);
        drop(heap);
        drop(t3);
    }
}

/// The indirect tests' arena: the source at 0, the records after it, the destination at half.
/// In bytes, not pages: 4 KiB pages (x86_64 under Rosetta) would leave 3 pages too small.
const INDIRECT_ARENA: usize = 48 * 1024;

#[test]
fn indirect_dispatch_reads_its_group_counts_from_title_memory() {
    for m in backends() {
        let p = m.create_compute_pipeline(&fixture("heap_rw")).unwrap();
        let a = Arena::new(&m, INDIRECT_ARENA.div_ceil(page_size()));
        let (dst, record) = (a.region.len / 2, N * 4);
        a.write(0, &(0..N as u32).collect::<Vec<_>>());
        // `D3D12_DISPATCH_ARGUMENTS`: half the groups.
        a.write(record, &[(N / 128) as u32, 1, 1]);
        let heap = m.create_heap(HeapKind::Resource, 16).unwrap();
        m.write_buffer(&heap, 5, &a.buf, a.at(0), (N * 4) as u32);
        m.write_buffer(&heap, 6, &a.buf, a.at(dst), (N * 4) as u32);
        let w = [Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[5, 7])
                .address(m.heap_address(&heap, 5)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps {
                resource: Some(&heap),
                sampler: None,
            },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [0, 0, 0],
            threads_per_group: [64, 1, 1],
            indirect: Some((&a.buf, a.at(record) as *const u8)),
            count: None,
            barrier_before: BarrierBefore::None,
        }];
        run(&m, &w);
        let out: Vec<u32> = a.read(dst, N);
        assert!(out[..N / 2].iter().enumerate().all(|(i, v)| *v == i as u32 * 5 + 7));
        assert!(out[N / 2..].iter().all(|v| *v == 0), "groups past the record's count do not run");
    }
}

/// One indirect dispatch of `heap_rw` with `record`; returns the destination.
fn indirect(m: &Metal, record: [u32; 3]) -> Vec<u32> {
    let p = m.create_compute_pipeline(&fixture("heap_rw")).unwrap();
    let a = Arena::new(m, INDIRECT_ARENA.div_ceil(page_size()));
    let (dst, at) = (a.region.len / 2, N * 4);
    a.write(0, &(0..N as u32).collect::<Vec<_>>());
    a.write(at, &record);
    let heap = m.create_heap(HeapKind::Resource, 16).unwrap();
    m.write_buffer(&heap, 5, &a.buf, a.at(0), (N * 4) as u32);
    m.write_buffer(&heap, 6, &a.buf, a.at(dst), (N * 4) as u32);
    let w = [Dispatch {
        pipeline: &p,
        root: RootArgs::default().constants(&[5, 7]).address(m.heap_address(&heap, 5)),
        resources: vec![],
        heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
        heap_access: Default::default(),
        root_heap_views: None,
        groups: [0, 0, 0],
        threads_per_group: [64, 1, 1],
        indirect: Some((&a.buf, a.at(at) as *const u8)),
        count: None,
        barrier_before: BarrierBefore::None,
    }];
    run(m, &w);
    a.read(dst, N)
}

/// A record that asks for more than 2^22 groups in all is what its writer left unfinished there:
/// it dispatches nothing (Metal would run it, for as long as it takes).
#[test]
fn an_indirect_dispatch_past_the_most_groups_runs_nothing() {
    for m in backends() {
        let half = (N / 128) as u32;
        for record in [[half, 1 << 20, 1], [half, 1_182_027_346, 1_314_076_063], [1 << 16, 1 << 16, 1 << 16]] {
            let out = indirect(&m, record);
            assert!(out.iter().all(|v| *v == 0), "{record:?}: {:?}", &out[..4]);
        }
        // More than D3D12's 65,535 groups in one dimension still runs: the title asks for that.
        let out = indirect(&m, [half, 1, 70_000]);
        assert!(out[..N / 2].iter().enumerate().all(|(i, v)| *v == i as u32 * 5 + 7), "{:?}", &out[..4]);
        assert!(out[N / 2..].iter().all(|v| *v == 0));
    }
}

#[test]
fn a_count_buffer_limits_the_indirect_dispatches_that_run() {
    for m in backends() {
        let p = m.create_compute_pipeline(&fixture("heap_rw")).unwrap();
        // Three records of 2, 4 and 8 groups of 64: what ran shows in how much was written.
        for (count, written) in [(2u32, 256), (0, 0), (5, 512)] {
            let a = Arena::new(&m, INDIRECT_ARENA.div_ceil(page_size()));
            let (dst, records, counter) = (a.region.len / 2, N * 4, N * 4 + 64);
            a.write(0, &(0..N as u32).collect::<Vec<_>>());
            a.write(records, &[2u32, 1, 1, 4, 1, 1, 8, 1, 1]);
            a.write(counter, &[count]);
            let heap = m.create_heap(HeapKind::Resource, 16).unwrap();
            m.write_buffer(&heap, 5, &a.buf, a.at(0), (N * 4) as u32);
            m.write_buffer(&heap, 6, &a.buf, a.at(dst), (N * 4) as u32);
            let w: Vec<_> = (0..3u32)
                .map(|i| Dispatch {
                    pipeline: &p,
                    root: RootArgs::default()
                        .constants(&[5, 7])
                        .address(m.heap_address(&heap, 5)),
                    resources: vec![],
                    heaps: baremetal_metal::backend::Heaps {
                        resource: Some(&heap),
                        sampler: None,
                    },
                    heap_access: Default::default(),
                    root_heap_views: None,
                    groups: [0, 0, 0],
                    threads_per_group: [64, 1, 1],
                    indirect: Some((&a.buf, a.at(records + 12 * i as usize) as *const u8)),
                    count: Some((&a.buf, a.at(counter) as *const u8, i)),
                    barrier_before: BarrierBefore::None,
                })
                .collect();
            run(&m, &w);
            let out: Vec<u32> = a.read(dst, N);
            let want: Vec<u32> = (0..N as u32)
                .map(|i| if (i as usize) < written { i * 5 + 7 } else { 0 })
                .collect();
            assert_eq!(out, want, "count {count}");
        }
    }
}

#[test]
fn zero_sized_dispatch_and_blit_do_not_fail_validation() {
    for m in backends() {
        let p = m.create_compute_pipeline(&fixture("heap_rw")).unwrap();
        let a = Arena::new(&m, 1);
        let heap = m.create_heap(HeapKind::Resource, 16).unwrap();
        m.write_buffer(&heap, 5, &a.buf, a.at(0), 64);
        m.write_buffer(&heap, 6, &a.buf, a.at(64), 64);
        let q = m.create_queue().unwrap();
        let fence = m.create_fence(0).unwrap();
        let dispatches = [Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[5, 7])
                .address(m.heap_address(&heap, 5)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps {
                resource: Some(&heap),
                sampler: None,
            },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [0, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }];
        let blits = vec![
            BlitOp::Fill { dst: (&a.buf, a.at(0) as *const u8), len: 0, value: 0xaa },
            BlitOp::Copy { src: (&a.buf, a.at(0) as *const u8), dst: (&a.buf, a.at(64) as *const u8), len: 0 },
        ];
        let passes = [Pass::Compute(&dispatches), Pass::Blit(blits)];
        let signals = [(&fence, 1)];
        m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &signals }).unwrap();
        assert!(m.wait(&fence, 1, 5000));
    }
}

#[test]
fn texture_blit_ops_copy_between_textures_and_buffers() {
    let Some(m) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let q = m.create_queue().unwrap();
    let f = m.create_fence(0).unwrap();
    let a = Arena::new(&m, 0x20000);

    let (w, h) = (8usize, 8usize);
    let pitch = 256usize;
    let src_data: Vec<u8> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| [x as u8 * 17, y as u8 * 29, 99, 255]))
        .collect();
    let mut staged = vec![0u8; (h - 1) * pitch + w * 4];
    for y in 0..h {
        staged[y * pitch..y * pitch + w * 4].copy_from_slice(&src_data[y * w * 4..(y + 1) * w * 4]);
    }
    a.write(0, &staged);

    let desc = TextureDesc {
        dim: TexDim::D2,
        format: Format::Rgba8Unorm,
        width: w,
        height: h,
        depth_or_layers: 1,
        mips: 1,
        render_target: false,
        unordered_access: false,
    };
    let tex_a = m.create_texture(&desc).unwrap();
    let mut srgb_desc = desc;
    srgb_desc.format = Format::Rgba8UnormSrgb;
    let tex_b = m.create_texture(&srgb_desc).unwrap();
    let dst_off = 0x10000;

    let passes = [Pass::Blit(vec![
        BlitOp::CopyBufferToTexture {
            src: (&a.buf, a.at(0) as *const u8),
            len: staged.len(),
            row_pitch: pitch,
            slice_pitch: pitch * h,
            size: [w, h, 1],
            dst: &tex_a,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [0, 0, 0],
        },
        BlitOp::CopyTexture {
            src: &tex_a,
            src_mip: 0,
            src_slice: 0,
            src_origin: [2, 1, 0],
            size: [4, 4, 1],
            dst: &tex_b,
            dst_mip: 0,
            dst_slice: 0,
            dst_origin: [1, 2, 0],
        },
        BlitOp::CopyTextureToBuffer {
            src: &tex_b,
            src_mip: 0,
            src_slice: 0,
            src_origin: [1, 2, 0],
            size: [4, 4, 1],
            dst: (&a.buf, a.at(dst_off) as *const u8),
            len: 3 * pitch + 16,
            row_pitch: pitch,
            slice_pitch: pitch * 4,
        },
    ])];
    m.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &[(&f, 1)] })
        .unwrap();
    assert!(m.wait(&f, 1, 5000));

    let out: Vec<u8> = a.read(dst_off, 3 * pitch + 16);
    for row in 0..4 {
        for col in 0..4 {
            let at = row * pitch + col * 4;
            assert_eq!(
                &out[at..at + 4],
                &[(col as u8 + 2) * 17, (row as u8 + 1) * 29, 99, 255],
                "texel ({col}, {row})"
            );
        }
    }
}

/// One dispatch of `dxil` writing `tex` through a UAV (table entry 0) over a `w` x `h` grid of
/// 4x4 groups, `k` its root constants.
fn fill(m: &Metal, dxil: &[u8], tex: &<Metal as ResourceBackend>::Texture, k: &[u32], g: [usize; 3], w: usize, h: usize) {
    let p = m.create_compute_pipeline(dxil).unwrap();
    let res = m.create_heap(HeapKind::Resource, 2).unwrap();
    m.write_texture(&res, 0, tex, 0.0);
    let mut root = RootArgs::default();
    if !k.is_empty() {
        root = root.constants(k);
    }
    run(
        m,
        &[Dispatch {
            pipeline: &p,
            root: root.address(m.heap_address(&res, 0)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&res), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [w.div_ceil(g[0]), h.div_ceil(g[1]), 1],
            threads_per_group: g,
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        }],
    );
}

/// A view with a component mapping (D3D12's `Shader4ComponentMapping`, as the host gives it):
/// red reads alpha, green a forced 1, blue red, alpha a forced 0.
#[test]
fn a_view_samples_through_its_component_mapping() {
    let Some(m) = backend() else { return };
    let t = m.create_texture(&d2(Format::Rgba8Unorm, 4, 4)).unwrap();
    let texels: Vec<u8> = [51u8, 102, 153, 204].repeat(16);
    m.upload_texture(&t, 0, 0, &texels, 16, 0);
    let view = m
        .create_texture_view(&t, &ViewDesc { format: Format::Rgba8Unorm, dim: None, mips: (0, 1), slices: (0, 1), swizzle: [3, 5, 0, 4] })
        .unwrap();
    let g = Grid { m: &m, dxil: &fixture("sample2d"), g: [4, 4], z: 1, filter: Filter::Nearest };
    for (i, c) in g.run(&view).iter().enumerate() {
        let want = [0.8, 1.0, 0.2, 0.0];
        assert!((0..4).all(|k| near(c[k], want[k])), "texel {i}: {c:?} != {want:?}");
    }
}

/// A title's R9G9B9E5 view over an R32_UINT texture compute writes (fix 5): Metal casts the
/// integer texture to `RGB9E5Float`, and a sample of the view decodes the bits the dispatch stored.
#[test]
fn an_rgb9e5_view_reads_what_compute_stored_as_r32_uint() {
    let Some(m) = backend() else { return };
    let mut d = d2(Format::R32Uint, 4, 4);
    d.unordered_access = true;
    let t = m.create_texture(&d).unwrap();
    // Exponent 16 (scale 2^-8), red mantissa 256 (1.0, plus the shader's x + 4y), green 128
    // (0.5), blue 64 (0.25).
    let k = 256 | 128 << 9 | 64 << 18 | 16 << 27;
    fill(&m, &fixture("uint_fill"), &t, &[k], [4, 4, 1], 4, 4);
    let view = m
        .create_texture_view(&t, &ViewDesc { format: Format::Rgb9e5Float, dim: None, mips: (0, 1), slices: (0, 1), swizzle: ViewDesc::IDENTITY })
        .expect("an RGB9E5 view of an R32Uint texture");
    let g = Grid { m: &m, dxil: &fixture("sample2d"), g: [4, 4], z: 1, filter: Filter::Nearest };
    for (i, c) in g.run(&view).iter().enumerate() {
        assert_eq!(*c, [(256 + i) as f32 / 256.0, 0.5, 0.25, 1.0], "texel {i}");
    }
}

/// The B5G5R5A1 sun-mask lead: a compute store into a `BGR5A1Unorm` texture through a converted
/// shader lands, quantized to 5 bits a channel.
#[test]
fn a_compute_store_into_bgr5a1() {
    let Some(m) = backend() else { return };
    let mut d = d2(Format::Bgr5a1Unorm, 8, 8);
    d.unordered_access = true;
    let t = m.create_texture(&d).unwrap();
    m.upload_texture(&t, 0, 0, &[0u8; 128], 16, 0);
    fill(&m, &fixture("tex_fill"), &t, &[], [8, 8, 1], 8, 8);
    let mut bytes = [0u8; 128];
    m.read_texture(&t, 0, 0, &mut bytes, 16, 0);
    let out: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    // (x, y, 64, 255) / 255 in 5 bits: blue = 64 * 31 / 255 = 8 (rounded), alpha 1.
    let want: Vec<u16> = (0..64u32)
        .map(|i| {
            let five = |v: u32| (v * 31 + 127) / 255;
            (8 | five(i / 8) << 5 | five(i % 8) << 10 | 1 << 15) as u16
        })
        .collect();
    assert_eq!(out, want);
}

#[test]
fn barrier_free_indirect_compute_dispatches_batch_into_one_gate_and_barriers_split_producers() {
    let Some(m) = backend() else { return };
    let p = m.create_compute_pipeline(&fixture("heap_rw")).unwrap();
    let a = Arena::new(&m, INDIRECT_ARENA.div_ceil(page_size()));
    let (dst, records, counter) = (a.region.len / 2, N * 4, N * 4 + 256);
    a.write(0, &(0..N as u32).collect::<Vec<_>>());
    a.write(dst, &vec![0u32; N]);
    for i in 0..4 {
        a.write(records + 12 * i, &[(N / 256) as u32, 1, 1]);
    }
    a.write(counter, &[3u32]);
    let heap = m.create_heap(HeapKind::Resource, 32).unwrap();
    for i in 0..4u32 {
        let off = i as usize * (N / 4) * 4;
        m.write_buffer(&heap, 2 * i as usize, &a.buf, a.at(off), (N * 4 / 4) as u32);
        m.write_buffer(&heap, 2 * i as usize + 1, &a.buf, a.at(dst + off), (N * 4 / 4) as u32);
    }

    // Four barrier-free indirect dispatches run under a single batched `gates` dispatch.
    let before = m.gate_dispatches();
    let w: Vec<_> = (0..4u32)
        .map(|i| Dispatch {
            pipeline: &p,
            root: RootArgs::default()
                .constants(&[5, 7])
                .address(m.heap_address(&heap, 2 * i as usize)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [0, 0, 0],
            threads_per_group: [64, 1, 1],
            indirect: Some((&a.buf, a.at(records + 12 * i as usize) as *const u8)),
            count: Some((&a.buf, a.at(counter) as *const u8, i)),
            barrier_before: BarrierBefore::None,
        })
        .collect();
    run(&m, &w);
    assert_eq!(m.gate_dispatches() - before, 1, "barrier-free span gates all 4 records in 1 dispatch");
    let out: Vec<u32> = a.read(dst, N);
    let written = 3 * (N / 4);
    assert!(out[..written].iter().enumerate().all(|(i, v)| *v == i as u32 * 5 + 7));
    assert!(out[written..].iter().all(|v| *v == 0));

    // Producer indirect dispatch writes a consumer's record `[N / 64, 1, 1]` into `gen_rec`,
    // separated by `barrier_before: true`: must split into 2 gate dispatches and see the write.
    let (gen_src, gen_rec) = (N * 4 + 512, N * 4 + 768);
    a.write(gen_src, &[(N / 64) as u32, 1, 1]);
    a.write(gen_rec, &[0u32, 0, 0]);
    a.write(dst, &vec![0u32; N]);
    m.write_buffer(&heap, 16, &a.buf, a.at(gen_src), 64 * 4);
    m.write_buffer(&heap, 17, &a.buf, a.at(gen_rec), 64 * 4);
    m.write_buffer(&heap, 18, &a.buf, a.at(0), (N * 4) as u32);
    m.write_buffer(&heap, 19, &a.buf, a.at(dst), (N * 4) as u32);
    let before = m.gate_dispatches();
    let chained = [
        Dispatch {
            pipeline: &p,
            root: RootArgs::default().constants(&[1, 0]).address(m.heap_address(&heap, 16)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [0, 0, 0],
            threads_per_group: [64, 1, 1],
            indirect: Some((&a.buf, a.at(records) as *const u8)),
            count: None,
            barrier_before: BarrierBefore::None,
        },
        Dispatch {
            pipeline: &p,
            root: RootArgs::default().constants(&[3, 9]).address(m.heap_address(&heap, 18)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [0, 0, 0],
            threads_per_group: [64, 1, 1],
            indirect: Some((&a.buf, a.at(gen_rec) as *const u8)),
            count: None,
            barrier_before: BarrierBefore::Required,
        },
    ];
    run(&m, &chained);
    assert_eq!(m.gate_dispatches() - before, 2, "barrier_before splits indirect gate batches");
    let out: Vec<u32> = a.read(dst, N);
    assert!(out.iter().enumerate().all(|(i, v)| *v == i as u32 * 3 + 9));

    // A direct dispatch interleaved between two indirect dispatches with `barrier_before: false`
    // stays in the same concurrent wave and gates both indirect records in a single gate dispatch.
    a.write(dst, &vec![0u32; N]);
    let before = m.gate_dispatches();
    let mixed = [
        Dispatch {
            pipeline: &p,
            root: RootArgs::default().constants(&[2, 1]).address(m.heap_address(&heap, 0)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [0, 0, 0],
            threads_per_group: [64, 1, 1],
            indirect: Some((&a.buf, a.at(records) as *const u8)),
            count: None,
            barrier_before: BarrierBefore::None,
        },
        Dispatch {
            pipeline: &p,
            root: RootArgs::default().constants(&[2, 1]).address(m.heap_address(&heap, 2)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [N / 256, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        },
        Dispatch {
            pipeline: &p,
            root: RootArgs::default().constants(&[2, 1]).address(m.heap_address(&heap, 4)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [0, 0, 0],
            threads_per_group: [64, 1, 1],
            indirect: Some((&a.buf, a.at(records + 24) as *const u8)),
            count: None,
            barrier_before: BarrierBefore::None,
        },
    ];
    run(&m, &mixed);
    assert_eq!(m.gate_dispatches() - before, 1, "mixed direct+indirect barrier-free wave uses 1 gate dispatch");
    let out: Vec<u32> = a.read(dst, 3 * (N / 4));
    assert!(out.iter().enumerate().all(|(i, v)| *v == i as u32 * 2 + 1));

    // Two direct dispatches under `MTLDispatchType::Concurrent` with a UAV data dependency across
    // `barrier_before: true`: a 1-group producer spins through 16,384 loop iterations on one GPU
    // core before storing `mid[0]`, while a 1-group `heap_rw` consumer reads `mid[0]` and writes
    // `dst[0] = mid[0] * 2 + 5`. Without `barrier_before: true`, the consumer launches concurrently
    // on another GPU core and reads stale `0` (`0 * 2 + 5 = 5`).
    let iters = 16_384u32;
    let (slow_pso, udata) = {
        use baremetal_metal::backend::{RootLayout, RootParam};
        use baremetal_shader::emit::{Options, USER_DATA_SPACE, emit_with};
        use baremetal_shader::native::{
            ComputeIo, HwStage, NativeProgram, ResourceType, RootParam as NRootParam, RootType,
            StageIo, UsedResource,
        };
        use baremetal_shader::{Container, io, ir, resource, structure};
        let words: &[u32] = &[
            0xBE84_0302, // s_mov_b32 s4, s2
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBE86_0300, // s_mov_b32 s6, s0
            0xBE87_0381, // s_mov_b32 s7, 1
            0x8007_8107, // loop: s_add_u32 s7, s7, 1
            0x8086_8106, // s_sub_u32 s6, s6, 1
            0xBF01_8006, // s_cmp_lg_i32 s6, 0
            0xBF85_FFFC, // s_cbranch_scc1 loop (-4)
            0x7E02_0207, // v_mov_b32 v1, s7
            0xE070_0000,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                NRootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                NRootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 2,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 3 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p_ir = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p_ir).expect("structure");
        let res = resource::track(&p_ir, &native.layout, native.stage, Some(&st)).expect("track");
        let io_ir = io::raise(&p_ir, &native).expect("io::raise");
        let mut empty = b"DXBC".to_vec();
        empty.extend([0; 16]);
        empty.extend([1, 0, 0, 0]);
        empty.extend(32u32.to_le_bytes());
        empty.extend(0u32.to_le_bytes());
        let c = Container::parse(&empty).expect("container");
        let cs = emit_with(&c, &native, &p_ir, &st, &io_ir, &res, Options::default()).expect("emit");
        let mut udata = [0u32; 4];
        for u in &cs.user_data {
            udata[u.index as usize] = match (u.slot, u.dword) {
                (0, 0) => iters,
                (1, 0) => 20 * 32,
                _ => 0,
            };
        }
        let layout = RootLayout {
            params: vec![
                RootParam::Constants {
                    register: 0,
                    space: USER_DATA_SPACE,
                    dwords: 4,
                },
                RootParam::Srv {
                    register: 1,
                    space: baremetal_shader::emit::MEMORY_SPACE,
                },
            ],
            bounds_checked: true,
            static_samplers: vec![],
            tlas_root_offset: None,
            uses_hw_rt: false,
            shader_hash: None,
        };
        (m.create_compute_pipeline_with(&cs.dxil, &layout).expect("slow_pso"), udata)
    };
    let expected = 1 + iters;
    let mid = a.region.len / 4;
    let dummy_views = a.region.len / 8;
    a.write(dummy_views, &[0u32; 64]);
    a.write(mid, &[0u32; 64]);
    a.write(dst, &[0u32; 64]);
    m.write_buffer(&heap, 20, &a.buf, a.at(mid), 64 * 4);
    m.write_buffer(&heap, 22, &a.buf, a.at(mid), 64 * 4);
    m.write_buffer(&heap, 23, &a.buf, a.at(dst), 64 * 4);
    let direct_dep = [
        Dispatch {
            pipeline: &slow_pso,
            root: RootArgs::default()
                .constants(&udata)
                .address(m.gpu_address(&a.buf, a.at(dummy_views).cast())),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        },
        Dispatch {
            pipeline: &p,
            root: RootArgs::default().constants(&[2, 5]).address(m.heap_address(&heap, 22)),
            resources: vec![],
            heaps: baremetal_metal::backend::Heaps { resource: Some(&heap), sampler: None },
            heap_access: Default::default(),
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [64, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::Required,
        },
    ];
    run(&m, &direct_dep);
    let mid_out: Vec<u32> = a.read(mid, 1);
    let out: Vec<u32> = a.read(dst, 1);
    assert_eq!((mid_out[0], out[0]), (expected, expected * 2 + 5));
}

/// Each subresource of `d` (mip, then layer) with its row pitch, rows and depth slices, in blocks
/// for BC formats.
fn subresources(d: &TextureDesc) -> Vec<(usize, usize, usize, usize, usize)> {
    let layers = if d.dim == TexDim::D2Array { d.depth_or_layers } else { 1 };
    let block = d.format.block().0;
    (0..d.mips)
        .flat_map(|mip| {
            let (w, h) = ((d.width >> mip).max(1), (d.height >> mip).max(1));
            let depth = if d.dim == TexDim::D3 { (d.depth_or_layers >> mip).max(1) } else { 1 };
            let (row, rows) = (d.format.row_bytes(w), h.div_ceil(block));
            (0..layers).map(move |layer| (mip, layer, row, rows, depth))
        })
        .collect()
}

fn fill_texture(m: &Metal, t: &<Metal as ResourceBackend>::Texture, d: &TextureDesc, byte: u8) {
    for (mip, layer, row, rows, depth) in subresources(d) {
        m.upload_texture(t, mip, layer, &vec![byte; row * rows * depth], row, row * rows);
    }
}

/// A read that leaves any of the destination untouched must fail the check.
fn texture_is_filled_with(
    m: &Metal,
    t: &<Metal as ResourceBackend>::Texture,
    d: &TextureDesc,
    expected: u8,
) -> bool {
    subresources(d)
        .into_iter()
        .all(|(mip, layer, row, rows, depth)| {
            let mut out = vec![!expected; row * rows * depth];
            m.read_texture(t, mip, layer, &mut out, row, row * rows);
            out.iter().all(|&byte| byte == expected)
        })
}

/// The upload a never-uploaded, all-zero title texture skips (`textures/staging.rs`,
/// `zero_texture_reads`, #17) rests on new host textures reading as zero, which Metal does not
/// document. Checked for the kinds of sampled textures the title streams (mip chains, BC
/// formats, arrays, 3D), each made right after textures of the same kind were filled with non-zero
/// bytes and released, so the new one could land on their memory.
#[test]
fn a_new_texture_reads_zero_after_filled_ones_were_released() {
    let Some(m) = baremetal_metal::msc::test_resource(Metal::new()) else { return };
    let with = |format, size: usize, dim, layers| TextureDesc {
        dim,
        depth_or_layers: layers,
        mips: size.ilog2() as usize + 1,
        ..TextureDesc::d2(format, size, size)
    };
    let descs = [
        with(Format::Rgba8Unorm, 1024, TexDim::D2, 1),
        with(Format::Rgba8Unorm, 16, TexDim::D2, 1),
        with(Format::Bc7, 256, TexDim::D2, 1),
        with(Format::Bc1, 64, TexDim::D2, 1),
        with(Format::Bc5, 128, TexDim::D2Array, 3),
        with(Format::Rgba16Float, 32, TexDim::D2Array, 2),
        with(Format::R32Float, 16, TexDim::D3, 16),
    ];
    for d in &descs {
        // Positive control: verify that the upload and readback both worked.
        let t = m.create_texture(d).unwrap();
        fill_texture(&m, &t, d, 0xAB);
        assert!(texture_is_filled_with(&m, &t, d, 0xAB), "{d:?}: filled texture readback did not match");
    }
    for round in 0..4 {
        for d in &descs {
            objc2::rc::autoreleasepool(|_| {
                let old: Vec<_> = (0..8)
                    .map(|_| {
                        let t = m.create_texture(d).unwrap();
                        fill_texture(&m, &t, d, 0xAB);
                        t
                    })
                    .collect();
                drop(old);
            });
            for _ in 0..8 {
                let t = m.create_texture(d).unwrap();
                assert!(texture_is_filled_with(&m, &t, d, 0), "{d:?}, round {round}: new texture readback was not zero");
            }
        }
    }
}
