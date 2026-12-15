//! Run with `cargo run --release -p baremetal-formats --example texture_layout_bench`.

use std::hint::black_box;
use std::time::Instant;

use baremetal_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

fn main() {
    const CALLS: u64 = 50_000;
    let base = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth_or_array: 1,
        mips: 0,
        format: 98, // BC7
        samples: 1,
        swizzle: Swizzle::SW_64KB_D,
    };
    let cases = [
        ("BC7 64KB_D", base),
        (
            "BC1 64KB_S",
            TextureDesc {
                format: 71,
                swizzle: Swizzle::SW_64KB_S,
                ..base
            },
        ),
        (
            "RGBA8 4KB_D",
            TextureDesc {
                format: 28,
                swizzle: Swizzle::SW_4KB_D,
                ..base
            },
        ),
        (
            "R8 64KB_S",
            TextureDesc {
                format: 61,
                swizzle: Swizzle::SW_64KB_S,
                ..base
            },
        ),
        (
            "RGBA8 volume 64KB_S",
            TextureDesc {
                dimension: Dimension::Tex3d,
                width: 128,
                height: 128,
                depth_or_array: 64,
                format: 28,
                swizzle: Swizzle::SW_64KB_S,
                ..base
            },
        ),
        (
            "RGBA8 linear",
            TextureDesc {
                format: 28,
                swizzle: Swizzle::LINEAR,
                ..base
            },
        ),
    ];

    for (name, desc) in cases {
        let mut samples = [0.0; 7];
        black_box(Texture::new(black_box(&desc)).unwrap());
        let mut checksum = 0u64;
        for sample in &mut samples {
            let start = Instant::now();
            for i in 0..CALLS {
                let desc = TextureDesc {
                    width: desc.width + (i % 32) as u32,
                    ..desc
                };
                let texture = black_box(Texture::new(black_box(&desc)).unwrap());
                let layout = &texture.planes[0].layout;
                checksum =
                    checksum.wrapping_add(texture.size + layout.offset(0, 7, 11, 0).unwrap());
            }
            *sample = start.elapsed().as_secs_f64() * 1e9 / CALLS as f64;
        }
        samples.sort_by(f64::total_cmp);
        println!("{name:22} {:8.1} ns/layout  {checksum}", samples[3]);
    }

    println!("\n--- Detile throughput (1024x1024) ---");
    let detile_cases = [
        ("BC7 64KB_D_X (16B)", 98u32, Swizzle::SW_64KB_D_X),
        ("BC7 64KB_S_X (16B)", 98, Swizzle::SW_64KB_S_X),
        ("BC1 64KB_S_X (8B)", 71, Swizzle::SW_64KB_S_X),
        ("RGBA8 64KB_S_X (4B)", 28, Swizzle::SW_64KB_S_X),
        ("RGBA8 64KB_Z_X (4B)", 28, Swizzle::SW_64KB_Z_X),
    ];
    for (name, format, swizzle) in detile_cases {
        let texture = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 1024,
            depth_or_array: 1,
            mips: 1,
            format,
            samples: 1,
            swizzle,
        })
        .unwrap();
        let layout = &texture.planes[0].layout;
        let m = &layout.mips[0];
        let tiled = vec![0x5Au8; layout.size as usize];
        let row = m.width as usize * layout.desc.element_bytes as usize;
        let linear_len = row * m.height as usize;
        let mut linear = vec![0u8; linear_len];
        let iters = 32u32;
        layout.detile(&tiled, 0, 0, &mut linear, row, linear_len).unwrap();
        let start = Instant::now();
        for _ in 0..iters {
            layout.detile(black_box(&tiled), 0, 0, black_box(&mut linear), row, linear_len).unwrap();
        }
        let secs = start.elapsed().as_secs_f64() / f64::from(iters);
        let gb_s = (linear.len() as f64 / 1e9) / secs;
        println!("{name:22} {:8.3} ms/detile  {:6.2} GB/s  ({} bytes)", secs * 1e3, gb_s, linear.len());
    }
}
