//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

#[path = "texture_xor.rs"]
mod xor_tables;
#[cfg(test)]
#[path = "texture_xor_tests.rs"]
mod xor_tests;

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

/// The GPU's pipe configuration (`GB_ADDR_CONFIG`): what the addresses of the XOR modes (`_X`, `_T`)
/// depend on besides the swizzle mode, because they spread blocks over the GPU's pipes and banks by
/// XORing higher coordinate bits into the low address bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipeConfig {
    pub pipes_log2: u32,
    /// Pixel packers (RB+ shader array pairs), log2.
    pub packers_log2: u32,
}

impl PipeConfig {
    /// The tables' row for this configuration: 15 are defined, addrlib's RB+ (RDNA2) tables.
    fn row(self) -> Option<usize> {
        Some(match (self.packers_log2, self.pipes_log2) {
            (0 | 1, 0) => 0,
            (0 | 1, 1) => 1,
            (0 | 1, 2) => 2,
            (1, 3) => 3,
            (2, 2) => 4,
            (2, 3) => 5,
            (2, 4) => 6,
            (3, 3) => 7,
            (3, 4) => 8,
            (3, 5) => 9,
            (4, 4) => 10,
            (4, 5) => 11,
            (4, 6) => 12,
            (5, 5) => 13,
            (5, 6) => 14,
            _ => return None,
        })
    }

    /// Series X has 32 pipes and eight packers.
    pub const SERIES_X: Self = Self {
        pipes_log2: 5,
        packers_log2: 3,
    };

    /// Series S has eight pipes and four packers.
    pub const SERIES_S: Self = Self {
        pipes_log2: 3,
        packers_log2: 2,
    };

    /// The historical default for callers without a console profile.
    pub const DEFAULT: Self = Self::SERIES_S;
}

impl Default for PipeConfig {
    fn default() -> Self {
        PipeConfig::DEFAULT
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Byte offsets inside a block for each coordinate, per axis.
    /// Empty for linear, unsupported and XOR modes.
    pattern: &'static SwizzlePattern,
    /// The XOR modes' equations, by coordinate.
    xor: Option<Arc<Xor>>,
    /// This surface's pipe-bank XOR, in address bits.
    pipe_bank: u32,
}

/// The address equations of an XOR mode: each address bit of a block is the XOR of coordinate bits,
/// so the block offset before pipe-bank rotation is `x[x] ^ y[y] ^ z[z]` (coordinates masked
/// to the bits the equations read).
#[derive(Debug)]
struct Xor {
    /// The equation of each address bit inside a block.
    bits: Vec<xor_tables::Bit>,
    x: Vec<u32>,
    y: Vec<u32>,
    z: Vec<u32>,
}

impl PartialEq for Xor {
    fn eq(&self, o: &Xor) -> bool {
        self.bits == o.bits
    }
}

impl Eq for Xor {}

const XOR_XY: usize = 1 << 12;
const XOR_Z: usize = 1 << 9;

impl Xor {
    fn new(bits: Vec<xor_tables::Bit>) -> Xor {
        let table = |axis: usize, n: usize| -> Vec<u32> {
            (0..n as u32)
                .map(|c| {
                    bits.iter()
                        .enumerate()
                        .map(|(i, b)| ((u32::from(b[axis]) & c).count_ones() & 1) << i)
                        .sum()
                })
                .collect()
        };
        Xor {
            x: table(0, XOR_XY),
            y: table(1, XOR_XY),
            z: table(2, XOR_Z),
            bits,
        }
    }

    /// The byte offset inside the block of element (`x`, `y`, `z`): coordinates of the whole mip, not
    /// of the block, because the equations also read the bits that number the blocks.
    fn offset(&self, x: u32, y: u32, z: u32) -> u32 {
        self.x[x as usize & (XOR_XY - 1)]
            ^ self.y[y as usize & (XOR_XY - 1)]
            ^ self.z[z as usize & (XOR_Z - 1)]
    }
}

/// The tables of an XOR mode, if the mode has them: `thick` for 3D standard and display modes.
fn xor_patterns(swizzle: Swizzle, thick: bool) -> Option<&'static [[u16; 4]; 75]> {
    use xor_tables::*;
    Some(match (swizzle.0, thick) {
        (17, false) => &SW_64KB_S_T,
        (17, true) => &SW_64KB_S3_T,
        (18, _) => &SW_64KB_D_T,
        (21, false) => &SW_4KB_S_X,
        (21, true) => &SW_4KB_S3_X,
        (22, _) => &SW_4KB_D_X,
        (24, _) => &SW_64KB_Z_X,
        (25, false) => &SW_64KB_S_X,
        (25, true) => &SW_64KB_S3_X,
        (26, false) => &SW_64KB_D_X,
        (26, true) => &SW_64KB_D3_X,
        (27, _) => &SW_64KB_R_X,
        _ => return None,
    })
}

/// The address bits (`block_log2` of them) of a pattern row: the nibbles of the tables it names.
fn xor_bits(row: [u16; 4], block_log2: u32) -> Vec<xor_tables::Bit> {
    let r = row.map(usize::from);
    let mut bits: Vec<xor_tables::Bit> = xor_tables::NIBBLE01[r[0]].to_vec();
    bits.extend(xor_tables::NIBBLE2[r[1]]);
    bits.extend(xor_tables::NIBBLE3[r[2]]);
    bits.extend(xor_tables::NIBBLE4[r[3]]);
    bits.truncate(block_log2 as usize);
    bits
}

/// Keys come only from the fixed swizzle pattern rows and their block sizes.
/// Every extent, mip chain and pipe-bank rotation using a row can share its lookup tables.
fn shared_xor(row: [u16; 4], block_log2: u32) -> Arc<Xor> {
    type Key = ([u16; 4], u32);
    static TABLES: OnceLock<Mutex<HashMap<Key, Arc<Xor>>>> = OnceLock::new();
    let mut tables = TABLES.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner());
    tables.entry((row, block_log2))
        .or_insert_with(|| Arc::new(Xor::new(xor_bits(row, block_log2))))
        .clone()
}

type SwizzlePattern = [Vec<u32>; 3];
static EMPTY_PATTERN: SwizzlePattern = [const { Vec::new() }; 3];

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

/// Tables depend only on the micro-tile kind, block size and element size.
/// Texture extents, mip placement and array slices only affect the base
/// address, so layouts with the same key can share these immutable tables.
fn shared_pattern(kind: usize, element_log2: u32, block_log2: u32) -> &'static SwizzlePattern {
    // Indexed by MICRO kind, block size (256 B, 4 KiB, 64 KiB), then element size.
    static PATTERNS: [[[OnceLock<SwizzlePattern>; 5]; 3]; 3] =
        [const { [const { [const { OnceLock::new() }; 5] }; 3] }; 3];
    let block_index = ((block_log2 - 8) / 4) as usize;
    PATTERNS[kind][block_index][element_log2 as usize]
        .get_or_init(|| pattern(kind, element_log2, block_log2).map(|bits| spread(&bits)))
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        Layout::new_for(desc, PipeConfig::DEFAULT)
    }

    /// [`Layout::new`] for a GPU with the pipe configuration `config` (the XOR modes' addresses).
    pub fn new_for(desc: &Desc, config: PipeConfig) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1
                || (d.dimension == Dimension::Tex2d && d.mips == 1 && d.swizzle != Swizzle::LINEAR))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2, config))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            pattern: &EMPTY_PATTERN,
            xor: None,
            pipe_bank: 0,
        }
    }

    fn tiled(d: Desc, block_log2: u32, config: PipeConfig) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick =
            d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [
                b[0] << amp,
                b[1] << (amp + rest / 2),
                b[2] << (amp + u32::from(rest != 0)),
            ]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| {
            (
                padded_dim(d.width, i, d.block),
                padded_dim(d.height, i, d.block),
            )
        };
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size =
                u64::from(mips[0].pitch) * u64::from(mips[0].rows) * bpe * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = vec![];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes.push(one * u64::from(block[2]));
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset,
                        x: x * micro[0],
                        y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        let slices = slices / block[2];
        // The XOR modes: the equations of the tables, single-sampled, as far as the mode has tables.
        let xor = (d.swizzle.xor() && d.samples == 1)
            .then(|| {
                let row = *xor_patterns(d.swizzle, thick)?
                    .get(config.row()? * 5 + element_log2 as usize)?;
                Some(shared_xor(row, block_log2))
            })
            .flatten();
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let pattern = if addressable {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            shared_pattern(kind, element_log2, block_log2)
        } else {
            &EMPTY_PATTERN
        };
        Layout {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
            xor,
            pipe_bank: 0,
        }
    }

    /// Whether [`Layout::offset`] and the copies work for this layout: linear, the modes without
    /// pipe or bank XOR, and the XOR modes of the tables (every XOR mode but `SW_4KB_R_X`), all
    /// single-sampled.
    ///
    /// shortcut: no addressing for MSAA; render targets and depth are what the host renders, add it
    /// when a title copies into or out of one. The XOR modes depend on the GPU's pipe configuration
    /// ([`PipeConfig`]) and on the surface's pipe-bank XOR
    /// ([`Layout::with_pipe_bank_xor`], 0 unless set).
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || !self.pattern[0].is_empty() || self.xor.is_some()
    }

    /// This layout with the surface's pipe-bank XOR: the value the title's swizzle supplies for the
    /// surface (in units of 256 bytes, the low bits of the descriptor's address), of which the
    /// pipe and bank bits count. Does nothing for modes without XOR.
    pub fn with_pipe_bank_xor(mut self, value: u32, config: PipeConfig) -> Layout {
        if self.xor.is_some() {
            let block_log2 = self.alignment.trailing_zeros();
            let pipes = config.pipes_log2;
            let bank_bits = block_log2.saturating_sub(8 + pipes + 2).min(3);
            let mask = ((1u32 << pipes) - 1) | (((1u32 << bank_bits) - 1) << (pipes + 2));
            self.pipe_bank = ((value & mask) << 8) & ((1 << block_log2) - 1);
        }
        self
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block[2], z % self.block[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slice, inner) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if let Some(xor) = &self.xor {
            return Ok(base + self.xor_address(xor, m, x, y, z));
        }
        let z = inner;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// The address of element (`x`, `y`, `z`) of a mip in an XOR mode, from the start of its slice's
    /// mip: the block, then the equations of the mode over the coordinates (shifted into the tail
    /// block for a tail mip).
    fn xor_address(&self, xor: &Xor, m: &Mip, x: u32, y: u32, z: u32) -> u64 {
        let [bw, bh, _] = self.block;
        let (x, y) = (x + m.tail.map_or(0, |t| t.x), y + m.tail.map_or(0, |t| t.y));
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw) + u64::from(x / bw);
        (blocks << self.alignment.trailing_zeros()) + u64::from(xor.offset(x, y, z) ^ self.pipe_bank)
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw);
        (blocks << log2)
            + u64::from(self.pattern[1][(y % bh) as usize] | self.pattern[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let bw = self.block[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x / bw) << self.alignment.trailing_zeros())
            + u64::from(self.pattern[0][(x % bw) as usize])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes) into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let valid = self.validate_walk(tiled.len(), mip, slice, linear.len(), row_pitch, depth_pitch, None)?;
        #[cfg(target_arch = "aarch64")]
        if let Some(micro) = self.detect_micro_tile(valid.m) {
            return self.detile_neon(tiled, mip, linear, row_pitch, depth_pitch, &valid, micro);
        }
        self.walk_range(
            mip,
            linear.len(),
            row_pitch,
            depth_pitch,
            &valid,
            0..valid.m.width,
            0..valid.m.height,
            0,
            |t, l, len| {
                linear[l..][..len].copy_from_slice(&tiled[t..][..len]);
            },
        );
        Ok(())
    }

    /// Detile block rows of a 2D mip into a buffer whose first row is `rows.start`.
    pub fn detile_rows_band(
        &self, tiled: &[u8], mip: u32, slice: u32, linear: &mut [u8],
        row_pitch: usize, rows: std::ops::Range<u32>,
    ) -> Result<(), Error> {
        if self.desc.dimension != Dimension::Tex2d {
            return Err(Error::Unsupported);
        }
        let valid = self.validate_walk(tiled.len(), mip, slice, linear.len(), row_pitch, 0, Some(rows))?;
        #[cfg(target_arch = "aarch64")]
        if let Some(micro) = self.detect_micro_tile(valid.m) {
            return self.detile_neon(tiled, mip, linear, row_pitch, 0, &valid, micro);
        }
        let rows_origin = valid.rows.start;
        self.walk_range(mip, linear.len(), row_pitch, 0, &valid, 0..valid.m.width, valid.rows.clone(), rows_origin, |t, l, n| {
            linear[l..][..n].copy_from_slice(&tiled[t..][..n]);
        });
        Ok(())
    }

    /// Conservative source spans for 2D row bands. Swizzled bands are aligned to a tile
    /// row, so pipe-bank XOR moves bytes only within each band. Tail mips share the tail block.
    pub fn row_band_sources(
        &self, mip: u32, slice: u32,
    ) -> impl Iterator<Item = (std::ops::Range<u32>, std::ops::Range<usize>)> + '_ {
        let m = self.mips.get(mip as usize).filter(|_| {
            self.desc.dimension == Dimension::Tex2d && self.addressable() && slice < self.slices
        });
        m.into_iter().flat_map(move |m| {
            let base = (self.slice_size * u64::from(slice) + m.offset) as usize;
            let rows = self.block[1].max(16);
            let pitch = m.pitch as usize * self.desc.element_bytes as usize;
            let tail = m.tail.is_some();
            (0..m.height).step_by(if tail { m.height } else { rows } as usize).map(move |lo| {
                if tail {
                    (0..m.height, base..base + self.alignment as usize)
                } else {
                    let hi = (lo + rows).min(m.height);
                    let end = hi.next_multiple_of(self.block[1]);
                    (lo..hi, base + lo as usize * pitch..base + end as usize * pitch)
                }
            })
        })
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk(
            tiled.len(),
            mip,
            slice,
            linear.len(),
            row_pitch,
            depth_pitch,
            None,
            |t, l, len| {
                tiled[t..][..len].copy_from_slice(&linear[l..][..len]);
            },
        )
    }

    /// Visits contiguous runs as (tiled byte offset, linear byte offset, length).
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        tiled_len: usize,
        mip: u32,
        slice: u32,
        linear_len: usize,
        row_pitch: usize,
        depth_pitch: usize,
        rows: Option<std::ops::Range<u32>>,
        copy: impl FnMut(usize, usize, usize),
    ) -> Result<(), Error> {
        let valid = self.validate_walk(tiled_len, mip, slice, linear_len, row_pitch, depth_pitch, rows)?;
        let rows_origin = valid.rows.start;
        self.walk_range(mip, linear_len, row_pitch, depth_pitch, &valid, 0..valid.m.width, valid.rows.clone(), rows_origin, copy);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_walk<'a>(
        &'a self,
        tiled_len: usize,
        mip: u32,
        slice: u32,
        linear_len: usize,
        row_pitch: usize,
        depth_pitch: usize,
        rows: Option<std::ops::Range<u32>>,
    ) -> Result<WalkValid<'a>, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let rows = rows.unwrap_or(0..m.height);
        if rows.is_empty() || rows.end > m.height {
            return Err(Error::Invalid);
        }
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (rows.len() - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;

        // Multiple depth slices must not overwrite each other.
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }

        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        if tiled_len < self.size as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        Ok(WalkValid { m, rows, first, depth, n })
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_range(
        &self,
        _mip: u32,
        _linear_len: usize,
        row_pitch: usize,
        depth_pitch: usize,
        valid: &WalkValid<'_>,
        cols: std::ops::Range<u32>,
        rows: std::ops::Range<u32>,
        rows_origin: u32,
        mut copy: impl FnMut(usize, usize, usize),
    ) {
        if cols.is_empty() || rows.is_empty() {
            return;
        }
        let m = valid.m;
        let n = valid.n;
        let depth = valid.depth;
        let first = valid.first;
        if let Some(xor) = &self.xor {
            let [bw, bh, _] = self.block;
            let log2 = self.alignment.trailing_zeros();
            let (tx, ty) = m.tail.map_or((0, 0), |t| (t.x, t.y));
            let pitch_blocks = u64::from(m.pitch / bw);
            // Address bits below every bit touched by Y, Z or pipe-bank XOR are never flipped by
            // `yz_xor`, so adjacent columns that advance monotonically inside those low bits form a
            // contiguous run on every row and depth slice.
            let yz_mask: usize = xor
                .bits
                .iter()
                .enumerate()
                .fold(self.pipe_bank as usize, |acc, (i, b)| {
                    if b[1] != 0 || b[2] != 0 {
                        acc | (1usize << i)
                    } else {
                        acc
                    }
                });
            let low_x_mask = if yz_mask == 0 {
                usize::MAX
            } else {
                (1usize << yz_mask.trailing_zeros()) - 1
            };
            let col_parts = |x: u32| -> (usize, usize) {
                let sx = x + tx;
                (
                    ((u64::from(sx / bw)) << log2) as usize,
                    xor.x[sx as usize & (XOR_XY - 1)] as usize,
                )
            };
            thread_local! {
                static XOR_RUNS: std::cell::RefCell<Vec<(usize, usize, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            struct XorRunsGuard(Vec<(usize, usize, usize, usize)>);
            impl Drop for XorRunsGuard {
                fn drop(&mut self) {
                    let _ = XOR_RUNS.try_with(|cell| {
                        if let Ok(mut c) = cell.try_borrow_mut()
                            && self.0.capacity() > c.capacity()
                        {
                            *c = std::mem::take(&mut self.0);
                        }
                    });
                }
            }
            let mut runs_guard = XorRunsGuard(
                XOR_RUNS
                    .try_with(|cell| cell.try_borrow_mut().map(|mut c| std::mem::take(&mut *c)).unwrap_or_default())
                    .unwrap_or_default(),
            );
            let runs = &mut runs_guard.0;
            runs.clear();
            let (mut b0, mut x0) = col_parts(cols.start);
            let mut l0 = cols.start as usize * n;
            for x in cols.start + 1..cols.end {
                let (bx, xx) = col_parts(x);
                let at = x as usize * n;
                let len = at - l0;
                if bx != b0
                    || (xx & !low_x_mask) != (x0 & !low_x_mask)
                    || (xx & low_x_mask) != (x0 & low_x_mask) + len
                {
                    runs.push((b0, x0, l0, len));
                    (b0, x0, l0) = (bx, xx, at);
                }
            }
            runs.push((b0, x0, l0, cols.end as usize * n - l0));
            let (body, last) = runs.split_at(runs.len().saturating_sub(1));
            let run_len = body
                .first()
                .map(|r| r.3)
                .filter(|&len| body.iter().all(|r| r.3 == len));
            for z in 0..depth {
                let gz = first + z;
                let (s, _) = self.split(gz);
                let z_base = (u64::from(s) * self.slice_size + m.offset) as usize;
                let z_xor = (xor.z[gz as usize & (XOR_Z - 1)] ^ self.pipe_bank) as usize;
                for y in rows.clone() {
                    let sy = y + ty;
                    let row_base =
                        z_base + (((u64::from(sy / bh) * pitch_blocks) << log2) as usize);
                    let yz_xor = (xor.y[sy as usize & (XOR_XY - 1)] as usize) ^ z_xor;
                    let linear_row = z as usize * depth_pitch + (y - rows_origin) as usize * row_pitch;
                    match run_len {
                        Some(1) => copy_xor_runs::<1>(body, row_base, yz_xor, linear_row, &mut copy),
                        Some(2) => copy_xor_runs::<2>(body, row_base, yz_xor, linear_row, &mut copy),
                        Some(4) => copy_xor_runs::<4>(body, row_base, yz_xor, linear_row, &mut copy),
                        Some(8) => copy_xor_runs::<8>(body, row_base, yz_xor, linear_row, &mut copy),
                        Some(16) => copy_xor_runs::<16>(body, row_base, yz_xor, linear_row, &mut copy),
                        Some(32) => copy_xor_runs::<32>(body, row_base, yz_xor, linear_row, &mut copy),
                        _ => copy_xor_runs::<0>(body, row_base, yz_xor, linear_row, &mut copy),
                    }
                    copy_xor_runs::<0>(last, row_base, yz_xor, linear_row, &mut copy);
                }
            }
            return;
        }
        let linear = self.desc.swizzle == Swizzle::LINEAR;
        // The row and depth contribute one common base to every column, so
        // the same contiguous runs repeat on every row, including mip tails.
        thread_local! {
            static LINEAR_RUNS: std::cell::RefCell<Vec<(usize, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        struct LinearRunsGuard(Vec<(usize, usize, usize)>);
        impl Drop for LinearRunsGuard {
            fn drop(&mut self) {
                let _ = LINEAR_RUNS.try_with(|cell| {
                    if let Ok(mut c) = cell.try_borrow_mut()
                        && self.0.capacity() > c.capacity()
                    {
                        *c = std::mem::take(&mut self.0);
                    }
                });
            }
        }
        let mut runs_guard = LinearRunsGuard(
            LINEAR_RUNS
                .try_with(|cell| cell.try_borrow_mut().map(|mut c| std::mem::take(&mut *c)).unwrap_or_default())
                .unwrap_or_default(),
        );
        let runs = &mut runs_guard.0;
        runs.clear();
        let col_start_byte = cols.start as usize * n;
        let col_bytes = cols.end as usize * n - col_start_byte;
        if !linear {
            let mut first_linear = col_start_byte;
            let mut first_tiled = self.column(m, cols.start) as usize;
            for x in cols.start + 1..cols.end {
                let offset = self.column(m, x) as usize;
                let at = x as usize * n;
                if offset != first_tiled + (at - first_linear) {
                    runs.push((first_tiled, first_linear, at - first_linear));
                    first_tiled = offset;
                    first_linear = at;
                }
            }
            runs.push((first_tiled, first_linear, cols.end as usize * n - first_linear));
        }
        // A mip can end partway through the last run. Check the other runs
        // once so each row can copy them with a compile-time length.
        let (body, last) = runs.split_at(runs.len().saturating_sub(1));
        let run_len = body
            .first()
            .map(|run| run.2)
            .filter(|&len| body.iter().all(|run| run.2 == len));
        for z in 0..depth {
            let (s, inner) = self.split(first + z);
            let base = u64::from(s) * self.slice_size + m.offset;
            for y in rows.clone() {
                let linear_row = z as usize * depth_pitch + (y - rows_origin) as usize * row_pitch;
                if linear {
                    let tiled_row = base + (u64::from(y) * u64::from(m.pitch) + u64::from(cols.start)) * n as u64;
                    copy(tiled_row as usize, linear_row + col_start_byte, col_bytes);
                } else {
                    let tiled_row = (base + self.row(m, y, inner)) as usize;
                    match run_len {
                        Some(8) => copy_runs::<8>(body, tiled_row, linear_row, &mut copy),
                        Some(16) => copy_runs::<16>(body, tiled_row, linear_row, &mut copy),
                        Some(32) => copy_runs::<32>(body, tiled_row, linear_row, &mut copy),
                        _ => copy_runs::<0>(body, tiled_row, linear_row, &mut copy),
                    }
                    copy_runs::<0>(last, tiled_row, linear_row, &mut copy);
                }
            }
        }
    }
}

struct WalkValid<'a> {
    m: &'a Mip,
    rows: std::ops::Range<u32>,
    first: u32,
    depth: u32,
    n: usize,
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum MicroKind {
    /// 16B & 8B Thin S (`4x4` of 16B chunks stored column-major inside 256B).
    Transpose16x4,
    /// 16B Thin D & 16B Z_X (`4x4` of 16B elements: 32B row halves at 0/64, 32/96, 128/192, 160/224).
    ThinD64,
    /// 8B Thin D (`8x4` = `4x4` of 16B pairs: y=0 at 0/32/64/96, y=1 at 16/48/80/112, etc.).
    ThinD8B,
    /// 8B Z_X (`8x4` = `4x4` of 16B pairs: y=0 at 0/32/128/160, y=1 at 16/48/144/176, etc.).
    ZX8x4,
    /// 4B Thin S (`8x8` = 32B/row: y at 16*y and 128 + 16*y).
    ThinS4B,
    /// 4B Thin D (`8x8` = 32B/row: y=0..4 at 16*y / 64+16*y, y=4..8 at +128).
    ThinD4B,
    /// 4B Z_X (`8x8` Morton 4B).
    ZX4B,
    /// 1B Thin S (`16x16` row-major inside 256B: `y` at `16*y`).
    ThinS1B,
    /// 1B Thin D (`16x16`: two 8B halves at `s` and `s + 64` with `y0`/`y1` swapped).
    ThinD1B,
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct MicroSpec {
    kind: MicroKind,
    mw: u32,
    mh: u32,
}

#[cfg(target_arch = "aarch64")]
impl Layout {
    fn detect_micro_tile(&self, m: &Mip) -> Option<MicroSpec> {
        if self.thick
            || self.desc.swizzle == Swizzle::LINEAR
            || self.alignment < 256
            || self.desc.samples != 1
            || (self.pipe_bank & 0xFF) != 0
        {
            return None;
        }
        let elem = self.desc.element_bytes;
        if !matches!(elem, 1 | 2 | 4 | 8 | 16) {
            return None;
        }
        let spec = if let Some(xor) = &self.xor {
            if xor.bits.len() < 8 {
                return None;
            }
            let elog = elem.trailing_zeros() as usize;
            if xor.bits[..elog].iter().any(|b| *b != [0, 0, 0]) {
                return None;
            }
            // Encode each address bit in elog..8 as (is_y, coord_bit_index).
            let mut tags = [(false, 0u8); 8];
            let mut nx = 0u32;
            let mut ny = 0u32;
            for (bit_idx, b) in xor.bits.iter().enumerate().take(8).skip(elog) {
                if b[2] != 0 {
                    return None;
                }
                match (b[0], b[1]) {
                    (xm, 0) if xm.is_power_of_two() => {
                        tags[bit_idx] = (false, xm.trailing_zeros() as u8);
                        nx += 1;
                    }
                    (0, ym) if ym.is_power_of_two() => {
                        tags[bit_idx] = (true, ym.trailing_zeros() as u8);
                        ny += 1;
                    }
                    _ => return None,
                }
            }
            let mw = 1u32 << nx;
            let mh = 1u32 << ny;
            let x_mask = (mw - 1) as u16;
            let y_mask = (mh - 1) as u16;
            if xor.bits[8..].iter().any(|b| (b[0] & x_mask) != 0 || (b[1] & y_mask) != 0) {
                return None;
            }
            let kind = match elem {
                16 => match &tags[4..8] {
                    [(true, 0), (true, 1), (false, 0), (false, 1)] => MicroKind::Transpose16x4,
                    [(false, 0), (true, 0), (false, 1), (true, 1)] => MicroKind::ThinD64,
                    _ => return None,
                },
                8 => {
                    if tags[3] != (false, 0) {
                        return None;
                    }
                    match &tags[4..8] {
                        [(true, 0), (true, 1), (false, 1), (false, 2)] => MicroKind::Transpose16x4,
                        [(true, 0), (false, 1), (false, 2), (true, 1)] => MicroKind::ThinD8B,
                        [(true, 0), (false, 1), (true, 1), (false, 2)] => MicroKind::ZX8x4,
                        _ => return None,
                    }
                }
                4 => {
                    if tags[2] != (false, 0) {
                        return None;
                    }
                    match &tags[3..8] {
                        [(false, 1), (true, 0), (true, 1), (true, 2), (false, 2)] => MicroKind::ThinS4B,
                        [(false, 1), (true, 0), (true, 1), (false, 2), (true, 2)] => MicroKind::ThinD4B,
                        [(true, 0), (false, 1), (true, 1), (false, 2), (true, 2)] => MicroKind::ZX4B,
                        _ => return None,
                    }
                }
                2 => {
                    match &tags[1..8] {
                        [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1), (true, 2), (false, 3)] => {
                            MicroKind::ThinS4B
                        }
                        _ => return None,
                    }
                }
                1 => {
                    match &tags[0..8] {
                        [(false, 0), (false, 1), (false, 2), (false, 3), (true, 0), (true, 1), (true, 2), (true, 3)] => {
                            MicroKind::ThinS1B
                        }
                        [(false, 0), (false, 1), (false, 2), (true, 1), (true, 0), (true, 2), (false, 3), (true, 3)] => {
                            MicroKind::ThinD1B
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            };
            MicroSpec { kind, mw, mh }
        } else {
            // Non-XOR thin S/D modes.
            let (kind, mw, mh) = match (elem, self.desc.swizzle.display()) {
                (16, false) => (MicroKind::Transpose16x4, 4, 4),
                (16, true) => (MicroKind::ThinD64, 4, 4),
                (8, false) => (MicroKind::Transpose16x4, 8, 4),
                (8, true) => (MicroKind::ThinD8B, 8, 4),
                (4, false) => (MicroKind::ThinS4B, 8, 8),
                (4, true) => (MicroKind::ThinD4B, 8, 8),
                (2, _) => (MicroKind::ThinS4B, 16, 8),
                (1, false) => (MicroKind::ThinS1B, 16, 16),
                (1, true) => (MicroKind::ThinD1B, 16, 16),
                _ => return None,
            };
            if self.block[0] < mw || self.block[1] < mh {
                return None;
            }
            MicroSpec { kind, mw, mh }
        };
        let (tx, ty) = m.tail.map_or((0, 0), |t| (t.x, t.y));
        if !tx.is_multiple_of(spec.mw) || !ty.is_multiple_of(spec.mh) {
            return None;
        }
        Some(spec)
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_neon(
        &self,
        tiled: &[u8],
        mip: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
        valid: &WalkValid<'_>,
        spec: MicroSpec,
    ) -> Result<(), Error> {
        let m = valid.m;
        let rows = valid.rows.clone();
        let rows_origin = rows.start;
        let mw = spec.mw;
        let mh = spec.mh;
        let full_cols = m.width / mw;
        let full_cols_end = full_cols * mw;
        let band_start = rows.start.next_multiple_of(mh).min(rows.end);
        let band_end = (rows.end / mh * mh).max(band_start);

        // Top unaligned rows.
        if rows.start < band_start {
            let r = rows.start..band_start;
            self.walk_range(mip, linear.len(), row_pitch, depth_pitch, valid, 0..m.width, r, rows_origin, |t, l, len| {
                linear[l..][..len].copy_from_slice(&tiled[t..][..len]);
            });
        }
        // Aligned micro-tile interior.
        if band_end > band_start && full_cols > 0 {
            let micro_row_bytes = mw as usize * valid.n;
            let [bw, bh, _] = self.block;
            let bw_shift = if bw.is_power_of_two() { Some(bw.trailing_zeros()) } else { None };
            let bh_shift = if bh.is_power_of_two() { Some(bh.trailing_zeros()) } else { None };
            let log2 = self.alignment.trailing_zeros();
            let (tx, ty) = m.tail.map_or((0, 0), |t| (t.x, t.y));
            let pitch_blocks = u64::from(m.pitch / bw);
            let tiled_ptr = tiled.as_ptr();
            let tiled_len = tiled.len();
            let linear_ptr = linear.as_mut_ptr();
            let linear_len = linear.len();
            let row_limit = (mh as usize - 1) * row_pitch + micro_row_bytes;
            for z in 0..valid.depth {
                let gz = valid.first + z;
                let (s, inner) = self.split(gz);
                let slice_base = (u64::from(s) * self.slice_size + m.offset) as usize;
                let linear_slice = z as usize * depth_pitch;
                if let Some(xor) = &self.xor {
                    let z_xor = (xor.z[gz as usize & (XOR_Z - 1)] ^ self.pipe_bank) as usize;
                    for y in (band_start..band_end).step_by(mh as usize) {
                        let sy = y + ty;
                        let by = bh_shift.map_or_else(|| sy / bh, |sh| sy >> sh);
                        let row_block = slice_base + (((u64::from(by) * pitch_blocks) << log2) as usize);
                        let yz_xor = (xor.y[sy as usize & (XOR_XY - 1)] as usize) ^ z_xor;
                        let linear_y = linear_slice + (y - rows_origin) as usize * row_pitch;
                        assert!(linear_y + (full_cols as usize - 1) * micro_row_bytes + row_limit <= linear_len);
                        for tile_col in 0..full_cols {
                            let sx = tile_col * mw + tx;
                            let bx = bw_shift.map_or_else(|| sx / bw, |sh| sx >> sh);
                            let col_block = (u64::from(bx) << log2) as usize;
                            let tile_base = row_block + col_block + ((xor.x[sx as usize & (XOR_XY - 1)] as usize) ^ yz_xor);
                            let linear_off = linear_y + tile_col as usize * micro_row_bytes;
                            assert!(tile_base + 256 <= tiled_len);
                            // SAFETY: asserted that `[tile_base..tile_base + 256]` lies inside `tiled`
                            // and the row assertion above covers all `mh` output rows inside `linear`.
                            unsafe {
                                detile_micro_256(
                                    spec.kind,
                                    tiled_ptr.add(tile_base),
                                    linear_ptr.add(linear_off),
                                    row_pitch,
                                );
                            }
                        }
                    }
                } else {
                    for y in (band_start..band_end).step_by(mh as usize) {
                        let tiled_row = (slice_base as u64 + self.row(m, y, inner)) as usize;
                        let linear_y = linear_slice + (y - rows_origin) as usize * row_pitch;
                        assert!(linear_y + (full_cols as usize - 1) * micro_row_bytes + row_limit <= linear_len);
                        for tile_col in 0..full_cols {
                            let tile_base = tiled_row + self.column(m, tile_col * mw) as usize;
                            let linear_off = linear_y + tile_col as usize * micro_row_bytes;
                            assert!(tile_base + 256 <= tiled_len);
                            // SAFETY: asserted that `[tile_base..tile_base + 256]` lies inside `tiled`
                            // and the row assertion above covers all `mh` output rows inside `linear`.
                            unsafe {
                                detile_micro_256(
                                    spec.kind,
                                    tiled_ptr.add(tile_base),
                                    linear_ptr.add(linear_off),
                                    row_pitch,
                                );
                            }
                        }
                    }
                }
            }
            // Right-edge partial columns for interior rows.
            if full_cols_end < m.width {
                self.walk_range(mip, linear.len(), row_pitch, depth_pitch, valid, full_cols_end..m.width, band_start..band_end, rows_origin, |t, l, len| {
                    linear[l..][..len].copy_from_slice(&tiled[t..][..len]);
                });
            }
        } else if band_start < band_end {
            self.walk_range(mip, linear.len(), row_pitch, depth_pitch, valid, 0..m.width, band_start..band_end, rows_origin, |t, l, len| {
                linear[l..][..len].copy_from_slice(&tiled[t..][..len]);
            });
        }
        // Bottom unaligned rows.
        if band_end < rows.end {
            self.walk_range(mip, linear.len(), row_pitch, depth_pitch, valid, 0..m.width, band_end..rows.end, rows_origin, |t, l, len| {
                linear[l..][..len].copy_from_slice(&tiled[t..][..len]);
            });
        }
        Ok(())
    }
}

/// Detiles one aligned 256-byte GFX10 micro-tile from `src` into linear rows at `dst` (`row_pitch` apart).
///
/// # Safety
/// - `src` must be valid for reads of 256 bytes.
/// - `dst` must be valid for non-overlapping writes of `micro_row_bytes` (16, 32, or 64) bytes at
///   offsets `r * row_pitch` for `r in 0..mh` (`mh` is 4, 8, or 16).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn detile_micro_256(kind: MicroKind, src: *const u8, dst: *mut u8, row_pitch: usize) {
    use std::arch::aarch64::{
        uint8x16x2_t, uint8x16x4_t, vcombine_u8, vld1_u8, vld1q_u8, vreinterpretq_u64_u8,
        vreinterpretq_u8_u64, vst1q_u8, vst1q_u8_x2, vst1q_u8_x4, vtrn1q_u64, vtrn2q_u64,
    };
    // SAFETY: caller guarantees `src` covers 256 bytes and `dst` covers `mh` rows at `row_pitch` stride.
    unsafe {
        match kind {
            MicroKind::Transpose16x4 => {
                // 4 columns x 4 rows of 16B: col c at c*64 + r*16 -> row r gets [c0, c1, c2, c3].
                let r0 = uint8x16x4_t(
                    vld1q_u8(src),
                    vld1q_u8(src.add(64)),
                    vld1q_u8(src.add(128)),
                    vld1q_u8(src.add(192)),
                );
                let r1 = uint8x16x4_t(
                    vld1q_u8(src.add(16)),
                    vld1q_u8(src.add(80)),
                    vld1q_u8(src.add(144)),
                    vld1q_u8(src.add(208)),
                );
                let r2 = uint8x16x4_t(
                    vld1q_u8(src.add(32)),
                    vld1q_u8(src.add(96)),
                    vld1q_u8(src.add(160)),
                    vld1q_u8(src.add(224)),
                );
                let r3 = uint8x16x4_t(
                    vld1q_u8(src.add(48)),
                    vld1q_u8(src.add(112)),
                    vld1q_u8(src.add(176)),
                    vld1q_u8(src.add(240)),
                );
                vst1q_u8_x4(dst, r0);
                vst1q_u8_x4(dst.add(row_pitch), r1);
                vst1q_u8_x4(dst.add(row_pitch * 2), r2);
                vst1q_u8_x4(dst.add(row_pitch * 3), r3);
            }
            MicroKind::ThinD64 => {
                let r0 = uint8x16x4_t(
                    vld1q_u8(src),
                    vld1q_u8(src.add(16)),
                    vld1q_u8(src.add(64)),
                    vld1q_u8(src.add(80)),
                );
                let r1 = uint8x16x4_t(
                    vld1q_u8(src.add(32)),
                    vld1q_u8(src.add(48)),
                    vld1q_u8(src.add(96)),
                    vld1q_u8(src.add(112)),
                );
                let r2 = uint8x16x4_t(
                    vld1q_u8(src.add(128)),
                    vld1q_u8(src.add(144)),
                    vld1q_u8(src.add(192)),
                    vld1q_u8(src.add(208)),
                );
                let r3 = uint8x16x4_t(
                    vld1q_u8(src.add(160)),
                    vld1q_u8(src.add(176)),
                    vld1q_u8(src.add(224)),
                    vld1q_u8(src.add(240)),
                );
                vst1q_u8_x4(dst, r0);
                vst1q_u8_x4(dst.add(row_pitch), r1);
                vst1q_u8_x4(dst.add(row_pitch * 2), r2);
                vst1q_u8_x4(dst.add(row_pitch * 3), r3);
            }
            MicroKind::ThinD8B => {
                let r0 = uint8x16x4_t(
                    vld1q_u8(src),
                    vld1q_u8(src.add(32)),
                    vld1q_u8(src.add(64)),
                    vld1q_u8(src.add(96)),
                );
                let r1 = uint8x16x4_t(
                    vld1q_u8(src.add(16)),
                    vld1q_u8(src.add(48)),
                    vld1q_u8(src.add(80)),
                    vld1q_u8(src.add(112)),
                );
                let r2 = uint8x16x4_t(
                    vld1q_u8(src.add(128)),
                    vld1q_u8(src.add(160)),
                    vld1q_u8(src.add(192)),
                    vld1q_u8(src.add(224)),
                );
                let r3 = uint8x16x4_t(
                    vld1q_u8(src.add(144)),
                    vld1q_u8(src.add(176)),
                    vld1q_u8(src.add(208)),
                    vld1q_u8(src.add(240)),
                );
                vst1q_u8_x4(dst, r0);
                vst1q_u8_x4(dst.add(row_pitch), r1);
                vst1q_u8_x4(dst.add(row_pitch * 2), r2);
                vst1q_u8_x4(dst.add(row_pitch * 3), r3);
            }
            MicroKind::ZX8x4 => {
                let r0 = uint8x16x4_t(
                    vld1q_u8(src),
                    vld1q_u8(src.add(32)),
                    vld1q_u8(src.add(128)),
                    vld1q_u8(src.add(160)),
                );
                let r1 = uint8x16x4_t(
                    vld1q_u8(src.add(16)),
                    vld1q_u8(src.add(48)),
                    vld1q_u8(src.add(144)),
                    vld1q_u8(src.add(176)),
                );
                let r2 = uint8x16x4_t(
                    vld1q_u8(src.add(64)),
                    vld1q_u8(src.add(96)),
                    vld1q_u8(src.add(192)),
                    vld1q_u8(src.add(224)),
                );
                let r3 = uint8x16x4_t(
                    vld1q_u8(src.add(80)),
                    vld1q_u8(src.add(112)),
                    vld1q_u8(src.add(208)),
                    vld1q_u8(src.add(240)),
                );
                vst1q_u8_x4(dst, r0);
                vst1q_u8_x4(dst.add(row_pitch), r1);
                vst1q_u8_x4(dst.add(row_pitch * 2), r2);
                vst1q_u8_x4(dst.add(row_pitch * 3), r3);
            }
            MicroKind::ThinS4B => {
                for y in 0..8usize {
                    let s = y * 16;
                    let row = uint8x16x2_t(vld1q_u8(src.add(s)), vld1q_u8(src.add(128 + s)));
                    vst1q_u8_x2(dst.add(y * row_pitch), row);
                }
            }
            MicroKind::ThinD4B => {
                for y in 0..4usize {
                    let s = y * 16;
                    let row_lo = uint8x16x2_t(vld1q_u8(src.add(s)), vld1q_u8(src.add(64 + s)));
                    let row_hi = uint8x16x2_t(
                        vld1q_u8(src.add(128 + s)),
                        vld1q_u8(src.add(192 + s)),
                    );
                    vst1q_u8_x2(dst.add(y * row_pitch), row_lo);
                    vst1q_u8_x2(dst.add((y + 4) * row_pitch), row_hi);
                }
            }
            MicroKind::ZX4B => {
                const BASES: [usize; 4] = [0, 32, 128, 160];
                for (p, &b) in BASES.iter().enumerate() {
                    let q0 = vreinterpretq_u64_u8(vld1q_u8(src.add(b)));
                    let q1 = vreinterpretq_u64_u8(vld1q_u8(src.add(b + 16)));
                    let q2 = vreinterpretq_u64_u8(vld1q_u8(src.add(b + 64)));
                    let q3 = vreinterpretq_u64_u8(vld1q_u8(src.add(b + 80)));
                    let even = uint8x16x2_t(
                        vreinterpretq_u8_u64(vtrn1q_u64(q0, q1)),
                        vreinterpretq_u8_u64(vtrn1q_u64(q2, q3)),
                    );
                    let odd = uint8x16x2_t(
                        vreinterpretq_u8_u64(vtrn2q_u64(q0, q1)),
                        vreinterpretq_u8_u64(vtrn2q_u64(q2, q3)),
                    );
                    vst1q_u8_x2(dst.add((p * 2) * row_pitch), even);
                    vst1q_u8_x2(dst.add((p * 2 + 1) * row_pitch), odd);
                }
            }
            MicroKind::ThinS1B => {
                for y in 0..16usize {
                    vst1q_u8(dst.add(y * row_pitch), vld1q_u8(src.add(y * 16)));
                }
            }
            MicroKind::ThinD1B => {
                for y in 0..16usize {
                    let s = ((y & 1) << 4) | ((y & 2) << 2) | ((y & 4) << 3) | ((y & 8) << 4);
                    let row = vcombine_u8(vld1_u8(src.add(s)), vld1_u8(src.add(s + 64)));
                    vst1q_u8(dst.add(y * row_pitch), row);
                }
            }
        }
    }
}

/// Copy micro-tile runs inline at a known width, or use each run's length for N = 0.
fn copy_runs<const N: usize>(
    runs: &[(usize, usize, usize)],
    tiled_row: usize,
    linear_row: usize,
    copy: &mut impl FnMut(usize, usize, usize),
) {
    for &(tiled, linear, len) in runs {
        let len = if N == 0 { len } else { N };
        copy(tiled_row + tiled, linear_row + linear, len);
    }
}

/// Copy XOR-swizzled column runs inline at a known byte width (`N = 0` uses each run's length).
fn copy_xor_runs<const N: usize>(
    runs: &[(usize, usize, usize, usize)],
    row_base: usize,
    yz_xor: usize,
    linear_row: usize,
    copy: &mut impl FnMut(usize, usize, usize),
) {
    for &(col_block, col_xor, linear, len) in runs {
        let len = if N == 0 { len } else { N };
        copy(row_base + col_block + (col_xor ^ yz_xor), linear_row + linear, len);
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        Self::new_for(desc, PipeConfig::DEFAULT)
    }

    /// A texture layout for the selected GPU, including all of its planes.
    pub fn new_for(desc: &TextureDesc, config: PipeConfig) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => {
                32 - desc
                    .width
                    .max(desc.height)
                    .max(depth3d)
                    .max(1)
                    .leading_zeros()
            }
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new_for(&plane(f.bytes), config)?,
        }];
        if f.stencil {
            let layout = Layout::new_for(&plane(1), config)?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_xor_water_matches_both_consoles_with_padded_rows() {
        // XCL's independent tiler digests, ported from readmet3xt-lab/foxhound (GPL-3.0), commit 467a5b5.
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_R_X,
        };
        let pitch = 1040;
        let mut linear = vec![0xfe; 255 * pitch + 1024];
        for y in 0..256usize {
            for x in 0..256usize {
                let at = y * pitch + 4 * x;
                linear[at..at + 4].copy_from_slice(&((y * 256 + x) as u32).to_le_bytes());
            }
        }
        for (config, expected) in [
            (PipeConfig::SERIES_S, 0xc0e9_4c4e_1b16_af25),
            (PipeConfig::SERIES_X, 0x4952_7ce7_01b6_e325),
        ] {
            let layout = Layout::new_for(&desc, config).unwrap();
            assert!(layout.addressable());
            let mut tiled = vec![0xbc; layout.size as usize];
            layout.tile(&mut tiled, 0, 0, &linear, pitch, 256 * pitch).unwrap();
            let digest = tiled.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
            assert_eq!(digest, expected);
            for y in 0..256 {
                for x in 0..256 {
                    let at = layout.offset(0, x, y, 0).unwrap() as usize;
                    assert_eq!(&tiled[at..at + 4], &(y * 256 + x).to_le_bytes());
                }
            }
            let mut round_trip = vec![0xfe; linear.len()];
            layout.detile(&tiled, 0, 0, &mut round_trip, pitch, 256 * pitch).unwrap();
            assert_eq!(round_trip, linear);
        }
    }

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        }
    }

    #[test]
    fn xor_layouts_share_lookup_tables_across_extents_and_rotations() {
        let mode = Swizzle::SW_64KB_R_X;
        let first = Layout::new(&desc(128, 128, 1, 4, mode)).unwrap();
        let second = Layout::new(&desc(256, 128, 2, 4, mode)).unwrap();
        let rotated = first.clone().with_pipe_bank_xor(3, PipeConfig::SERIES_S);
        let other_format = Layout::new(&desc(128, 128, 1, 2, mode)).unwrap();
        let tables = first.xor.as_ref().unwrap();
        assert!(Arc::ptr_eq(tables, second.xor.as_ref().unwrap()));
        assert!(Arc::ptr_eq(tables, rotated.xor.as_ref().unwrap()));
        assert!(!Arc::ptr_eq(tables, other_format.xor.as_ref().unwrap()));
        assert_ne!(first, rotated);
        for (x, y) in [(0, 0), (31, 63), (127, 127)] {
            let offset = first.offset(0, x, y, 0).unwrap();
            assert_eq!(rotated.offset(0, x, y, 0).unwrap(), offset ^ 0x300);
        }
    }

    #[test]
    fn row_bands_match_full_detile_and_span_every_texel() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_D_X] {
            for (block, bpe) in [(1, 4), (4, 16)] {
                let layout = Layout::new(&Desc {
                    depth: 2,
                    block,
                    ..desc(259, 513, 6, bpe, swizzle)
                }).unwrap().with_pipe_bank_xor(3, PipeConfig::DEFAULT);
                let tiled: Vec<u8> = (0..layout.size).map(|i| (i ^ (i >> 11)) as u8).collect();
                for slice in 0..layout.slices {
                    for (mip, m) in layout.mips.iter().enumerate() {
                        let mip = mip as u32;
                        let row_pitch = (m.width * bpe) as usize + 32;
                        let mut whole = vec![0; row_pitch * m.height as usize];
                        layout.detile(&tiled, mip, slice, &mut whole, row_pitch, 0).unwrap();
                        let mut joined = Vec::new();
                        for (rows, source) in layout.row_band_sources(mip, slice) {
                            assert!(source.end <= tiled.len());
                            for y in rows.clone() {
                                for x in 0..m.width {
                                    let at = layout.offset(mip, x, y, slice).unwrap() as usize;
                                    assert!(source.start <= at && at + bpe as usize <= source.end);
                                }
                            }
                            let mut band = vec![0; rows.len() * row_pitch];
                            layout.detile_rows_band(&tiled, mip, slice, &mut band, row_pitch, rows).unwrap();
                            joined.extend(band);
                        }
                        assert_eq!(joined, whole, "{swizzle:?}, slice {slice}, mip {mip}");
                    }
                }
            }
        }
    }

    #[test]
    fn linear_layouts_require_one_sample() {
        let linear = desc(256, 256, 1, 4, Swizzle::LINEAR);
        let single = Layout::new(&linear).unwrap();
        assert!(single.addressable());
        assert_eq!(single.size, 256 * 256 * 4);

        for samples in [2, 4, 8] {
            let multisampled = Desc { samples, ..linear };
            assert_eq!(Layout::new(&multisampled), Err(Error::Invalid));

            let tiled = Layout::new(&Desc {
                swizzle: Swizzle::SW_64KB_R_X,
                ..multisampled
            })
            .unwrap();
            assert_eq!(tiled.size, single.size * u64::from(samples));
        }
    }

    /// Sizes past the hardware's 16384 texels per side are refused instead
    /// of overflowing the size arithmetic (found by random-input testing).
    #[test]
    fn extents_past_the_hardware_limit_are_invalid() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
            let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
            assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
            for (w, h) in [
                (MAX_EXTENT + 1, 1),
                (1, MAX_EXTENT + 1),
                (u32::MAX, u32::MAX),
            ] {
                let result = Layout::new(&desc(w, h, 1, 16, swizzle));
                assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
            }
            let mut deep = desc(1, 1, 1, 16, swizzle);
            deep.depth = u32::MAX;
            assert_eq!(Layout::new(&deep), Err(Error::Invalid));
        }
    }

    #[test]
    fn blocks_hold_their_size_in_elements() {
        for log2 in [8u32, 12, 16] {
            let swizzle = match log2 {
                8 => Swizzle::SW_256B_S,
                12 => Swizzle::SW_4KB_S,
                _ => Swizzle::SW_64KB_D,
            };
            for e in 0..5 {
                let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
                let [w, h, d] = l.block;
                assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
                // The pattern covers exactly the block's coordinates.
                assert_eq!(l.pattern[0].len() as u32, w);
                assert_eq!(l.pattern[1].len() as u32, h);
            }
        }
        // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
        let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.block, [64, 64, 1]);
        assert_eq!((l.size, l.alignment), (65536, 65536));
    }

    /// Every element of every mip and slice lands on its own address, inside
    /// the texture, and tiling then detiling gives the rows back.
    #[test]
    fn addresses_are_a_bijection_and_copies_round_trip() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0u8; l.size as usize];
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d {
                1
            } else {
                d.depth
            };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 13;
                    let plane = row * m.height as usize + 11;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| (i * 7 + mip as usize * 13 + slice as usize) as u8)
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xcc; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                let source = start + x as usize * n;
                                assert_eq!(tiled[at..at + n], linear[source..source + n]);
                                assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                                seen[at] = true;
                            }
                        }
                        assert!(
                            back[base + plane - 11..base + plane]
                                .iter()
                                .all(|&b| b == 0xcc)
                        );
                    }
                }
            }
        }
    }

    /// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
    /// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
    /// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
    #[test]
    fn hand_checked_addresses() {
        let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
        assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
        assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
        assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
        assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
        let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.block, [16, 16, 1]);
        assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
        // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
        assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
        assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
    }

    #[test]
    fn layouts_share_identical_swizzle_tables() {
        for (swizzle, kind, dimension, block_log2) in [
            (Swizzle::SW_256B_S, 0, Dimension::Tex2d, 8),
            (Swizzle::SW_256B_D, 1, Dimension::Tex2d, 8),
            (Swizzle::SW_4KB_S, 0, Dimension::Tex2d, 12),
            (Swizzle::SW_4KB_D, 1, Dimension::Tex2d, 12),
            (Swizzle::SW_64KB_S, 0, Dimension::Tex2d, 16),
            (Swizzle::SW_64KB_D, 1, Dimension::Tex2d, 16),
            (Swizzle::SW_4KB_S, 2, Dimension::Tex3d, 12),
            (Swizzle::SW_64KB_S, 2, Dimension::Tex3d, 16),
        ] {
            for element_log2 in 0..5 {
                let d = Desc {
                    dimension,
                    depth: 8,
                    ..desc(128, 96, 7, 1 << element_log2, swizzle)
                };
                let first = Layout::new(&d).unwrap();
                let second = Layout::new(&Desc {
                    width: 32,
                    height: 24,
                    mips: 3,
                    depth: 1,
                    ..d
                })
                .unwrap();
                let expected = pattern(kind, element_log2, block_log2).map(|bits| spread(&bits));
                assert_eq!(first.pattern, &expected);
                assert!(std::ptr::eq(first.pattern, second.pattern));
                assert!(std::ptr::eq(first.pattern, first.clone().pattern));
            }
        }
    }

    /// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
    /// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
    #[test]
    fn mip_tail_comes_first() {
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.first_tail_mip, 1);
        assert_eq!(l.size, 2 * 65536);
        assert_eq!(l.mips[0].offset, 65536);
        assert_eq!(
            l.mips[1].tail,
            Some(Tail {
                offset: 32768,
                x: 32,
                y: 0
            })
        );
        assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
        // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 4096);
        assert_eq!(l.mips[1].offset, 8192);
        assert_eq!(l.mips[0].offset, 8192 + 16384);
    }

    /// A volume deeper than its block keeps its whole chain in the tail when
    /// every mip's width and height fit it (addrlib's `mipChainInTail`): each
    /// depth slab has its own tail block, holding that slab's slices of
    /// every mip. 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs
    /// of one block; mip 1's 32 slices span the first two. Addresses from
    /// addrlib, as in [`layouts_match_addrlib`].
    #[test]
    fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 64,
            ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
        })
        .unwrap();
        assert_eq!(l.block, [32, 32, 16]);
        assert_eq!((l.first_tail_mip, l.size), (0, 4 * 65536));
        for (mip, x, y, z, address) in [
            (0, 0, 0, 0, 32768),
            (0, 0, 0, 15, 42128),
            (0, 0, 0, 16, 65536 + 32768),
            (0, 15, 15, 63, 3 * 65536 + 49148),
            (1, 0, 0, 0, 16384),
            (1, 0, 0, 16, 65536 + 16384),
            (1, 0, 0, 31, 65536 + 25744),
            (2, 0, 0, 0, 4096),
            (3, 1, 1, 7, 3740),
        ] {
            let at = l.offset(mip, x, y, z);
            assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
        }
    }

    /// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at ed09d38,
    /// `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
    /// Navi 21 settings, no pipe-bank XOR): its surface size, its first mip
    /// in the tail (`mipChainInTail` is 0; linear has no tail) and an
    /// FNV-1a hash of the address of every element (mips in order, then
    /// slices, rows and columns; 8 little-endian bytes each). Element sizes
    /// 1-16 bytes, block compression, arrays, mip tails and deep volumes, in
    /// every mode [`Layout::offset`] addresses.
    #[test]
    fn layouts_match_addrlib() {
        use Dimension::{Tex1d, Tex2d, Tex3d};
        #[rustfmt::skip]
        let cases = [
            // mode, dimension, element bytes, texels per element side,
            // [width, height, depth or array], mips,
            //     (size, first tail mip, hash)
            (Swizzle::SW_256B_S, Tex2d, 1, 1, [83, 31, 1], 6,
                (5120, 6, 0x435e_9cad_96ff_dd81)),
            (Swizzle::SW_256B_D, Tex2d, 16, 4, [109, 71, 1], 6,
                (13824, 6, 0xbc2b_b84f_c528_7cb3)),
            (Swizzle::SW_4KB_S, Tex2d, 8, 1, [250, 175, 1], 8,
                (495616, 4, 0x1e87_7240_4dcd_c56e)),
            (Swizzle::SW_4KB_S, Tex2d, 16, 1, [70, 70, 3], 4,
                (479232, 4, 0xf948_6d1d_511c_d75c)),
            (Swizzle::SW_4KB_D, Tex2d, 1, 1, [33, 17, 1], 6,
                (8192, 1, 0xaae1_0e3f_15a1_892e)),
            (Swizzle::SW_64KB_S, Tex2d, 2, 1, [40, 9, 1], 3,
                (65536, 0, 0xf7a3_7fe6_41c2_d565)),
            (Swizzle::SW_64KB_S, Tex2d, 4, 1, [100, 60, 6], 7,
                (786432, 1, 0xe6b7_50a0_b65e_09a3)),
            (Swizzle::SW_64KB_S, Tex2d, 8, 1, [65, 33, 1], 7,
                (131072, 1, 0xdf0a_7ddb_9b93_41ee)),
            (Swizzle::SW_64KB_D, Tex2d, 16, 4, [256, 256, 1], 9,
                (131072, 1, 0xe569_7630_03d8_3e28)),
            (Swizzle::SW_64KB_D, Tex2d, 4, 1, [100, 60, 1], 7,
                (131072, 1, 0xb1db_1641_adaf_77a6)),
            (Swizzle::SW_64KB_D, Tex2d, 1, 1, [255, 129, 2], 8,
                (262144, 1, 0xd706_42f5_9a01_5115)),
            (Swizzle::LINEAR, Tex2d, 4, 1, [30, 20, 1], 5,
                (10240, 5, 0x819a_9c12_81e6_40f2)),
            (Swizzle::LINEAR, Tex2d, 2, 1, [17, 9, 3], 5,
                (15360, 5, 0xbf1a_74f1_7803_df62)),
            (Swizzle::LINEAR, Tex1d, 4, 1, [1000, 1, 1], 10,
                (9216, 10, 0xd37e_f9ac_a5de_cab4)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [64, 32, 16], 7,
                (188416, 3, 0xf06b_d42a_7183_90e6)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [4, 4, 16], 5,
                (8192, 0, 0xbf87_001b_ad72_d375)),
            (Swizzle::SW_4KB_S, Tex3d, 1, 1, [1, 1, 17], 2,
                (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
            (Swizzle::SW_64KB_S, Tex3d, 4, 1, [16, 16, 64], 4,
                (262144, 0, 0x5d1a_a7af_c371_e8e5)),
            (Swizzle::SW_64KB_S, Tex3d, 1, 1, [8, 8, 128], 4,
                (262144, 0, 0x8fec_f010_6542_6225)),
            (Swizzle::SW_64KB_S, Tex3d, 16, 1, [33, 17, 40], 6,
                (1966080, 3, 0xec9c_fd44_b89c_2fd5)),
            (Swizzle::LINEAR, Tex3d, 4, 1, [9, 7, 5], 3,
                (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
        ];
        for (swizzle, dimension, element_bytes, block, extent, mips, expected) in cases {
            let [width, height, depth] = extent;
            let d = Desc {
                dimension,
                width,
                height,
                depth,
                mips,
                element_bytes,
                block,
                samples: 1,
                swizzle,
            };
            let l = Layout::new(&d).unwrap();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (mip, m) in (0..).zip(&l.mips) {
                let slices = if dimension == Tex3d { m.depth } else { depth };
                for z in 0..slices {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            for byte in l.offset(mip, x, y, z).unwrap().to_le_bytes() {
                                h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                            }
                        }
                    }
                }
            }
            assert_eq!((l.size, l.first_tail_mip, h), expected, "{d:?}");
        }
    }

    #[test]
    fn depth_stencil_is_two_planes() {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format: 20,
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        })
        .unwrap();
        assert_eq!(t.planes.len(), 2);
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
        assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
        assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
        assert_eq!(t.planes[1].layout.size, 2048 * 1280);
        // 64 KiB Z_X blocks are addressed by the XOR equations.
        assert!(t.planes[0].layout.addressable());
    }

    #[test]
    fn texture_copies_reject_overflowing_pitches() {
        let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = [0; 32];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
    }

    fn volume_pitch_layout(swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            ..desc(4, 2, 1, 4, swizzle)
        })
        .unwrap()
    }

    #[test]
    fn depth_pitch_rejects_overlapping_detile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let tiled = vec![0x42; l.size as usize];
            let mut linear = [0xcc; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.detile(&tiled, 0, 0, &mut linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert_eq!(linear, [0xcc; 72]);
            }
        }
    }

    #[test]
    fn depth_pitch_rejects_overlapping_tile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let mut tiled = vec![0xcc; l.size as usize];
            let linear = [0x42; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.tile(&mut tiled, 0, 0, &linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert!(tiled.iter().all(|&b| b == 0xcc));
            }
        }
    }

    #[test]
    fn depth_pitch_accepts_exact_and_padded_slices() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);

            for pitch in [36usize, 40, 64] {
                let len = pitch + 36;
                let mut tiled = vec![0; l.size as usize];

                let linear: Vec<u8> = (0..len).map(|i| i as u8).collect();

                let mut back = vec![0xcc; len];

                l.tile(&mut tiled, 0, 0, &linear, 20, pitch).unwrap();

                l.detile(&tiled, 0, 0, &mut back, 20, pitch).unwrap();

                for z in 0..2 {
                    for y in 0..2 {
                        let start = z * pitch + y * 20;

                        assert_eq!(back[start..start + 16], linear[start..start + 16]);
                    }
                }
            }
        }
    }

    #[test]
    fn volume_copy_rejects_overflowing_depth_pitch() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(4, 2, 1, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let tiled = vec![0; layout.size as usize];
        let mut linear = [0; 96];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn bad_descriptions_and_buffers_are_refused() {
        assert_eq!(
            Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
            Err(Error::Invalid)
        );
        let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(
            l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
    }

    #[test]
    fn micro_tile_detile_matches_walk_and_offsets_across_all_modes() {
        let formats_and_swizzles = [
            (1u32, Swizzle::SW_64KB_S),
            (1, Swizzle::SW_64KB_D),
            (1, Swizzle::SW_64KB_S_X),
            (1, Swizzle::SW_64KB_D_X),
            (2, Swizzle::SW_64KB_S),
            (2, Swizzle::SW_64KB_D),
            (2, Swizzle::SW_64KB_S_X),
            (2, Swizzle::SW_64KB_D_X),
            (4, Swizzle::SW_64KB_S),
            (4, Swizzle::SW_64KB_D),
            (4, Swizzle::SW_64KB_S_X),
            (4, Swizzle::SW_64KB_D_X),
            (4, Swizzle::SW_64KB_Z_X),
            (8, Swizzle::SW_64KB_S),
            (8, Swizzle::SW_64KB_D),
            (8, Swizzle::SW_64KB_S_X),
            (8, Swizzle::SW_64KB_D_X),
            (8, Swizzle::SW_64KB_Z_X),
            (16, Swizzle::SW_64KB_S),
            (16, Swizzle::SW_64KB_D),
            (16, Swizzle::SW_64KB_S_X),
            (16, Swizzle::SW_64KB_D_X),
            (16, Swizzle::SW_64KB_Z_X),
        ];
        for (bpe, swizzle) in formats_and_swizzles {
            for config in [PipeConfig::SERIES_S, PipeConfig::SERIES_X] {
                for (w, h, mips) in [(130u32, 75u32, 6u32), (37, 29, 4), (64, 64, 1)] {
                    let d = desc(w, h, mips, bpe, swizzle);
                    let l = Layout::new_for(&d, config)
                        .unwrap()
                        .with_pipe_bank_xor(0x15A, config);
                    let mut tiled = vec![0u8; l.size as usize];
                    for (idx, byte) in tiled.iter_mut().enumerate() {
                        *byte = (idx.wrapping_mul(131) ^ (idx >> 7)) as u8;
                    }
                    for mip in 0..mips {
                        let m = &l.mips[mip as usize];
                        #[cfg(target_arch = "aarch64")]
                        if mip == 0 && w >= 16 && h >= 16 {
                            assert!(
                                l.detect_micro_tile(m).is_some(),
                                "expected NEON micro-tile for bpe={bpe} {swizzle:?} {config:?} {w}x{h}"
                            );
                        }
                        let row = m.width as usize * bpe as usize + 16;
                        let got_len = row * m.height as usize;
                        let mut got = vec![0u8; got_len];
                        l.detile(&tiled, mip, 0, &mut got, row, got_len).unwrap();
                        let mut expected = vec![0u8; got.len()];
                        l.walk(tiled.len(), mip, 0, expected.len(), row, expected.len(), None, |t, lin, len| {
                            expected[lin..][..len].copy_from_slice(&tiled[t..][..len]);
                        }).unwrap();
                        assert_eq!(got, expected, "bpe={bpe} {swizzle:?} {w}x{h} mip={mip}");

                        if m.height >= 5 {
                            let band_rows = 2..m.height - 1;
                            let mut band_got = vec![0u8; row * band_rows.len()];
                            l.detile_rows_band(&tiled, mip, 0, &mut band_got, row, band_rows.clone()).unwrap();
                            let mut band_exp = vec![0u8; band_got.len()];
                            l.walk(tiled.len(), mip, 0, band_exp.len(), row, 0, Some(band_rows.clone()), |t, lin, len| {
                                band_exp[lin..][..len].copy_from_slice(&tiled[t..][..len]);
                            }).unwrap();
                            assert_eq!(band_got, band_exp, "band bpe={bpe} {swizzle:?} {w}x{h} mip={mip}");
                        }
                    }
                }
            }
        }
    }
}
