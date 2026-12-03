//! Depth textures the title also writes through unordered access, on the native host: the
//! design of `crate::twin` (the D3D12 host's; decision 0007, "One host texture per texture
//! memory"). The console allows both uses of one texture (the title's material depth, which a
//! compute shader writes and the tiled lighting draws then test EQUAL against; its shadow-map
//! copies; its upscaled depth). Metal does not: a depth texture takes no shader writes. Such a
//! texture gets a writable twin, a colour texture per plane (depth, then stencil), which its
//! unordered access views show instead (`NativeHost::twin_plane`), and the newer contents move
//! between the two where the use changes (`NativeHost::execute`): blits through a temporary GPU
//! buffer, in a pass of their own before the command that needs the other side.
//!
//! Where this differs from the D3D12 host's twin:
//! - The twin's depth plane has the host depth plane's own texel (32-bit floats for the 32-bit
//!   formats and for the console's 16-bit depth with stencil, which the host keeps as 32-bit
//!   float depth; 16-bit normalised values for 16-bit depth without stencil), so the copies are
//!   plain blits. The D3D12 host keeps the console's 16 bits in the twin and converts in a
//!   compute pass of its own (`depth = float(u16) * 0x37800080`). shortcut: a value a shader
//!   stores through a 16-bit view of a float plane is not rounded to 16 bits. The title's
//!   material depth stores `float(id) * 0x37800080` itself, which is what the conversion gives
//!   and what its draws rasterise, so EQUAL holds; upgrade (a rounding pass) if a title stores
//!   other values there and compares them.
//! - Uses are found per command at submission, from the entries of the tables it binds that
//!   show the texture or its twin (the shader's declared extent of each table, which may be
//!   more than it reads) and from its depth target. As on the D3D12 host, shaders that index
//!   the heap themselves move nothing.
//!
//! Models slice 0. Writable views select mip 0, while shader-resource views can read its mip chain.

use std::cell::Cell;
use std::rc::Rc;
use baremetal_backend::resources::*;

/// Which side holds the newer contents.
pub(super) const BOTH: u8 = 0;
pub(super) const DEPTH: u8 = 1;
pub(super) const TWIN: u8 = 2;

pub(super) struct Plane<B: GraphicsBackend> {
    /// The colour texture unordered access views of this plane show.
    pub texture: Rc<B::Texture>,
    /// Bytes a texel.
    bytes: usize,
}

pub(super) struct Twin<B: GraphicsBackend> {
    pub depth: Rc<B::Texture>,
    /// The depth plane, then the stencil plane if the format has one.
    pub planes: Vec<Plane<B>>,
    size: [usize; 2],
    mips: usize,
    /// Which side is newer as of the commands planned so far.
    pub newer: Cell<u8>,
}

pub(super) fn preserve_view() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::DEPTH_TWIN_VIEWS)
}

pub(super) fn plane_view(format: Format, mips: Option<(u32, u32)>, swizzle: [u8; 4]) -> ViewDesc {
    let (mips, swizzle) = if preserve_view() {
        (mips.map_or((0, usize::MAX), |(first, count)| (first as usize, count as usize)), swizzle)
    } else {
        ((0, 1), ViewDesc::IDENTITY)
    };
    ViewDesc { format, dim: None, mips, slices: (0, 1), swizzle }
}

/// The twin's plane formats for a host depth format, with their texel sizes.
pub(super) fn plane_formats(depth: Format) -> Option<&'static [(Format, usize)]> {
    match depth {
        Format::D32FloatS8 => Some(&[(Format::R32Float, 4), (Format::R8Uint, 1)]),
        Format::D32Float => Some(&[(Format::R32Float, 4)]),
        Format::D16Unorm => Some(&[(Format::R16Unorm, 2)]),
        _ => None,
    }
}

impl<B: GraphicsBackend> Twin<B> {
    /// The twin of depth texture `depth`, which is as `desc` says; an error if the host makes
    /// none.
    pub(super) fn new(backend: &B, depth: &Rc<B::Texture>, desc: &TextureDesc) -> Result<Twin<B>, String> {
        let formats = plane_formats(desc.format).ok_or("not a depth format with a writable twin")?;
        if desc.dim == TexDim::D3 {
            return Err("a 3D depth texture".into());
        }
        let (w, h) = (desc.width, desc.height);
        let mips = if preserve_view() { desc.mips } else { 1 };
        let mut planes = Vec::new();
        for &(format, bytes) in formats {
            let texture = backend.create_texture(&TextureDesc {
                dim: TexDim::D2,
                format,
                width: w,
                height: h,
                depth_or_layers: 1,
                mips,
                render_target: true,
                unordered_access: true,
                deny_shader_resource: false,
            })?;
            planes.push(Plane { texture: Rc::new(texture), bytes });
        }
        Ok(Twin { depth: depth.clone(), planes, size: [w, h], mips, newer: Cell::new(DEPTH) })
    }

    /// Width and height.
    pub(super) fn size(&self) -> [usize; 2] {
        self.size
    }

    /// The blits that bring one side up to date from the other.
    pub(super) fn copy(&self, to_depth: bool) -> Vec<BlitOp<'_, B>> {
        let mut ops = Vec::with_capacity(self.mips * self.planes.len());
        for mip in 0..self.mips {
            let [w, h] = self.size.map(|n| (n >> mip).max(1));
            for (i, p) in self.planes.iter().enumerate() {
                ops.push(BlitOp::CopyDepthPlane {
                    texture: self.depth.as_ref(),
                    color: p.texture.as_ref(),
                    mip,
                    stencil: i == 1,
                    to_texture: to_depth,
                    size: [w, h],
                    row_pitch: w * p.bytes,
                });
            }
        }
        ops
    }

    /// Before a use that needs `side` current: whether a copy must come first (true: into the
    /// depth texture). Then both sides are current.
    pub(super) fn need(&self, side: u8) -> Option<bool> {
        let newer = self.newer.get();
        (newer != BOTH && newer != side).then(|| {
            self.newer.set(BOTH);
            side == DEPTH
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn writable_twin_blits_every_packed_depth_and_stencil_mip() {
        use baremetal_backend::backend::ComputeBackend;
        use baremetal_metal::metal::Metal;

        let metal = Metal::new().expect("Metal device");
        let desc = TextureDesc {
            mips: 3,
            render_target: true,
            ..TextureDesc::d2(Format::D32FloatS8, 8, 8)
        };
        let depth = Rc::new(metal.create_texture(&desc).unwrap());
        let twin = Twin::new(&metal, &depth, &desc).unwrap();
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let submit = |passes: &[Pass<'_, Metal>], value| {
            metal.submit_passes(&queue, &PassSubmission {
                waits: &[], passes, signals: &[(&fence, value)],
            }).unwrap();
            assert!(metal.wait(&fence, value, 10_000));
        };
        for mip in 0..3 {
            let side = 8 >> mip;
            let depth_value = (mip + 1) as f32 / 8.0;
            let stencil_value = 80 + mip as u8;
            metal.upload_texture(&twin.planes[0].texture, mip, 0,
                &depth_value.to_ne_bytes().repeat(side * side), side * 4, 0);
            metal.upload_texture(&twin.planes[1].texture, mip, 0,
                &vec![stencil_value; side * side], side, 0);
        }
        submit(&[Pass::Blit(twin.copy(true))], 1);
        for mip in 0..3 {
            let side = 8 >> mip;
            metal.upload_texture(&twin.planes[0].texture, mip, 0,
                &vec![0u8; side * side * 4], side * 4, 0);
            metal.upload_texture(&twin.planes[1].texture, mip, 0,
                &vec![0u8; side * side], side, 0);
        }
        submit(&[Pass::Blit(twin.copy(false))], 2);
        for mip in 0..3 {
            let side = 8 >> mip;
            let mut d = vec![0; side * side * 4];
            let mut s = vec![0; side * side];
            metal.read_texture(&twin.planes[0].texture, mip, 0, &mut d, side * 4, 0);
            metal.read_texture(&twin.planes[1].texture, mip, 0, &mut s, side, 0);
            assert!(d.as_chunks::<4>().0.iter().all(|p| f32::from_ne_bytes(*p) == (mip + 1) as f32 / 8.0));
            assert!(s.iter().all(|&p| p == 80 + mip as u8));
        }
    }

    #[test]
    fn every_host_depth_format_has_twin_planes_of_its_own_texels() {
        assert_eq!(plane_formats(Format::D32FloatS8).unwrap(), &[(Format::R32Float, 4), (Format::R8Uint, 1)]);
        assert_eq!(plane_formats(Format::D32Float).unwrap(), &[(Format::R32Float, 4)]);
        assert_eq!(plane_formats(Format::D16Unorm).unwrap(), &[(Format::R16Unorm, 2)]);
        assert!(plane_formats(Format::R32Float).is_none());
    }
}
