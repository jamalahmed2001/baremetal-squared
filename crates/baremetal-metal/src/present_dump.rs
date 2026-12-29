//! Present-dump capture from the presented drawable, not the title plane Present sampled.
//! Title-plane readback goes black under private targets / RT reuse while the dump waits.

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLPixelFormat, MTLTexture};

/// Which texture a present dump reads. Production always uses [`PresentDumpTarget::Presented`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentDumpTarget {
    /// Composited drawable / spare written by the present CB (`Surface::last`).
    Presented,
    /// Title plane Present sampled — black once that RT is reused or Private-unread.
    TitlePlane,
}

/// Capture target the dump path must use. Reverting to [`PresentDumpTarget::TitlePlane`] fails
/// [`tests::present_dump_target_is_presented_drawable`].
pub fn present_dump_target() -> PresentDumpTarget {
    PresentDumpTarget::Presented
}

/// Staged BGRA8 read of a presented drawable. HDR / other formats fail closed (`None`).
pub fn present_dump_read_bgra(
    tex: &ProtocolObject<dyn MTLTexture>,
) -> Option<(usize, usize, Vec<u8>)> {
    if tex.pixelFormat() != MTLPixelFormat::BGRA8Unorm {
        return None;
    }
    let (w, h) = (tex.width(), tex.height().max(1));
    let bytes = w.checked_mul(h)?.checked_mul(4)?;
    let mut out = vec![0u8; bytes];
    if !crate::gfx::read_mtl_texture_raw(tex, 0, 0, &mut out, w * 4, bytes) {
        return None;
    }
    Some((w, h, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ComputeBackend, Submission};
    use crate::metal::Metal;
    use super::super::PRESENTING_FOR_TEST;
    use crate::resources::{Format, PresentBackend, ResourceBackend, TextureDesc};

    #[test]
    fn present_dump_target_is_presented_drawable() {
        assert_eq!(
            present_dump_target(),
            PresentDumpTarget::Presented,
            "dump must read the presented drawable; TitlePlane is the black path"
        );
    }

    /// Clearing the title plane after present: title read is black, drawable read stays red.
    #[test]
    fn present_dump_survives_title_plane_clear() {
        let _turn = PRESENTING_FOR_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _flight = crate::gfx::FLIGHTS_IN_TESTS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let layer = metal.create_layer(8, 8);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let plane = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 8, 8))
            .unwrap();
        let red = [255u8, 0, 0, 255].repeat(8 * 8);
        metal.upload_texture(&plane, 0, 0, &red, 8 * 4, 8 * 8 * 4);
        metal.present(&queue, &surface, &[&plane]).unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal
            .submit(
                &queue,
                &Submission {
                    waits: &[],
                    dispatches: &[],
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 5000));

        let black = [0u8; 4].repeat(8 * 8);
        metal.upload_texture(&plane, 0, 0, &black, 8 * 4, 8 * 8 * 4);

        let mut title = vec![0u8; 8 * 8 * 4];
        metal.read_texture(&plane, 0, 0, &mut title, 8 * 4, 8 * 8 * 4);
        assert!(
            title.chunks_exact(4).all(|p| p[..3] == [0, 0, 0]),
            "TitlePlane path is black after clear"
        );

        assert_eq!(present_dump_target(), PresentDumpTarget::Presented);
        let (w, h, bgra) = surface
            .read_last()
            .expect("presented drawable must be capturable");
        assert_eq!((w, h), (8, 8));
        let mid = &bgra[(4 * 8 + 4) * 4..(4 * 8 + 4) * 4 + 4];
        assert_eq!(
            mid,
            &[0, 0, 255, 255],
            "Presented path keeps the red frame after the title plane was cleared"
        );
    }

    #[test]
    fn present_dump_fail_closed_without_drawable() {
        let _turn = PRESENTING_FOR_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let layer = metal.create_layer(4, 4);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        assert!(surface.read_last().is_none());
    }
}
