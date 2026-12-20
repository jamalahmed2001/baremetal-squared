//! Shared-memory blit helpers: elide redundant buffer copies on `MTLStorageModeShared`.

use crate::metal::Buffer;
use baremetal_backend::resources::BlitOp;
use objc2::rc::Retained;
use objc2_metal::{MTLResource, MTLStorageMode};

/// Exact same range only; overlapping same-buffer copies with different offsets still encode.
#[inline]
pub(crate) fn blit_copy_is_redundant(
    src: (&Buffer, *const u8),
    dst: (&Buffer, *const u8),
    len: usize,
) -> bool {
    if len == 0 {
        return true;
    }
    let same_mtl = Retained::as_ptr(&src.0.buf) == Retained::as_ptr(&dst.0.buf);
    if same_mtl && std::ptr::eq(src.1, dst.1) {
        return true;
    }
    // Shared wrappers over the same host VA are one coherent allocation.
    if !std::ptr::eq(src.1, dst.1) {
        return false;
    }
    src.0.buf.storageMode() == MTLStorageMode::Shared
        && dst.0.buf.storageMode() == MTLStorageMode::Shared
}

#[inline]
pub(crate) fn blit_op_encodes_work(op: &BlitOp<'_, crate::metal::Metal>) -> bool {
    match op {
        BlitOp::Copy { src, dst, len } => *len > 0 && !blit_copy_is_redundant(*src, *dst, *len),
        BlitOp::Fill { len, .. } => *len > 0,
        BlitOp::CopyTexture { size, .. } => !size.contains(&0),
        BlitOp::CopyBufferToTexture { len, size, .. }
        | BlitOp::CopyTextureToBuffer { len, size, .. } => *len > 0 && !size.contains(&0),
        BlitOp::CopyDepthPlane { size, row_pitch, .. } => !size.contains(&0) && *row_pitch > 0,
    }
}

#[inline]
pub(crate) fn blit_ops_needing_encoder(ops: &[BlitOp<'_, crate::metal::Metal>]) -> usize {
    ops.iter().filter(|op| blit_op_encodes_work(op)).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend as _;
    use crate::metal::Metal;
    use baremetal_backend::resources::BlitOp;

    #[test]
    fn identical_shared_range_is_redundant_zero_copy() {
        let Ok(m) = Metal::new() else {
            return;
        };
        let (buf, ptr) = m.host_buffer(64).unwrap();
        assert!(blit_copy_is_redundant((&buf, ptr), (&buf, ptr), 32));
        assert!(blit_copy_is_redundant((&buf, ptr), (&buf, ptr), 0));
        // SAFETY: ptr+16 is inside the 64-byte host buffer.
        let other = unsafe { ptr.add(16) };
        assert!(!blit_copy_is_redundant((&buf, ptr), (&buf, other), 16));
    }

    #[test]
    fn filter_counts_skip_redundant_copies_keep_fills() {
        let Ok(m) = Metal::new() else {
            return;
        };
        let (buf, ptr) = m.host_buffer(64).unwrap();
        let ops = [
            BlitOp::Copy {
                src: (&buf, ptr),
                dst: (&buf, ptr),
                len: 32,
            },
            BlitOp::Fill {
                dst: (&buf, ptr),
                len: 8,
                value: 0xAB,
            },
            BlitOp::Copy {
                src: (&buf, ptr),
                dst: (&buf, ptr),
                len: 0,
            },
        ];
        assert_eq!(blit_ops_needing_encoder(&ops), 1);
        assert!(!blit_op_encodes_work(&ops[0]));
        assert!(blit_op_encodes_work(&ops[1]));
        assert!(!blit_op_encodes_work(&ops[2]));
    }

    #[test]
    fn distinct_shared_buffers_still_encode() {
        let Ok(m) = Metal::new() else {
            return;
        };
        let (a, pa) = m.host_buffer(64).unwrap();
        let (b, pb) = m.host_buffer(64).unwrap();
        assert!(!blit_copy_is_redundant((&a, pa), (&b, pb), 32));
        let ops = [BlitOp::Copy {
            src: (&a, pa),
            dst: (&b, pb),
            len: 32,
        }];
        assert_eq!(blit_ops_needing_encoder(&ops), 1);
    }
}
