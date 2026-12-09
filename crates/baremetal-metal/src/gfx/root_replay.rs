//! Metal keeps a stage's inline root binding until another write to the same slot (#23).
//! The pass owns the root bytes and sampler tables for the encoder's lifetime.

use super::StaticSamplers;
use std::ffi::c_void;
use std::ptr::NonNull;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Binding<'a> {
    samplers: Option<usize>,
    root: &'a [u8],
}

pub(super) struct RootReplay<'a, const N: usize> {
    last: Option<[Option<Binding<'a>>; N]>,
}

impl<'a, const N: usize> RootReplay<'a, N> {
    pub(super) fn new() -> Self {
        Self::with_cache(baremetal_core::switch_on!(
            baremetal_core::switches::ROOT_REPLAY_CACHE
        ))
    }

    fn with_cache(enabled: bool) -> Self {
        Self {
            last: enabled.then_some([None; N]),
        }
    }

    /// Whether `BAREMETAL_ROOT_REPLAY_CACHE` is on for this encoder.
    pub(super) fn active(&self) -> bool {
        self.last.is_some()
    }

    /// Drop every cached stage. Call after any other path writes `ARGUMENT_BUFFER`
    /// (e.g. `MERGE_DRAWS` temporary patched roots) so the next bind cannot skip a stale slot.
    pub(super) fn invalidate_all(&mut self) {
        if let Some(last) = self.last.as_mut() {
            *last = [None; N];
        }
    }

    fn needs_upload(&mut self, stage: usize, root: &'a [u8], samplers: Option<usize>) -> bool {
        // An empty binding leaves the encoder's previous bytes as they were.
        if root.is_empty() && samplers.is_none() {
            return false;
        }
        let Some(last) = self.last.as_mut() else {
            return true;
        };
        let binding = Binding { samplers, root };
        if last[stage] == Some(binding) {
            return false;
        }
        last[stage] = Some(binding);
        true
    }

    pub(super) fn bind(
        &mut self,
        stage: usize,
        root: &'a [u8],
        statics: Option<&StaticSamplers>,
        scratch: &mut Vec<u8>,
        send: impl FnOnce(NonNull<c_void>, usize),
    ) {
        // The pass retains each table, so this identity covers its fixed offset and GPU address.
        let key = statics.map(|table| std::ptr::from_ref(table) as usize);
        if self.needs_upload(stage, root, key) {
            let bytes = StaticSamplers::args_into(statics, root, scratch);
            send(
                NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                bytes.len(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ARGUMENT_BUFFER;
    use super::RootReplay;
    use objc2_foundation::NSString;
    use objc2_metal::*;

    #[test]
    fn root_binding_compares_bytes_and_keeps_each_stage_separate() {
        let same_bytes = [1, 2, 3, 4];
        let mut cache = RootReplay::<2>::with_cache(true);
        assert!(cache.needs_upload(0, b"\x01\x02\x03\x04", None));
        assert!(!cache.needs_upload(0, &same_bytes, None));
        assert!(cache.needs_upload(1, &same_bytes, None));
        assert!(cache.needs_upload(0, &same_bytes, Some(10)));
        assert!(cache.needs_upload(0, &same_bytes, Some(11)));
        assert!(!cache.needs_upload(0, &same_bytes, Some(11)));
        assert!(cache.needs_upload(0, &same_bytes[..3], Some(11)));
        assert!(cache.needs_upload(0, &same_bytes, None));
        assert!(!cache.needs_upload(1, &same_bytes, None));
    }

    #[test]
    fn empty_binding_preserves_state_and_a_new_encoder_has_no_state() {
        let mut cache = RootReplay::<1>::with_cache(true);
        assert!(cache.needs_upload(0, b"root", None));
        assert!(!cache.needs_upload(0, b"", None));
        assert!(!cache.needs_upload(0, b"root", None));
        assert!(cache.needs_upload(0, b"", Some(10)));
        assert!(!cache.needs_upload(0, b"", Some(10)));
        assert!(cache.needs_upload(0, b"root", None));
        assert!(RootReplay::<1>::with_cache(true).needs_upload(0, b"root", None));
    }

    #[test]
    fn disabled_cache_uploads_every_nonempty_binding() {
        let mut cache = RootReplay::<1>::with_cache(false);
        assert!(cache.needs_upload(0, b"root", None));
        assert!(cache.needs_upload(0, b"root", None));
        assert!(!cache.needs_upload(0, b"", None));
        assert!(cache.needs_upload(0, b"", Some(10)));
        assert!(!cache.active());
    }

    #[test]
    fn invalidate_all_clears_cached_stages() {
        let mut cache = RootReplay::<2>::with_cache(true);
        assert!(cache.active());
        assert!(cache.needs_upload(0, b"root", None));
        assert!(!cache.needs_upload(0, b"root", None));
        assert!(cache.needs_upload(1, b"other", Some(1)));
        cache.invalidate_all();
        assert!(cache.needs_upload(0, b"root", None));
        assert!(cache.needs_upload(1, b"other", Some(1)));
        RootReplay::<1>::with_cache(false).invalidate_all();
    }

    #[test]
    fn compute_replay_preserves_inline_binding_across_pipeline_changes() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            crate::msc::skip_or_fail("no Metal device");
            return;
        };
        let source = NSString::from_str(
            "#include <metal_stdlib>
            using namespace metal;
            kernel void write_value(device uint *out [[buffer(0)]], constant uint &value [[buffer(2)]]) {
                *out = value;
            }
            kernel void write_biased(device uint *out [[buffer(0)]], constant uint &value [[buffer(2)]]) {
                *out = value + 100;
            }",
        );
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .unwrap();
        let pipeline = |name| {
            let shader = library
                .newFunctionWithName(&NSString::from_str(name))
                .unwrap();
            device
                .newComputePipelineStateWithFunction_error(&shader)
                .unwrap()
        };
        let plain = pipeline("write_value");
        let plus = pipeline("write_biased");
        let queue = device.newCommandQueue().unwrap();
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        let roots = [7u32, 7, 9, 9].map(u32::to_le_bytes);
        const STRIDE: usize = 256;

        for enabled in [false, true] {
            let out = device
                .newBufferWithLength_options(4 * STRIDE, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let cb = queue.commandBuffer().unwrap();
            let encoder = cb.computeCommandEncoder().unwrap();
            let mut replay = RootReplay::<1>::with_cache(enabled);
            for (i, (pso, bytes)) in [&plain, &plus, &plus, &plain]
                .into_iter()
                .zip(&roots)
                .enumerate()
            {
                encoder.setComputePipelineState(pso);
                // SAFETY: offset i * STRIDE leaves room for one u32. setBytes copies its input.
                unsafe { encoder.setBuffer_offset_atIndex(Some(&out), i * STRIDE, 0) };
                let mut scratch = Vec::new();
                replay.bind(0, bytes, None, &mut scratch, |ptr, len| unsafe {
                    encoder.setBytes_length_atIndex(ptr, len, ARGUMENT_BUFFER);
                });
                encoder.dispatchThreadgroups_threadsPerThreadgroup(one, one);
            }
            encoder.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            for (i, want) in [7u32, 107, 109, 9].into_iter().enumerate() {
                // SAFETY: the GPU finished writing one u32 at each aligned offset.
                let actual = unsafe {
                    out.contents()
                        .as_ptr()
                        .cast::<u8>()
                        .add(i * STRIDE)
                        .cast::<u32>()
                        .read()
                };
                assert_eq!(actual, want, "cache {enabled}, dispatch {i}");
            }
        }
    }
}
