//! A paged staging ring for sampled texture uploads (#745).
//! Each page belongs to one command buffer until Metal reports completion or error.

use crate::frame_time::{self, Metric};
use crate::gfx::{Encoding, Texture, mtl_texture_slices, transfer_need};
use crate::metal::{Metal, Queue};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const PAGES: usize = 4;
const PAGE_BYTES: usize = 16 * 1024 * 1024;

type Buffer = ProtocolObject<dyn MTLBuffer>;
type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type Blit = ProtocolObject<dyn MTLBlitCommandEncoder>;
type MetalTexture = ProtocolObject<dyn MTLTexture>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    On,
    Check,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::TEXTURE_UPLOAD_RING
            .var()
            .as_deref()
        {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => Mode::Off,
        }
    })
}

/// The same subresource and host pitches the synchronous upload accepts.
pub struct TextureUpload<'a> {
    pub mip: usize,
    pub slice: usize,
    pub rows: Option<std::ops::Range<usize>>,
    pub bytes: &'a [u8],
    pub row_pitch: usize,
    pub slice_pitch: usize,
}

struct Copy {
    texture: Retained<MetalTexture>,
    reference: Option<Retained<MetalTexture>>,
    mip: usize,
    slice: usize,
    size: MTLSize,
    y: usize,
    offset: usize,
    len: usize,
    row: usize,
    image: usize,
}

impl Copy {
    fn region(&self) -> MTLRegion {
        MTLRegion {
            origin: MTLOrigin {
                x: 0,
                y: self.y,
                z: 0,
            },
            size: self.size,
        }
    }

    fn replace(&self, destination: &MetalTexture, bytes: NonNull<std::ffi::c_void>) {
        // SAFETY: callers supply the original bytes or their retained staging range.
        unsafe {
            destination.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                self.region(),
                self.mip,
                self.slice,
                bytes,
                self.row,
                self.image,
            );
        }
    }

    fn read(&self, texture: &MetalTexture) -> Vec<u8> {
        let mut bytes = vec![0; self.len];
        // SAFETY: Metal finished the write and the slice covers the validated region.
        unsafe {
            texture.getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                NonNull::new(bytes.as_mut_ptr().cast()).unwrap(),
                self.row,
                self.image,
                self.region(),
                self.mip,
                self.slice,
            );
        }
        bytes
    }

    fn encode(&self, buffer: &Buffer, blit: &Blit) {
        // SAFETY: plan validated the copy geometry and the leased range in the ring buffer.
        unsafe {
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                buffer, self.offset, self.row,
                if self.texture.textureType() == MTLTextureType::Type3D { self.image } else { 0 },
                self.size, &self.texture, self.slice, self.mip, self.region().origin, MTLBlitOption::None,
            );
        }
    }

    fn check(&self) -> Option<bool> {
        let expected = self.read(self.reference.as_ref()?);
        let matches = self.read(&self.texture) == expected;
        frame_time::count(Metric::UploadChecked, 1);
        if !matches {
            frame_time::count(Metric::UploadDifferences, 1);
            tracing::error!(
                mip = self.mip,
                slice = self.slice,
                "staged texture upload differs from replaceRegion"
            );
            self.replace(&self.texture, NonNull::from(expected.as_slice()).cast());
        }
        Some(matches)
    }
}

#[derive(Default)]
struct Page {
    copies: Vec<Copy>,
    end: usize,
}

// SAFETY: A shared page is immutable and owns its Metal references. If the blit fails,
// the completion handler is the sole writer of the recovery texels until it signals the
// upload event. The ring retains the staging bytes until the handler has finished.
unsafe impl Send for Page {}
unsafe impl Sync for Page {}

struct Lease {
    cb: Retained<CommandBuffer>,
    page: Arc<Page>,
    released: Option<Arc<AtomicBool>>,
}

pub(crate) struct PresentRead {
    cb: Retained<CommandBuffer>,
    textures: Vec<Retained<MetalTexture>>,
}

pub(crate) struct Ring {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    check_queue: Option<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    buffer: Retained<Buffer>,
    pending: [Option<Page>; PAGES],
    pending_order: Vec<(u64, usize)>,
    staged: u64,
    pages: [Option<Lease>; PAGES],
    open: Option<usize>,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    last: u64,
}

// SAFETY: the ring is accessed under its mutex. Only the consuming thread encodes or commits
// the buffer. The producer polls a consuming buffer after its completion handler runs, or waits
// after draining admissions. GPU and recovery reads lease disjoint pages from CPU staging writes.
unsafe impl Send for Ring {}

impl Ring {
    fn new(metal: &Metal) -> Option<Self> {
        let buffer = metal.dev.newBufferWithLength_options(
            PAGES * PAGE_BYTES,
            MTLResourceOptions::StorageModeShared,
        )?;
        Some(Self {
            device: metal.dev.clone(),
            check_queue: None,
            buffer,
            pending: Default::default(),
            pending_order: Vec::with_capacity(PAGES),
            staged: 0,
            pages: Default::default(),
            open: None,
            event: crate::gfx::track_event(metal.dev.newSharedEvent()?),
            last: 0,
        })
    }

    fn has_pending(&self) -> bool {
        !self.pending_order.is_empty()
    }

    fn has_live(&self) -> bool {
        self.pages.iter().any(Option::is_some)
    }

    fn stage(&mut self, texture: &Texture, uploads: &[TextureUpload<'_>], mode: Mode) -> bool {
        let checks = if mode == Mode::Check {
            let targets = (
                reference_texture(&self.device, &texture.tex),
                reference_texture(&self.device, &texture.tex),
            );
            let (Some(staged), Some(reference)) = targets else {
                frame_time::count(Metric::UploadCheckSkipped, uploads.len() as u64);
                return false;
            };
            Some((staged, reference))
        } else {
            None
        };
        let tail = self.open.and_then(|i| {
            plan(texture, uploads, i, self.pending[i].as_ref()?.end).map(|copies| (i, copies))
        });
        let (index, copies) = if let Some(tail) = tail {
            tail
        } else {
            self.retire(false, mode);
            let Some(i) =
                (0..PAGES).find(|&i| self.pending[i].is_none() && self.pages[i].is_none())
            else {
                frame_time::count(Metric::UploadRingFull, 1);
                return false;
            };
            let Some(copies) = plan(texture, uploads, i, 0) else {
                return false;
            };
            self.open = Some(i);
            self.staged = self
                .staged
                .checked_add(1)
                .expect("upload page sequence overflow");
            self.pending_order.push((self.staged, i));
            (i, copies)
        };
        let page = self.pending[index].get_or_insert_with(Page::default);
        for (mut copy, upload) in copies.into_iter().zip(uploads) {
            if let Some((staged, reference)) = &checks {
                copy.replace(reference, NonNull::from(upload.bytes).cast());
                copy.texture = staged.clone();
                copy.reference = Some(reference.clone());
            }
            // SAFETY: the leased range is CPU-owned and the transfer fits the page.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    upload.bytes.as_ptr(),
                    self.buffer.contents().add(copy.offset).as_ptr().cast(),
                    copy.len,
                );
            }
            page.end = copy.offset + copy.len - index * PAGE_BYTES;
            page.copies.push(copy);
        }
        frame_time::maximum(
            Metric::UploadRingBytes,
            self.pending
                .iter()
                .flatten()
                .map(|p| p.end)
                .chain(self.pages.iter().flatten().map(|lease| lease.page.end))
                .sum::<usize>() as u64,
        );
        true
    }

    fn restore_pending(&mut self, count: usize) {
        for (_, index) in self.pending_order.drain(..count) {
            if self.open == Some(index) {
                self.open = None;
            }
            let page = self.pending[index].take().unwrap();
            restore_page(&self.buffer, &page);
        }
    }

    fn encode(&mut self, cb: &Retained<CommandBuffer>, consumer: bool, count: usize) -> bool {
        let Some(blit) = cb.blitCommandEncoder() else {
            return false;
        };
        let encoder = Encoding::new(blit);
        let mut recovery = Vec::new();
        let mut staged_bytes = 0;
        let released = consumer.then(|| Arc::new(AtomicBool::new(false)));
        for (_, index) in self.pending_order.drain(..count) {
            if self.open == Some(index) {
                self.open = None;
            }
            let page = self.pending[index].take().unwrap();
            let page = Arc::new(page);
            for copy in &page.copies {
                copy.encode(&self.buffer, &encoder);
                staged_bytes += copy.len;
            }
            if consumer {
                recovery.push(page.clone());
            }
            self.pages[index] = Some(Lease {
                cb: cb.clone(),
                page,
                released: released.clone(),
            });
        }
        encoder.end();
        frame_time::count(Metric::UploadStagedBytes, staged_bytes as u64);
        if let Some(released) = released {
            let event = self.event.clone();
            let value = self.last.checked_add(1).expect("upload event overflow");
            let buffer = self.buffer.clone();
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*event), value);
            // The in-buffer wait also orders resources sampled only through a residency set.
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), value);
            let done = block2::RcBlock::new(move |_: NonNull<CommandBuffer>| {
                objc2::rc::autoreleasepool(|_| {
                    if event.signaledValue() < value {
                        frame_time::count(Metric::UploadRingFailures, 1);
                        for page in &recovery {
                            restore_page(&buffer, page);
                        }
                        event.setSignaledValue(value);
                    }
                    released.store(true, Ordering::Release);
                });
            });
            // SAFETY: Metal retains the handler. Its captures own the immutable transfer data,
            // buffer and event. A page stays leased until its handler has stopped reading it.
            unsafe { cb.addCompletedHandler(&*done as *const _ as *mut _) };
            self.last = value;
        }
        true
    }

    fn prefix_pending(&self) -> bool {
        self.last > 0 && self.event.signaledValue() < self.last
    }

    fn wait_on_prefix(&self, cb: &CommandBuffer) {
        // Even the same ordered queue can proceed early if a failed buffer's order event
        // is recovered before the upload completion handler has restored the bytes.
        if self.prefix_pending() {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.event), self.last);
        }
    }

    fn check_pending(&mut self) {
        if !self.has_pending() {
            return;
        }
        if self.check_queue.is_none() {
            self.check_queue = self.device.newCommandQueue();
            if self.check_queue.is_some() {
                crate::metal::queue_made();
            }
        }
        if let Some(cb) = self
            .check_queue
            .as_ref()
            .and_then(|queue| queue.commandBuffer())
            && self.encode(&cb, false, self.pending_order.len())
        {
            cb.commit();
        } else {
            self.restore_pending(self.pending_order.len());
        }
        self.retire(true, Mode::Check);
    }

    fn retire(&mut self, wait: bool, mode: Mode) {
        for page in &mut self.pages {
            let Some(lease) = page.as_ref() else { continue };
            let ready = || {
                lease
                    .released
                    .as_ref()
                    .is_none_or(|done| done.load(Ordering::Acquire))
                    && terminal(&lease.cb)
            };
            if wait && !ready() {
                frame_time::count(Metric::UploadRingWaits, 1);
                lease.cb.waitUntilCompleted();
            }
            if !ready() {
                continue;
            }
            let lease = page.take().unwrap();
            if lease.released.is_some() {
                continue;
            }
            if lease.cb.status() == MTLCommandBufferStatus::Error {
                restore_page(&self.buffer, &lease.page);
                frame_time::count(Metric::UploadRingFailures, 1);
            } else if mode == Mode::Check {
                for copy in &lease.page.copies {
                    let _ = copy.check();
                }
            }
        }
    }
}

fn restore_page(buffer: &Buffer, page: &Page) {
    for copy in &page.copies {
        // SAFETY: the caller owns this range and keeps it leased while restoring its texels.
        let bytes = unsafe { buffer.contents().add(copy.offset) };
        copy.replace(&copy.texture, bytes);
    }
}

fn texture_root(texture: &Texture) -> Retained<MetalTexture> {
    let mut root = texture.tex.clone();
    while let Some(parent) = root.parentTexture() {
        root = parent;
    }
    root
}

fn terminal(cb: &CommandBuffer) -> bool {
    matches!(
        cb.status(),
        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
    )
}

fn plan(
    texture: &Texture,
    uploads: &[TextureUpload<'_>],
    page: usize,
    mut end: usize,
) -> Option<Vec<Copy>> {
    let tex = &texture.tex;
    let (block, pixel_bytes) = texture.format.block();
    let mut copies = Vec::with_capacity(uploads.len());
    for upload in uploads {
        let mip = upload.mip;
        if mip >= tex.mipmapLevelCount() || upload.slice >= mtl_texture_slices(tex) {
            return None;
        }
        let [w, height, d] = [tex.width(), tex.height(), tex.depth()].map(|n| (n >> mip).max(1));
        let (y, h) = if let Some(rows) = &upload.rows {
            if tex.textureType() == MTLTextureType::Type3D
                || rows.is_empty()
                || rows.end > height
                || !rows.start.is_multiple_of(block)
                || (rows.end != height && !rows.end.is_multiple_of(block))
            {
                return None;
            }
            (rows.start, rows.len())
        } else {
            (0, height)
        };
        let row = upload.row_pitch;
        let image = upload.slice_pitch;
        if row > PAGE_BYTES
            || image > PAGE_BYTES
            || !row.is_multiple_of(pixel_bytes)
            || !image.is_multiple_of(pixel_bytes)
        {
            return None;
        }
        let len = transfer_need(texture.format, [w, h, d], row, image, upload.bytes.len()).ok()?;
        let offset = (page * PAGE_BYTES + end).next_multiple_of(pixel_bytes.max(4));
        end = offset.checked_add(len)?.checked_sub(page * PAGE_BYTES)?;
        if end > PAGE_BYTES {
            return None;
        }
        copies.push(Copy {
            texture: tex.clone(),
            reference: None,
            mip,
            slice: upload.slice,
            size: MTLSize {
                width: w,
                height: h,
                depth: d,
            },
            y,
            offset,
            len,
            row,
            image,
        });
    }
    Some(copies)
}

fn reference_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    tex: &MetalTexture,
) -> Option<Retained<MetalTexture>> {
    let desc = MTLTextureDescriptor::new();
    desc.setTextureType(tex.textureType());
    desc.setPixelFormat(tex.pixelFormat());
    // SAFETY: copy the live texture's validated dimensions, type and mip count.
    unsafe {
        desc.setWidth(tex.width());
        desc.setHeight(tex.height());
        desc.setDepth(tex.depth());
        desc.setArrayLength(tex.arrayLength());
        desc.setMipmapLevelCount(tex.mipmapLevelCount());
    }
    desc.setStorageMode(MTLStorageMode::Shared);
    device.newTextureWithDescriptor(&desc)
}

/// The producer's ring and the last page staged when the consuming packet was admitted.
pub(crate) struct UploadPrefix {
    ring: Arc<Mutex<Option<Ring>>>,
    through: u64,
}

impl UploadPrefix {
    pub(crate) fn encode(
        &self,
        cb: &Retained<CommandBuffer>,
        queue: &Queue,
        ordered: bool,
        has_waits: bool,
    ) {
        let mut state = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let ring = state.as_mut().expect("captured a live upload ring");
        let count = ring
            .pending_order
            .partition_point(|&(serial, _)| serial <= self.through);
        let queue = Retained::as_ptr(&queue.0) as *const u8 as usize;
        if count == 0 {
            ring.wait_on_prefix(cb);
            return;
        }
        ring.retire(false, mode());
        // As on ordered submit, a stage must follow earlier readers. Foreign in-flight
        // submissions or explicit waits keep A2's synchronous fallback.
        let safe = !has_waits && crate::gfx::can_prefix_texture_upload(ordered.then_some(queue));
        if safe {
            ring.wait_on_prefix(cb);
            if ring.encode(cb, true, count) {
                return;
            }
        }
        if ring.prefix_pending() {
            ring.retire(true, mode());
        }
        ring.restore_pending(count);
    }
}

impl Metal {
    pub fn texture_upload_ring_enabled(&self) -> bool {
        mode() != Mode::Off
    }

    pub(crate) fn track_texture_present(&self, cb: &Retained<CommandBuffer>, sources: &[&Texture]) {
        if mode() != Mode::On {
            return;
        }
        let mut reads = self.texture_present_reads.borrow_mut();
        reads.retain(|read| !terminal(&read.cb));
        // Presentation uses its own command buffer outside the tracked pass submissions.
        let textures: Vec<_> = sources
            .iter()
            .filter(|source| source.staged_upload || source.tex.parentTexture().is_some())
            .map(|source| texture_root(source))
            .collect();
        if !textures.is_empty() {
            reads.push(PresentRead {
                cb: cb.clone(),
                textures,
            });
        }
    }

    pub fn texture_upload_ring_min_bytes(&self) -> usize {
        static MIN_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MIN_BYTES.get_or_init(|| {
            let switch = baremetal_core::switches::TEXTURE_UPLOAD_RING_MIN_BYTES;
            switch
                .var()
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| switch.default.parse().expect("upload cutoff default"))
        })
    }

    pub fn stage_texture_upload(&self, texture: &Texture, uploads: &[TextureUpload<'_>]) -> bool {
        self.stage_texture_upload_with(
            texture,
            uploads,
            mode(),
            self.texture_upload_ring_min_bytes(),
        )
    }

    fn stage_texture_upload_with(
        &self,
        texture: &Texture,
        uploads: &[TextureUpload<'_>],
        mode: Mode,
        min_bytes: usize,
    ) -> bool {
        if mode == Mode::Off
            || !texture.staged_upload
            || uploads.is_empty()
            || uploads.iter().any(|upload| upload.bytes.len() < min_bytes)
            || matches!(
                texture.tex.textureType(),
                MTLTextureType::Type1D | MTLTextureType::Type1DArray
            )
        {
            return false;
        }
        objc2::rc::autoreleasepool(|_| {
            if mode == Mode::On {
                let mut reads = self.texture_present_reads.borrow_mut();
                reads.retain(|read| !terminal(&read.cb));
                if reads
                    .iter()
                    .flat_map(|read| &read.textures)
                    .any(|root| Retained::as_ptr(root) == Retained::as_ptr(&texture.tex))
                {
                    return false;
                }
            }
            let mut ring = self
                .texture_upload_ring
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if ring.is_none() {
                *ring = Ring::new(self);
            }
            let staged = ring
                .as_mut()
                .is_some_and(|r| r.stage(texture, uploads, mode));
            // Keep the ordered texture authoritative during the comparison.
            staged && mode == Mode::On
        })
    }

    pub fn commit_texture_uploads(&self) {
        if mode() == Mode::Check
            && let Some(ring) = self
                .texture_upload_ring
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
        {
            ring.check_pending();
        }
    }

    pub(crate) fn capture_upload_prefix(&self) -> Option<UploadPrefix> {
        if mode() != Mode::On {
            return None;
        }
        let mut state = self
            .texture_upload_ring
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ring = state.as_mut()?;
        // A later stage must allocate a different page. An uncommitted or rejected packet
        // leaves its pages pending for the next consumer without changing their order.
        ring.open = None;
        Some(UploadPrefix {
            ring: Arc::clone(&self.texture_upload_ring),
            through: ring.staged,
        })
    }

    #[cfg(test)]
    pub(crate) fn upload_prefix_state(&self) -> (u64, usize, usize) {
        let mut state = self
            .texture_upload_ring
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ring = state.as_mut().unwrap();
        ring.retire(false, Mode::On);
        (
            ring.last,
            ring.pending_order.len(),
            ring.pages.iter().flatten().count(),
        )
    }

    pub(crate) fn synchronize_texture_io(
        &self,
        texture: &Texture,
    ) -> Option<crate::gfx::encode_worker::OrderedGuard> {
        if mode() != Mode::On {
            return None;
        }
        // Direct CPU access must observe all earlier admitted prefixes, just like present.
        let ordered = crate::gfx::encode_worker::ordered();
        self.wait_texture_uploads(texture);
        ordered
    }

    pub(crate) fn wait_texture_uploads(&self, texture: &Texture) {
        let mut state = self
            .texture_upload_ring
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(ring) = state.as_mut() else { return };
        ring.retire(false, mode());
        if !ring.has_pending() && !ring.has_live() {
            return;
        }
        let root = texture_root(texture);
        let used = ring
            .pending
            .iter()
            .flatten()
            .chain(ring.pages.iter().flatten().map(|lease| lease.page.as_ref()))
            .flat_map(|page| &page.copies)
            .any(|copy| Retained::as_ptr(&copy.texture) == Retained::as_ptr(&root));
        if !used {
            return;
        }
        ring.retire(true, mode());
        ring.restore_pending(ring.pending_order.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::{Format, ResourceBackend, TexDim, TextureDesc};

    #[test]
    fn upload_cutoff_leaves_newer_staging_for_the_next_packet() {
        use baremetal_backend::backend::ComputeBackend;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        if mode() != Mode::On {
            return;
        }
        let desc = TextureDesc::d2(Format::Rgba8Unorm, 64, 1);
        let old = metal.create_texture(&desc).unwrap();
        let new = metal.create_texture(&desc).unwrap();
        let upload = TextureUpload {
            mip: 0,
            slice: 0,
            rows: None,
            bytes: &[98; 256],
            row_pitch: 256,
            slice_pitch: 0,
        };
        assert!(metal.stage_texture_upload_with(&old, std::slice::from_ref(&upload), Mode::On, 0));
        let first = metal.capture_upload_prefix().unwrap();
        assert!(metal.stage_texture_upload_with(&new, std::slice::from_ref(&upload), Mode::On, 0));
        let queue = metal.create_queue().unwrap();
        let cb = queue.0.commandBuffer().unwrap();
        first.encode(&cb, &queue, false, false);
        let (_, pending, _) = metal.upload_prefix_state();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(pending, 1);
        let next = metal.capture_upload_prefix().unwrap();
        let cb = queue.0.commandBuffer().unwrap();
        next.encode(&cb, &queue, false, false);
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(metal.upload_prefix_state().1, 0);
    }

    #[test]
    fn live_command_buffers_keep_every_page_leased() {
        use baremetal_backend::backend::ComputeBackend;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let mut ring = Ring::new(&metal).expect("staging ring");
        let queue = metal.create_queue().unwrap();
        let event = metal.dev.newSharedEvent().expect("test event");
        for page in &mut ring.pages {
            let cb = queue.0.commandBuffer().unwrap();
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
            cb.commit();
            *page = Some(Lease {
                cb,
                page: Arc::new(Page::default()),
                released: None,
            });
        }
        ring.retire(false, Mode::On);
        let held = ring.pages.iter().all(Option::is_some);
        event.setSignaledValue(1);
        ring.retire(true, Mode::On);
        assert!(held);
        assert!(!ring.has_live());
    }

    #[test]
    fn upload_cutoff_is_inclusive_and_applies_in_check_mode() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let texture = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let upload = TextureUpload {
            mip: 0,
            slice: 0,
            rows: None,
            bytes: &[0x52; 64],
            row_pitch: 16,
            slice_pitch: 64,
        };
        let uploads = std::slice::from_ref(&upload);
        for mode in [Mode::On, Mode::Check] {
            assert!(!metal.stage_texture_upload_with(&texture, uploads, mode, 65));
            assert!(metal.texture_upload_ring.lock().unwrap().is_none());
        }

        assert!(!metal.stage_texture_upload_with(&texture, uploads, Mode::Check, 64));
        {
            let mut state = metal.texture_upload_ring.lock().unwrap();
            let ring = state.as_mut().expect("check staged at the cutoff");
            assert!(ring.has_pending());
            ring.check_pending();
        }
        assert!(metal.stage_texture_upload_with(&texture, uploads, Mode::On, 64));
    }

    #[test]
    fn consuming_command_buffer_observes_the_staged_dirty_rows() {
        use baremetal_backend::backend::ComputeBackend;
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let desc = TextureDesc::d2(Format::Rgba8Unorm, 256, 256);
        let source = metal.create_texture(&desc).unwrap();
        let output = metal.create_texture(&desc).unwrap();
        let queue = metal.create_queue().unwrap();
        let row = desc.width * 4;
        let initial = vec![23; row * desc.height];
        let update = vec![174; row * 32];
        let upload = TextureUpload {
            mip: 0,
            slice: 0,
            rows: Some(32..64),
            bytes: &update,
            row_pitch: row,
            slice_pitch: 0,
        };
        metal.upload_texture(&source, 0, 0, &initial, row, 0);
        let direct_start = std::time::Instant::now();
        for _ in 0..22 {
            metal.upload_texture_rows(&source, (0, 0), 32..64, &update, row);
        }
        let direct_time = direct_start.elapsed();
        let mut ordered = vec![0; initial.len()];
        metal.read_texture(&source, 0, 0, &mut ordered, row, 0);
        metal.upload_texture(&source, 0, 0, &initial, row, 0);

        let mut ring = Ring::new(&metal).unwrap();
        let cb = queue.0.commandBuffer().unwrap();
        let stage_start = std::time::Instant::now();
        for _ in 0..22 {
            assert!(ring.stage(&source, std::slice::from_ref(&upload), Mode::On));
        }
        assert!(ring.encode(&cb, true, ring.pending_order.len()));
        let stage_time = stage_start.elapsed();
        // Encode a read in the same command buffer. Keep the prefix lease until
        // both the consumer and the completion handler have finished.
        let encoder = Encoding::new(cb.blitCommandEncoder().unwrap());
        // SAFETY: both textures contain the whole copy region.
        unsafe {
            encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &source.tex, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: 256, height: 256, depth: 1 },
            &output.tex, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
        )
        };
        encoder.end();
        cb.commit();
        ring.retire(true, Mode::On);
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            cb.error()
        );
        assert!(!ring.has_live());
        let mut actual = vec![0; initial.len()];
        metal.read_texture(&output, 0, 0, &mut actual, row, 0);
        let mut expected = initial;
        expected[32 * row..64 * row].copy_from_slice(&update);
        assert_eq!(ordered, expected);
        assert_eq!(actual, ordered);
        eprintln!(
            "upload fixture: 22 dirty-row transfers, replaceRegion {direct_time:?}, staging and prefix {stage_time:?}"
        );
    }

    #[test]
    #[ignore = "offline Rosetta timing fixture"]
    fn upload_size_crossover() {
        use baremetal_backend::backend::ComputeBackend;
        const ROW: usize = 4096;
        const WARMUP: usize = 5;
        const SAMPLES: usize = 41;

        assert!(mode() == Mode::On, "set BAREMETAL_TEXTURE_UPLOAD_RING=1");
        let metal = Metal::new().expect("Metal for the timing fixture");
        let queue = metal.create_queue().unwrap();

        for batch in [1, 4] {
            for kib in [
                4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
            ] {
                let bytes = kib * 1024;
                let updated_rows = bytes / ROW;
                let height = updated_rows + 2;
                let desc = TextureDesc::d2(Format::Rgba8Unorm, ROW / 4, height);
                let textures: Vec<_> = (0..batch)
                    .map(|_| metal.create_texture(&desc).unwrap())
                    .collect();
                let initial = vec![23; height * ROW];
                let data: Vec<_> = (0..batch).map(|i| vec![174 + i as u8; bytes]).collect();
                for texture in &textures {
                    metal.upload_texture(texture, 0, 0, &initial, ROW, 0);
                }

                let sample = |staged| {
                    objc2::rc::autoreleasepool(|_| {
                        // Both paths get a fresh consuming command buffer. Fixture setup, GPU
                        // execution, and retirement waits are outside the timed CPU work.
                        let cb = queue.0.commandBuffer().unwrap();
                        let previous = metal
                            .texture_upload_ring
                            .lock().unwrap()
                            .as_ref()
                            .map_or(0, |r| r.last);
                        let started = std::time::Instant::now();
                        for (texture, bytes) in textures.iter().zip(&data) {
                            let rows = 1..updated_rows + 1;
                            if staged {
                                let uploads = std::hint::black_box(vec![TextureUpload {
                                    mip: 0,
                                    slice: 0,
                                    rows: Some(rows),
                                    bytes,
                                    row_pitch: ROW,
                                    slice_pitch: bytes.len(),
                                }]);
                                assert!(metal.stage_texture_upload(texture, &uploads));
                            } else {
                                metal.upload_texture_rows(texture, (0, 0), rows, bytes, ROW);
                            }
                        }
                        if let Some(prefix) = metal.capture_upload_prefix() {
                            prefix.encode(&cb, &queue, queue.1.load(Ordering::Acquire), false);
                        }
                        let elapsed = started.elapsed().as_nanos();
                        cb.commit();
                        cb.waitUntilCompleted();
                        assert_eq!(
                            cb.status(),
                            MTLCommandBufferStatus::Completed,
                            "{:?}",
                            cb.error()
                        );
                        if staged {
                            let mut ring = metal.texture_upload_ring.lock().unwrap();
                            let ring = ring.as_mut().unwrap();
                            ring.retire(true, Mode::On);
                            assert_eq!(ring.last, previous + 1, "the prefix was encoded");
                            assert!(!ring.has_live());
                        }
                        elapsed
                    })
                };
                let check = || {
                    let mut actual = initial.clone();
                    for (texture, bytes) in textures.iter().zip(&data) {
                        metal.read_texture(texture, 0, 0, &mut actual, ROW, 0);
                        assert_eq!(&actual[..ROW], &initial[..ROW]);
                        assert_eq!(&actual[ROW..bytes.len() + ROW], bytes);
                        assert_eq!(&actual[bytes.len() + ROW..], &initial[bytes.len() + ROW..]);
                    }
                };
                sample(false);
                check();
                for texture in &textures {
                    metal.upload_texture(texture, 0, 0, &initial, ROW, 0);
                }
                sample(true);
                check();

                let mut ordered_cpu = Vec::with_capacity(SAMPLES);
                let mut staged_cpu = Vec::with_capacity(SAMPLES);
                for n in 0..WARMUP + SAMPLES {
                    let (direct, staged) = if n % 2 == 0 {
                        (sample(false), sample(true))
                    } else {
                        let staged = sample(true);
                        (sample(false), staged)
                    };
                    if n >= WARMUP {
                        ordered_cpu.push(direct);
                        staged_cpu.push(staged);
                    }
                }
                ordered_cpu.sort_unstable();
                staged_cpu.sort_unstable();
                eprintln!(
                    "crossover,{batch},{kib},{},{},{},{}",
                    ordered_cpu[SAMPLES / 2],
                    staged_cpu[SAMPLES / 2],
                    ordered_cpu[SAMPLES * 9 / 10],
                    staged_cpu[SAMPLES * 9 / 10],
                );
            }
        }
    }

    #[test]
    fn blit_bytes_match_replace_region_for_mips_slices_and_compressed_blocks() {
        let Some(metal) = crate::msc::test_resource(Metal::new()) else {
            return;
        };
        let mut ring = Ring::new(&metal).expect("staging ring");
        for (format, dim) in [
            (Format::Rgba8Unorm, TexDim::D2Array),
            (Format::Bc1, TexDim::D2Array),
            (Format::Rgba8Unorm, TexDim::D3),
        ] {
            let desc = TextureDesc {
                dim,
                depth_or_layers: 2,
                mips: 2,
                ..TextureDesc::d2(format, 13, 9)
            };
            let texture = metal.create_texture(&desc).expect("texture");
            let mut uploads = Vec::new();
            let mut data = Vec::new();
            for mip in 0..2 {
                let row = format.row_bytes(desc.width >> mip);
                let rows = (desc.height >> mip).div_ceil(format.block().0);
                let image = row * rows;
                let (slices, depth) = if dim == TexDim::D3 {
                    (1, 2 >> mip)
                } else {
                    (2, 1)
                };
                for slice in 0..slices {
                    let bytes: Vec<u8> = (0..image * depth)
                        .map(|i| (i + 17 * mip + 123 * slice) as u8)
                        .collect();
                    data.push((mip, slice, row, image, bytes));
                }
            }
            for (mip, slice, row, image, bytes) in &data {
                uploads.push(TextureUpload {
                    mip: *mip,
                    slice: *slice,
                    rows: None,
                    bytes,
                    row_pitch: *row,
                    slice_pitch: *image,
                });
            }
            assert!(ring.stage(&texture, &uploads, Mode::Check));
            let page = ring.open.unwrap();
            use baremetal_backend::backend::ComputeBackend;
            let queue = metal.create_queue().unwrap();
            let cb = queue.0.commandBuffer().unwrap();
            assert!(ring.encode(&cb, false, ring.pending_order.len()));
            cb.commit();
            let lease = ring.pages[page].as_ref().expect("committed page");
            lease.cb.waitUntilCompleted();
            assert_eq!(
                lease.cb.status(),
                MTLCommandBufferStatus::Completed,
                "{:?}",
                lease.cb.error()
            );
            assert_eq!(lease.page.copies.len(), uploads.len());
            for (copy, upload) in lease.page.copies.iter().zip(&uploads) {
                assert_eq!(copy.check(), Some(true));
                let mut actual = vec![0; upload.bytes.len()];
                actual.copy_from_slice(&copy.read(&copy.texture));
                assert_eq!(actual, upload.bytes);
            }
            ring.retire(false, Mode::On);
            assert!(!ring.has_live());
        }
    }
}
