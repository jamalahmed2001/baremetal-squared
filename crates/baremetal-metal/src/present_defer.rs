//! The real picture of an interpolated pair presented by the drawable worker
//! (`BAREMETAL_PRESENT_INTERPOLATION=on`, #153).
//!
//! `on` shows two pictures per real frame: the generated one at once and the real one half an
//! interval later, each on a drawable of its own. A layer has at most three drawables; in a window
//! the compositor holds the one on screen and the one queued behind it, so the second of the two
//! often is not back yet when the title presents (20 to 40 of 64 midpoints were skipped in a 1080p
//! window, almost none headless). Waiting for it would hold the title's present.
//!
//! So when only one drawable is there, the generated picture goes on it at once, the real picture
//! (with its planes) is drawn into a spare texture, and a [`Deferred`] job asks the drawable worker
//! to put that texture on the next drawable it gets and present it at the real picture's time.
//! The worker serves such jobs before the drawables asked for by the presents
//! ([`Inbox::deliver`]): a drawable it was already waiting for when the job came goes to the job,
//! and the request it was for is served by the next one. The submit thread never waits.
//!
//! Latency is already fail-closed and bounded (no extra guard): at most [`SPARES`] deferred reals
//! can be out; a further pair with no spare presents the real picture on the one drawable
//! (`skipped_no_drawable`). Jobs are FIFO and never replaced, so a deferred wait is always
//! released when its drawable arrives or when [`Deferred::present`] runs with `None`. The scheduled
//! present offset is half a pace gap, itself capped by [`crate::present_pair::STALL`].

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use objc2_quartz_core::CAMetalDrawable;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, channel};

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;

/// Spare textures for deferred real pictures made at most: one in the worker, one queued behind
/// it, one being drawn.
pub(crate) const SPARES: usize = 3;

/// What the presents ask of the drawable worker.
pub(crate) enum Request<J> {
    /// A drawable of this colour mode (HDR or not), handed back through the results channel.
    Acquire(bool),
    /// A job that takes the next drawable of this colour mode itself.
    Present(bool, J),
}

/// Where a drawable the worker acquired goes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Delivery<J> {
    /// To the oldest job of its colour mode.
    Job(J),
    /// To the presents, for the oldest acquire request (of the mode given).
    Caller(bool),
}

/// The worker's requests not served yet. Jobs come before acquire requests.
pub(crate) struct Inbox<J> {
    acquires: VecDeque<bool>,
    jobs: VecDeque<(bool, J)>,
}

impl<J> Default for Inbox<J> {
    fn default() -> Self {
        Self {
            acquires: VecDeque::new(),
            jobs: VecDeque::new(),
        }
    }
}

impl<J> Inbox<J> {
    pub(crate) fn push(&mut self, r: Request<J>) {
        match r {
            Request::Acquire(hdr) => self.acquires.push_back(hdr),
            Request::Present(hdr, job) => self.jobs.push_back((hdr, job)),
        }
    }

    pub(crate) fn extend(&mut self, rs: impl IntoIterator<Item = Request<J>>) {
        for r in rs {
            self.push(r);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.acquires.is_empty() && self.jobs.is_empty()
    }

    /// The colour mode to acquire the next drawable in: the oldest job's, else the oldest
    /// request's.
    pub(crate) fn wanted(&self) -> Option<bool> {
        self.jobs
            .front()
            .map(|(hdr, _)| *hdr)
            .or(self.acquires.front().copied())
    }

    /// A drawable of mode `hdr` was acquired: the oldest job of that mode takes it, else the
    /// oldest acquire request. `None` (nothing wants it) drops it.
    pub(crate) fn deliver(&mut self, hdr: bool) -> Option<Delivery<J>> {
        if let Some(i) = self.jobs.iter().position(|(h, _)| *h == hdr) {
            return self.jobs.remove(i).map(|(_, job)| Delivery::Job(job));
        }
        self.acquires.pop_front().map(Delivery::Caller)
    }

    /// Drain deferred jobs (put-off / stall): caller must `Deferred::present(None)` each so
    /// spares return; acquire requests stay so the next plain present can proceed.
    #[allow(dead_code)] // wired from present put-off path outside this module
    pub(crate) fn take_jobs(&mut self) -> Vec<J> {
        self.jobs.drain(..).map(|(_, job)| job).collect()
    }

    /// A new generated midpoint may be staged only when no deferred real is still waiting:
    /// queueing another pair would delay the next real behind a late one.
    #[allow(dead_code)] // consulted from present generated path outside this module
    pub(crate) fn may_stage_generated(&self) -> bool {
        self.jobs.is_empty()
    }
}

/// A real picture drawn into `picture`, to be put on the next drawable and presented at `at`
/// (`CACurrentMediaTime` seconds; a time already past presents at once).
pub(crate) struct Deferred {
    pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// The present copy pipeline for the drawable's format, without blending.
    pub(crate) pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub(crate) picture: Tex,
    pub(crate) at: f64,
    /// Where the picture goes back to once its copy is committed.
    pub(crate) back: Sender<Tex>,
}

// SAFETY: command queues, pipeline states and textures may be used from any thread; the job is
// moved to the worker once and used only there.
unsafe impl Send for Deferred {}

impl Deferred {
    /// Draws the picture over `drawable` (any size: the copy samples it) and presents it at
    /// `at`, in a command buffer committed after the one that drew the picture (one queue: in
    /// order). Without a drawable the picture is not shown. The picture goes back either way.
    pub(crate) fn present(self, drawable: Option<&ProtocolObject<dyn CAMetalDrawable>>) {
        let done = drawable.and_then(|d| self.encode(d));
        if done.is_none() {
            tracing::warn!("present interpolation: a deferred real picture was not shown");
        }
        let _ = self.back.send(self.picture);
    }

    fn encode(&self, drawable: &ProtocolObject<dyn CAMetalDrawable>) -> Option<()> {
        let cb = self.queue.commandBuffer()?;
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(&drawable.texture()));
        a.setLoadAction(MTLLoadAction::DontCare);
        a.setStoreAction(MTLStoreAction::Store);
        let e = cb.renderCommandEncoderWithDescriptor(&pass)?;
        e.setRenderPipelineState(&self.pipeline);
        // SAFETY: slot 0 of the fragment stage takes the source texture.
        unsafe { e.setFragmentTexture_atIndex(Some(&self.picture), 0) };
        // SAFETY: three vertices, no buffers.
        unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        e.endEncoding();
        cb.presentDrawable_atTime(ProtocolObject::from_ref(drawable), self.at);
        cb.commit();
        Some(())
    }
}

/// The spare textures real pictures are drawn into, and the channel they come back through.
pub(crate) struct Spares {
    back: Sender<Tex>,
    returned: Receiver<Tex>,
    free: Vec<Tex>,
    /// Made and not dropped (free, or out in a job).
    made: usize,
}

impl Default for Spares {
    fn default() -> Self {
        let (back, returned) = channel();
        Self {
            back,
            returned,
            free: Vec::new(),
            made: 0,
        }
    }
}

impl Spares {
    /// A spare texture of this size and format (render target, readable), or `None` when
    /// [`SPARES`] are out in jobs. Returned ones of another size or format are dropped.
    pub(crate) fn take(
        &mut self,
        dev: &ProtocolObject<dyn MTLDevice>,
        [w, h]: [usize; 2],
        format: MTLPixelFormat,
    ) -> Option<Tex> {
        self.free.extend(self.returned.try_iter());
        let before = self.free.len();
        self.free
            .retain(|t| t.width() == w && t.height() == h && t.pixelFormat() == format);
        self.made -= before - self.free.len();
        if let Some(t) = self.free.pop() {
            return Some(t);
        }
        if self.made >= SPARES {
            return None;
        }
        // SAFETY: the drawable's size and format; Metal validates them at creation.
        let td = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, w, h, false,
            )
        };
        // Shared: `read_last` (the frame dump) reads the real picture back from it.
        td.setStorageMode(MTLStorageMode::Shared);
        td.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        let t = dev.newTextureWithDescriptor(&td)?;
        self.made += 1;
        Some(t)
    }

    /// Where a job sends its texture back.
    pub(crate) fn back(&self) -> Sender<Tex> {
        self.back.clone()
    }
}

/// Outstanding deferred reals cannot exceed [`SPARES`]; the next pair presents the real one now.
#[cfg(test)]
mod latency_bound_tests {
    use super::*;
    use crate::metal::Metal;

    fn gpu() -> Option<Metal> {
        crate::msc::test_resource(Metal::new())
    }

    #[test]
    fn no_spare_means_present_real_at_once() {
        let Some(m) = gpu() else { return };
        let f = MTLPixelFormat::BGRA8Unorm;
        let mut s = Spares::default();
        let held: Vec<Tex> = (0..SPARES)
            .map(|_| s.take(&m.dev, [8, 4], f).expect("spare within cap"))
            .collect();
        assert!(
            s.take(&m.dev, [8, 4], f).is_none(),
            "caller must present the real picture at once (skipped_no_drawable)"
        );
        assert_eq!(held.len(), SPARES);
        // Releasing one spare re-arms deferral; the cap never grows past SPARES.
        let back = s.back();
        back.send(held.into_iter().next().unwrap()).unwrap();
        assert!(s.take(&m.dev, [8, 4], f).is_some());
        assert!(s.take(&m.dev, [8, 4], f).is_none());
    }

    /// Jobs stay in order: a later present cannot replace an earlier deferred real.
    #[test]
    fn deferred_jobs_are_fifo_never_replaced() {
        let mut i = Inbox::default();
        i.push(Request::Present(false, "first"));
        i.push(Request::Present(false, "second"));
        i.push(Request::Acquire(false));
        assert_eq!(i.deliver(false), Some(Delivery::Job("first")));
        assert_eq!(i.deliver(false), Some(Delivery::Job("second")));
        assert_eq!(i.deliver(false), Some(Delivery::Caller(false)));
        assert!(i.is_empty());
    }

    /// Put-off / stall drains deferred jobs without dropping pending acquire requests.
    #[test]
    fn take_jobs_drains_deferred_pair_work_fail_closed() {
        let mut i = Inbox::default();
        i.push(Request::Present(false, "stale"));
        i.push(Request::Present(true, "hdr"));
        i.push(Request::Acquire(false));
        assert_eq!(i.take_jobs(), vec!["stale", "hdr"]);
        assert!(i.take_jobs().is_empty());
        assert_eq!(i.wanted(), Some(false), "acquires must survive the drain");
        assert_eq!(i.deliver(false), Some(Delivery::Caller(false)));
    }

    /// While a deferred real waits, a new generated must not be staged (would queue behind it).
    #[test]
    fn outstanding_deferred_blocks_staging_another_generated() {
        let mut i = Inbox::default();
        assert!(i.may_stage_generated());
        i.push(Request::Acquire(false));
        assert!(
            i.may_stage_generated(),
            "acquire-only must not block a generated midpoint"
        );
        i.push(Request::Present(false, "deferred_real"));
        assert!(
            !i.may_stage_generated(),
            "outstanding deferred real must skip the next generated"
        );
        assert_eq!(i.take_jobs(), vec!["deferred_real"]);
        assert!(i.may_stage_generated(), "after drain, staging is allowed again");
    }
}

#[cfg(test)]
#[path = "present_defer_tests.rs"]
mod tests;
