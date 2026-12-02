//! `VICTORY_TRACE_HOST_WRITES=1`: lock-free per-thread ring (4096) of host→title writes for av-trace.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const RING: usize = 4096;
const PAGE: usize = 0x1000;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostWriter {
    WatchWriting = 0,
    TextureCopyBack = 1,
    ShadowCopyBack = 2,
    XgTileInto = 3,
    XgDetileFrom = 4,
    OwedRefund = 5,
    OwedMainFill = 6,
    UncommittedFill = 7,
    HleMemcpy = 8,
    HleMemmove = 9,
    HleMemset = 10,
    FileRead = 11,
    DstorageDest = 12,
    CommitZero = 13,
    NocopyCreate = 14,
    NocopyGpuComplete = 15,
    ListTextureReadback = 16,
}

impl HostWriter {
    pub const ALL: [HostWriter; 17] = [
        HostWriter::WatchWriting,
        HostWriter::TextureCopyBack,
        HostWriter::ShadowCopyBack,
        HostWriter::XgTileInto,
        HostWriter::XgDetileFrom,
        HostWriter::OwedRefund,
        HostWriter::OwedMainFill,
        HostWriter::UncommittedFill,
        HostWriter::HleMemcpy,
        HostWriter::HleMemmove,
        HostWriter::HleMemset,
        HostWriter::FileRead,
        HostWriter::DstorageDest,
        HostWriter::CommitZero,
        HostWriter::NocopyCreate,
        HostWriter::NocopyGpuComplete,
        HostWriter::ListTextureReadback,
    ];

    pub fn from_u8(v: u8) -> Option<HostWriter> {
        Self::ALL.into_iter().find(|w| *w as u8 == v)
    }

    pub fn site(self) -> &'static str {
        match self {
            HostWriter::WatchWriting => "victory-gpu/src/watch.rs:945",
            HostWriter::TextureCopyBack => "victory-gpu/src/native/textures.rs:2065",
            HostWriter::ShadowCopyBack => "victory-gpu/src/shadow.rs:212",
            HostWriter::XgTileInto => "victory-hle/src/modules/xg.rs:377",
            HostWriter::XgDetileFrom => "victory-hle/src/modules/xg.rs:413",
            HostWriter::OwedRefund => "victory-metal/src/gfx.rs:4453",
            HostWriter::OwedMainFill => "victory-metal/src/gfx.rs:4472",
            HostWriter::UncommittedFill => "victory-gpu/src/native/host.rs:7182",
            HostWriter::HleMemcpy => "victory-hle/src/host_posix/ucrt/string.rs:18",
            HostWriter::HleMemmove => "victory-hle/src/host_posix/ucrt/string.rs:26",
            HostWriter::HleMemset => "victory-hle/src/host_posix/ucrt/string.rs:34",
            HostWriter::FileRead => "victory-hle/src/host_posix/files.rs:294",
            HostWriter::DstorageDest => "victory-hle/src/modules/dstorage.rs:1334",
            HostWriter::CommitZero => "victory-hle/src/host_posix.rs:338",
            HostWriter::NocopyCreate => "victory-metal/src/metal.rs:989",
            HostWriter::NocopyGpuComplete => "victory-metal/src/gfx.rs:4511",
            HostWriter::ListTextureReadback => "victory-gpu/src/list.rs:1023",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            HostWriter::WatchWriting => "watch_writing",
            HostWriter::TextureCopyBack => "texture_copy_back",
            HostWriter::ShadowCopyBack => "shadow_copy_back",
            HostWriter::XgTileInto => "xg_tile_into",
            HostWriter::XgDetileFrom => "xg_detile_from",
            HostWriter::OwedRefund => "owed_refund",
            HostWriter::OwedMainFill => "owed_main_fill",
            HostWriter::UncommittedFill => "uncommitted_fill",
            HostWriter::HleMemcpy => "hle_memcpy",
            HostWriter::HleMemmove => "hle_memmove",
            HostWriter::HleMemset => "hle_memset",
            HostWriter::FileRead => "file_read",
            HostWriter::DstorageDest => "dstorage_dest",
            HostWriter::CommitZero => "commit_zero",
            HostWriter::NocopyCreate => "nocopy_create",
            HostWriter::NocopyGpuComplete => "nocopy_gpu_complete",
            HostWriter::ListTextureReadback => "list_texture_readback",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HostWriteEvent {
    pub writer: HostWriter,
    pub start: u64,
    pub len: u64,
    pub tid: u32,
    pub at: Instant,
}

struct Slot {
    writer: AtomicU8, // 0xff empty; HostWriter otherwise (Release-published last)
    tid: AtomicU32,
    start: AtomicU64,
    len: AtomicU64,
    nanos: AtomicU64, // since ORIGIN
}

impl Slot {
    const fn empty() -> Self {
        Self {
            writer: AtomicU8::new(0xff),
            tid: AtomicU32::new(0),
            start: AtomicU64::new(0),
            len: AtomicU64::new(0),
            nanos: AtomicU64::new(0),
        }
    }
}

struct ThreadRing {
    slots: [Slot; RING],
    seq: AtomicU64,
    tid: u32,
}

impl ThreadRing {
    fn new(tid: u32) -> Self {
        Self {
            slots: std::array::from_fn(|_| Slot::empty()),
            seq: AtomicU64::new(0),
            tid,
        }
    }

    fn record(&self, writer: HostWriter, start: u64, len: u64) {
        let i = self.seq.fetch_add(1, Ordering::Relaxed) as usize % RING;
        let slot = &self.slots[i];
        let nanos = ORIGIN
            .get()
            .map(|o| o.elapsed().as_nanos() as u64)
            .unwrap_or(0);
        slot.start.store(start, Ordering::Relaxed);
        slot.len.store(len, Ordering::Relaxed);
        slot.tid.store(self.tid, Ordering::Relaxed);
        slot.nanos.store(nanos, Ordering::Relaxed);
        slot.writer.store(writer as u8, Ordering::Release);
    }

    fn for_each(&self, mut f: impl FnMut(HostWriteEvent)) {
        let Some(origin) = ORIGIN.get() else {
            return;
        };
        let seq = self.seq.load(Ordering::Acquire);
        let n = seq.min(RING as u64) as usize;
        if n == 0 {
            return;
        }
        let last = seq.wrapping_sub(1);
        for k in 0..n {
            let i = last.wrapping_sub(k as u64) as usize % RING;
            let slot = &self.slots[i];
            let w = slot.writer.load(Ordering::Acquire);
            let Some(writer) = HostWriter::from_u8(w) else {
                continue;
            };
            let nanos = slot.nanos.load(Ordering::Relaxed);
            let at = *origin + std::time::Duration::from_nanos(nanos);
            f(HostWriteEvent {
                writer,
                start: slot.start.load(Ordering::Relaxed),
                len: slot.len.load(Ordering::Relaxed),
                tid: slot.tid.load(Ordering::Relaxed),
                at,
            });
        }
    }
}

static ORIGIN: OnceLock<Instant> = OnceLock::new();
static RINGS: Mutex<Vec<&'static ThreadRing>> = Mutex::new(Vec::new());

thread_local! {
    static LOCAL: Cell<Option<&'static ThreadRing>> = const { Cell::new(None) };
}

pub fn host_writes_on() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TRACE_HOST_WRITES").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub fn force_on(on: bool) -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(None));
        }
    }
    FORCE.with(|c| c.set(Some(on)));
    let _ = ORIGIN.get_or_init(Instant::now);
    Guard
}

fn local_ring() -> &'static ThreadRing {
    LOCAL.with(|c| {
        if let Some(r) = c.get() {
            return r;
        }
        let _ = ORIGIN.get_or_init(Instant::now);
        let tid = crate::thread::current_id();
        let r: &'static ThreadRing = Box::leak(Box::new(ThreadRing::new(tid)));
        if let Ok(mut g) = RINGS.lock() {
            g.push(r);
        }
        c.set(Some(r));
        r
    })
}

#[inline]
pub fn note_host_write(writer: HostWriter, start: usize, len: usize) {
    if len == 0 || !host_writes_on() {
        return;
    }
    local_ring().record(writer, start as u64, len as u64);
}

fn ranges_overlap(a: u64, alen: u64, lo: u64, hi: u64) -> bool {
    if alen == 0 || hi <= lo {
        return false;
    }
    let a_end = a.saturating_add(alen);
    a < hi && a_end > lo
}

pub fn collect_for_av(node: usize) -> (Vec<HostWriteEvent>, Vec<HostWriteEvent>) {
    if !host_writes_on() {
        return (Vec::new(), Vec::new());
    }
    let page = node & !(PAGE - 1);
    let lo = page.saturating_sub(4 * PAGE) as u64;
    let hi = (page + PAGE) as u64;
    let mut overlapping = Vec::new();
    let mut lasts: [Option<HostWriteEvent>; 17] = [None; 17];
    let rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
    for ring in rings.iter() {
        ring.for_each(|ev| {
            let idx = ev.writer as usize;
            if lasts[idx].is_none() {
                lasts[idx] = Some(ev);
            }
            if ranges_overlap(ev.start, ev.len, lo, hi) {
                overlapping.push(ev);
            }
        });
    }
    overlapping.sort_by(|a, b| b.at.cmp(&a.at));
    let lasts: Vec<_> = lasts.into_iter().flatten().collect();
    (overlapping, lasts)
}

pub fn format_event(ev: &HostWriteEvent, now: Instant) -> String {
    let age_ms = now.duration_since(ev.at).as_millis() as u64;
    format!(
        "{}:{:#x}+{:#x}:tid{}:{age_ms}ms:{}",
        ev.writer.name(),
        ev.start,
        ev.len,
        ev.tid,
        ev.writer.site()
    )
}

pub fn av_window(node: usize) -> (usize, usize) {
    let page = node & !(PAGE - 1);
    (page.saturating_sub(4 * PAGE), page + PAGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_records_and_finds_overlap_on_node_page() {
        let _force = force_on(true);
        let base = 0x1000_0000usize;
        note_host_write(HostWriter::HleMemcpy, base + 0x100, 0x40);
        note_host_write(HostWriter::OwedMainFill, base + 5 * PAGE, 0x10); // outside window
        note_host_write(HostWriter::TextureCopyBack, base + PAGE - 8, 16); // straddles into page
        let node = base + 0x80;
        let (hits, lasts) = collect_for_av(node);
        assert!(
            hits.iter().any(|e| e.writer == HostWriter::HleMemcpy),
            "memcpy on node page: {hits:?}"
        );
        assert!(
            hits.iter()
                .any(|e| e.writer == HostWriter::TextureCopyBack),
            "straddle into page: {hits:?}"
        );
        assert!(
            !hits.iter().any(|e| e.writer == HostWriter::OwedMainFill),
            "far fill must not hit: {hits:?}"
        );
        assert!(
            lasts.iter().any(|e| e.writer == HostWriter::OwedMainFill),
            "lasts still has far fill"
        );
        assert_eq!(HostWriter::HleMemcpy.site().contains("string.rs"), true);
    }

    #[test]
    fn off_by_default_records_nothing() {
        let _force = force_on(false);
        note_host_write(HostWriter::FileRead, 0x2000_0000, 64);
        let (hits, lasts) = collect_for_av(0x2000_0000);
        assert!(hits.is_empty());
        assert!(lasts.is_empty());
    }
}
