//! `BAREMETAL_TRACE_BVH_COPIES=1` (#496, #227): logs the BVH builder's copy-shaped dispatches and
//! flags a structure copy past the reported size or into another structure. The switch page says
//! what each line means. Off, a dispatch pays one `OnceLock` load. Hooked from `ic_trace`.

use super::glue::{MetalList, MetalTitle};
use super::list::{Root, View};
use crate::object::This;
use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc};
use baremetal_metal::metal::Metal;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes of each end read back: the header (a post-build size is the first 8).
const HEAD_BYTES: usize = 16;
/// Snapshot texture width in dwords: the head plus the 16-byte alignment below it.
const ROW_WORDS: usize = (HEAD_BYTES + 16) / 4;
const UNWRITTEN: u32 = 0xA5A5_A5A5;
const MAX_LINES: u64 = 5000;
const MAX_OVERFLOW_LINES: u64 = 1000;
const MAX_PENDING: usize = 1024;
/// Presents a snapshot that has not landed is read again for.
const RETRY_PRESENTS: u64 = 30;
/// D3D12 places ray-tracing structures on 256-byte boundaries.
const STRUCTURE_ALIGN: u64 = 256;

/// A root SRV in parameter 0 and a root UAV in parameter 1, and no other root view.
pub(crate) fn is_copy_shape(views: &[(u8, View)]) -> bool {
    let mut v = views.to_vec();
    v.sort_by_key(|&(slot, _)| slot);
    v == [(0, View::Srv), (1, View::Uav)]
}

/// The bytes the copy program moves for a source whose header dword 1 is `dword1` (#227).
pub(crate) fn header_size(dword1: u32) -> u64 {
    u64::from(dword1) * 64 + 64
}

/// Whether a copy of `size` bytes runs past the size the title last reported for its source.
pub(crate) fn past_reported(size: u64, reported: Option<u64>) -> bool {
    reported.is_some_and(|r| size > r)
}

pub(crate) fn ranges_overlap(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a_len > 0 && b_len > 0 && a < b.saturating_add(b_len) && b < a.saturating_add(a_len)
}

/// A known structure: its size, first two header dwords and the present it was last seen at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Structure {
    pub(crate) size: u64,
    pub(crate) head: [u32; 2],
    pub(crate) frame: u64,
}

/// A known structure a range meets, and whether its header still reads as last seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Met {
    pub(crate) at: u64,
    pub(crate) structure: Structure,
    pub(crate) intact: bool,
}

/// The structures seen so far, by address.
#[derive(Default)]
pub(crate) struct Structures {
    map: BTreeMap<u64, Structure>,
}

impl Structures {
    pub(crate) fn note(&mut self, at: u64, structure: Structure) {
        if at == 0 || structure.size == 0 {
            return;
        }
        self.map.insert(at, structure);
    }

    /// The structures other than the one at `at` that `[at, at + size)` meets. `head_now` reads a
    /// header as it is now. A structure whose header changed is reported once and forgotten.
    pub(crate) fn meets(
        &mut self,
        at: u64,
        size: u64,
        head_now: impl Fn(u64) -> Option<[u32; 2]>,
    ) -> Vec<Met> {
        let met: Vec<Met> = self
            .map
            .range(..at.saturating_add(size))
            .filter(|&(&a, s)| a != at && ranges_overlap(at, size, a, s.size))
            .map(|(&a, s)| Met {
                at: a,
                structure: *s,
                intact: head_now(a) == Some(s.head),
            })
            .collect();
        for m in met.iter().filter(|m| !m.intact) {
            self.map.remove(&m.at);
        }
        met
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

/// What a dispatch of the copy shape turned out to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The source and the destination are one address.
    InPlace,
    /// The source is not 256-byte aligned, so it is not a structure.
    Record,
    /// The destination starts with the source's header: `size` bytes copied.
    Copy { size: u64 },
    /// A post-build size written to the destination.
    Info { reported: u64 },
}

/// Classifies one dispatch from its addresses and the first dwords of each end after it ran.
pub(crate) fn classify(src_at: u64, dst_at: u64, src: &[u32], dst: &[u32]) -> Option<Kind> {
    let ([s0, s1, ..], [d0, d1, ..]) = (src, dst) else {
        return None;
    };
    Some(if src_at == dst_at {
        Kind::InPlace
    } else if !src_at.is_multiple_of(STRUCTURE_ALIGN) {
        Kind::Record
    } else if [s0, s1] == [d0, d1] && dst_at.is_multiple_of(STRUCTURE_ALIGN) {
        Kind::Copy {
            size: header_size(*s1),
        }
    } else {
        Kind::Info {
            reported: u64::from(*d0) | u64::from(*d1) << 32,
        }
    })
}

pub(crate) fn is_enabled() -> bool {
    baremetal_core::switch_on!(baremetal_core::switches::TRACE_BVH_COPIES)
}

struct Snap {
    frame: u64,
    program: String,
    src: u64,
    dst: u64,
    tex: Rc<<Metal as ResourceBackend>::Texture>,
}

/// Counts in the order of `NAMES`, a list of words.
#[derive(Default)]
struct State {
    snaps: Vec<Snap>,
    structures: Structures,
    /// The size last reported for each source, and the present it was read at.
    reported: HashMap<u64, (u64, u64)>,
    counts: [u64; 7],
}

const NAMES: &str = "copy info in-place record overflow unsampled unread";

// SAFETY: only touched while the title is held (`with_title`), like the title's own `Rc`s.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static LINES: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_LINES: AtomicU64 = AtomicU64::new(0);

/// Right after a compute dispatch on `l`: snapshot the head of each end on the GPU.
pub(crate) fn after(t: &mut MetalTitle, l: &mut MetalList) {
    if !is_enabled() || !crate::pipeline::is_builder_copy(l.pipeline as This) {
        return;
    }
    let root = l.list.compute_args();
    let (Some(Some(Root::View(src))), Some(Some(Root::View(dst)))) = (root.first(), root.get(1))
    else {
        return;
    };
    let (src, dst) = (*src, *dst);
    let stages = crate::pipeline::native_stages(l.pipeline as This);
    let program = stages.and_then(|(s, _)| s.first().map(|(_, s)| s.hash.clone()));
    let program = program.unwrap_or_default();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.get_or_insert_with(State::default);
    if st.snaps.len() >= MAX_PENDING {
        st.counts[5] += 1;
        return;
    }
    let mut desc = TextureDesc::d2(Format::R32Uint, ROW_WORDS, 2);
    desc.mips = 1;
    let Ok(tex) = t.host.texture(&desc) else {
        return;
    };
    let fill = UNWRITTEN.to_le_bytes().repeat(ROW_WORDS * 2);
    let backend = &t.host.backend;
    backend.upload_texture(&tex, 0, 0, &fill, ROW_WORDS * 4, fill.len());
    // Orders the copies after the dispatch's writes, which untracked memory does not.
    l.list.barrier();
    for (row, at) in [src, dst].into_iter().enumerate() {
        let len = (HEAD_BYTES + (at & 15) as usize + 15) & !15;
        let size = [len / 4, 1, 1];
        l.list
            .copy_buffer_to_texture(at & !15, len, len, len, size, &tex, 0, 0, [0, row, 0]);
    }
    let frame = PRESENTS.load(Ordering::Relaxed);
    st.snaps.push(Snap {
        frame,
        program,
        src,
        dst,
        tex,
    });
}

/// The dwords of row `row` from address `at` on (the copy started 16-byte aligned below it), and
/// whether the copy landed.
fn row_words(raw: &[u8], row: usize, at: u64) -> (Vec<u32>, bool) {
    let skip = (at & 15) as usize;
    let bytes = &raw[row * ROW_WORDS * 4..][..ROW_WORDS * 4];
    let landed = bytes.chunks(4).any(|w| w != UNWRITTEN.to_le_bytes());
    let words = bytes[skip..][..HEAD_BYTES].chunks(4);
    let words = words.map(|w| u32::from_le_bytes(w.try_into().unwrap_or_default()));
    (words.collect(), landed)
}

/// A structure's first two header dwords in title memory now.
fn head_now(at: u64) -> Option<[u32; 2]> {
    let mut b = [0u8; 8];
    super::safe_read(at as *const u8, &mut b).then_some(())?;
    let (lo, hi) = b.split_at(4);
    Some([lo, hi].map(|d| u32::from_le_bytes(d.try_into().unwrap_or_default())))
}

/// At each present: read back the snapshots from two presents ago and log them.
pub(crate) fn present(t: &mut MetalTitle) {
    if !is_enabled() {
        return;
    }
    let frame = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.get_or_insert_with(State::default);
    let (done, mut keep): (Vec<Snap>, Vec<Snap>) = std::mem::take(&mut st.snaps)
        .into_iter()
        .partition(|s| s.frame + 2 <= frame);
    for s in done {
        let mut raw = vec![0u8; ROW_WORDS * 4 * 2];
        let n = raw.len();
        let backend = &t.host.backend;
        backend.read_texture(&s.tex, 0, 0, &mut raw, ROW_WORDS * 4, n);
        let (src, src_landed) = row_words(&raw, 0, s.src);
        let (dst, dst_landed) = row_words(&raw, 1, s.dst);
        let landed = src_landed && dst_landed;
        if !landed && s.frame + RETRY_PRESENTS > frame {
            keep.push(s);
        } else {
            log_snap(st, &s, &src, &dst, landed);
        }
    }
    st.snaps = keep;
    if frame.is_multiple_of(300) && st.counts.iter().any(|&c| c > 0) {
        let counts = NAMES.split(' ').zip(st.counts);
        let counts: String = counts.map(|(n, c)| format!(" {n}={c}")).collect();
        tracing::info!("BAREMETAL_TRACE_BVH_COPIES so far frame={frame}{counts}");
    }
}

/// Logs one snapshot read back with heads `src` and `dst`, and counts it.
fn log_snap(st: &mut State, s: &Snap, src: &[u32], dst: &[u32], landed: bool) {
    let head = |w: &[u32]| format!("{:08x?}", &w[..4]);
    let (s_head, d_head) = (head(src), head(dst));
    let (frame, program) = (s.frame, &s.program);
    let line = |what: &str, extra: String| {
        let at = format!(
            "src={:#x} src_head={s_head} dst={:#x} dst_head={d_head}",
            s.src, s.dst
        );
        format!("{what} frame={frame} program={program} {at}{extra}")
    };
    let kind = landed.then(|| classify(s.src, s.dst, src, dst)).flatten();
    let structure = |size| Structure {
        size,
        head: [src[0], src[1]],
        frame,
    };
    let text = match kind {
        None => (6, line("unread", String::new())),
        Some(Kind::InPlace) => (2, line("in-place", String::new())),
        Some(Kind::Record) => (3, line("record", String::new())),
        Some(Kind::Info { reported }) => {
            st.reported.insert(s.src, (reported, frame));
            let size = header_size(src[1]);
            if src[1] != 0 {
                st.structures.note(s.src, structure(size));
            }
            let extra = format!(" src_size={size:#x} reported={reported:#x}");
            (1, line("info", extra))
        }
        Some(Kind::Copy { size }) => {
            let reported = st.reported.get(&s.src).copied();
            st.structures.note(s.src, structure(size));
            let met = st.structures.meets(s.dst, size, head_now);
            st.structures.note(s.dst, structure(size));
            let past = past_reported(size, reported.map(|r| r.0));
            let meets: String = met
                .iter()
                .map(|m| {
                    let state = if m.intact { "intact" } else { "changed" };
                    let age = frame.saturating_sub(m.structure.frame);
                    format!(" {:#x}+{:#x}/{state}/age{age}", m.at, m.structure.size)
                })
                .collect();
            let rep = reported.map_or("none".into(), |(r, at)| {
                format!("{r:#x} reported_age={}", frame.saturating_sub(at))
            });
            let end = s.dst.saturating_add(size);
            let extra = format!(
                " size={size:#x} dst_end={end:#x} reported={rep} meets=[{}]",
                meets.trim_start()
            );
            let text = line("copy", extra);
            if past || !met.is_empty() {
                st.counts[4] += 1;
                if OVERFLOW_LINES.fetch_add(1, Ordering::Relaxed) < MAX_OVERFLOW_LINES {
                    tracing::warn!("BAREMETAL_TRACE_BVH_COPIES overflow {text}");
                }
                st.counts[0] += 1;
                return;
            }
            (0, text)
        }
    };
    st.counts[text.0] += 1;
    if LINES.fetch_add(1, Ordering::Relaxed) < MAX_LINES {
        tracing::info!("BAREMETAL_TRACE_BVH_COPIES {}", text.1);
    }
}

#[cfg(test)]
#[path = "bvh_copy_trace_tests.rs"]
mod tests;
