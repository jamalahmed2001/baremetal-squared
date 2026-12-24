//! Texture sync and copy-back by changed subresource (`BAREMETAL_TEXTURE_SUBRESOURCE_SYNC=1`, #14).
//!
//! A part is one mip of one slice (3D: one mip across all depth slabs), or the whole packed mip
//! tail per slice. Every byte of a part is hashed/compared. The whole-texture hash still detects
//! changes; part hashes narrow uploads ([`Record`]), and copy-back writes only changed parts.
use super::*;
use crate::native::content_hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switches::TEXTURE_SUBRESOURCE_SYNC.on();
        if on {
            tracing::info!("texture subresource sync on (BAREMETAL_TEXTURE_SUBRESOURCE_SYNC, #14)");
        }
        on
    })
}

/// Part hashes of what a host texture holds (valid while `Tracked::last` matches the whole hash).
#[derive(Clone, Default)]
pub(super) struct Record(Option<(Hash, usize, Arc<[Hash]>)>);

pub(super) type Fresh = Option<(usize, Arc<[Hash]>)>;

impl Record {
    pub(super) fn after(fresh: Fresh, hash: Hash, ok: bool) -> Self {
        Self(
            fresh
                .filter(|_| ok)
                .map(|(skip, parts)| (hash, skip, parts)),
        )
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Option<(Hash, usize, Arc<[Hash]>)> {
        self.0.clone()
    }
}

/// Base part hashes for a [`Job`]: `None` if ineligible (e.g. GPU-written), `Some(None)` if
/// eligible with no prior parts recorded yet.
pub(super) fn base<B: ResourceBackend>(t: &Tracked<B>, skip: usize) -> Option<Option<Arc<[Hash]>>> {
    let eligible = on()
        && !t.gpu_written
        && !t.barrier_owned
        && !t.info.written_kind()
        && t.uploaded_mips != u32::MAX;
    eligible.then(|| {
        t.parts
            .0
            .as_ref()
            .filter(|(whole, at, _)| t.last == Some(*whole) && *at == skip)
            .map(|(_, _, parts)| parts.clone())
    })
}

/// The parts of a layout.
pub(super) struct Parts {
    #[cfg(any(target_os = "macos", test))]
    groups: usize,
    #[cfg(any(target_os = "macos", test))]
    slices: usize,
    #[cfg(any(target_os = "macos", test))]
    first_tail: usize,
    #[cfg(any(target_os = "macos", test))]
    mips: usize,
    spans: Vec<Vec<Range<usize>>>,
    covered: usize,
}

impl Parts {
    /// `None` when not addressable or any part lies outside `len`.
    pub(super) fn of(layout: &Layout, dimension: Dimension, len: usize) -> Option<Self> {
        let mips = layout.mips.len();
        if !layout.addressable() || mips == 0 {
            return None;
        }
        let first_tail = (layout.first_tail_mip as usize).min(mips);
        let groups = first_tail + usize::from(first_tail < mips);
        let three_d = dimension == Dimension::Tex3d;
        let slices = if three_d { 1 } else { layout.slices as usize };
        let slice_size = usize::try_from(layout.slice_size).ok()?;
        let tail = usize::try_from(layout.alignment).ok()?;
        let local = |g: usize| -> Range<usize> {
            if g >= first_tail {
                0..tail
            } else {
                let end = if g == 0 {
                    slice_size
                } else {
                    layout.mips[g - 1].offset as usize
                };
                layout.mips[g].offset as usize..end
            }
        };
        let mut spans = Vec::with_capacity(groups * slices);
        for slice in 0..slices {
            for g in 0..groups {
                let r = local(g);
                let bases = if three_d {
                    0..layout.slices as usize
                } else {
                    slice..slice + 1
                };
                let part: Vec<Range<usize>> = bases
                    .map(|b| b * slice_size + r.start..b * slice_size + r.end)
                    .collect();
                if r.start > r.end || part.iter().any(|s| s.end > len) {
                    return None;
                }
                spans.push(part);
            }
        }
        let covered = slice_size.checked_mul(layout.slices as usize)?.min(len);
        Some(Self {
            #[cfg(any(target_os = "macos", test))]
            groups,
            #[cfg(any(target_os = "macos", test))]
            slices,
            #[cfg(any(target_os = "macos", test))]
            first_tail,
            #[cfg(any(target_os = "macos", test))]
            mips,
            spans,
            covered,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.spans.len()
    }

    #[cfg(any(target_os = "macos", test))]
    fn index(&self, mip: usize, slice: usize) -> usize {
        slice * self.groups + mip.min(self.first_tail)
    }

    pub(super) fn hash(&self, tiled: &[u8]) -> Arc<[Hash]> {
        self.spans
            .iter()
            .map(|part| {
                let mut h = Hasher::new();
                for s in part {
                    h.update(&tiled[s.clone()]);
                }
                h.finalize()
            })
            .collect()
    }

    /// Spans of every part that differs between `before` and `after`, plus any changed tail bytes.
    pub(super) fn changed_spans(&self, before: &[u8], after: &[u8]) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        for part in &self.spans {
            if part.iter().any(|s| before[s.clone()] != after[s.clone()]) {
                out.extend(part.iter().cloned());
            }
        }
        let rest = self.covered..after.len();
        if before.get(rest.clone()) != after.get(rest.clone()) {
            out.push(rest);
        }
        out
    }
}

/// Detiles only parts whose hash in `now` differs from `before` (mips `>= skip`).
#[cfg(any(target_os = "macos", test))]
pub(super) fn detile_parts(
    layout: &Layout,
    format: u32,
    tiled: &[u8],
    parts: &Parts,
    before: &[Hash],
    now: &[Hash],
    skip: usize,
) -> Option<(Vec<Level>, u32, Result<(), String>)> {
    if before.len() != parts.len() || now.len() != parts.len() {
        return None;
    }
    let n = layout.desc.element_bytes as usize;
    let mut levels = Vec::new();
    let mut detiled = 0u32;
    let mut kept = 0u64;
    for mip in skip..parts.mips {
        let m = &layout.mips[mip];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip as u32).max(1) as usize;
        for slice in 0..parts.slices {
            let i = parts.index(mip, slice);
            if before[i] == now[i] {
                kept += 1;
                continue;
            }
            let mut texels = vec![0u8; slice_pitch * depth];
            if let Err(e) = layout.detile(
                tiled,
                mip as u32,
                slice as u32,
                &mut texels,
                row,
                slice_pitch,
            ) {
                return Some((
                    levels,
                    detiled,
                    Err(format!("detile mip {mip} slice {slice}: {e:?}")),
                ));
            }
            to_host(format, &mut texels);
            levels.push(Level {
                rows: None,
                mip: mip - skip,
                slice,
                texels,
                row,
                slice_pitch,
            });
            if mip < 32 {
                detiled |= 1 << mip;
            }
        }
    }
    COUNTS[0].fetch_add(levels.len() as u64, Relaxed);
    COUNTS[1].fetch_add(kept, Relaxed);
    trace();
    Some((levels, detiled, Ok(())))
}

/// Subresources detiled and kept by [`detile_parts`]; copy-back bytes written and kept.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Writes `after` into `dst` (whole, or only changed parts against `before`).
/// # Safety
/// `dst` must be valid for writes of `after.len()` bytes.
pub(super) unsafe fn write_back(
    before: Option<&(Parts, Scratch)>,
    after: &[u8],
    dst: *mut u8,
) -> usize {
    let Some((parts, before)) = before else {
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy_nonoverlapping(after.as_ptr(), dst, after.len()) };
        return after.len();
    };
    let mut written = 0;
    for s in parts.changed_spans(before, after) {
        // SAFETY: `s` lies in `after` (`changed_spans`), so in `dst` by the caller's contract.
        unsafe {
            std::ptr::copy_nonoverlapping(after[s.clone()].as_ptr(), dst.add(s.start), s.len())
        };
        written += s.len();
    }
    COUNTS[2].fetch_add(written as u64, Relaxed);
    COUNTS[3].fetch_add((after.len() - written) as u64, Relaxed);
    trace();
    written
}

/// With `BAREMETAL_TRACE_TEXTURE_SYNC`, logs the totals at most every 5 s.
pub(super) fn trace() {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    if !baremetal_core::switch_on!(baremetal_core::switches::TRACE_TEXTURE_SYNC) {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
        return;
    }
    *last = Some(std::time::Instant::now());
    let [up, kept, written, skipped] = COUNTS.each_ref().map(|c| c.load(Relaxed));
    tracing::info!(
        up,
        kept,
        written,
        skipped,
        "texture subresource sync totals (#14)"
    );
}

/// Per-thread copy-back scratch buffer (reused when the experiment is on).
pub(super) struct Scratch {
    bytes: Vec<u8>,
    slot: Option<usize>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<[Vec<u8>; 2]> = const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
}

impl Scratch {
    pub(super) fn new(len: usize, slot: usize) -> Self {
        if !on() {
            return Self {
                bytes: vec![0u8; len],
                slot: None,
            };
        }
        let mut bytes = SCRATCH.with(|s| std::mem::take(&mut s.borrow_mut()[slot]));
        bytes.resize(len, 0);
        Self {
            bytes,
            slot: Some(slot),
        }
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            let bytes = std::mem::take(&mut self.bytes);
            SCRATCH.with(|s| s.borrow_mut()[slot] = bytes);
        }
    }
}

/// Snapshot of title memory before copy-back, if the experiment is on and there are > 1 parts.
pub(super) fn keep_before(info: &TextureInfo, tiled: &[u8]) -> Option<(Parts, Scratch)> {
    if !on() {
        return None;
    }
    let parts = Parts::of(&info.layout, info.dimension, tiled.len()).filter(|p| p.len() > 1)?;
    let mut before = Scratch::new(tiled.len(), 1);
    before.copy_from_slice(tiled);
    Some((parts, before))
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_formats::texture::{Desc, Swizzle};

    fn layout(
        width: u32,
        height: u32,
        mips: u32,
        slices: u32,
        dimension: Dimension,
        swizzle: Swizzle,
    ) -> Layout {
        let desc = Desc {
            dimension,
            width,
            height,
            depth: slices,
            mips,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle,
        };
        Layout::new(&desc).unwrap()
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 + i / 251) as u8).collect()
    }

    fn cases() -> Vec<(Layout, Dimension)> {
        let mut out = Vec::new();
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_64KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_R_X,
        ] {
            out.push((
                layout(256, 128, 9, 1, Dimension::Tex2d, swizzle),
                Dimension::Tex2d,
            ));
            out.push((
                layout(64, 64, 7, 6, Dimension::Tex2d, swizzle),
                Dimension::Tex2d,
            ));
            out.push((
                layout(300, 20, 1, 3, Dimension::Tex2d, swizzle),
                Dimension::Tex2d,
            ));
        }
        out.push((
            layout(32, 32, 6, 16, Dimension::Tex3d, Swizzle::SW_64KB_S),
            Dimension::Tex3d,
        ));
        out.push((
            layout(32, 32, 6, 16, Dimension::Tex3d, Swizzle::LINEAR),
            Dimension::Tex3d,
        ));
        out.retain(|(l, _)| l.addressable());
        out
    }

    /// The parts of a slice cover it without overlap, so every byte belongs to exactly one part.
    #[test]
    fn parts_cover_every_byte_once() {
        for (layout, dimension) in cases() {
            let len = layout.size as usize;
            let parts = Parts::of(&layout, dimension, len).expect("addressable");
            let mut owners = vec![0u32; len];
            for part in &parts.spans {
                for s in part {
                    owners[s.clone()].iter_mut().for_each(|o| *o += 1);
                }
            }
            assert!(owners.iter().all(|&o| o == 1), "{:?}", layout.desc);
            assert_eq!(parts.covered, len);
        }
    }

    /// Every byte that `Layout::detile` reads for a (mip, slice) lies in the part that holds it:
    /// a write to any of those bytes changes that part's hash.
    #[test]
    fn detile_reads_only_its_own_part() {
        for (layout, dimension) in cases() {
            let len = layout.size as usize;
            let parts = Parts::of(&layout, dimension, len).expect("addressable");
            let n = layout.desc.element_bytes as usize;
            for mip in 0..parts.mips {
                for slice in 0..parts.slices {
                    let part = &parts.spans[parts.index(mip, slice)];
                    // Poison every byte outside the part: detile must not see it.
                    let mut tiled = vec![0xA5u8; len];
                    let clean = pattern(len);
                    for s in part {
                        tiled[s.clone()].copy_from_slice(&clean[s.clone()]);
                    }
                    let m = &layout.mips[mip];
                    let row = m.width as usize * n;
                    let pitch = row * m.height as usize;
                    let depth = layout.subresource_depth(mip as u32).max(1) as usize;
                    let (mut got, mut want) = (vec![0u8; pitch * depth], vec![0u8; pitch * depth]);
                    layout
                        .detile(&tiled, mip as u32, slice as u32, &mut got, row, pitch)
                        .unwrap();
                    layout
                        .detile(&clean, mip as u32, slice as u32, &mut want, row, pitch)
                        .unwrap();
                    assert!(got == want, "{:?} mip {mip} slice {slice}", layout.desc);
                }
            }
        }
    }

    /// One changed byte anywhere in a part changes that part's hash and no other.
    #[test]
    fn any_byte_written_changes_only_its_part() {
        for (layout, dimension) in cases() {
            let len = layout.size as usize;
            let parts = Parts::of(&layout, dimension, len).expect("addressable");
            let base = pattern(len);
            let before = parts.hash(&base);
            for (i, part) in parts.spans.iter().enumerate() {
                for s in part {
                    for at in [s.start, s.start + s.len() / 2, s.end - 1] {
                        let mut written = base.clone();
                        written[at] ^= 0x40;
                        let now = parts.hash(&written);
                        for (j, (a, b)) in before.iter().zip(now.iter()).enumerate() {
                            assert_eq!(a != b, i == j, "{:?} byte {at} part {j}", layout.desc);
                        }
                    }
                }
            }
        }
    }

    /// Detiling the changed parts leaves a host texture with the same texels as detiling all.
    #[test]
    fn detiled_parts_match_a_whole_detile() {
        for (layout, dimension) in cases() {
            let len = layout.size as usize;
            let parts = Parts::of(&layout, dimension, len).expect("addressable");
            let old = pattern(len);
            let mut new = old.clone();
            let changed = parts.len() / 2;
            let at = parts.spans[changed][0].start;
            new[at] = new[at].wrapping_add(1);
            let (before, now) = (parts.hash(&old), parts.hash(&new));
            let (narrow, _, ok) =
                detile_parts(&layout, 28, &new, &parts, &before, &now, 0).unwrap();
            ok.unwrap();
            let (all, ok) = detile(&layout, dimension, 28, &new, 0);
            ok.unwrap();
            let (old_all, _) = detile(&layout, dimension, 28, &old, 0);
            // The host texture: every level from the old upload, then the narrowed upload on top.
            let mut host: Vec<_> = old_all
                .iter()
                .map(|l| ((l.mip, l.slice), l.texels.clone()))
                .collect();
            for l in &narrow {
                host.iter_mut()
                    .find(|(k, _)| *k == (l.mip, l.slice))
                    .unwrap()
                    .1 = l.texels.clone();
            }
            let want: Vec<_> = all
                .iter()
                .map(|l| ((l.mip, l.slice), l.texels.clone()))
                .collect();
            assert!(host == want, "{:?}", layout.desc);
            assert!(!narrow.is_empty());
            assert!(
                narrow.len() < all.len() || parts.len() == 1,
                "{:?}",
                layout.desc
            );
        }
    }

    /// Unchanged hashes detile nothing; hashes of other parts are refused.
    #[test]
    fn unchanged_parts_detile_nothing() {
        let (layout, dimension) = cases().remove(0);
        let len = layout.size as usize;
        let parts = Parts::of(&layout, dimension, len).unwrap();
        let tiled = pattern(len);
        let hashes = parts.hash(&tiled);
        let (levels, mips, ok) =
            detile_parts(&layout, 28, &tiled, &parts, &hashes, &hashes, 0).unwrap();
        assert!(levels.is_empty() && mips == 0 && ok.is_ok());
        assert!(detile_parts(&layout, 28, &tiled, &parts, &hashes[1..], &hashes, 0).is_none());
    }

    /// Copy-back spans: every part with a changed byte whole, the rest untouched, and bytes after
    /// the parts when they differ.
    #[test]
    fn changed_spans_hold_every_changed_byte() {
        for (layout, dimension) in cases() {
            let len = layout.size as usize + 300;
            let parts = Parts::of(&layout, dimension, len).expect("addressable");
            let before = pattern(len);
            assert!(parts.changed_spans(&before, &before).is_empty());
            for at in [0, len / 3, layout.size as usize - 1, len - 1] {
                let mut after = before.clone();
                after[at] ^= 1;
                let spans = parts.changed_spans(&before, &after);
                let mut title = before.clone();
                for s in &spans {
                    title[s.clone()].copy_from_slice(&after[s.clone()]);
                }
                assert!(title == after, "{:?} byte {at}", layout.desc);
                let written: usize = spans.iter().map(|s| s.len()).sum();
                assert!(
                    written < len || parts.len() == 1,
                    "{:?} byte {at}",
                    layout.desc
                );
            }
        }
    }

    #[test]
    fn a_part_outside_the_memory_is_refused() {
        let (layout, dimension) = cases().remove(1);
        assert!(Parts::of(&layout, dimension, layout.size as usize - 1).is_none());
    }
}
