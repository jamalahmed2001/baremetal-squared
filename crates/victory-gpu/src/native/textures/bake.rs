//! Textures a draw takes from the resource heap at indices in its constants (`VICTORY_BAKE_SOURCES=1`,
//! docs/outfit-notes.md). The title's decoration bakes (`PS_BakeDecorations_*`,
//! `PS_DecorationBlend_*`) draw once into a corner of a large target, picking each source texture
//! by a heap index in a constant word, through no table. The host cannot tell which entries such a
//! shader reads ([`crate::native::list::Binding::heap`]), so nothing makes sure they show a texture:
//! a placed copy given up as covered, or a texture given up under the budget, leaves its entries
//! null, and a draw that reads one bakes black into a texture the title keeps for the rest of the
//! run (a face, a garment).
//!
//! Guess (marked, not console behaviour): every root-constant word and every word of the first
//! [`CBV_BYTES`] of each root constant buffer is a candidate heap index. Words that name a texture
//! record in the bound resource heap are made sure of before the draw is recorded: a texture
//! missing on the host (covered, evicted, never made) is made again and its entry written again;
//! its contents are uploaded at the submission that runs the draw, before the GPU does. Such
//! textures count as read ([`Title::heap_read`]) for [`super::HEAP_READ_KEEP`] submissions: neither
//! covered-clear nor the budget gives them up meanwhile. A word that only looks like an index
//! makes one texture more resident than needed; an index the shader computes otherwise (from a
//! buffer, a texture) is not seen.
//!
//! `VICTORY_ENSURE_MEMO=1|check`: skip the full ensure for a heap entry the last full pass left
//! shown and unchanged (record, resource version, mirror stamp) for [`MEMO_KEEP`] submissions.
//! `=check` takes the same skip decision as `=1`, compares it to flag-off (and to a full on-path
//! ensure), and panics on a difference. Flag-off runs the pre-memo ensure only.

use crate::native::host::DescriptorBackend;
use crate::native::list::{NativeHeap, Root};
use crate::native::title::Title;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use victory_backend::resources::{GraphicsBackend, PresentBackend};

/// Bytes of a root constant buffer read for candidate indices.
const CBV_BYTES: usize = 4096;

/// Counters: heap-indexed draws looked at, texture entries their words named, of those null at
/// the draw (no host texture: covered, evicted or not yet made), not yet uploaded at the draw (made
/// now or earlier but no upload yet: the submission uploads them first), made again, and still
/// null after the attempt.
pub(crate) static BAKE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Nanoseconds spent in [`Title::heap_draw_sources`] (and the reads of its constants, counted by
/// the caller).
pub(crate) static BAKE_NS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_ENSURE_MEMO`: `1` (on), `check`/`verify` (on-path skip + compare to flag-off, panic on
/// mismatch); unset/`off` is off.
fn ensure_memo_mode() -> Option<bool> {
    static MEMO: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *MEMO.get_or_init(|| match std::env::var("VICTORY_ENSURE_MEMO").as_deref() {
        Ok("1") => Some(false),
        Ok("check") | Ok("verify") => Some(true),
        _ => None,
    })
}

/// Submissions an entry's memo is trusted for: well inside [`super::HEAP_READ_KEEP`], which the
/// full pass's stamp lasts for, so the entry's texture is not given up meanwhile.
const MEMO_KEEP: u64 = 16;

/// What the last full pass over one heap entry left, for `VICTORY_ENSURE_MEMO`: the title's
/// record, the texture it showed with the version it was mirrored at, and the submission.
pub(crate) struct EnsureMemo {
    record: [u8; 12],
    shown: Option<(usize, u64)>,
    serial: u64,
}

/// What [`Title::heap_draw_sources`] found for one draw.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Sources {
    pub textures: usize,
    pub null: usize,
    pub not_uploaded: usize,
    pub made: usize,
    pub still_null: usize,
    /// Entries a memo answered without the full pass.
    pub memo_hits: usize,
}

/// The candidate heap indices in the words a draw's root parameters give it (sorted, once each):
/// below `count`, the heap's size. `read` fills a buffer from title memory at an address (false:
/// not readable).
pub(crate) fn candidates<B: GraphicsBackend>(root: &[Option<Root<B>>], count: usize, read: impl Fn(u64, &mut [u8]) -> bool) -> Vec<usize> {
    let mut out = Vec::new();
    let mut take = |w: u32| {
        if (w as usize) < count {
            out.push(w as usize);
        }
    };
    let mut buf = Vec::new();
    for r in root.iter().flatten() {
        match r {
            Root::Constants(c) => c.iter().copied().for_each(&mut take),
            Root::View(a) if *a != 0 => {
                buf.resize(CBV_BYTES, 0);
                // A buffer near the end of its mapping: the first 256 bytes then.
                let n = if read(*a, &mut buf) {
                    CBV_BYTES
                } else if read(*a, &mut buf[..256]) {
                    256
                } else {
                    0
                };
                buf[..n].as_chunks::<4>().0.iter().for_each(|c| take(u32::from_le_bytes(*c)));
            }
            _ => {}
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

impl<B: PresentBackend + DescriptorBackend> Title<B> {
    /// Before a draw whose shaders take views from `heap` at indices they compute
    /// ([`candidates`] of its root parameters): each texture an index names is on the host and
    /// shown by its entry, counted as read now. Counted in [`BAKE`]; a null or not yet uploaded
    /// source is logged (`pipeline` names the draw's shaders).
    pub(crate) fn heap_draw_sources(&mut self, heap: &Rc<NativeHeap<B>>, indices: &[usize], pipeline: &str) -> Sources {
        self.ensure_sources_in(heap, indices, pipeline, ensure_memo_mode())
    }

    /// Drop every ensure memo for the heap that started at `heap_start` (descriptor heap release /
    /// address reuse must not hit a stale skip).
    pub(crate) fn forget_ensure_memo(&mut self, heap_start: u64) {
        self.ensure_memo.retain(|&(start, _), _| start != heap_start);
    }

    /// Whether a memo hit for `index` is still valid.
    fn ensure_memo_hit(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        let record = self.host.entry_record(heap, index);
        self.ensure_memo.get(&(heap.start, index)).is_some_and(|m| {
            m.record == record
                && self.sync_serial.saturating_sub(m.serial) < MEMO_KEEP
                && m.shown.is_none_or(|(key, version)| {
                    heap.shows_at(index) == Some(key)
                        && self.host.resource_version(key) == version
                        && self.host.mirror_carries(heap, index, &record, key, version)
                })
        })
    }

    /// Work flag-off's ensure would still do for `index` (make/mirror). Heap-read refresh alone is
    /// not a difference: the memo's point is to skip that while the stamp holds.
    fn flag_off_needs_ensure_work(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        let Some((key, _)) = self.host.entry_texture(heap, index) else {
            return false;
        };
        !(heap.shows_at(index) == Some(key) && self.host.texture_at(key).is_some())
    }

    /// Work a full on-path ensure would still do for `index` (stricter shown + upload queue).
    fn on_path_needs_ensure_work(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        let Some((key, _)) = self.host.entry_texture(heap, index) else {
            return true;
        };
        let record = self.host.entry_record(heap, index);
        let version = self.host.resource_version(key);
        let shown = heap.shows_at(index) == Some(key)
            && self.host.texture_at(key).is_some()
            && self.host.mirror_carries(heap, index, &record, key, version);
        if !shown {
            return true;
        }
        let owner = self.owner_of(key);
        let owner = self.sharing_object(owner).unwrap_or(owner);
        self.textures.get(&owner).is_some_and(|t| t.uploads == 0 && !t.info.render_target() && !t.gpu_written)
    }

    /// [`Self::heap_draw_sources`] with the memo mode (`VICTORY_ENSURE_MEMO`).
    /// `None` = flag-off (perf/next ensure). `Some(false)` = on. `Some(true)` = check.
    pub(crate) fn ensure_sources_in(
        &mut self,
        heap: &Rc<NativeHeap<B>>,
        indices: &[usize],
        pipeline: &str,
        memo: Option<bool>,
    ) -> Sources {
        let mut found = Sources::default();
        BAKE[0].fetch_add(1, Relaxed);
        if self.ensure_memo.len() > 1 << 16 {
            self.ensure_memo.clear();
        }
        for &index in indices {
            let memoed = memo.is_some() && self.ensure_memo_hit(heap, index);
            if memoed {
                // On and check both take the skip decision.
                found.memo_hits += 1;
                found.textures += usize::from(self.ensure_memo[&(heap.start, index)].shown.is_some());
                if memo == Some(true)
                    && (self.flag_off_needs_ensure_work(heap, index) || self.on_path_needs_ensure_work(heap, index))
                {
                    panic!(
                        "VICTORY_ENSURE_MEMO=check: on-path skip differs from flag-off/full ensure (heap {:#x} index {index} pipeline {pipeline})",
                        heap.start
                    );
                }
                continue;
            }
            // No "no texture" memo: the object behind an unchanged record can become one.
            let Some((key, placed)) = self.host.entry_texture(heap, index) else {
                if memo.is_some() {
                    self.ensure_memo.remove(&(heap.start, index));
                }
                continue;
            };
            found.textures += 1;
            let record = self.host.entry_record(heap, index);
            // With the memo on, require a matching mirror stamp too (sibling mir=ok): shows_at alone
            // can stay set after the stamp goes stale, and a memo must not skip a remirror.
            let version_now = self.host.resource_version(key);
            let shown = heap.shows_at(index) == Some(key)
                && self.host.texture_at(key).is_some()
                && (memo.is_none() || self.host.mirror_carries(heap, index, &record, key, version_now));
            if !shown {
                found.null += 1;
                let covered = self.host.is_covered(key);
                let evicted = self.host.is_evicted(key);
                self.make_for_heap_read(key, placed);
                let now = self.host.mirror_index(heap, index) && heap.shows_at(index) == Some(key);
                found.made += usize::from(now);
                found.still_null += usize::from(!now);
                let n = BAKE[2].fetch_add(1, Relaxed);
                if n < 64 || n.is_power_of_two() {
                    tracing::warn!(pipeline, index, key = format!("{key:#x}"), placed = placed.is_some(), covered, evicted, shown_now = now, null_sources = n + 1, "a heap-indexed draw names a texture its entry did not show: made again before the draw");
                }
            }
            let owner = self.owner_of(key);
            let owner = self.sharing_object(owner).unwrap_or(owner);
            self.heap_read.insert(owner, self.sync_serial);
            self.heap_read.insert(key, self.sync_serial);
            let serial = self.budget.serial;
            let mut needs_upload = false;
            if let Some(t) = self.textures.get_mut(&owner) {
                t.used = serial;
                if t.uploads == 0 && !t.info.render_target() && !t.gpu_written {
                    needs_upload = true;
                    found.not_uploaded += 1;
                    let n = BAKE[3].fetch_add(1, Relaxed);
                    if n < 64 || n.is_power_of_two() {
                        tracing::warn!(pipeline, index, key = format!("{key:#x}"), not_uploaded = n + 1, "a heap-indexed draw names a texture not uploaded yet: its submission uploads it before the draw runs");
                    }
                }
            }
            if needs_upload {
                // Flag-off keeps the old warn-only path; with the memo on, queue the upload as the
                // sibling ensure does so a memo never skips that side effect.
                if memo.is_some() {
                    self.unloaded.insert(owner);
                }
            }
            if memo.is_some() {
                let version = self.host.resource_version(key);
                let stored = !needs_upload
                    && heap.shows_at(index) == Some(key)
                    && self.host.texture_at(key).is_some()
                    && self.host.mirror_carries(heap, index, &record, key, version);
                if stored {
                    let serial = self.sync_serial;
                    self.ensure_memo.insert((heap.start, index), EnsureMemo { record, shown: Some((key, version)), serial });
                } else {
                    self.ensure_memo.remove(&(heap.start, index));
                }
            }
        }
        BAKE[1].fetch_add(found.textures as u64, Relaxed);
        BAKE[4].fetch_add(found.made as u64, Relaxed);
        BAKE[5].fetch_add(found.still_null as u64, Relaxed);
        let draws = BAKE[0].load(Relaxed);
        if draws.is_power_of_two() && draws >= 64 {
            let [d, t, n, u, m, s] = std::array::from_fn::<u64, 6, _>(|i| BAKE[i].load(Relaxed));
            let ms = BAKE_NS.load(Relaxed) / 1_000_000;
            tracing::info!(draws = d, textures = t, null = n, not_uploaded = u, made_again = m, still_null = s, ms, "heap-indexed draws and the textures their constants name (VICTORY_BAKE_SOURCES)");
        }
        found
    }

    /// Texture `key` (a placed description at `placed`'s address, or a resource object) on the
    /// host again for a heap-indexed read: a covered copy is placed again (the title still reads
    /// it, so the placement that covered it does not cover it again), an evicted or pending one
    /// made.
    fn make_for_heap_read(&mut self, key: usize, placed: Option<(u64, [u32; 14])>) {
        if self.host.is_covered(key) {
            self.host.placed_again(key);
            self.covered_history.revived(key);
        }
        match placed {
            Some((address, res)) if !self.host.knows(key) || self.host.texture_at(key).is_none() => {
                let Some(info) = crate::resource::placed_info(address, &res) else { return };
                let Some((pool, _)) = self.host.memory().resolve(address, 1) else { return };
                // Released with its pool like any placement, unless another owns the address now
                // (then it goes as a covered copy once no heap-indexed draw names it).
                let owner = *self.placed.entry(address).or_insert((key, pool.id));
                self.placed_reach = self.placed_reach.max(info.size as u64);
                if owner.0 != key {
                    self.covered.insert(key, owner.0);
                }
                if !self.alias_placed(address, key, &info) {
                    if !self.textures.contains_key(&key) && !self.copies_of.contains_key(&key) {
                        self.texture_created(key, info);
                    }
                    self.realize(key);
                }
            }
            Some(_) => {}
            None => {
                self.realize(key);
            }
        }
    }
}
