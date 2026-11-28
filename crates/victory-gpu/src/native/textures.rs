//! Title textures on the native host: the console's tiled layouts (`victory_formats::texture`)
//! detiled from title memory into backend textures.
//!
//! A title texture lives in title memory in the console's swizzled layout; the backend's texture is
//! Apple's own. Each texture the host samples is detiled into a linear staging buffer and uploaded,
//! mip by mip and slice by slice, when the memory's content changed since the last time (a hash of
//! the memory, taken when work is submitted). Render targets and depth targets are the GPU's: they
//! start empty and are not read from memory. With `VICTORY_TEXTURE_BACK=1`, textures compute writes
//! are retiled back into title memory ([`Back`]).
//!
//! shortcut: the detile runs on the CPU (`Layout::detile`, the code the D3D12 host uses too) and
//! a thread hashes the memory of every sampled texture round after round (see `Watch`); a compute detile that reads the
//! pool buffer directly and a per-page change test (what `watch.rs` gives the D3D12 host) are the
//! next step. A change detiles the whole texture.

use super::descriptors::format;
use super::host::NativeHost;
use super::title::Title;
use std::collections::HashMap;
use std::rc::Rc;
use victory_backend::resources::*;
use victory_formats::texture::{Dimension, Layout};

/// `D3D12_RESOURCE_FLAGS`.
const RENDER_TARGET: u32 = 1;
const DEPTH_STENCIL: u32 = 2;
const UNORDERED_ACCESS: u32 = 4;

/// A title texture as the title made it: its description and where its memory is.
#[derive(Clone)]
pub struct TextureInfo {
    pub dimension: Dimension,
    /// DXGI format number, the console's (before `pc_format`).
    pub format: u32,
    pub width: u32,
    pub height: u32,
    /// Array length, or depth for 3D.
    pub depth_or_layers: u32,
    pub flags: u32,
    /// The layout of plane 0 (depth, for depth and stencil).
    pub layout: Layout,
    pub memory: *const u8,
    pub size: usize,
}

impl TextureInfo {
    pub fn render_target(&self) -> bool {
        self.flags & (RENDER_TARGET | DEPTH_STENCIL) != 0
    }

    /// The backend's description of it; `None` for formats or shapes the host does not know.
    pub fn desc(&self) -> Option<TextureDesc> {
        let depth = self.flags & DEPTH_STENCIL != 0;
        let mut format = format(self.format)?;
        // A typeless 32-bit float is a depth target when the texture is one.
        if depth && format == Format::R32Float {
            format = Format::D32Float;
        }
        if depth && format == Format::R16Unorm {
            format = Format::D16Unorm;
        }
        let (dim, d) = match self.dimension {
            Dimension::Tex3d => (TexDim::D3, self.depth_or_layers as usize),
            _ if self.depth_or_layers > 1 => (TexDim::D2Array, self.depth_or_layers as usize),
            _ => (TexDim::D2, 1),
        };
        Some(TextureDesc {
            dim,
            format,
            width: self.width as usize,
            height: self.height.max(1) as usize,
            depth_or_layers: d,
            mips: self.layout.mips.len().max(1),
            render_target: self.render_target(),
            unordered_access: self.flags & UNORDERED_ACCESS != 0,
        })
    }
}

/// Reads `len` bytes of title memory (zeros where it cannot be read: a page the title never mapped).
pub fn read_memory(at: *const u8, len: usize) -> Vec<u8> {
    const CHUNK: usize = 1 << 20;
    let mut out = vec![0u8; len];
    for (i, chunk) in out.chunks_mut(CHUNK).enumerate() {
        // Only an address, checked by the kernel when read.
        let _ = super::safe_read(at.wrapping_add(i * CHUNK), chunk);
    }
    out
}

/// Host texels as title memory holds them: the reverse of [`to_host`].
fn from_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        for t in texels.as_chunks_mut::<2>().0 {
            *t = u16::from_le_bytes(*t).rotate_right(4).to_le_bytes();
        }
    }
}

/// Title texels as the host format holds them: DXGI `B4G4R4A4_UNORM` (115) has blue in the low
/// nibble and alpha in the top one, Metal's `ABGR4Unorm` alpha low and red top. The host's own
/// writes and reads agree with each other, so only bytes from title memory are converted.
pub fn to_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        for t in texels.as_chunks_mut::<2>().0 {
            *t = u16::from_le_bytes(*t).rotate_left(4).to_le_bytes();
        }
    }
}

/// Detiles every mip of every slice of `tiled` (the texture's whole memory) into `tex`.
pub fn upload<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &[u8],
) -> Result<(), String> {
    let layout = &info.layout;
    let slices = if info.dimension == Dimension::Tex3d {
        1
    } else {
        layout.slices
    };
    let n = layout.desc.element_bytes as usize;
    for mip in 0..layout.mips.len() as u32 {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip).max(1) as usize;
        let mut linear = vec![0u8; slice_pitch * depth];
        for slice in 0..slices {
            layout
                .detile(tiled, mip, slice, &mut linear, row, slice_pitch)
                .map_err(|e| format!("detile mip {mip} slice {slice}: {e:?}"))?;
            to_host(info.format, &mut linear);
            backend.upload_texture(tex, mip as usize, slice as usize, &linear, row, slice_pitch);
        }
    }
    Ok(())
}

/// The reverse of [`upload`]: every mip of every slice of `tex`, retiled into `tiled` (the
/// texture's whole memory; bytes between subresources stay as they are).
fn download<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &mut [u8],
) -> Result<(), String> {
    let layout = &info.layout;
    let slices = if info.dimension == Dimension::Tex3d {
        1
    } else {
        layout.slices
    };
    let n = layout.desc.element_bytes as usize;
    for mip in 0..layout.mips.len() as u32 {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip).max(1) as usize;
        let mut linear = vec![0u8; slice_pitch * depth];
        for slice in 0..slices {
            backend.read_texture(tex, mip as usize, slice as usize, &mut linear, row, slice_pitch);
            from_host(info.format, &mut linear);
            layout
                .tile(tiled, mip, slice, &linear, row, slice_pitch)
                .map_err(|e| format!("tile mip {mip} slice {slice}: {e:?}"))?;
        }
    }
    Ok(())
}

/// The largest texture copied back (the ocean maps are small; a guess until a world run's
/// "copied back" lines show what is written).
const BACK_LIMIT: usize = 4 << 20;

/// Textures compute work wrote, to be copied back into title memory once it completes
/// (`VICTORY_TEXTURE_BACK=1`). Host textures are the GPU's own, so without this the title's CPU
/// reads what was there before (VIctory-macOS issue #46: boats sink).
///
/// shortcut: copied back before a fence value is shown to the title; a title that instead polls a
/// label the GPU writes into memory may read a frame late.
pub(super) struct Back<B: PresentBackend> {
    /// A fence of ours per title queue, and the last value queued on it.
    fences: HashMap<usize, (Rc<B::Fence>, u64)>,
    /// Submissions not yet copied back: reached when the fence has the value.
    pending: Vec<(Rc<B::Fence>, u64, Vec<usize>)>,
    /// Textures already logged.
    logged: std::collections::HashSet<usize>,
}

impl<B: PresentBackend> Default for Back<B> {
    fn default() -> Self {
        Back {
            fences: HashMap::new(),
            pending: Vec::new(),
            logged: Default::default(),
        }
    }
}

impl<B: PresentBackend> Back<B> {
    /// The signal the next work of title queue `key` carries (`None` with copy-back off): in the
    /// work's own command buffer, so it does not hang on the order command buffers complete in.
    pub(super) fn next(&mut self, host: &NativeHost<B>, key: usize) -> Option<(Rc<B::Fence>, u64)> {
        if !host.collecting_written() {
            return None;
        }
        let (fence, value) = match self.fences.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => match host.backend.create_fence(0) {
                Ok(f) => e.insert((Rc::new(f), 0)),
                Err(error) => {
                    tracing::warn!(%error, "no fence to copy textures back by");
                    return None;
                }
            },
        };
        *value += 1;
        Some((fence.clone(), *value))
    }

    /// That work went to the GPU: if it wrote textures, they are copied back once `signal` is
    /// reached.
    pub(super) fn submitted(&mut self, host: &NativeHost<B>, signal: Option<(Rc<B::Fence>, u64)>) {
        let written = host.take_written();
        if let Some((fence, value)) = signal
            && !written.is_empty()
        {
            self.pending.push((fence, value, written));
        }
    }
}

/// Textures whose memory the scanner thread watches, and those it found changed.
///
/// Hashing every sampled texture's memory on every submission (150 ms at 170 MiB, under the
/// title lock the title's other threads wait on) made a title that streams textures slow to a
/// crawl as they accumulated. A thread of its own hashes them in rounds, off the lock, and a
/// submission only looks at the textures it marked.
/// shortcut: a change is seen one round later (a round is as long as the hashing takes, about
/// 100 ms for 150 MiB), so a texture written just before it is sampled may show its old content
/// for a few frames; a per-page write test would make that exact.
#[derive(Default)]
struct Watch {
    /// Title texture key to (address, bytes, whether it is a render target: its first sight is
    /// its baseline, not a change).
    entries: HashMap<usize, (usize, usize, bool)>,
    dirty: std::collections::HashSet<usize>,
    /// The hash of each texture's memory as last read whole, by the scanner or by a submission.
    /// What a submission read, the host texture holds: the scanner must not report it again (it
    /// used to, and each report is the whole texture hashed once more — during a world load that
    /// was the TRACE's `unchanged` MiB and most of the off-lock hash ms).
    seen: HashMap<usize, blake3::Hash>,
    /// Bumped whenever a submission begins or applies a whole read of a watched texture, so an
    /// in-flight scanner round that started earlier discards its older (possibly torn) hash.
    epoch: HashMap<usize, u64>,
}

type Watched = std::sync::Mutex<Option<Watch>>;

static WATCH: Watched = std::sync::Mutex::new(None);

fn watch<R>(f: impl FnOnce(&mut Watch) -> R) -> R {
    watch_in(&WATCH, f)
}

fn watch_in<R>(watched: &Watched, f: impl FnOnce(&mut Watch) -> R) -> R {
    f(watched.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

/// One round of the scanner: hashes the memory of each texture `watched` lists, without holding
/// it, and marks those that changed since they were last read whole.
///
/// A round reads at most [`SCAN_BUDGET`] bytes, resuming at the key after the last one it did, so
/// the scan's cost is bounded however many textures are watched. Before, a round hashed every
/// watched texture and the loop ran again 5 ms later: on a world run that was the largest single
/// cost in the frame (BLAKE3 texture hashing ~39% of samples). A full pass now takes
/// `watched bytes / SCAN_BUDGET` rounds, which is the staleness a texture the probes miss can have.
fn scan_round(watched: &Watched, buf: &mut [u8]) {
    scan_round_within(watched, buf, SCAN_BUDGET, &SCAN_CURSOR);
}

/// [`scan_round`] with an explicit byte budget and cursor (tests pin a small budget).
fn scan_round_within(
    watched: &Watched,
    buf: &mut [u8],
    budget: usize,
    cursor: &std::sync::atomic::AtomicUsize,
) {
    let mut list: Vec<(usize, (usize, usize, bool))> = watch_in(watched, |w| {
        w.seen.retain(|k, _| w.entries.contains_key(k));
        w.epoch.retain(|k, _| w.entries.contains_key(k));
        w.entries.iter().map(|(&k, &v)| (k, v)).collect()
    });
    if list.is_empty() {
        cursor.store(0, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    // A stable order, so the cursor means the same thing from one round to the next.
    list.sort_unstable_by_key(|&(k, _)| k);
    let start = cursor.load(std::sync::atomic::Ordering::Relaxed) % list.len();
    let mut spent = 0usize;
    let mut done = 0usize;
    for i in 0..list.len() {
        if spent >= budget {
            break;
        }
        let (key, entry) = list[(start + i) % list.len()];
        let (at, size, target) = entry;
        spent += size;
        done += 1;
        // What it is compared with; `None` (skipped) if it was released since the list.
        let known = |w: &Watch| {
            (w.entries.get(&key) == Some(&entry))
                .then(|| (w.seen.get(&key).copied(), w.epoch.get(&key).copied().unwrap_or(0)))
        };
        let Some(state) = watch_in(watched, |w| known(w)) else {
            continue;
        };
        let mut h = blake3::Hasher::new();
        for off in (0..size).step_by(buf.len()) {
            let n = buf.len().min(size - off);
            buf[..n].fill(0);
            let _ = super::safe_read((at + off) as *const u8, &mut buf[..n]);
            h.update(&buf[..n]);
        }
        let h = h.finalize();
        watch_in(watched, |w| {
            // Released, or begun/applied by a submission while it was hashed here: this reading is
            // the older one, and the next round compares with the submission's.
            if known(w) != Some(state) {
                return;
            }
            let before = w.seen.insert(key, h);
            if before != Some(h) && !(target && before.is_none()) {
                w.dirty.insert(key);
            }
        });
    }
    cursor.store((start + done) % list.len(), std::sync::atomic::Ordering::Relaxed);
}

/// Bytes one scanner round may read. A pass over the watched textures takes
/// `watched bytes / SCAN_BUDGET` rounds, each 5 ms apart.
const SCAN_BUDGET: usize = 8 << 20;

/// The key the scanner resumes at, an index into the round's key-sorted list.
static SCAN_CURSOR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn start_scanner() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory texture scan".into()).spawn(|| {
            let mut buf = vec![0u8; 1 << 20];
            loop {
                scan_round(&WATCH, &mut buf);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });
    });
}

/// A texture the host keeps for a title texture.
pub struct Tracked<B: ResourceBackend> {
    pub texture: Rc<B::Texture>,
    info: TextureInfo,
    /// The hash of the memory last uploaded; `None` for targets and before the first upload.
    last: Option<blake3::Hash>,
    /// Uploads of its memory so far.
    pub uploads: u64,
    /// Submissions left in which its memory is probed at submission rather than left to the
    /// scanner (0: cold), and the hash of what the last probe read.
    hot: u32,
    probe: Option<blake3::Hash>,
    /// Whether its writes show in the sampled probe (a movie's planes, rewritten whole): then it is
    /// read whole only every `WHOLE_EVERY` probes, and probes skipped since. A change the samples
    /// missed clears it.
    sampled_sees_writes: bool,
    skipped: u32,
    /// Its last upload was all zeros: it is probed (`Title::blank_keys`) until written, however
    /// long that takes (a movie's planes are made blank about 40 s before the movie decodes into
    /// them; once left to the scanner, their first frames showed green for a second or two).
    blank: bool,
    /// Its view in the other format of its sRGB pair, once a render target view named it.
    twin: Option<Rc<B::Texture>>,
}

/// The other format of an sRGB pair.
fn srgb_twin(f: Format) -> Option<Format> {
    Some(match f {
        Format::Rgba8Unorm => Format::Rgba8UnormSrgb,
        Format::Rgba8UnormSrgb => Format::Rgba8Unorm,
        Format::Bgra8Unorm => Format::Bgra8UnormSrgb,
        Format::Bgra8UnormSrgb => Format::Bgra8Unorm,
        _ => return None,
    })
}

/// Submissions a texture whose memory changed stays hot without a further change.
const HOT: u32 = 600;
/// Time one submission spends probing hot textures, and again blank ones. Boot movies and UI
/// glyph caches have a few hot textures and a few hundred blank ones (the movie's planes among
/// them, blank until the title decodes into them), all of which a submission must reach: a count
/// limit left a plane's first frames unseen (solid green). When world streaming realizes thousands
/// of blank textures the time bounds the probing and the cursor resumes where the last submission
/// stopped, while the scanner thread catches the rest off the host lock.
///
/// shortcut: past a few thousand blank textures a write is noticed a few submissions late (unless
/// the scanner catches it first); at least `MIN_SYNC_HOT` of each are probed whatever the time.
const PROBE_BUDGET: std::time::Duration = std::time::Duration::from_millis(2);
/// Hot textures a submission probes at least, however long the probes take.
const MIN_SYNC_HOT: usize = 32;
/// Pages of a large hot texture's memory a probe reads, spread over it.
const PROBE_PAGES: usize = 8;
/// Bytes sampled per page when probing a large hot texture.
const PROBE_SAMPLE: usize = 256;
/// Hot textures up to this size that changed more than once are probed whole (a glyph cache gets
/// a few glyphs at a time). Textures written once after a blank upload (streaming) are sampled:
/// probing all of them whole looked about 15% slower in one run.
const PROBE_WHOLE: usize = 4 << 20;

/// A hot texture whose writes show in its samples is read whole once in this many probes, to
/// catch the write that misses them (a glyph added to an atlas a movie-like rewrite went through).
/// Reading the movie's chroma planes whole at every submission cost 15 ms a submission, halving
/// the movie's frame rate.
pub(super) const WHOLE_EVERY: u32 = 8;

/// Hash of the bytes a probe of `size` bytes at `at` reads ([`probe_read`]).
fn probe_hash(at: usize, size: usize, whole: bool, scratch: &mut Vec<u8>) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    probe_read(at, size, whole, scratch, |b| {
        hasher.update(b);
    });
    hasher.finalize()
}

/// Whether the `PROBE_SAMPLE` bytes in the middle of the `size` bytes at `at` are not all zero:
/// a blank texture's probe, one read (a few hundred blank textures are probed every submission).
///
/// shortcut: a first write that misses the middle (a glyph in a blank atlas) waits for the
/// scanner; textures written whole (streaming, a movie's planes) are seen at once.
fn probe_nonzero(at: usize, size: usize, scratch: &mut Vec<u8>) -> bool {
    let off = (size / 2) & !4095;
    let n = PROBE_SAMPLE.min(size - off);
    if scratch.len() < n {
        scratch.resize(n, 0);
    }
    scratch[..n].fill(0);
    let _ = super::safe_read((at + off) as *const u8, &mut scratch[..n]);
    scratch[..n].iter().any(|&b| b != 0)
}

/// Hands `seen` the bytes a probe of `size` bytes at `at` reads: all of them if `whole`, else
/// `PROBE_PAGES` samples of `PROBE_SAMPLE` bytes spread across the texture, reusing `scratch`.
///
/// shortcut: when sampled, a write that misses every sampled window goes unseen until the
/// scanner's next round; a texture the title rewrites whole (a movie's planes) is caught at once.
fn probe_read(at: usize, size: usize, whole: bool, scratch: &mut Vec<u8>, mut seen: impl FnMut(&[u8])) {
    if whole || size <= PROBE_PAGES * PROBE_SAMPLE {
        const CHUNK: usize = 1 << 20;
        let cap = size.min(CHUNK);
        if scratch.len() < cap {
            scratch.resize(cap, 0);
        }
        for off in (0..size).step_by(CHUNK) {
            let n = CHUNK.min(size - off);
            scratch[..n].fill(0);
            let _ = super::safe_read((at + off) as *const u8, &mut scratch[..n]);
            seen(&scratch[..n]);
        }
        return;
    }
    const PAGE: usize = 4096;
    let pages = size.div_ceil(PAGE);
    if scratch.len() < PROBE_SAMPLE {
        scratch.resize(PROBE_SAMPLE, 0);
    }
    for k in 0..PROBE_PAGES {
        let off = k * pages / PROBE_PAGES * PAGE;
        let n = PROBE_SAMPLE.min(size - off);
        scratch[..n].fill(0);
        let _ = super::safe_read((at + off) as *const u8, &mut scratch[..n]);
        seen(&scratch[..n]);
    }
}

/// Probes `keys` round-robin from `cursor`, each at most once, until `until` once
/// `MIN_SYNC_HOT` were probed; those whose memory changed go to `dirty`. Hot textures that stay
/// unchanged cool down and leave; blank ones (`blank`) stay until they are written.
fn probe_round<B: ResourceBackend>(
    textures: &mut Textures<B>,
    keys: &mut Vec<usize>,
    cursor: &mut usize,
    until: std::time::Instant,
    blank: bool,
    scratch: &mut Vec<u8>,
    dirty: &mut std::collections::HashSet<usize>,
) {
    let mut left = keys.len();
    let mut probed = 0;
    while left > 0 && !keys.is_empty() {
        if probed >= MIN_SYNC_HOT && std::time::Instant::now() >= until {
            break;
        }
        left -= 1;
        let idx = *cursor % keys.len();
        let key = keys[idx];
        let Some(t) = textures.get_mut(&key).filter(|t| if blank { t.blank } else { t.hot > 0 }) else {
            keys.swap_remove(idx);
            continue;
        };
        probed += 1;
        let at = t.info.memory as usize;
        let leave = if blank {
            // Written at last.
            let written = probe_nonzero(at, t.info.size, scratch);
            if written {
                dirty.insert(key);
                t.blank = false;
            }
            written
        } else {
            let sampled = probe_hash(at, t.info.size, false, scratch);
            let before = t.probe.replace(sampled);
            let mut changed = before != Some(sampled);
            if changed && before.is_some() {
                // Its writes reach the samples (a movie's planes): no need to read it whole.
                t.sampled_sees_writes = true;
            }
            if !changed && t.uploads >= 2 && t.info.size <= PROBE_WHOLE {
                t.skipped = if t.sampled_sees_writes { t.skipped + 1 } else { WHOLE_EVERY };
                if t.skipped >= WHOLE_EVERY {
                    t.skipped = 0;
                    // The same hash as the upload's (`last`): what the GPU has.
                    changed = t.last != Some(probe_hash(at, t.info.size, true, scratch));
                    if changed {
                        // A write the samples missed (a glyph): read it whole every time again.
                        t.sampled_sees_writes = false;
                    }
                }
            }
            if changed {
                dirty.insert(key);
            } else {
                t.hot -= 1;
            }
            if t.hot == 0 {
                t.probe = None;
            }
            t.hot == 0
        };
        if leave {
            keys.swap_remove(idx);
        } else {
            *cursor = idx + 1;
        }
    }
}

/// The key of a texture a view names by address and description (no resource object): a number no
/// object address has (the top bit is set).
pub fn placed_key(address: u64, description: &[u32; 14]) -> usize {
    let mut h = blake3::Hasher::new();
    h.update(&address.to_le_bytes());
    for (i, w) in description.iter().enumerate() {
        // Words 1 and 13 are padding (stack bytes in the title's records).
        h.update(&(if i == 1 || i == 13 { 0 } else { *w }).to_le_bytes());
    }
    let b = h.finalize();
    (u64::from_le_bytes(b.as_bytes()[..8].try_into().expect("8 bytes")) | 1 << 63) as usize
}

impl<B: PresentBackend> Title<B> {
    /// Turns copying GPU-written textures back into title memory on or off.
    pub fn set_texture_back(&mut self, on: bool) {
        self.host.collect_written(on);
    }

    /// Copies back what completed submissions wrote.
    pub(super) fn copy_back(&mut self) {
        let mut done = Vec::new();
        let backend = &self.host.backend;
        self.back.pending.retain(|(fence, value, keys)| {
            let reached = backend.completed(fence) >= *value;
            if reached {
                done.extend(keys.iter().copied());
            }
            !reached
        });
        done.sort_unstable();
        done.dedup();
        for key in done {
            self.write_back(key);
        }
    }

    /// Retiles the host texture of `key` into its title memory.
    fn write_back(&mut self, key: usize) {
        // Not a texture (a buffer view), or released since: nothing to copy.
        let Some(t) = self.textures.get_mut(&key) else { return };
        let info = &t.info;
        // Render and depth targets are left out: nothing says the title reads one.
        if info.flags & UNORDERED_ACCESS == 0 || info.render_target() {
            return;
        }
        let described = (info.format, info.width, info.height, info.depth_or_layers, info.size);
        if info.size > BACK_LIMIT {
            if self.back.logged.insert(key) {
                tracing::info!(texture = key, ?described, "a GPU-written texture is too large to copy back");
            }
            return;
        }
        let mut tiled = read_memory(info.memory, info.size);
        // The title wrote the memory since the host texture was filled from it: its bytes stay,
        // and the next submission uploads them.
        if t.last != Some(blake3::hash(&tiled)) {
            return;
        }
        if let Err(error) = download(&self.host.backend, &t.texture, info, &mut tiled) {
            if self.back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, %error, "a GPU-written texture was not copied back");
            }
            return;
        }
        let hash = blake3::hash(&tiled);
        if t.last == Some(hash) {
            return;
        }
        // Through the pool's own mapping; `None` when the title unmapped the memory meanwhile.
        let Ok((_buffer, at)) = self.host.resolve(info.memory as u64, info.size as u64) else { return };
        // SAFETY: `resolve` gives `size` mapped, writable bytes of the pool; the buffer is kept.
        unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at.cast_mut(), tiled.len()) };
        // What the host texture holds, so the scanner's sighting of this write uploads nothing.
        t.last = Some(hash);
        watch(|w| {
            if w.entries.contains_key(&key) {
                *w.epoch.entry(key).or_default() += 1;
                w.seen.insert(key, hash);
                w.dirty.remove(&key);
            }
        });
        if self.back.logged.insert(key) {
            tracing::info!(texture = key, ?described, layout = ?info.layout.desc, "a GPU-written texture is copied back into title memory");
        }
    }

    /// A title texture exists. Its host texture is made when a view, a render target or a clear
    /// first names it (most of a title's textures are never used), and filled from title memory
    /// when work next goes to the GPU.
    pub fn texture_created(&mut self, key: usize, info: TextureInfo) {
        self.pending.insert(key, info);
    }

    /// Makes the host texture of title texture `key` if it has none yet and registers it for
    /// views. `false` when there is none (not a title texture, or one the host cannot represent).
    pub fn realize(&mut self, key: usize) -> bool {
        if self.textures.contains_key(&key) {
            return true;
        }
        let Some(info) = self.pending.remove(&key) else {
            return false;
        };
        let Some(desc) = info.desc() else {
            // Loud once per format: views of it get no texture and their draws sample nothing.
            static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&info.format) {
                seen.push(info.format);
                tracing::warn!(format = info.format, w = info.width, h = info.height, flags = info.flags, "a title texture format the host does not represent (first of this format)");
            }
            return false;
        };
        let tex = match self.host.texture(&desc) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, ?desc, "no host texture");
                return false;
            }
        };
        self.host.register_texture(key, &tex);
        // Render targets too: what the title (CPU, DMA) writes into their memory is uploaded when
        // it changes, as it is not otherwise seen (a GPU write never changes title memory).
        watch(|w| w.entries.insert(key, (info.memory as usize, info.size, info.render_target())));
        start_scanner();
        // Debugging (VICTORY_MAGENTA=1): render targets start magenta, so a frame that stays so
        // was never drawn into, and a black one was drawn black.
        if info.render_target() && env_set!("VICTORY_MAGENTA") {
            let m = &info.layout.mips[0];
            let n = info.layout.desc.element_bytes as usize;
            let row = m.width as usize * n;
            let pixel = [0xffu8, 0, 0xff, 0xff];
            let linear: Vec<u8> = (0..row * m.height as usize).map(|i| pixel[i % 4]).collect();
            self.host.backend.upload_texture(&tex, 0, 0, &linear, row, row * m.height as usize);
        }
        if !info.render_target() {
            self.unloaded.insert(key);
        }
        self.textures.insert(
            key,
            Tracked {
                texture: tex,
                info,
                last: None,
                uploads: 0,
                hot: 0,
                probe: None,
                sampled_sees_writes: false,
                skipped: 0,
                blank: false,
                twin: None,
            },
        );
        true
    }

    /// The format of the host texture of title texture `key`.
    pub fn format_of(&self, key: usize) -> Option<Format> {
        self.textures.get(&key).and_then(|t| t.info.desc()).map(|d| d.format)
    }

    /// The host texture of title texture `key`.
    pub fn texture_of(&mut self, key: usize) -> Option<Rc<B::Texture>> {
        self.realize(key);
        self.textures.get(&key).map(|t| t.texture.clone())
    }

    /// What a render target view of title texture `key` in DXGI format `named` (0: the texture's
    /// own) draws into, and its format: the host texture, or its view in the other format of
    /// its sRGB pair when the view names that one. The view's format says how writes are stored:
    /// a picture written through a plain view of an sRGB texture is display values already (a
    /// movie), and drawn into the texture itself it was encoded again and shown too bright.
    pub fn target_of(&mut self, key: usize, named: u32) -> Option<(Rc<B::Texture>, Format)> {
        self.realize(key);
        let t = self.textures.get_mut(&key)?;
        let own = t.info.desc()?.format;
        let Some(twin) = format(named).filter(|&f| srgb_twin(own) == Some(f)) else {
            return Some((t.texture.clone(), own));
        };
        if t.twin.is_none() {
            let view = ViewDesc {
                format: twin,
                mips: (0, usize::MAX),
                slices: (0, usize::MAX),
            };
            match self.host.backend.create_texture_view(&t.texture, &view) {
                Ok(v) => t.twin = Some(Rc::new(v)),
                Err(e) => {
                    tracing::warn!(error = %e, ?own, view = ?twin, "no host view for a render target view: drawn in the texture's format");
                    return Some((t.texture.clone(), own));
                }
            }
        }
        t.twin.clone().map(|v| (v, twin))
    }

    /// How many times title texture `key`'s memory was detiled into its host texture.
    pub fn uploads_of(&self, key: usize) -> u64 {
        self.textures.get(&key).map_or(0, |t| t.uploads)
    }

    pub fn texture_released(&mut self, key: usize) {
        self.textures.remove(&key);
        self.pending.remove(&key);
        self.unloaded.remove(&key);
        self.hot_keys.retain(|&k| k != key);
        self.blank_keys.retain(|&k| k != key);
        watch(|w| {
            w.entries.remove(&key);
            w.dirty.remove(&key);
            w.seen.remove(&key);
            w.epoch.remove(&key);
        });
    }

    /// A view placed texture `key` at title `address` (in pool `pool`). The title has no object to
    /// release for it, so the texture another description placed at that address before goes
    /// now (guess: the title is done with it once it places another there), and every texture
    /// placed in a pool goes when the pool is released ([`Self::sync_dirty`]).
    pub fn texture_placed(&mut self, address: u64, key: usize, pool: usize) {
        if let Some((old, _)) = self.placed.insert(address, (key, pool))
            && old != key
        {
            self.host.forget_resource(old);
            self.texture_released(old);
        }
    }

    /// Releases the textures placed in pools the title released since the last call.
    fn release_placed(&mut self) {
        let gone = self.host.released_pools();
        if gone.is_empty() {
            return;
        }
        let dead: Vec<u64> = self
            .placed
            .iter()
            .filter(|(_, (_, pool))| gone.contains(pool))
            .map(|(&a, _)| a)
            .collect();
        for a in dead {
            let (key, _) = self.placed.remove(&a).expect("listed above");
            self.host.release_resource(key);
            self.texture_released(key);
        }
    }

    /// Brings the textures the host samples up to date with title memory: those whose memory
    /// changed since their last upload are detiled again.
    pub fn sync_textures(&mut self) {
        let keys: Vec<usize> = self
            .textures
            .iter()
            .filter(|(_, t)| !t.info.render_target())
            .map(|(&k, _)| k)
            .collect();
        self.sync_keys(keys);
    }

    /// What a submission does: the textures not uploaded yet, and those the scanner or hot probe
    /// found changed since.
    pub fn sync_dirty(&mut self) {
        self.release_placed();
        let mut dirty = watch(|w| std::mem::take(&mut w.dirty));
        for key in &dirty {
            // Missed by the sampled probe, so read it whole while it stays hot.
            if let Some(t) = self.textures.get_mut(key) {
                t.sampled_sees_writes = false;
            }
        }
        // Hot textures (a movie's planes, a glyph cache) are probed synchronously, round-robin within
        // a time budget so world streaming (thousands of blank textures) never stalls submissions;
        // the ones that changed lately first, then the blank ones.
        let started = std::time::Instant::now();
        let until = started + PROBE_BUDGET;
        probe_round(&mut self.textures, &mut self.hot_keys, &mut self.hot_cursor, until, false, &mut self.probe_buf, &mut dirty);
        // The blank ones get a budget of their own: a busy movie must not starve its next planes.
        let hot = std::time::Instant::now();
        let until = hot + PROBE_BUDGET;
        probe_round(&mut self.textures, &mut self.blank_keys, &mut self.blank_cursor, until, true, &mut self.probe_buf, &mut dirty);
        if env_set!("VICTORY_TRACE_TEXTURE_SYNC") {
            SyncCost {
                probe: [hot - started, hot.elapsed()],
                hot: self.hot_keys.len() as u64,
                ..Default::default()
            }
            .log();
        }
        let unloaded = std::mem::take(&mut self.unloaded);
        if unloaded.is_empty() && dirty.is_empty() {
            return;
        }
        let mut todo: Vec<usize> = unloaded.into_iter().collect();
        for key in dirty {
            if !todo.contains(&key) {
                todo.push(key);
            }
        }
        self.sync_keys(todo);
    }

    fn sync_keys(&mut self, keys: Vec<usize>) {
        let jobs: Vec<SyncJob> = keys
            .into_iter()
            .filter_map(|key| {
                let t = self.textures.get(&key)?;
                Some(SyncJob {
                    key,
                    memory: t.info.memory as usize,
                    size: t.info.size,
                })
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        // In-flight scanner rounds that started before this read discard their older hash.
        watch(|w| {
            for j in &jobs {
                if w.entries.contains_key(&j.key) {
                    *w.epoch.entry(j.key).or_default() += 1;
                }
            }
        });
        let prepared = prepare(&jobs);
        let Title {
            host,
            textures,
            hot_keys,
            blank_keys,
            stats,
            ..
        } = self;
        let started = std::time::Instant::now();
        let mut cost = SyncCost {
            batches: 1,
            prepare: prepared.took,
            ..Default::default()
        };
        let mut read = Vec::new();
        for r in prepared.ready {
            cost.textures += 1;
            cost.bytes += r.tiled.len() as u64;
            cost.read += r.cost[0];
            cost.hash += r.cost[1];
            let Some(t) = textures.get_mut(&r.key) else {
                continue;
            };
            if t.last == Some(r.hash) {
                cost.unchanged += 1;
                read.push((r.key, r.hash));
                continue;
            }
            cost.first += u64::from(t.last.is_none());
            let blank = r.tiled.iter().all(|&b| b == 0);
            cost.blank += u64::from(blank);
            if !t.info.render_target() {
                if blank && !t.blank {
                    blank_keys.push(r.key);
                } else if !blank && t.uploads > 0 {
                    // Written again after its first upload: hot.
                    if t.hot == 0 {
                        hot_keys.push(r.key);
                    }
                    t.hot = HOT;
                }
                t.blank = blank;
            }
            match upload(&host.backend, &t.texture, &t.info, &r.tiled) {
                Ok(()) => {
                    t.last = Some(r.hash);
                    t.uploads += 1;
                    stats.detiles += 1;
                }
                Err(e) => {
                    t.last = Some(r.hash);
                    stats.undetilable += 1;
                    tracing::warn!(texture = r.key, error = %e, "a title texture was not detiled");
                }
            }
            read.push((r.key, r.hash));
        }
        // What the host texture holds: the scanner does not report this content again.
        watch(|w| {
            for (key, hash) in read {
                if w.entries.contains_key(&key) {
                    *w.epoch.entry(key).or_default() += 1;
                    if w.seen.insert(key, hash) == Some(hash) {
                        w.dirty.remove(&key);
                    }
                }
            }
        });
        if env_set!("VICTORY_TRACE_TEXTURE_SYNC") {
            cost.upload = started.elapsed();
            cost.log();
        }
    }
}

/// A texture whose memory a submission reads: address and size, taken under the host's lock so
/// that [`prepare`] runs without it.
struct SyncJob {
    key: usize,
    memory: usize,
    size: usize,
}

/// What [`prepare`] made of one job.
struct Ready {
    key: usize,
    tiled: Vec<u8>,
    hash: blake3::Hash,
    /// Time reading and hashing.
    cost: [std::time::Duration; 2],
}

/// What [`prepare`] made of a batch of jobs, and how long it took.
struct Prepared {
    ready: Vec<Ready>,
    took: std::time::Duration,
}

/// Threads a submission's textures are read on (the submitting thread is one of them).
const SYNC_THREADS: usize = 6;

/// Reads and hashes the textures of `jobs`, in their order. This is the bulk of a texture sync and
/// needs nothing of the host, so it runs without the host's lock, on a few threads.
fn prepare(jobs: &[SyncJob]) -> Prepared {
    let started = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::with_capacity(jobs.len()));
    let work = || {
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(job) = jobs.get(i) else { break };
            let started = std::time::Instant::now();
            let tiled = read_memory(job.memory as *const u8, job.size);
            let read = started.elapsed();
            let hash = blake3::hash(&tiled);
            let hashed = started.elapsed();
            done.lock().unwrap_or_else(|e| e.into_inner()).push((
                i,
                Ready {
                    key: job.key,
                    tiled,
                    hash,
                    cost: [read, hashed - read],
                },
            ));
        }
    };
    std::thread::scope(|s| {
        for _ in 1..SYNC_THREADS.min(jobs.len()) {
            // Without the thread, the others (this one at least) read its share.
            let _ = std::thread::Builder::new().name("victory texture read".into()).spawn_scoped(s, &work);
        }
        work();
    });
    let mut done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    done.sort_by_key(|&(i, _)| i);
    Prepared {
        ready: done.into_iter().map(|(_, r)| r).collect(),
        took: started.elapsed(),
    }
}

/// What syncing textures cost: logged with `VICTORY_TRACE_TEXTURE_SYNC=1`, summed over each second.
#[derive(Default)]
struct SyncCost {
    batches: u64,
    textures: u64,
    /// Never uploaded before (a new texture, or a render target's memory written for the first time).
    first: u64,
    /// Read and hashed, and what the host texture holds already.
    unchanged: u64,
    /// All zeros (detiled and uploaded all the same).
    blank: u64,
    bytes: u64,
    /// Hot textures at a submission (the last of the second is logged).
    hot: u64,
    /// Under the host's lock: probing hot textures and blank ones, and uploading.
    probe: [std::time::Duration; 2],
    upload: std::time::Duration,
    /// What the reading took the submission, without the host's lock.
    prepare: std::time::Duration,
    /// On the reading threads, summed: reading title memory, hashing it.
    read: std::time::Duration,
    hash: std::time::Duration,
}

impl SyncCost {
    /// Counts the trace line prints, in the order of its fields (test pins them).
    fn counts(&self) -> [u64; 12] {
        let us = |d: std::time::Duration| d.as_micros() as u64;
        [
            self.batches,
            self.textures,
            self.first,
            self.unchanged,
            self.blank,
            self.bytes,
            us(self.probe[0]),
            us(self.probe[1]),
            us(self.upload),
            us(self.prepare),
            us(self.read),
            us(self.hash),
        ]
    }

    fn log(self) {
        static SUM: std::sync::Mutex<Option<(std::time::Instant, [u64; 12])>> = std::sync::Mutex::new(None);
        let mut sum = SUM.lock().unwrap_or_else(|e| e.into_inner());
        let (since, s) = sum.get_or_insert_with(|| (std::time::Instant::now(), [0; 12]));
        s.iter_mut().zip(self.counts()).for_each(|(s, a)| *s += a);
        static HOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if self.hot > 0 {
            HOT.store(self.hot, std::sync::atomic::Ordering::Relaxed);
        }
        if since.elapsed().as_secs() >= 1 {
            let hot = HOT.swap(0, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(
                "texture sync in the last {:.1} s: {} batches, {} textures ({} for the first time, {} unchanged, {} blank), {} MiB; under the lock: probes of {} hot textures {} ms, of blank ones {} ms, uploads {} ms; off it: {} ms (on its threads: read {} ms, hash {} ms)",
                since.elapsed().as_secs_f32(),
                s[0],
                s[1],
                s[2],
                s[3],
                s[4],
                s[5] >> 20,
                hot,
                s[6] / 1000,
                s[7] / 1000,
                s[8] / 1000,
                s[9] / 1000,
                s[10] / 1000,
                s[11] / 1000,
            );
            *sum = None;
        }
    }
}

/// The textures of a title host, by title resource key.
pub type Textures<B> = HashMap<usize, Tracked<B>>;

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// Every mip, array slice and depth slice goes up and comes back where it was: 1D, 2D and 3D,
    /// element sizes 1 to 8, the shapes a world run names (#46).
    #[test]
    fn download_undoes_upload_for_every_mip_and_slice() {
        use victory_formats::texture::{Desc, Swizzle};
        let Ok(metal) = victory_metal::metal::Metal::new() else { return };
        use Dimension::{Tex1d, Tex2d, Tex3d};
        // (dimension, DXGI format, element bytes, width, height, depth or layers, mips)
        let shapes = [
            (Tex1d, 28, 4, 256, 1, 1, 1),
            (Tex2d, 61, 1, 128, 64, 1, 5),
            (Tex2d, 10, 8, 256, 256, 1, 9),
            (Tex2d, 41, 4, 64, 64, 4, 6),
            (Tex3d, 41, 4, 256, 256, 16, 1),
            (Tex3d, 17, 8, 64, 64, 64, 1),
            (Tex3d, 28, 4, 32, 32, 32, 6),
        ];
        let mut ran = 0;
        for (dimension, format, element_bytes, width, height, depth, mips) in shapes {
            for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D_X] {
                let what = format!("{dimension:?} {format} {width}x{height}x{depth} mips {mips} {swizzle:?}");
                let desc = Desc { dimension, width, height, depth, mips, element_bytes, block: 1, samples: 1, swizzle };
                // Not every mode exists for every shape.
                let Ok(layout) = Layout::new(&desc) else { continue };
                let mut want = vec![0u8; layout.size as usize];
                let slices = if dimension == Tex3d { 1 } else { layout.slices };
                let tiled = (0..layout.mips.len() as u32).all(|mip| {
                    let m = &layout.mips[mip as usize];
                    let row = (m.width * element_bytes) as usize;
                    let pitch = row * m.height as usize;
                    (0..slices).all(|slice| {
                        let n = pitch * layout.subresource_depth(mip).max(1) as usize;
                        let linear: Vec<u8> = (0..n).map(|i| (i % 251) as u8 ^ (mip * 37 + slice * 11) as u8).collect();
                        layout.tile(&mut want, mip, slice, &linear, row, pitch).is_ok()
                    })
                });
                if !tiled {
                    continue;
                }
                let info = TextureInfo {
                    dimension,
                    format,
                    width,
                    height,
                    depth_or_layers: depth,
                    flags: UNORDERED_ACCESS,
                    size: want.len(),
                    layout,
                    memory: std::ptr::null(),
                };
                let tex = metal.create_texture(&info.desc().unwrap()).unwrap();
                upload(&metal, &tex, &info, &want).unwrap();
                let mut got = vec![0u8; want.len()];
                download(&metal, &tex, &info, &mut got).unwrap();
                let at = got.iter().zip(&want).position(|(a, b)| a != b);
                assert!(at.is_none(), "{what}: differs first at byte {at:?}");
                eprintln!("round trip: {what}");
                ran += 1;
            }
        }
        // Linear at least, for each shape.
        assert!(ran >= shapes.len(), "{ran}");
    }

    #[test]
    fn from_host_undoes_to_host() {
        let title: Vec<u8> = (0..=255).collect();
        for format in [28, 115] {
            let mut texels = title.clone();
            to_host(format, &mut texels);
            from_host(format, &mut texels);
            assert_eq!(texels, title, "{format}");
        }
    }

    #[test]
    fn probe_hash_detects_writes_in_sampled_and_whole_modes() {
        let mut mem = vec![0u8; 16 * 4096];
        let mut scratch = Vec::new();
        let h0_sampled = probe_hash(mem.as_ptr() as usize, mem.len(), false, &mut scratch);
        let h0_whole = probe_hash(mem.as_ptr() as usize, mem.len(), true, &mut scratch);
        // Flip a byte in the first sampled window.
        mem[42] = 0xAB;
        let h1_sampled = probe_hash(mem.as_ptr() as usize, mem.len(), false, &mut scratch);
        let h1_whole = probe_hash(mem.as_ptr() as usize, mem.len(), true, &mut scratch);
        assert_ne!(h0_sampled, h1_sampled);
        assert_ne!(h0_whole, h1_whole);
        // Flip a byte outside sampled windows: whole mode catches it.
        mem[42] = 0;
        mem[1000] = 0xCD;
        assert_ne!(h0_whole, probe_hash(mem.as_ptr() as usize, mem.len(), true, &mut scratch));
    }

    #[test]
    fn prepare_reads_and_hashes_jobs_in_key_order() {
        let a = [1u8; 16];
        let b = [2u8; 32];
        let c = [3u8; 8];
        let jobs = [
            SyncJob { key: 10, memory: a.as_ptr() as usize, size: a.len() },
            SyncJob { key: 20, memory: b.as_ptr() as usize, size: b.len() },
            SyncJob { key: 30, memory: c.as_ptr() as usize, size: c.len() },
        ];
        let prepared = prepare(&jobs);
        let ready = &prepared.ready;
        assert_eq!(ready.len(), 3);
        assert_eq!(ready[0].key, 10);
        assert_eq!(ready[0].hash, blake3::hash(&a));
        assert_eq!(ready[0].tiled, a);
        assert_eq!(ready[1].key, 20);
        assert_eq!(ready[1].hash, blake3::hash(&b));
        assert_eq!(ready[2].key, 30);
        assert_eq!(ready[2].hash, blake3::hash(&c));
    }

    /// The trace line's counts are the SyncCost fields in order (values in the test).
    #[test]
    fn texture_sync_trace_counts_match_the_fields_the_line_prints() {
        let cost = SyncCost {
            batches: 2,
            textures: 5,
            first: 1,
            unchanged: 2,
            blank: 1,
            bytes: 3 << 20,
            hot: 7,
            probe: [
                std::time::Duration::from_millis(4),
                std::time::Duration::from_millis(6),
            ],
            upload: std::time::Duration::from_millis(8),
            prepare: std::time::Duration::from_millis(10),
            read: std::time::Duration::from_millis(3),
            hash: std::time::Duration::from_millis(9),
        };
        let c = cost.counts();
        assert_eq!(c[0], 2, "batches");
        assert_eq!(c[1], 5, "textures");
        assert_eq!(c[2], 1, "first");
        assert_eq!(c[3], 2, "unchanged");
        assert_eq!(c[4], 1, "blank");
        assert_eq!(c[5] >> 20, 3, "MiB");
        assert_eq!(c[6] / 1000, 4, "hot probe ms");
        assert_eq!(c[7] / 1000, 6, "blank probe ms");
        assert_eq!(c[8] / 1000, 8, "upload ms");
        assert_eq!(c[9] / 1000, 10, "prepare ms");
        assert_eq!(c[10] / 1000, 3, "read ms");
        assert_eq!(c[11] / 1000, 9, "hash ms");
    }

    /// Past the probe deadline the round still takes [`MIN_SYNC_HOT`] probes, then stops (values in
    /// the test: `MIN_SYNC_HOT + 8` hot textures, an already-elapsed deadline).
    #[test]
    fn probe_round_stops_at_its_budget_after_the_minimum() {
        use victory_formats::texture::{Desc, Swizzle};

        let Ok(metal) = victory_metal::metal::Metal::new() else { return };
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 4,
            height: 4,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let tex = Rc::new(
            metal
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
                .unwrap(),
        );
        let mem = [0x42u8; 256];
        let n = MIN_SYNC_HOT + 8;
        let mut textures: Textures<victory_metal::metal::Metal> = (0..n)
            .map(|k| {
                (
                    k,
                    Tracked {
                        texture: tex.clone(),
                        info: TextureInfo {
                            dimension: Dimension::Tex2d,
                            format: 28,
                            width: 4,
                            height: 4,
                            depth_or_layers: 1,
                            flags: 0,
                            layout: layout.clone(),
                            memory: mem.as_ptr(),
                            size: mem.len(),
                        },
                        last: Some(blake3::hash(&mem)),
                        uploads: 2,
                        hot: HOT,
                        probe: None,
                        sampled_sees_writes: false,
                        skipped: 0,
                        blank: false,
                        twin: None,
                    },
                )
            })
            .collect();
        let mut keys: Vec<usize> = (0..n).collect();
        let mut cursor = 0usize;
        let mut scratch = Vec::new();
        let mut dirty = std::collections::HashSet::new();
        let until = std::time::Instant::now();
        probe_round(&mut textures, &mut keys, &mut cursor, until, false, &mut scratch, &mut dirty);
        let probed = textures.values().filter(|t| t.probe.is_some()).count();
        assert_eq!(probed, MIN_SYNC_HOT, "budgeted round takes its minimum then stops");
        assert_eq!(keys.len(), n, "unchanged hot textures stay for the next submission");
    }

    /// A round stops once it has spent the byte budget and the next round resumes at the next key
    /// (values in the test: three 4-byte textures, budget of 8 bytes).
    #[test]
    fn scanner_stops_at_the_byte_budget_and_resumes_at_the_next_key() {
        let a = [1u8; 4];
        let b = [2u8; 4];
        let c = [3u8; 4];
        let entry = |bytes: &[u8]| (bytes.as_ptr() as usize, bytes.len(), false);
        let watched = Watched::new(Some(Watch {
            entries: [(1, entry(&a)), (2, entry(&b)), (3, entry(&c))].into(),
            dirty: Default::default(),
            seen: Default::default(),
            epoch: Default::default(),
        }));
        let mut buf = [0u8; 64];
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        const BUDGET: usize = 8;

        scan_round_within(&watched, &mut buf, BUDGET, &cursor);
        let seen = watch_in(&watched, |w| w.seen.clone());
        assert_eq!(seen.len(), 2, "first round hashes two 4-byte textures under an 8-byte budget");
        assert!(seen.contains_key(&1) && seen.contains_key(&2));
        assert!(!seen.contains_key(&3));
        assert_eq!(cursor.load(std::sync::atomic::Ordering::Relaxed), 2);
        let dirty = watch_in(&watched, |w| std::mem::take(&mut w.dirty));
        assert_eq!(dirty, [1, 2].into());

        scan_round_within(&watched, &mut buf, BUDGET, &cursor);
        assert!(watch_in(&watched, |w| w.seen.contains_key(&3)), "second round resumes at key 3");
        let dirty = watch_in(&watched, |w| std::mem::take(&mut w.dirty));
        assert_eq!(dirty, [3].into(), "only the new key is dirty; key 1 rehashed unchanged");
    }

    /// A submission that already hashed a watched texture seeds `Watch::seen`, so the scanner's
    /// next round does not mark it dirty again (the load's TRACE `unchanged` / off-lock hash).
    #[test]
    fn submission_seen_stops_the_scanner_reporting_the_same_content() {
        let bytes = [9u8; 16];
        let entry = (bytes.as_ptr() as usize, bytes.len(), false);
        let hash = blake3::hash(&bytes);
        let watched = Watched::new(Some(Watch {
            entries: [(1, entry)].into(),
            dirty: Default::default(),
            seen: Default::default(),
            epoch: Default::default(),
        }));
        let mut buf = [0u8; 64];
        let cursor = std::sync::atomic::AtomicUsize::new(0);

        // What sync_keys writes after prepare: the host texture holds `hash`.
        watch_in(&watched, |w| {
            *w.epoch.entry(1).or_default() += 1;
            w.seen.insert(1, hash);
        });
        scan_round_within(&watched, &mut buf, SCAN_BUDGET, &cursor);
        let dirty = watch_in(&watched, |w| std::mem::take(&mut w.dirty));
        assert!(dirty.is_empty(), "scanner must not re-report content a submission already held");

        // A real write after that is still reported.
        let mut rewritten = bytes;
        rewritten[0] = 0xAB;
        let entry = (rewritten.as_ptr() as usize, rewritten.len(), false);
        watch_in(&watched, |w| {
            w.entries.insert(1, entry);
        });
        scan_round_within(&watched, &mut buf, SCAN_BUDGET, &cursor);
        let dirty = watch_in(&watched, |w| std::mem::take(&mut w.dirty));
        assert_eq!(dirty, [1].into(), "a write after the submission's sight is dirty");
    }
}
