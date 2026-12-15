//! `BAREMETAL_TRACE_IC[=<every>]`: what `CS_IrradianceCache_ShadeVerify` (`5a51983c7d66607b`) sees
//! when it decides whether a scheduled probe is shaded (raises counter 18), checked one condition
//! at a time. Diagnostic only; off, each compute dispatch pays one load of a `OnceLock`.
//!
//! In one frame of every `<every>` (16) frames that run the program, right after its dispatch and
//! after `CS_IrradianceCache_GatherCopy` (`c519f7a7946e3702`), the host copies on the GPU, in queue
//! order, the first 64 KiB of the views the program's conditions read into a texture of its own:
//! the counter buffer (counters 13-20), the scheduled list, the shade list and the "shaded" marks
//! it writes, its two constant buffers, the ray records GatherCopy copies from, and the exposure
//! image. Two presents later (the GPU is done with that frame) it reads them back, reads the
//! probes' records and ray records in title memory (they persist), and logs one line a frame:
//! `BAREMETAL_TRACE_IC verify ...` and `BAREMETAL_TRACE_IC gathercopy ...`.
//!
//! What ShadeVerify does (read from its machine code): one lane a scheduled probe (lane <
//! counter 19). The item `(x, y)` (entry 0 of the table in s5) names record A (entry 22 of the
//! table in s4, element x) and record B (entry 2, element y); both must not be `0xffffffff`, with
//! bit 29 clear, and the dword at +0x54 of the constant buffer (entry 18 of s5) must be >= 0. Then
//! it re-shades one random ray of the probe's 64 from its record (entry 7 of s5, 6 elements a ray,
//! at `((B & 0x1ffff) << 6 | ray) * 6`) and compares the change in luminance, times the exposure
//! (entry 59 of s4, a 1x1 image), with the threshold at +0x21c. A lane that passes adds to counter
//! 18 (wave-aggregated `buffer_atomic_add`), writes its item to the shade list (entry 14 of s5, at
//! the counter's old value plus its rank) and `0xffffffff` to entry 13 of s5 at its lane.

use super::glue::{MetalList, MetalTitle};
use super::host::EntryView;
use super::list::ComputePso;
use crate::object::This;
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc};
use baremetal_metal::metal::Metal;

type Texture = <Metal as ResourceBackend>::Texture;
/// Named views of a table.
type Views = Vec<(&'static str, Option<EntryView>)>;
/// Named copies read back, as dwords.
type Got = Vec<(&'static str, Vec<u32>)>;

const VERIFY: &str = "5a51983c";
const GATHER_COPY: &str = "c519f7a7";
/// Words a region copies at most (one row of the snapshot texture: 64 KiB).
pub(crate) const ROW_WORDS: usize = 16384;
/// What the snapshot texture holds before the copies land.
pub(crate) const UNWRITTEN: u32 = 0xA5A5_A5A5;
/// Lines logged at most.
const MAX_LINES: u64 = 400;

/// `BAREMETAL_TRACE_IC`: off (`None`), or one frame of every this many.
fn every() -> Option<u64> {
    static EVERY: OnceLock<Option<u64>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let v = std::env::var("BAREMETAL_TRACE_IC").ok()?;
        if v == "0" || v.is_empty() {
            return None;
        }
        Some(v.parse().ok().filter(|&n| n > 0).unwrap_or(16))
    })
}

/// This trace or `bvh_copy_trace` (#496), which runs from these hooks.
pub(super) fn is_enabled() -> bool {
    every().is_some() || super::bvh_copy_trace::is_enabled()
}

/// A view copied on the GPU into row `row` of the snapshot texture: `skip` bytes from the row's
/// start (the copy starts at the 16-byte unit below the view) up to `len` bytes.
#[derive(Clone)]
pub(crate) struct Region {
    pub(crate) what: &'static str,
    pub(crate) view: EntryView,
    pub(crate) skip: usize,
    pub(crate) len: usize,
}

struct Snap {
    kind: &'static str,
    /// Presents counted when it was taken.
    frame: u64,
    seq: u64,
    tex: Rc<Texture>,
    rows: Vec<Option<Region>>,
    /// Views read in title memory at the readback (records that persist).
    views: Vec<(&'static str, Option<EntryView>)>,
    /// The exposure image: its copy and DXGI format.
    exposure: Option<(Rc<Texture>, u32, usize)>,
}

struct State {
    snaps: Vec<Snap>,
    /// Frames with a ShadeVerify dispatch seen, and the frame (present count) of the last one.
    frames_with: u64,
    last_frame: u64,
    /// Whether this frame is sampled.
    sampling: bool,
    /// The counter buffer, shade list and marks ShadeVerify bound last (for GatherCopy's copies,
    /// the state before ShadeVerify runs).
    verify_views: Vec<(&'static str, EntryView)>,
}

// SAFETY: only touched while the title is held (`with_title`), like the title's own `Rc`s.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State { snaps: Vec::new(), frames_with: 0, last_frame: u64::MAX, sampling: false, verify_views: Vec::new() });
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static SEQ: AtomicU64 = AtomicU64::new(0);
static LINES: AtomicU64 = AtomicU64::new(0);

/// The root parameter whose table the program finds in user SGPR `sgpr`.
pub(super) fn table_slot(pso: &ComputePso<Metal>, sgpr: u32) -> Option<usize> {
    let b = pso.binding.as_ref()?;
    b.user_data
        .iter()
        .find(|u| u.index == sgpr && u.root == baremetal_shader::RootType::Table)
        .map(|u| usize::from(u.slot))
}

/// Right after a compute dispatch on `l` (its pipeline `pso`).
pub(super) fn after(t: &mut MetalTitle, l: &mut MetalList, pso: &ComputePso<Metal>) {
    super::bvh_copy_trace::after(t, l);
    let Some(every) = every() else { return };
    let Some((stages, _)) = crate::pipeline::native_stages(l.pipeline as This) else { return };
    let Some(hash) = stages.first().map(|(_, s)| s.hash.clone()) else { return };
    let kind = if hash.starts_with(VERIFY) {
        "verify"
    } else if hash.starts_with(GATHER_COPY) {
        "gathercopy"
    } else {
        return;
    };
    let frame = PRESENTS.load(Ordering::Relaxed);
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // GatherCopy runs before ShadeVerify in a frame: a frame is sampled from its first of either.
    if st.last_frame != frame {
        st.last_frame = frame;
        st.sampling = st.frames_with.is_multiple_of(every) && LINES.load(Ordering::Relaxed) < MAX_LINES;
        st.frames_with += 1;
    }
    if !st.sampling || st.snaps.len() >= 16 {
        return;
    }
    let (Some(s4), Some(s5)) = (table_slot(pso, 4), table_slot(pso, 5)) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(kind, binding = ?pso.binding.as_ref().map(|b| &b.user_data), "BAREMETAL_TRACE_IC: no tables in user SGPRs 4 and 5");
        });
        return;
    };
    let root = l.list.compute_args();
    let at = |slot: usize, entry: u64| t.host.entry_view(root, slot, entry);
    let (copies, views, exposure): (Views, Views, Option<EntryView>) = if kind == "verify" {
        let counters = at(s5, 15);
        let marks = at(s5, 13);
        let shade = at(s5, 14);
        st.verify_views = [("counters", &counters), ("marks", &marks), ("shade", &shade)]
            .into_iter()
            .filter_map(|(w, v)| v.clone().map(|v| (w, v)))
            .collect();
        (
            vec![("counters", counters), ("list", at(s5, 0)), ("shade", shade), ("marks", marks), ("cb", at(s5, 18)), ("cb4_17", at(s4, 17)), ("cb4_20", at(s4, 20))],
            vec![("rays", at(s5, 7)), ("recA", at(s4, 22)), ("recB", at(s4, 2)), ("atlas", at(s5, 10))],
            at(s4, 59),
        )
    } else {
        let mut c: Vec<(&'static str, Option<EntryView>)> = vec![("list", at(s5, 0)), ("src", at(s5, 2))];
        c.extend(st.verify_views.iter().map(|(w, v)| (*w, Some(v.clone()))));
        (c, vec![("src", at(s5, 2)), ("dst", at(s5, 7))], None)
    };
    let mut desc = TextureDesc::d2(Format::R32Uint, ROW_WORDS, copies.len().max(1));
    desc.mips = 1;
    let Ok(tex) = t.host.texture(&desc) else { return };
    let fill: Vec<u8> = std::iter::repeat_n(UNWRITTEN.to_le_bytes(), ROW_WORDS * copies.len().max(1)).flatten().collect();
    t.host.backend.upload_texture(&tex, 0, 0, &fill, ROW_WORDS * 4, fill.len());
    let mut rows = Vec::new();
    for (row, (what, v)) in copies.into_iter().enumerate() {
        rows.push(v.and_then(|v| copy_view(&mut l.list, &tex, row, what, v)));
    }
    let exposure = exposure.and_then(|e| match e {
        EntryView::Image(key) => {
            // `key` may be a placed view's key, not a resource object: ask the host, never the object.
            let src = t.texture_of(key)?;
            let info = t.info_of(key)?.clone();
            let mut d = info.desc()?;
            d.mips = 1;
            d.depth_or_layers = 1;
            d.dim = baremetal_backend::resources::TexDim::D2;
            let (w, h) = (info.width.clamp(1, 4) as usize, info.height.clamp(1, 4) as usize);
            d.width = w;
            d.height = h;
            let bytes = d.format.block().1;
            let copy = t.host.texture(&d).ok()?;
            l.list.copy_texture_region(&src, 0, 0, [0; 3], [w, h, 1], &copy, 0, 0, [0; 3]);
            Some((copy, info.format, bytes))
        }
        _ => None,
    });
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    st.snaps.push(Snap { kind, frame, seq, tex, rows, views, exposure });
}

/// At each present: read back the snapshots the GPU is done with (two presents ago) and log them.
pub(super) fn present(t: &mut MetalTitle) {
    super::bvh_copy_trace::present(t);
    if every().is_none() {
        return;
    }
    let frame = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (done, keep): (Vec<Snap>, Vec<Snap>) = std::mem::take(&mut st.snaps).into_iter().partition(|s| s.frame + 2 <= frame);
    st.snaps = keep;
    drop(st);
    // The GatherCopy snapshot of a frame gives ShadeVerify's state before it ran.
    let mut before: Option<(u64, Got)> = None;
    for s in done {
        let rows = s.rows.len().max(1);
        let mut raw = vec![0u8; ROW_WORDS * 4 * rows];
        let n = raw.len();
        t.host.backend.read_texture(&s.tex, 0, 0, &mut raw, ROW_WORDS * 4, n);
        let mut got: Vec<(&'static str, Vec<u32>)> = Vec::new();
        let mut missing = Vec::new();
        for (row, r) in s.rows.iter().enumerate() {
            let Some(r) = r else { continue };
            let (words, landed) = view_words(&raw, row, r);
            if !landed {
                missing.push(r.what);
            }
            got.push((r.what, words));
        }
        let views: Vec<String> = s
            .rows
            .iter()
            .flatten()
            .map(|r| (r.what, Some(r.view.clone())))
            .chain(s.views.iter().cloned())
            .map(|(w, v)| match v {
                Some(EntryView::Buffer { addr, size, element, format }) => format!("{w}@{addr:#x}+{size:#x}/e{element}{}", format.map(|f| format!(":{f:?}")).unwrap_or_default()),
                Some(EntryView::Image(k)) => format!("{w}=img{k:#x}"),
                None => format!("{w}=none"),
            })
            .collect();
        let line = if s.kind == "verify" {
            verify_line(&s, &got, before.as_ref().filter(|(f, _)| *f == s.frame).map(|(_, b)| b.as_slice()), t)
        } else {
            let l = gather_line(&s, &got);
            before = Some((s.frame, got.clone()));
            l
        };
        if LINES.fetch_add(1, Ordering::Relaxed) < MAX_LINES {
            eprintln!(
                "BAREMETAL_TRACE_IC {} frame={} seq={} {line} not_landed={missing:?} views=[{}]",
                s.kind,
                s.frame,
                s.seq,
                views.join(" ")
            );
        }
    }
}

/// Copies the first 64 KiB of buffer view `view` into row `row` of `tex` (an `R32Uint` texture
/// [`ROW_WORDS`] wide), from the 16-byte unit below its first element, on `list` in queue order.
pub(crate) fn copy_view(list: &mut super::list::NativeList<Metal>, tex: &Rc<Texture>, row: usize, what: &'static str, view: EntryView) -> Option<Region> {
    let EntryView::Buffer { addr, size, .. } = view else { return None };
    if size == 0 {
        return None;
    }
    let start = addr & !15;
    let skip = (addr - start) as usize;
    let len = ((size as usize + skip).min(ROW_WORDS * 4) + 15) & !15;
    list.copy_buffer_to_texture(start, len, len, len, [len / 4, 1, 1], tex, 0, 0, [0, row, 0]);
    Some(Region { what, view, skip, len })
}

/// The dwords of the view region `r` copied into row `row` of the texture read back as `raw`
/// (from the view's first element), and whether the copy landed (not all the fill).
pub(crate) fn view_words(raw: &[u8], row: usize, r: &Region) -> (Vec<u32>, bool) {
    let bytes = &raw[row * ROW_WORDS * 4..][..r.len];
    let landed = !bytes.as_chunks::<4>().0.iter().all(|w| u32::from_le_bytes(*w) == UNWRITTEN);
    let words = bytes[r.skip..]
        .chunks(4)
        .map(|w| {
            let mut b = [0u8; 4];
            b[..w.len()].copy_from_slice(w);
            u32::from_le_bytes(b)
        })
        .collect();
    (words, landed)
}

fn region<'a>(got: &'a [(&'static str, Vec<u32>)], what: &str) -> Option<&'a [u32]> {
    got.iter().find(|(w, _)| *w == what).map(|(_, v)| v.as_slice())
}

/// Element `i` of buffer view `v` in title memory (its first dword for wider elements).
fn element(v: &EntryView, i: u64) -> Option<u32> {
    let EntryView::Buffer { addr, size, element, .. } = *v else { return None };
    let e = u64::from(element);
    if (i + 1) * e > u64::from(size) {
        return None;
    }
    let n = e.min(4) as usize;
    let b = super::textures::read_memory((addr + i * e) as *const u8, n);
    let mut w = [0u8; 4];
    w[..n].copy_from_slice(&b[..n]);
    Some(u32::from_le_bytes(w))
}

/// Element `i` of a view copied as dwords (`element` bytes each).
fn copied(words: &[u32], element: u32, i: usize) -> Option<u32> {
    let bytes = element.max(1) as usize;
    let at = i * bytes;
    let word = words.get(at / 4)?;
    Some(match bytes {
        1 => word >> (8 * (at % 4)) & 0xff,
        2 => word >> (8 * (at % 4)) & 0xffff,
        _ => *word,
    })
}

fn element_of(s: &Snap, what: &str) -> u32 {
    s.rows.iter().flatten().find(|r| r.what == what).map_or(4, |r| match r.view {
        EntryView::Buffer { element, .. } => element,
        EntryView::Image(_) => 4,
    })
}

fn view_of<'a>(s: &'a Snap, what: &str) -> Option<&'a EntryView> {
    s.views.iter().find(|(w, _)| *w == what).and_then(|(_, v)| v.as_ref())
}

/// How many of the 64 ray records of probe `p` (6 elements each, from element `p * 384`) are all
/// zero, have bit 0 of element 0 set, or are otherwise non-zero.
fn rays(v: &EntryView, p: u64) -> [u32; 3] {
    let mut n = [0; 3];
    for r in 0..64 {
        let e: Vec<u32> = (0..6).map(|k| element(v, (p * 64 + r) * 6 + k).unwrap_or(0)).collect();
        if e.iter().all(|&x| x == 0) {
            n[0] += 1;
        } else if e[0] & 1 != 0 {
            n[1] += 1;
        } else {
            n[2] += 1;
        }
    }
    n
}

fn verify_line(s: &Snap, got: &[(&'static str, Vec<u32>)], before: Option<&[(&'static str, Vec<u32>)]>, t: &mut MetalTitle) -> String {
    let counters = region(got, "counters").unwrap_or(&[]);
    let c = |i: usize| counters.get(i).copied();
    let c18_before = before.and_then(|b| region(b, "counters")).and_then(|w| w.get(18).copied());
    let cb = region(got, "cb").unwrap_or(&[]);
    let cbw = |at: usize| cb.get(at / 4).copied().unwrap_or(0);
    let flags = cbw(0x54) as i32;
    let threshold = f32::from_bits(cbw(0x21c));
    let cb17 = region(got, "cb4_17").unwrap_or(&[]);
    let scale = f32::from_bits(cb17.get(2).copied().unwrap_or(0));
    let list = region(got, "list").unwrap_or(&[]);
    let list_e = element_of(s, "list");
    let n19 = c(19).unwrap_or(0).min(256) as usize;
    let (rec_a, rec_b, ray_view) = (view_of(s, "recA"), view_of(s, "recB"), view_of(s, "rays"));
    let (mut a_ff, mut b_ff, mut bit29, mut valid, mut no_rec) = (0, 0, 0, 0, 0);
    let (mut rays_b, mut rays_a) = ([0u32; 3], [0u32; 3]);
    let mut sample = Vec::new();
    for i in 0..n19 {
        // An item is two dwords (x, y).
        let (x, y) = if list_e >= 8 { (list.get(i * list_e as usize / 4).copied(), list.get(i * list_e as usize / 4 + 1).copied()) } else { (list.get(2 * i).copied(), list.get(2 * i + 1).copied()) };
        let (Some(x), Some(y)) = (x, y) else { continue };
        let a = rec_a.and_then(|v| element(v, u64::from(x)));
        let b = rec_b.and_then(|v| element(v, u64::from(y)));
        let (Some(a), Some(b)) = (a, b) else {
            no_rec += 1;
            continue;
        };
        a_ff += u32::from(a == u32::MAX);
        b_ff += u32::from(b == u32::MAX);
        let ok = a != u32::MAX && b != u32::MAX && (a | b) & 0x2000_0000 == 0;
        bit29 += u32::from(a != u32::MAX && b != u32::MAX && (a | b) & 0x2000_0000 != 0);
        if sample.len() < 4 {
            sample.push(format!("({x:#x},{y:#x})->A{a:#x}/B{b:#x}"));
        }
        if !ok {
            continue;
        }
        valid += 1;
        if let Some(v) = ray_view {
            let rb = rays(v, u64::from(b & 0x1_ffff));
            let ra = rays(v, u64::from(a & 0x1_ffff));
            (0..3).for_each(|k| {
                rays_b[k] += rb[k];
                rays_a[k] += ra[k];
            });
        }
    }
    let marks = region(got, "marks").unwrap_or(&[]);
    let marks_e = element_of(s, "marks").max(4) as usize / 4;
    let marked = (0..n19).filter(|&i| marks.get(i * marks_e) == Some(&u32::MAX)).count();
    let marked_before = before.and_then(|b| region(b, "marks")).map(|m| (0..n19).filter(|&i| m.get(i * marks_e) == Some(&u32::MAX)).count());
    let shade = region(got, "shade").unwrap_or(&[]);
    let shade_e = element_of(s, "shade").max(4) as usize / 4;
    let shade_head: Vec<String> = (0..4).filter_map(|i| shade.get(i * shade_e)).map(|w| format!("{w:#x}")).collect();
    let exposure = s.exposure.as_ref().map(|(tex, format, bytes)| {
        let mut px = vec![0u8; bytes * 16];
        let n = px.len();
        t.host.backend.read_texture(tex, 0, 0, &mut px, bytes * 4, n);
        let first = &px[..*bytes];
        let v = match (*format, *bytes) {
            // R32_FLOAT, R32G32B32A32_FLOAT, R32G32_FLOAT: the first channel.
            (41 | 2 | 16, _) => format!("{}", f32::from_le_bytes(first[..4].try_into().unwrap())),
            (54 | 10 | 34, _) => format!("{}", half(u16::from_le_bytes([first[0], first[1]]))),
            _ => format!("{first:02x?}"),
        };
        format!("{v}(f{format})")
    });
    format!(
        "c19={:?} c18={:?} c18_before={c18_before:?} c13={:?} c14={:?} c15={:?} c20={:?} items={n19} no_record={no_rec} A_ff={a_ff} B_ff={b_ff} bit29={bit29} valid={valid} rays_by_B[zero,bit0,other]={rays_b:?} rays_by_A={rays_a:?} cb54={flags:#x}({}) cb21c={threshold} cb4_17_8={scale} cb14={} exposure={exposure:?} marked={marked} marked_before={marked_before:?} shade_head={shade_head:?} sample={sample:?}",
        c(19),
        c(18),
        c(13),
        c(14),
        c(15),
        c(20),
        if flags >= 0 { "ok" } else { "NEG: skips all" },
        cbw(0x14)
    )
}

fn gather_line(s: &Snap, got: &[(&'static str, Vec<u32>)]) -> String {
    let list = region(got, "list").unwrap_or(&[]);
    let src_words = region(got, "src").unwrap_or(&[]);
    let src_e = element_of(s, "src");
    let (src, dst) = (view_of(s, "src"), view_of(s, "dst"));
    // The first 16 items: their source rays (as the GPU left them right after the copy, from the
    // snapshot when they fall in it) and their copies in title memory now.
    let (mut src_zero, mut src_hit, mut equal, mut dst_zero, mut n) = (0, 0, 0, 0, 0);
    for i in 0..16 {
        let (Some(&x), Some(&y)) = (list.get(2 * i), list.get(2 * i + 1)) else { break };
        if x == 0 && y == 0 && i > 0 {
            break;
        }
        n += 1;
        for r in 0..64u64 {
            let s_at = |k: u64| (u64::from(y) * 64 + r) * 6 + k;
            let se: Vec<u32> = (0..6).map(|k| copied(src_words, src_e, s_at(k) as usize).or_else(|| src.and_then(|v| element(v, s_at(k)))).unwrap_or(0)).collect();
            let de: Vec<u32> = (0..6).map(|k| dst.and_then(|v| element(v, (u64::from(x) * 64 + r) * 6 + k)).unwrap_or(0)).collect();
            src_zero += u32::from(se.iter().all(|&v| v == 0));
            src_hit += u32::from(se[0] & 1 != 0);
            dst_zero += u32::from(de.iter().all(|&v| v == 0));
            equal += u32::from(se == de);
        }
    }
    let counters = region(got, "counters").unwrap_or(&[]);
    format!(
        "items={n} list_head={:x?} rays: src_zero={src_zero} src_bit0={src_hit} dst_zero={dst_zero} src_eq_dst={equal} of {} counters_before[18,19]={:?}",
        &list[..list.len().min(8)],
        n * 64,
        (counters.get(18), counters.get(19))
    )
}

/// An IEEE half as f32, exactly (a NaN's payload too).
pub(crate) fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match e {
        0 if m == 0 => s << 31,
        0 => {
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s << 31 | (e as u32) << 23 | (m & 0x3ff) << 13
        }
        31 => s << 31 | 0xff << 23 | m << 13,
        _ => s << 31 | (e + 127 - 15) << 23 | m << 13,
    };
    f32::from_bits(bits)
}
