//! `BAREMETAL_UPSCALER=9` and `9-check` (#745): after the title's FidelityFX output pass, MetalFX
//! temporal upscaling runs on the inputs FidelityFX's main pass read. With `9` its output
//! replaces FidelityFX's (the backend's `metalfx_upscale`); with `9-check` it is compared with
//! FidelityFX's and the picture does not change (`metalfx_check`). The title runs FidelityFX
//! (kind 7) either way. `6-mfx` replaces the title's own TAAU chain (kind 6) the same way; 
//! `6-mfx-probe` only logs the first three dispatches of those shaders. Unset, the only cost is
//! one switch read per dispatch.
//!
//! FidelityFX binds (#745): main `a5c970cce63a623f` colour 1.3, depth 1.2, motion 1.1; output
//! `39ef10815cb825a0` UAV 0.2; constants root CBV 3 (jitter +0x18, reset +0x48). TAAU binds
//! (`6-mfx`, probe): `c77856cbc8c1e306` colour 1.7, depth 1.4, motion 1.10, UAV 1.17 and 1.20;
//! CBV `(1, 22)` 208 bytes (jitter words 12–13, exposure 31, cut 46, frame 47).

use super::glue::MetalList;
use super::list::{Cmd, NativeHeap, Root};
use baremetal_backend::resources::{GraphicsBackend, HeapKind, UpscalePass};
use baremetal_metal::metal::Metal;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

/// FidelityFX's main pass, which reads the inputs, and its output pass (#745).
const MAIN: &str = "a5c970cce63a623f";
const OUTPUT: &str = "39ef10815cb825a0";
/// The title's own TAAU pre-pass and temporal upscale (`BAREMETAL_UPSCALER=6-mfx-probe`).
const TAAU_PRE: &str = "193dfd6c2b0480dd";
const TAAU: &str = "c77856cbc8c1e306";
/// Table entries (root slot, entry) of colour, depth and motion in the main pass, and of the
/// output in the output pass (#745).
const COLOR: (usize, usize) = (1, 3);
const DEPTH: (usize, usize) = (1, 2);
const MOTION: (usize, usize) = (1, 1);
const OUT: (usize, usize) = (0, 2);
/// TAAU `c77856cbc8c1e306` under `6-mfx` (probe `v440-6-mfx-probe`).
const TAAU_COLOR: (usize, usize) = (1, 7);
const TAAU_DEPTH: (usize, usize) = (1, 4);
const TAAU_MOTION: (usize, usize) = (1, 10);
const TAAU_OUT1: (usize, usize) = (1, 17);
const TAAU_OUT2: (usize, usize) = (1, 20);
/// TAAU constants CBV: table slot 1 entry 22 (`s5+0x2c0`), 208 bytes.
const TAAU_CBV: (usize, usize) = (1, 22);
/// Bytes needed to cover word[47] (frame counter) in the TAAU CBV.
const TAAU_CBV_LEN: usize = 192;
/// Subpixel jitter (`jitterOffsetX/Y`) in render pixels: words[12], words[13].
/// Same MetalFX convention as FidelityFX (+0x18): minus the sample offset from the pixel centre
/// (y down). Pass through as-is — do not negate again in `metalfx_temporal`.
const TAAU_JITTER_WORDS: [usize; 2] = [12, 13];
/// Camera-cut / disocclusion flag (u32); 0 in a steady-state probe frame.
const TAAU_CUT_WORD: usize = 46;
/// Pre-exposure multiplier; 1.0 leaves colour unchanged (probe word[31]).
const TAAU_EXPOSURE_WORD: usize = 31;
/// Word index of the monotonic frame counter in the TAAU CBV.
const TAAU_FRAME_WORD: usize = 47;
/// Reject jitter outside this absolute range (pixels); MetalFX expects ~±0.5.
const TAAU_JITTER_MAX: f32 = 4.0;
/// Bounded submission-time probe lines under `6-mfx-probe`.
const TAAU_PROBE_FRAMES: usize = 5;
/// The root slot of the upscaler's constants (#745).
const CONSTANTS: usize = 3;

/// One frame's upscaler constants, and whether FidelityFX's chain was left out that frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    pub jitter: [f32; 2],
    pub reset: bool,
    pub left_out: bool,
    /// Multiplier for MetalFX's 1×1 exposure texture; `1.0` leaves colour as it is.
    pub exposure: f32,
    /// Recorded from the title's TAAU shader (`c77856cbc8c1e306`) rather than FidelityFX.
    pub taau: bool,
}

impl Default for Constants {
    fn default() -> Self {
        Self {
            jitter: [0.0; 2],
            reset: false,
            left_out: false,
            exposure: 1.0,
            taau: false,
        }
    }
}

/// Reads the constants: the jitter at +0x18 and the reset flag at +0x48 (#745).
fn decode(bytes: &[u8; 0x4c]) -> Constants {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
    Constants {
        jitter: [f32::from_bits(word(0x18)), f32::from_bits(word(0x1c))],
        reset: word(0x48) != 0,
        left_out: false,
        exposure: 1.0,
        taau: false,
    }
}

/// What `BAREMETAL_UPSCALER` asks of MetalFX. `6-mfx-probe` is a bind dump only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `9-check`: compare MetalFX with FidelityFX; picture unchanged.
    Check,
    /// `9`: MetalFX replaces FidelityFX's output.
    Replace,
    /// `6-mfx`: MetalFX replaces the title's TAAU chain.
    Taau,
    /// `6-mfx-check`: compare MetalFX with the title's TAAU; picture unchanged.
    TaauCheck,
}

pub(crate) fn mode(spec: &str) -> Option<Mode> {
    match spec.trim() {
        "9-check" => Some(Mode::Check),
        "9" => Some(Mode::Replace),
        "6-mfx" => Some(Mode::Taau),
        "6-mfx-check" => Some(Mode::TaauCheck),
        _ => None,
    }
}

fn asked() -> Option<Mode> {
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    *MODE.get_or_init(|| mode(&baremetal_core::switches::UPSCALER.var().ok()?))
}

fn interp_capture_from_env(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("check" | "on" | "1"))
}

fn interp_capture() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        interp_capture_from_env(
            baremetal_core::switches::PRESENT_INTERPOLATION
                .var()
                .ok()
                .as_deref(),
        )
    })
}

/// `BAREMETAL_PRESENT_INTERPOLATION=on|check` without a MetalFX upscaler mode (`6`, `7`, unset):
/// capture real depth, motion, jitter and cut reset without replacing or comparing the upscaler.
fn capture_only() -> bool {
    asked().is_none() && interp_capture()
}

pub(super) fn on() -> bool {
    // `6-mfx-probe` is not a replace mode, but submission still reads the TAAU CBV to log it.
    asked().is_some() || probe() || interp_capture()
}

fn replaces() -> bool {
    matches!(asked(), Some(Mode::Replace | Mode::Taau))
}

fn is_taau() -> bool {
    matches!(asked(), Some(Mode::Taau | Mode::TaauCheck)) || (probe() && asked().is_none())
}

fn probe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        baremetal_core::switches::UPSCALER.var().ok().as_deref().map(str::trim) == Some("6-mfx-probe")
    })
}

fn probe_n(hash: &str) -> Option<&'static AtomicUsize> {
    static PRE: AtomicUsize = AtomicUsize::new(0);
    static UPS: AtomicUsize = AtomicUsize::new(0);
    match hash {
        TAAU_PRE => Some(&PRE),
        TAAU => Some(&UPS),
        _ => None,
    }
}

/// FidelityFX's chain, from its first pass (the luminance pyramid) through its output pass: the
/// programs it ran, in order, in pass traces of `7` and `9` world runs (#745). Nothing outside
/// the chain read what it wrote but its output, which MetalFX's replaces under `9`.
const CHAIN: [&str; 20] = [
    "394ca16944415931",
    "6655a3522e84f9d2",
    MAIN,
    "930673812f30c756",
    "a58cc7eeb5ac532c",
    "d95f558b98c9a026",
    "7c216d5cb3638fb9",
    "c26c45cd5d7c0381",
    "760dc51da81464a8",
    "aed4eaa06eb16007",
    "53ec7735f2310af8",
    "bb4bd8dabaeccc85",
    "2a9c3a0930911a90",
    "6962fe252045c29a",
    "6d057adb08fc61d0",
    "1a8df0d2a89d8502",
    "08aeb5e5c0096fb6",
    "af1d4ced219adb29",
    "8696430e9d7dface",
    OUTPUT,
];

thread_local! {
    /// The root the main pass read its inputs through, and the list it was recorded in.
    static INPUTS: RefCell<Option<(usize, Vec<Option<Root<Metal>>>)>> = const { RefCell::new(None) };
    /// The list a FidelityFX chain began in and has not ended in.
    static OPEN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Whether a dispatch of `hash` in list `key` is one of FidelityFX's that `9` leaves out, and
/// the chain then open (`open` before): its first pass opens one in the list when `replace`
/// (MetalFX wrote the output last time), and the chain's programs after it in the same list are
/// left out through the output pass, which closes it. A chain is left out whole or not at all.
fn chain_step(replace: bool, hash: &str, open: Option<usize>, key: usize) -> (bool, Option<usize>) {
    match hash {
        first if first == CHAIN[0] => (replace, replace.then_some(key)),
        OUTPUT if open == Some(key) => (true, None),
        _ if open == Some(key) && CHAIN.contains(&hash) => (true, open),
        _ => (false, open),
    }
}

/// The title's TAAU pre-pass opens the chain; `TAAU` closes it (`6-mfx`, like FidelityFX under `9`).
fn taau_step(replace: bool, hash: &str, open: Option<usize>, key: usize) -> (bool, Option<usize>) {
    match hash {
        TAAU_PRE => (replace, replace.then_some(key)),
        TAAU if open == Some(key) => (true, None),
        _ => (false, open),
    }
}

/// Whether the compute dispatch about to be recorded in `l` is left out: FidelityFX under `9`, or
/// TAAU under `6-mfx`. Only while MetalFX writes the output; until then the title's chain runs.
pub(super) fn skip(l: &MetalList) -> bool {
    let Some(mode) = asked().filter(|m| matches!(m, Mode::Replace | Mode::Taau)) else {
        return false;
    };
    let Some(shader) = crate::pipeline::compute_shader(l.pipeline as crate::object::This) else {
        return false;
    };
    let key = std::ptr::from_ref(l) as usize;
    let running = baremetal_metal::gfx::metalfx_upscale::running();
    let (skipped, open) = if mode == Mode::Taau {
        taau_step(running, &shader.hash, OPEN.get(), key)
    } else {
        chain_step(running, &shader.hash, OPEN.get(), key)
    };
    OPEN.set(open);
    skipped
}

/// Locked path for [`skip`]/[`after`]: FidelityFX under `9`/`9-check` (#16), TAAU under
/// `6-mfx`, `6-mfx-probe` (first three of each), or the upscaler dispatches when capturing real
/// depth/motion for `BAREMETAL_PRESENT_INTERPOLATION`. Other dispatches stay list-local.
pub(super) fn takes_lock(l: &MetalList) -> bool {
    let Some(shader) = crate::pipeline::compute_shader(l.pipeline as crate::object::This) else {
        return false;
    };
    let taau = matches!(shader.hash.as_str(), TAAU_PRE | TAAU);
    (asked().is_some() && in_chain(&shader.hash))
        || (is_taau() && taau)
        || (capture_only() && matches!(shader.hash.as_str(), TAAU | MAIN | OUTPUT))
        || (probe() && probe_n(&shader.hash).is_some_and(|n| n.load(Relaxed) < 3))
}

/// Whether `hash` is one of FidelityFX's programs, the ones [`chain_step`] and [`step`] act on.
fn in_chain(hash: &str) -> bool {
    CHAIN.contains(&hash)
}

/// What a dispatch of the program `hash`, recorded in list `key`, does to the check when the
/// main pass kept its root in list `kept`.
#[derive(Debug, PartialEq)]
enum Step {
    /// The main pass: keep its root.
    Keep,
    /// The output pass after the main pass in the same list: record MetalFX beside it.
    Record,
    Nothing,
}

fn step(hash: &str, kept: Option<usize>, key: usize) -> Step {
    match hash {
        MAIN => Step::Keep,
        OUTPUT if kept == Some(key) => Step::Record,
        _ => Step::Nothing,
    }
}

/// `Reset` of the list at `key`: a main pass kept from it is forgotten, so a list made again at
/// the same address cannot pair with it.
pub(super) fn forget(key: usize) {
    INPUTS.with_borrow_mut(|kept| kept.take_if(|k| k.0 == key).map(drop));
    OPEN.set(OPEN.get().filter(|&open| open != key));
}

/// The upscaler constants root CBV 3 of `root` points at, as title memory holds them now.
fn constants<B: GraphicsBackend>(root: &[Option<Root<B>>]) -> Option<Constants> {
    let Some(Some(Root::View(address))) = root.get(CONSTANTS) else {
        return None;
    };
    let mut bytes = [0u8; 0x4c];
    super::safe_read(*address as *const u8, &mut bytes).then(|| decode(&bytes))
}

/// Guest address of the TAAU constants CBV at table `(1, 22)`, if bound and readable.
fn taau_cbv_addr<B: GraphicsBackend>(root: &[Option<Root<B>>]) -> Option<u64> {
    let Some(Some(Root::Table(heap, start))) = root.get(TAAU_CBV.0) else {
        return None;
    };
    if heap.kind != HeapKind::Resource {
        return None;
    }
    let i = start.checked_add(TAAU_CBV.1).filter(|&i| i < heap.count)?;
    let handle = heap.start + i as u64 * heap.meta.step;
    let mut addr = 0u64;
    crate::descriptor::with_view(handle, |view| {
        if let Some(crate::descriptor::View::Constant(a, _)) = view {
            addr = *a;
        }
    });
    if addr == 0 {
        let mut slot = [0u8; 32];
        if super::safe_read(handle as *const u8, &mut slot) {
            let v3 = u32::from_le_bytes(slot[28..32].try_into().unwrap());
            if v3 == baremetal_backend::guest_descriptor::CONSTANT_DWORD3 {
                let (a, _) = baremetal_backend::guest_descriptor::view_range(&slot);
                addr = a;
            }
        }
    }
    (addr != 0).then_some(addr)
}

/// TAAU CBV bytes at submission (or recording); `None` if unbound or unreadable.
fn read_taau_cbv<B: GraphicsBackend>(root: &[Option<Root<B>>]) -> Option<[u8; TAAU_CBV_LEN]> {
    let addr = taau_cbv_addr(root)?;
    let mut bytes = [0u8; TAAU_CBV_LEN];
    super::safe_read(addr as *const u8, &mut bytes).then_some(bytes)
}

/// Recording-time: CBV readability only; submission re-reads and decodes fields.
fn taau_jitter<B: GraphicsBackend>(root: &[Option<Root<B>>]) -> [f32; 2] {
    let _ = read_taau_cbv(root);
    [0.0, 0.0]
}

/// `words[i]` as f32 equals `want` pixels (header signature for input/output sizes).
fn taau_dim_word(words: &[u32], i: usize, want: u32) -> bool {
    let Some(&bits) = words.get(i) else {
        return false;
    };
    let v = f32::from_bits(bits);
    v.is_finite() && v > 0.0 && v.round() as u32 == want
}

/// Header signature: words[0..1] = input wh, words[4..5] = output wh (f32 pixel sizes).
pub(crate) fn taau_cbv_header_ok(words: &[u32], input: [u32; 2], output: [u32; 2]) -> bool {
    taau_dim_word(words, 0, input[0])
        && taau_dim_word(words, 1, input[1])
        && taau_dim_word(words, 4, output[0])
        && taau_dim_word(words, 5, output[1])
}

/// Jitter from words[12..13]: finite and within [`TAAU_JITTER_MAX`], else `[0, 0]`.
/// Values are already MetalFX jitter offsets in render pixels (not NDC, not sample offsets).
pub(crate) fn decode_taau_jitter(words: &[u32]) -> [f32; 2] {
    let j = |i: usize| words.get(i).copied().map(f32::from_bits).unwrap_or(0.0);
    let [jx, jy] = [j(TAAU_JITTER_WORDS[0]), j(TAAU_JITTER_WORDS[1])];
    if jx.is_finite() && jy.is_finite() && jx.abs() <= TAAU_JITTER_MAX && jy.abs() <= TAAU_JITTER_MAX
    {
        map_taau_jitter_to_metalfx([jx, jy])
    } else {
        [0.0, 0.0]
    }
}

/// Title TAAU `jitterOffset` → MetalFX: identity (CBV already holds minus the sample offset).
pub(crate) fn map_taau_jitter_to_metalfx(jitter: [f32; 2]) -> [f32; 2] {
    jitter
}

/// Exposure from word[31]: positive finite, else `1.0`.
pub(crate) fn decode_taau_exposure(words: &[u32]) -> f32 {
    let v = words
        .get(TAAU_EXPOSURE_WORD)
        .copied()
        .map(f32::from_bits)
        .unwrap_or(1.0);
    if v.is_finite() && v > 0.0 {
        v
    } else {
        1.0
    }
}

/// Explicit cut / disocclusion flag at word[46].
pub(crate) fn decode_taau_cut(words: &[u32]) -> bool {
    words.get(TAAU_CUT_WORD).copied().is_some_and(|w| w != 0)
}

/// Submission-time TAAU CBV: header must match dims; bad/stale → safe reset and zero jitter.
pub(crate) fn resolve_taau_constants(
    recorded: Constants,
    cbv: Option<&[u8]>,
    input: [u32; 2],
    output: [u32; 2],
    prev_frame: &mut Option<u32>,
) -> Constants {
    let safe = |reset: bool| Constants {
        jitter: [0.0, 0.0],
        reset,
        left_out: recorded.left_out,
        exposure: 1.0,
        taau: recorded.taau,
    };
    let Some(bytes) = cbv.filter(|b| b.len() >= TAAU_CBV_LEN) else {
        return safe(prev_frame.is_none() || recorded.reset);
    };
    let mut words = [0u32; TAAU_CBV_LEN / 4];
    for (i, w) in words.iter_mut().enumerate() {
        let at = i * 4;
        *w = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
    }
    probe_taau_submission(&words);
    if input[0] == 0 || input[1] == 0 || output[0] == 0 || output[1] == 0 {
        return safe(prev_frame.is_none() || recorded.reset);
    }
    if !taau_cbv_header_ok(&words, input, output) {
        return safe(true);
    }
    let frame = words[TAAU_FRAME_WORD];
    let cut = decode_taau_cut(&words);
    let reset = match *prev_frame {
        None => true,
        Some(prev) if frame != prev.wrapping_add(1) => true,
        Some(_) => recorded.reset || cut,
    };
    *prev_frame = Some(frame);
    Constants {
        jitter: decode_taau_jitter(&words),
        reset,
        left_out: recorded.left_out,
        exposure: decode_taau_exposure(&words),
        taau: recorded.taau,
    }
}

fn probe_taau_submission(words: &[u32]) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static N: AtomicUsize = AtomicUsize::new(0);
    if !probe() {
        return;
    }
    let n = N.fetch_add(1, Relaxed);
    if n >= TAAU_PROBE_FRAMES {
        return;
    }
    let mid: String = (12..=26)
        .filter_map(|i| words.get(i).copied())
        .map(|u| format!("{u:#x}/{} ", f32::from_bits(u)))
        .collect();
    let frame = words.get(TAAU_FRAME_WORD).copied();
    tracing::info!(
        n,
        words_12_26 = %mid,
        word_47 = ?frame,
        "6-mfx-probe submission cbv"
    );
}

thread_local! {
    /// Last accepted TAAU CBV frame counter (submission); `None` before the first valid header.
    static TAAU_PREV_FRAME: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Colour / output sizes from a resource table entry, for CBV header checks.
fn root_texture_wh<B: GraphicsBackend>(
    root: &[Option<Root<B>>],
    at: (usize, usize),
) -> Option<[u32; 2]> {
    use crate::descriptor::View;
    let Some(Some(Root::Table(heap, start))) = root.get(at.0) else {
        return None;
    };
    if heap.kind != HeapKind::Resource {
        return None;
    }
    let i = start.checked_add(at.1).filter(|&i| i < heap.count)?;
    let handle = heap.start + i as u64 * heap.meta.step;
    let mut wh = None;
    crate::descriptor::with_view(handle, |view| {
        match view {
            Some(View::Shader(r, _) | View::Unordered(r, _, _)) => {
                if let Some(info) = crate::resource::is_resource(*r as _)
                    .then(|| crate::resource::texture_info(*r as _))
                    .flatten()
                {
                    wh = Some([info.width, info.height]);
                }
            }
            Some(View::Placed(_, res, _)) if res[0] > 1 => {
                wh = Some([res[4], res[6]]);
            }
            _ => {}
        }
    });
    wh
}

/// After a dispatch was recorded in `l` (or left out, [`skip`]): keeps the main pass's root, and
/// after the output pass records MetalFX beside it. `6-mfx` records on `TAAU`; `6-mfx-probe` logs.
pub(super) fn after(l: &mut MetalList, left_out: bool) {
    if probe() {
        probe_after(l);
    }
    if !on() {
        return;
    }
    let Some(shader) = crate::pipeline::compute_shader(l.pipeline as crate::object::This) else {
        return;
    };
    if is_taau() || (capture_only() && shader.hash == TAAU) {
        if shader.hash == TAAU {
            let root = l.list.compute_args().to_vec();
            let _ = taau_jitter(&root); // recording-time readability only; jitter stays zero
            l.list.cmds.push(Cmd::Upscale {
                constants: Constants {
                    jitter: [0.0, 0.0],
                    reset: false,
                    left_out,
                    exposure: 1.0,
                    taau: true,
                },
                inputs: root.clone(),
                root,
            });
        }
        return;
    }
    let key = std::ptr::from_ref(l) as usize;
    let kept = INPUTS.with_borrow(|kept| kept.as_ref().map(|k| k.0));
    match step(&shader.hash, kept, key) {
        Step::Keep => INPUTS.set(Some((key, l.list.compute_args().to_vec()))),
        Step::Record => {
            let (Some((_, inputs)), root) = (INPUTS.take(), l.list.compute_args().to_vec()) else {
                return;
            };
            if let Some(constants) = constants(&root).map(|c| Constants { left_out, ..c }) {
                l.list.cmds.push(Cmd::Upscale {
                    constants,
                    inputs,
                    root,
                });
            }
        }
        Step::Nothing => {}
    }
}

fn probe_after(l: &MetalList) {
    let Some(shader) = crate::pipeline::compute_shader(l.pipeline as crate::object::This) else { return };
    let Some(n) = probe_n(&shader.hash) else { return };
    if n.fetch_add(1, Relaxed) >= 3 { return; }
    let (hash, n_ent) = (shader.hash.as_str(), if shader.hash == TAAU_PRE { 16 } else { 28 });
    for (slot, r) in l.list.compute_args().iter().enumerate() {
        match r {
            Some(Root::View(_)) => tracing::info!(hash, slot, kind = "View", "6-mfx-probe root"),
            Some(Root::Constants(_)) => tracing::info!(hash, slot, kind = "Constants", "6-mfx-probe root"),
            Some(Root::Table(heap, start)) => {
                tracing::info!(hash, slot, kind = "Table", heap = format!("{:#x}", heap.start), start, "6-mfx-probe root");
                probe_table(hash, slot, heap, *start, n_ent);
            }
            None => {}
        }
    }
}

fn probe_table(hash: &str, slot: usize, heap: &NativeHeap<Metal>, start: usize, entries: usize) {
    use crate::descriptor::View;
    if heap.kind != HeapKind::Resource { return; }
    for entry in 0..entries {
        let Some(i) = start.checked_add(entry).filter(|&i| i < heap.count) else { continue };
        crate::descriptor::with_view(heap.start + i as u64 * heap.meta.step, |view| {
            let Some(view) = view else { return };
            let tex = |is_uav, w, h, fmt| {
                tracing::info!(hash, slot, entry, width = w, height = h, format = fmt, is_uav, "6-mfx-probe texture");
            };
            match view {
                View::Shader(r, _) | View::Unordered(r, _, _) => {
                    if let Some(info) = crate::resource::is_resource(*r as _)
                        .then(|| crate::resource::texture_info(*r as _)).flatten()
                    {
                        tex(matches!(view, View::Unordered(..)), info.width, info.height, info.format);
                    }
                }
                View::Placed(uav, res, d) if res[0] > 1 => tex(*uav, res[4], res[6], d[0]),
                View::Constant(addr, _) if hash == TAAU && matches!(entry, 0 | 22) && *addr != 0 => {
                    let mut b = [0u8; 192];
                    if !super::safe_read(*addr as *const u8, &mut b) {
                        tracing::info!(hash, slot, entry, addr = format!("{addr:#x}"), "6-mfx-probe cbv unreadable");
                        return;
                    }
                    let words: String = b.chunks_exact(4).map(|w| {
                        let u = u32::from_le_bytes(w.try_into().unwrap());
                        format!("{u:#x}/{} ", f32::from_bits(u))
                    }).collect();
                    tracing::info!(hash, slot, entry, addr = format!("{addr:#x}"), %words, "6-mfx-probe cbv");
                }
                _ => {}
            }
        });
    }
}

/// Whether the constants read again at submission are the ones read at recording: PR 3 must
/// know which to use (#745). Counts both, said every 64 submissions and at the first change.
fn compare_at_submission(recorded: Constants, now: Option<Constants>) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let now = now.map(|now| Constants {
        left_out: recorded.left_out,
        ..now
    });
    let differ = now.is_some_and(|now| now != recorded);
    let n = COUNTS[usize::from(differ)].fetch_add(1, Relaxed) + 1;
    let [same, changed] = [&COUNTS[0], &COUNTS[1]].map(|c| c.load(Relaxed));
    if (differ && n == 1) || (same + changed).is_multiple_of(64) {
        tracing::info!(
            same,
            changed,
            unbound = UNBOUND.load(Relaxed),
            left_out_unwritten = baremetal_metal::gfx::metalfx_upscale::missed_so_far(),
            ?recorded,
            ?now,
            "metalfx check: constants at submission"
        );
    }
}

/// Submissions whose inputs or output were not bound (#745: in world runs, the first minute of the
/// world, from FidelityFX's first dispatch).
static UNBOUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a root parameter is, for the warning: none, constants, a view, or a table (its heap kind,
/// first entry and size).
fn shape<B: GraphicsBackend>(root: &Option<Root<B>>) -> String {
    match root {
        None => "unset".into(),
        Some(Root::Constants(c)) => format!("constants {}", c.len()),
        Some(Root::View(at)) => format!("view {at:#x}"),
        Some(Root::Table(heap, start)) => {
            format!("table {:?} {start} of {}", heap.kind, heap.count)
        }
    }
}

/// The pass for one recorded check, its textures found by `image(root, entry, write)` as the
/// submission binds them; `None` (said once, and counted) when one is missing.
pub(super) fn pass<B: GraphicsBackend, T>(
    constants: Constants,
    inputs: &[Option<Root<B>>],
    root: &[Option<Root<B>>],
    image: impl Fn(&[Option<Root<B>>], (usize, usize), bool) -> Option<T>,
) -> Option<UpscalePass<T>> {
    build_pass_with_mode(
        is_taau() || constants.taau,
        replaces(),
        capture_only(),
        constants,
        inputs,
        root,
        image,
    )
}

#[cfg(test)]
fn build_pass<B: GraphicsBackend, T>(
    taau: bool,
    replace: bool,
    constants: Constants,
    inputs: &[Option<Root<B>>],
    root: &[Option<Root<B>>],
    image: impl Fn(&[Option<Root<B>>], (usize, usize), bool) -> Option<T>,
) -> Option<UpscalePass<T>> {
    build_pass_with_mode(taau, replace, false, constants, inputs, root, image)
}

fn build_pass_with_mode<B: GraphicsBackend, T>(
    taau: bool,
    replace: bool,
    capture_only: bool,
    constants: Constants,
    inputs: &[Option<Root<B>>],
    root: &[Option<Root<B>>],
    image: impl Fn(&[Option<Root<B>>], (usize, usize), bool) -> Option<T>,
) -> Option<UpscalePass<T>> {
    // `6-mfx-probe`: submission-time CBV log only; do not encode MetalFX unless interp captures.
    if taau && probe() && asked().is_none() {
        if let Some(bytes) = read_taau_cbv(root) {
            let mut words = [0u32; TAAU_CBV_LEN / 4];
            for (i, w) in words.iter_mut().enumerate() {
                let at = i * 4;
                *w = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
            }
            probe_taau_submission(&words);
        }
        if !capture_only {
            return None;
        }
    }
    let [color, depth, motion] = if taau {
        [TAAU_COLOR, TAAU_DEPTH, TAAU_MOTION]
    } else {
        [COLOR, DEPTH, MOTION]
    }
    .map(|at| image(inputs, at, false));
    let output = image(root, if taau { TAAU_OUT1 } else { OUT }, true);
    let output2 = taau.then(|| image(root, TAAU_OUT2, true)).flatten();
    let need2 = !taau || capture_only || output2.is_some();
    let bound = [&color, &depth, &motion, &output].map(Option::is_some);
    let (Some(color), Some(depth), Some(motion), Some(output), true) =
        (color, depth, motion, output, need2)
    else {
        static SAID: std::sync::Once = std::sync::Once::new();
        let said = "metalfx check: not every texture is bound (colour, depth, motion, output)";
        SAID.call_once(|| tracing::warn!(?bound, root = ?inputs.get(1).map(shape), "{said}"));
        UNBOUND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if !capture_only {
            if constants.left_out {
                baremetal_metal::gfx::metalfx_upscale::missed();
            }
            baremetal_metal::gfx::metalfx_upscale::stop();
        }
        return None;
    };
    let constants = if taau {
        let input = root_texture_wh(inputs, TAAU_COLOR).unwrap_or([0, 0]);
        let out = root_texture_wh(root, TAAU_OUT1).unwrap_or([0, 0]);
        let cbv = read_taau_cbv(root);
        TAAU_PREV_FRAME.with(|prev| {
            let mut p = prev.get();
            let resolved =
                resolve_taau_constants(constants, cbv.as_ref().map(|b| b.as_slice()), input, out, &mut p);
            prev.set(p);
            resolved
        })
    } else {
        if !capture_only {
            compare_at_submission(constants, self::constants(root));
        }
        constants
    };
    Some(UpscalePass {
        color,
        depth,
        motion,
        output,
        output2,
        jitter: constants.jitter,
        exposure: constants.exposure,
        reset: constants.reset,
        replace: replace && !capture_only,
        left_out: constants.left_out,
        capture_only,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Recording-time root walk stays zero; submission decodes the CBV.
    #[test]
    fn recording_time_taau_jitter_is_zero_without_a_bound_cbv() {
        assert_eq!(taau_jitter::<Metal>(&[]), [0.0, 0.0]);
        assert_eq!(taau_jitter::<Metal>(&[None, None]), [0.0, 0.0]);
    }

    /// The constants of the first output pass of a run (#745): no jitter (-0.0) and a reset.
    #[test]
    fn the_jitter_and_reset_are_read_where_the_title_puts_them() {
        let mut bytes = [0u8; 0x4c];
        let words = [
            (0x00, 0x3a08_8889),
            (0x08, 0x3fc0_0000),
            (0x18, 0x8000_0000),
        ];
        let more = [
            (0x1c, 0x8000_0000),
            (0x28, 0x44f0_0000),
            (0x40, 0x780),
            (0x48, 1),
        ];
        for (at, w) in words.into_iter().chain(more) {
            bytes[at..at + 4].copy_from_slice(&u32::to_le_bytes(w));
        }
        let first = decode(&bytes);
        assert_eq!(
            first,
            Constants {
                jitter: [-0.0, -0.0],
                reset: true,
                left_out: false,
                exposure: 1.0,
                taau: false,
            }
        );
        // A later frame: the R2 jitter (0.2451, 0.4302) and no reset.
        bytes[0x18..0x1c].copy_from_slice(&0.2451f32.to_le_bytes());
        bytes[0x1c..0x20].copy_from_slice(&0.4302f32.to_le_bytes());
        bytes[0x48..0x4c].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            decode(&bytes),
            Constants {
                jitter: [0.2451, 0.4302],
                reset: false,
                left_out: false,
                exposure: 1.0,
                taau: false,
            }
        );
    }

    /// `takes_lock` sends a program to the locked path exactly when `chain_step` or `step` would
    /// act on it in some state, so the dispatches left list-local are ones they never touch (#16).
    #[test]
    fn the_locked_path_gets_every_program_metalfx_acts_on() {
        let acts = |hash: &str| {
            let opens = [None, Some(1), Some(2)];
            let chained = |replace, open| chain_step(replace, hash, open, 1) != (false, open);
            let chain = [true, false]
                .iter()
                .any(|&r| opens.iter().any(|&o| chained(r, o)));
            chain
                || [None, Some(1)]
                    .iter()
                    .any(|&kept| step(hash, kept, 1) != Step::Nothing)
        };
        assert!(in_chain(MAIN) && in_chain(OUTPUT));
        for hash in CHAIN.iter().copied().chain(["0123456789abcdef"]) {
            assert_eq!(in_chain(hash), acts(hash), "{hash}");
        }
    }

    /// The output pass records MetalFX only after the main pass in the same list.
    #[test]
    fn the_output_pass_pairs_with_the_main_pass_of_its_list() {
        let (main, output) = ("a5c970cce63a623f", "39ef10815cb825a0");
        assert_eq!(step(main, None, 1), Step::Keep);
        assert_eq!(step(main, Some(2), 1), Step::Keep);
        assert_eq!(step(output, Some(1), 1), Step::Record);
        assert_eq!(
            step(output, Some(2), 1),
            Step::Nothing,
            "another list's main pass"
        );
        assert_eq!(step(output, None, 1), Step::Nothing, "no main pass");
        assert_eq!(step("0123456789abcdef", Some(1), 1), Step::Nothing);
    }

    /// Under `9`, exactly FidelityFX's chain is left out: in one list, from its first pass through
    /// its output pass, as a pass trace of a world run recorded it, with other programs before,
    /// between and after; in another list, nothing. `7`, `9-check` and unset leave out nothing.
    #[test]
    fn nine_leaves_out_exactly_fidelityfxs_chain() {
        let other = "0123456789abcdef";
        let mut list: Vec<(&str, usize)> = vec![(other, 1), (MAIN, 2), (OUTPUT, 2)];
        list.push(("394ca16944415931", 1));
        for hash in CHAIN[1..10].iter().copied() {
            list.push((hash, 1));
        }
        list.extend([(other, 1), ("6655a3522e84f9d2", 2), (OUTPUT, 2)]);
        list.extend(CHAIN[10..].iter().map(|&hash| (hash, 1)));
        list.extend([(MAIN, 1), (OUTPUT, 1), (other, 1)]);
        for replace in [true, false] {
            let mut open = None;
            let skipped: Vec<usize> = (list.iter().enumerate())
                .filter_map(|(n, &(hash, key))| {
                    let (skip, now) = chain_step(replace, hash, open, key);
                    open = now;
                    skip.then_some(n)
                })
                .collect();
            let chain: Vec<usize> = (3..13).chain(16..26).collect();
            assert_eq!(
                skipped,
                if replace { chain } else { Vec::new() },
                "replace {replace}"
            );
            assert_eq!(open, None, "the output pass closes the chain");
        }
    }

    /// A chain is left out whole or not at all: whether MetalFX writes the output is read at its
    /// first pass only, so a change while it is recorded does not split it.
    #[test]
    fn the_gate_is_read_at_the_chain_s_first_pass() {
        let mut open = None;
        let mut run = |running: bool, hash: &str| {
            let (skip, now) = chain_step(running, hash, open, 1);
            open = now;
            skip
        };
        // MetalFX not running at the first pass: the whole chain runs, even if it starts meanwhile.
        assert!(!run(false, CHAIN[0]));
        assert!(CHAIN[1..].iter().all(|&hash| !run(true, hash)));
        // Running at the first pass: the whole chain is left out, even if it stops meanwhile.
        assert!(run(true, CHAIN[0]));
        assert!(CHAIN[1..].iter().all(|&hash| run(false, hash)));
        assert_eq!(open, None);
    }

    /// A reset list's kept main pass is forgotten; another list's is not.
    #[test]
    fn a_reset_forgets_the_lists_main_pass() {
        INPUTS.set(Some((1, Vec::new())));
        forget(2);
        assert_eq!(INPUTS.with_borrow(|k| k.as_ref().map(|k| k.0)), Some(1));
        forget(1);
        assert!(INPUTS.with_borrow(Option::is_none));
        // An open chain too.
        OPEN.set(Some(1));
        forget(2);
        assert_eq!(OPEN.get(), Some(1));
        forget(1);
        assert_eq!(OPEN.get(), None);
    }

    #[test]
    fn only_9_9_check_and_6_mfx_turn_metalfx_on() {
        assert_eq!(mode("9-check"), Some(Mode::Check));
        assert_eq!(mode(" 9-check "), Some(Mode::Check));
        assert_eq!(mode("9"), Some(Mode::Replace));
        assert_eq!(mode(" 9 "), Some(Mode::Replace));
        assert_eq!(mode("6-mfx"), Some(Mode::Taau));
        assert_eq!(mode(" 6-mfx "), Some(Mode::Taau));
        assert_eq!(mode("6-mfx-check"), Some(Mode::TaauCheck));
        assert_eq!(mode(" 6-mfx-check "), Some(Mode::TaauCheck));
        // Flag-off `6` (and other kinds) must not select a MetalFX mode.
        for other in ["7", "6", "6-mfx-probe", "8", "9check", "99", ""] {
            assert_eq!(mode(other), None, "{other}");
        }
    }

    /// `BAREMETAL_UPSCALER=6` is not MetalFX: skip/after stay inert (parity with unset).
    #[test]
    fn flag_off_six_is_not_a_metalfx_mode() {
        assert_eq!(mode("6"), None);
        assert_eq!(mode(" 6 "), None);
        assert!(!matches!(mode("6"), Some(Mode::Taau | Mode::TaauCheck | Mode::Replace | Mode::Check)));
    }

    #[test]
    fn taau_probe_counts_only_its_shaders() {
        assert!(probe_n(TAAU_PRE).is_some());
        assert!(probe_n(TAAU).is_some());
        assert!(probe_n(MAIN).is_none());
        assert!(probe_n(OUTPUT).is_none());
    }

    /// Under `6-mfx`, exactly the TAAU pre-pass and upscale are left out when MetalFX is running.
    #[test]
    fn six_mfx_leaves_out_exactly_the_taau_chain() {
        let other = "0123456789abcdef";
        let list = [(other, 1), (TAAU_PRE, 1), (other, 1), (TAAU, 1), (TAAU_PRE, 2), (TAAU, 2)];
        for replace in [true, false] {
            let mut open = None;
            let skipped: Vec<usize> = list
                .iter()
                .enumerate()
                .filter_map(|(n, &(hash, key))| {
                    let (skip, now) = taau_step(replace, hash, open, key);
                    open = now;
                    skip.then_some(n)
                })
                .collect();
            assert_eq!(
                skipped,
                if replace {
                    vec![1, 3, 4, 5]
                } else {
                    Vec::new()
                },
                "replace {replace}"
            );
            assert_eq!(open, None);
        }
    }

    /// The pass takes the main pass's colour, depth and motion and the output pass's output.
    #[test]
    fn the_pass_takes_each_texture_from_its_entry() {
        let constants = Constants {
            jitter: [0.25, -0.5],
            reset: true,
            ..Constants::default()
        };
        let none: Vec<Option<Root<Metal>>> = vec![None; 4];
        let named = |root: &[Option<Root<Metal>>], at: (usize, usize), write: bool| {
            let side = if std::ptr::eq(root, none.as_slice()) {
                "main"
            } else {
                "output"
            };
            Some(format!("{side} {}.{} {write}", at.0, at.1))
        };
        let other: Vec<Option<Root<Metal>>> = vec![None; 4];
        let pass = pass(constants, &none, &other, named).expect("all bound");
        assert_eq!(pass.color, "main 1.3 false");
        assert_eq!(pass.depth, "main 1.2 false");
        assert_eq!(pass.motion, "main 1.1 false");
        assert_eq!(pass.output, "output 0.2 true");
        assert!(pass.output2.is_none());
        assert_eq!((pass.jitter, pass.reset), ([0.25, -0.5], true));
        assert_eq!(pass.exposure, 1.0);
        let missing =
            |_: &[Option<Root<Metal>>], at: (usize, usize), _| (at != DEPTH).then_some(());
        assert!(super::pass(constants, &none, &other, missing).is_none());
    }

    /// Two passes prepared on one thread before either is consumed keep their own exposures
    /// (`0.5` then `2.0`), not the thread-local overwrite (`2.0` then `1.0`).
    #[test]
    fn two_pending_passes_retain_distinct_exposures() {
        let root: Vec<Option<Root<Metal>>> = vec![None; 4];
        let named = |_: &[Option<Root<Metal>>], at: (usize, usize), write: bool| {
            Some(format!("{}.{} {write}", at.0, at.1))
        };
        let make = |exposure: f32| {
            build_pass(
                false,
                true,
                Constants {
                    exposure,
                    ..Constants::default()
                },
                &root,
                &root,
                named,
            )
            .expect("bound")
        };
        let first = make(0.5);
        let second = make(2.0);
        assert!((first.exposure - 0.5).abs() < 1e-6, "got {}", first.exposure);
        assert!((second.exposure - 2.0).abs() < 1e-6, "got {}", second.exposure);
    }

    /// Exposure on `UpscalePass` survives a prepare→consume handoff across threads.
    #[test]
    fn exposure_survives_cross_thread_handoff() {
        let root: Vec<Option<Root<Metal>>> = vec![None; 4];
        let named = |_: &[Option<Root<Metal>>], _: (usize, usize), _| Some(());
        let pass = build_pass(
            false,
            true,
            Constants {
                jitter: [0.1, -0.2],
                reset: true,
                exposure: 0.5,
                ..Constants::default()
            },
            &root,
            &root,
            named,
        )
        .expect("bound");
        let got = std::thread::spawn(move || {
            assert!((pass.exposure - 0.5).abs() < 1e-6);
            assert_eq!(pass.jitter, [0.1, -0.2]);
            assert!(pass.reset);
            pass.exposure
        })
        .join()
        .expect("join");
        assert!((got - 0.5).abs() < 1e-6);
    }

    /// Camera-cut reset keeps the CBV exposure on the resolved constants (and thus on the pass).
    #[test]
    fn camera_cut_reset_keeps_cbv_exposure() {
        let recorded = Constants::default();
        let input = [1280, 720];
        let output = [1920, 1080];
        let cbv = pack_taau_cbv_full(input, output, 4, [0.1, -0.2], 2.0, true);
        let mut prev = Some(3);
        let got = resolve_taau_constants(recorded, Some(&cbv), input, output, &mut prev);
        assert!(got.reset, "cut forces reset");
        assert!((got.exposure - 2.0).abs() < 1e-6);
        assert_eq!(got.jitter, [0.1, -0.2]);
    }

    /// `6-mfx` takes TAAU's colour, depth, motion and both 1080p UAVs from table slot 1.
    #[test]
    fn six_mfx_pass_takes_taau_entries() {
        let constants = Constants {
            left_out: true,
            ..Constants::default()
        };
        let root: Vec<Option<Root<Metal>>> = vec![None; 4];
        let named = |_: &[Option<Root<Metal>>], at: (usize, usize), write: bool| {
            Some(format!("{}.{} {write}", at.0, at.1))
        };
        TAAU_PREV_FRAME.set(None);
        let pass = build_pass(true, true, constants, &root, &root, named).expect("all bound");
        assert_eq!(pass.color, "1.7 false");
        assert_eq!(pass.depth, "1.4 false");
        assert_eq!(pass.motion, "1.10 false");
        assert_eq!(pass.output, "1.17 true");
        assert_eq!(pass.output2.as_deref(), Some("1.20 true"));
        // No readable CBV / first submission → reset (history must not start on garbage).
        assert!(pass.replace && pass.left_out && pass.reset);
        let miss_out2 =
            |_: &[Option<Root<Metal>>], at: (usize, usize), _| (at != TAAU_OUT2).then_some(());
        assert!(build_pass(true, true, constants, &root, &root, miss_out2).is_none());
    }

    fn put_f(bytes: &mut [u8], i: usize, v: f32) {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }

    fn put_u(bytes: &mut [u8], i: usize, v: u32) {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn pack_taau_cbv(input: [u32; 2], output: [u32; 2], frame: u32) -> [u8; TAAU_CBV_LEN] {
        pack_taau_cbv_full(input, output, frame, [0.0, 0.0], 1.0, false)
    }

    fn pack_taau_cbv_full(
        input: [u32; 2],
        output: [u32; 2],
        frame: u32,
        jitter: [f32; 2],
        exposure: f32,
        cut: bool,
    ) -> [u8; TAAU_CBV_LEN] {
        let mut bytes = [0u8; TAAU_CBV_LEN];
        put_f(&mut bytes, 0, input[0] as f32);
        put_f(&mut bytes, 1, input[1] as f32);
        put_f(&mut bytes, 2, 1.0 / input[0] as f32);
        put_f(&mut bytes, 3, 1.0 / input[1] as f32);
        put_f(&mut bytes, 4, output[0] as f32);
        put_f(&mut bytes, 5, output[1] as f32);
        put_f(&mut bytes, 6, 1.0 / output[0] as f32);
        put_f(&mut bytes, 7, 1.0 / output[1] as f32);
        put_f(&mut bytes, TAAU_JITTER_WORDS[0], jitter[0]);
        put_f(&mut bytes, TAAU_JITTER_WORDS[1], jitter[1]);
        put_f(&mut bytes, TAAU_EXPOSURE_WORD, exposure);
        put_u(&mut bytes, TAAU_CUT_WORD, u32::from(cut));
        put_u(&mut bytes, TAAU_FRAME_WORD, frame);
        bytes
    }

    /// Submission-time CBV with a matching header supplies real jitter / exposure.
    #[test]
    fn submission_cbv_reads_jitter_exposure_and_keeps_history() {
        let recorded = Constants {
            jitter: [1.0, 2.0],
            left_out: true,
            exposure: 0.5,
            ..Constants::default()
        };
        let input = [1280, 720];
        let output = [1920, 1080];
        let cbv = pack_taau_cbv_full(input, output, 10, [-0.017456, -0.005219], 0.9, false);
        let mut prev = Some(9);
        let got = resolve_taau_constants(recorded, Some(&cbv), input, output, &mut prev);
        assert_eq!(got.jitter, [-0.017456, -0.005219]);
        assert!((got.exposure - 0.9).abs() < 1e-6);
        assert!(!got.reset, "monotonic frame 9→10 keeps history");
        assert!(got.left_out);
        assert_eq!(prev, Some(10));
    }

    /// Cut flag at word[46] forces reset even when the frame counter is monotonic.
    #[test]
    fn submission_cbv_cut_flag_forces_reset() {
        let recorded = Constants::default();
        let input = [960, 540];
        let output = [1920, 1080];
        let cbv = pack_taau_cbv_full(input, output, 4, [0.1, -0.2], 1.0, true);
        let mut prev = Some(3);
        let got = resolve_taau_constants(recorded, Some(&cbv), input, output, &mut prev);
        assert!(got.reset);
        assert_eq!(got.jitter, [0.1, -0.2]);
        assert_eq!(prev, Some(4));
    }

    /// NaN / out-of-range jitter and non-positive exposure fall back safely.
    #[test]
    fn taau_jitter_and_exposure_reject_garbage() {
        let mut words = [0u32; TAAU_CBV_LEN / 4];
        words[TAAU_JITTER_WORDS[0]] = f32::NAN.to_bits();
        words[TAAU_JITTER_WORDS[1]] = 0.25f32.to_bits();
        assert_eq!(decode_taau_jitter(&words), [0.0, 0.0]);
        words[TAAU_JITTER_WORDS[0]] = 8.0f32.to_bits(); // > TAAU_JITTER_MAX
        words[TAAU_JITTER_WORDS[1]] = (-0.1f32).to_bits();
        assert_eq!(decode_taau_jitter(&words), [0.0, 0.0]);
        words[TAAU_JITTER_WORDS[0]] = 0.25f32.to_bits();
        assert_eq!(decode_taau_jitter(&words), [0.25, -0.1]);
        words[TAAU_EXPOSURE_WORD] = 0.0f32.to_bits();
        assert_eq!(decode_taau_exposure(&words), 1.0);
        words[TAAU_EXPOSURE_WORD] = (-1.0f32).to_bits();
        assert_eq!(decode_taau_exposure(&words), 1.0);
        words[TAAU_EXPOSURE_WORD] = f32::INFINITY.to_bits();
        assert_eq!(decode_taau_exposure(&words), 1.0);
        words[TAAU_EXPOSURE_WORD] = 1.25f32.to_bits();
        assert_eq!(decode_taau_exposure(&words), 1.25);
        assert!(!decode_taau_cut(&words));
        words[TAAU_CUT_WORD] = 1;
        assert!(decode_taau_cut(&words));
    }

    /// Uninitialized / mismatched header is rejected: safe default, no NaN/garbage into MetalFX.
    #[test]
    fn mismatched_cbv_header_is_rejected_safe_default() {
        let recorded = Constants {
            jitter: [f32::NAN, f32::INFINITY],
            exposure: 2.0,
            ..Constants::default()
        };
        let input = [1280, 720];
        let output = [1920, 1080];
        // Wrong sizes in the header (stale recording-time garbage).
        let bad = pack_taau_cbv([64, 64], [128, 128], 3);
        let mut prev = Some(2);
        let got = resolve_taau_constants(recorded, Some(&bad), input, output, &mut prev);
        assert_eq!(got.jitter, [0.0, 0.0]);
        assert_eq!(got.exposure, 1.0);
        assert!(got.reset);
        assert!(got.jitter.iter().all(|v| v.is_finite()));
        assert_eq!(prev, Some(2), "rejected header must not advance the frame cursor");
        // All-zero / uninitialized buffer.
        let zero = [0u8; TAAU_CBV_LEN];
        let got = resolve_taau_constants(recorded, Some(&zero), input, output, &mut prev);
        assert_eq!(got.jitter, [0.0, 0.0]);
        assert!(got.reset);
    }

    /// Unreadable CBV falls back to safe zeros / unit exposure without NaNs.
    #[test]
    fn unreadable_cbv_falls_back_to_recording_constants() {
        let recorded = Constants {
            left_out: true,
            ..Constants::default()
        };
        let mut prev = Some(5);
        let got = resolve_taau_constants(recorded, None, [1280, 720], [1920, 1080], &mut prev);
        assert_eq!(got, recorded);
        let mut first = None;
        let got = resolve_taau_constants(recorded, None, [1280, 720], [1920, 1080], &mut first);
        assert!(got.reset, "first frame still resets when CBV is unreadable");
    }

    /// First accepted frame and non-monotonic / jumped counters force reset=true.
    #[test]
    fn first_frame_and_frame_counter_jumps_force_reset() {
        let recorded = Constants::default();
        let input = [1280, 720];
        let output = [1920, 1080];
        let mut prev = None;
        let c0 = resolve_taau_constants(
            recorded,
            Some(&pack_taau_cbv(input, output, 0)),
            input,
            output,
            &mut prev,
        );
        assert!(c0.reset);
        assert_eq!(prev, Some(0));
        let c1 = resolve_taau_constants(
            recorded,
            Some(&pack_taau_cbv(input, output, 1)),
            input,
            output,
            &mut prev,
        );
        assert!(!c1.reset);
        // Jump 1→5.
        let jump = resolve_taau_constants(
            recorded,
            Some(&pack_taau_cbv(input, output, 5)),
            input,
            output,
            &mut prev,
        );
        assert!(jump.reset);
        assert_eq!(prev, Some(5));
        // Non-monotonic 5→4.
        let back = resolve_taau_constants(
            recorded,
            Some(&pack_taau_cbv(input, output, 4)),
            input,
            output,
            &mut prev,
        );
        assert!(back.reset);
        assert_eq!(prev, Some(4));
    }

    /// Positive control: matching header accepts; negative: NaN dim word rejects.
    #[test]
    fn taau_cbv_header_positive_and_negative_controls() {
        let input = [1280, 720];
        let output = [1920, 1080];
        let good = pack_taau_cbv(input, output, 1);
        let mut words = [0u32; TAAU_CBV_LEN / 4];
        for (i, w) in words.iter_mut().enumerate() {
            *w = u32::from_le_bytes(good[i * 4..i * 4 + 4].try_into().unwrap());
        }
        assert!(taau_cbv_header_ok(&words, input, output));
        words[0] = f32::NAN.to_bits();
        assert!(!taau_cbv_header_ok(&words, input, output));
        words[0] = (input[0] as f32).to_bits();
        words[4] = f32::INFINITY.to_bits();
        assert!(!taau_cbv_header_ok(&words, input, output));
    }

    /// TAAU words[12..13] are MetalFX offsets in render pixels: pass-through, no second negation.
    #[test]
    fn taau_jitter_is_metalfx_offsets_not_negated_again() {
        let j = [-0.017_456, -0.005_219];
        assert_eq!(map_taau_jitter_to_metalfx(j), j);
        assert_eq!(map_taau_jitter_to_metalfx([0.25, -0.5]), [0.25, -0.5]);
        // Bounds: typical R2 ±0.5; reject beyond TAAU_JITTER_MAX.
        let mut words = [0u32; TAAU_CBV_LEN / 4];
        words[TAAU_JITTER_WORDS[0]] = (-0.49f32).to_bits();
        words[TAAU_JITTER_WORDS[1]] = 0.49f32.to_bits();
        assert_eq!(decode_taau_jitter(&words), [-0.49, 0.49]);
        words[TAAU_JITTER_WORDS[0]] = 4.1f32.to_bits();
        assert_eq!(decode_taau_jitter(&words), [0.0, 0.0]);
        // Not NDC: values stay in pixel units (magnitude << 1 for subpixel), never scaled by 2.
        let cbv = pack_taau_cbv_full([1280, 720], [1920, 1080], 2, j, 1.0, false);
        let mut prev = Some(1);
        let got = resolve_taau_constants(Constants::default(), Some(&cbv), [1280, 720], [1920, 1080], &mut prev);
        assert_eq!(got.jitter, j);
    }

    /// `6-mfx` requires both TAA history UAVs (1.17 and 1.20); MetalFX copies into each.
    #[test]
    fn taau_out2_is_required_and_wired_as_companion_output() {
        assert_eq!(TAAU_OUT1, (1, 17));
        assert_eq!(TAAU_OUT2, (1, 20));
        let constants = Constants {
            left_out: true,
            ..Constants::default()
        };
        let root: Vec<Option<Root<Metal>>> = vec![None; 4];
        let named = |_: &[Option<Root<Metal>>], at: (usize, usize), write: bool| {
            Some(format!("{}.{} {write}", at.0, at.1))
        };
        TAAU_PREV_FRAME.set(None);
        let pass = build_pass(true, true, constants, &root, &root, named).expect("both UAVs");
        assert_eq!(pass.output, "1.17 true");
        assert_eq!(pass.output2.as_deref(), Some("1.20 true"));
        let miss = |_: &[Option<Root<Metal>>], at: (usize, usize), _| (at != TAAU_OUT2).then_some(());
        assert!(build_pass(true, true, constants, &root, &root, miss).is_none());
    }

    #[test]
    fn interp_capture_mode_parses_and_builds_capture_only_pass() {
        assert!(!interp_capture_from_env(None));
        assert!(!interp_capture_from_env(Some("")));
        assert!(!interp_capture_from_env(Some("off")));
        assert!(!interp_capture_from_env(Some("0")));
        assert!(interp_capture_from_env(Some("check")));
        assert!(interp_capture_from_env(Some("on")));
        assert!(interp_capture_from_env(Some(" 1 ")));

        let root: Vec<Option<Root<Metal>>> = vec![None; 4];
        let named = |_: &[Option<Root<Metal>>], at: (usize, usize), write: bool| {
            // Even without TAAU_OUT2, capture_only still snapshots depth + motion cleanly.
            (at != TAAU_OUT2).then(|| format!("{}.{} {write}", at.0, at.1))
        };
        TAAU_PREV_FRAME.set(None);
        let pass = build_pass_with_mode(
            true,
            false,
            true,
            Constants { taau: true, ..Constants::default() },
            &root,
            &root,
            named,
        )
        .expect("capture_only pass");
        assert!(pass.capture_only);
        assert!(!pass.replace);
        assert_eq!(pass.depth, "1.4 false");
        assert_eq!(pass.motion, "1.10 false");
    }
}
