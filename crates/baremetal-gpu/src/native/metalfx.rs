//! `BAREMETAL_UPSCALER=9` and `9-check` (#745): after the title's FidelityFX output pass, MetalFX
//! temporal upscaling runs on the inputs FidelityFX's main pass read. With `9` its output
//! replaces FidelityFX's (the backend's `metalfx_upscale`); with `9-check` it is compared with
//! FidelityFX's and the picture does not change (`metalfx_check`). The title runs FidelityFX
//! (kind 7) either way. `6-mfx-probe` keeps the title's own upscaler (kind 6) and logs the first
//! three dispatches of its TAAU shaders. Unset, the only cost is one switch read per dispatch.
//!
//! What the passes bind, from the E1.1 findings (#745): the main pass `a5c970cce63a623f` reads
//! colour at SRV table 1 entry 3, depth at 1.2 and motion vectors at 1.1; the output pass
//! `39ef10815cb825a0` writes the output at UAV table 0 entry 2, and both take the upscaler's
//! constants as root CBV 3: the jitter in render pixels at +0x18 and the reset flag at +0x48.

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
/// The root slot of the upscaler's constants (#745).
const CONSTANTS: usize = 3;

/// One frame's upscaler constants, and whether FidelityFX's chain was left out that frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Constants {
    pub jitter: [f32; 2],
    pub reset: bool,
    pub left_out: bool,
}

/// Reads the constants: the jitter at +0x18 and the reset flag at +0x48 (#745).
fn decode(bytes: &[u8; 0x4c]) -> Constants {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
    Constants {
        jitter: [f32::from_bits(word(0x18)), f32::from_bits(word(0x1c))],
        reset: word(0x48) != 0,
        left_out: false,
    }
}

/// What `BAREMETAL_UPSCALER` asks of MetalFX: nothing, the check (`9-check`, false) or the
/// upscale (`9`, true). `6-mfx-probe` is a bind dump only and does not turn this on.
pub(crate) fn mode(spec: &str) -> Option<bool> {
    match spec.trim() {
        "9-check" => Some(false),
        "9" => Some(true),
        _ => None,
    }
}

fn asked() -> Option<bool> {
    static MODE: OnceLock<Option<bool>> = OnceLock::new();
    *MODE.get_or_init(|| mode(&baremetal_core::switches::UPSCALER.var().ok()?))
}

pub(super) fn on() -> bool {
    asked().is_some()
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

/// Whether the compute dispatch about to be recorded in `l` is one of FidelityFX's that `9`
/// leaves out: MetalFX's output replaces the chain's (#745). Only while MetalFX writes it: until
/// its scaler is made, while one is remade, and after it could not run, FidelityFX runs.
pub(super) fn skip(l: &MetalList) -> bool {
    if asked() != Some(true) {
        return false;
    }
    let Some(shader) = crate::pipeline::compute_shader(l.pipeline as crate::object::This) else {
        return false;
    };
    let (skipped, open) = chain_step(
        baremetal_metal::gfx::metalfx_upscale::running(),
        &shader.hash,
        OPEN.get(),
        std::ptr::from_ref(l) as usize,
    );
    OPEN.set(open);
    skipped
}

/// Locked path for [`skip`]/[`after`]: FidelityFX under `9`/`9-check` (#16), or TAAU under
/// `6-mfx-probe` (first three of each). Other dispatches stay list-local.
pub(super) fn takes_lock(l: &MetalList) -> bool {
    let Some(shader) = crate::pipeline::compute_shader(l.pipeline as crate::object::This) else {
        return false;
    };
    (on() && in_chain(&shader.hash))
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

/// After a dispatch was recorded in `l` (or left out, [`skip`]): keeps the main pass's root, and
/// after the output pass records MetalFX beside it. `6-mfx-probe` logs TAAU binds (first 3 each).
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
    let [color, depth, motion] = [COLOR, DEPTH, MOTION].map(|at| image(inputs, at, false));
    let output = image(root, OUT, true);
    let bound = [&color, &depth, &motion, &output].map(Option::is_some);
    let (Some(color), Some(depth), Some(motion), Some(output)) = (color, depth, motion, output)
    else {
        static SAID: std::sync::Once = std::sync::Once::new();
        let said = "metalfx check: not every texture is bound (colour, depth, motion, output)";
        SAID.call_once(|| tracing::warn!(?bound, root = ?inputs.get(1).map(shape), "{said}"));
        UNBOUND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if constants.left_out {
            baremetal_metal::gfx::metalfx_upscale::missed();
        }
        baremetal_metal::gfx::metalfx_upscale::stop();
        return None;
    };
    compare_at_submission(constants, self::constants(root));
    let (jitter, reset, replace) = (constants.jitter, constants.reset, asked() == Some(true));
    Some(UpscalePass {
        color,
        depth,
        motion,
        output,
        jitter,
        reset,
        replace,
        left_out: constants.left_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn only_9_and_9_check_turn_metalfx_on() {
        assert_eq!(mode("9-check"), Some(false));
        assert_eq!(mode(" 9-check "), Some(false));
        assert_eq!(mode("9"), Some(true));
        assert_eq!(mode(" 9 "), Some(true));
        for other in ["7", "6", "6-mfx", "6-mfx-probe", "8", "9check", "99", ""] {
            assert_eq!(mode(other), None, "{other}");
        }
    }

    #[test]
    fn taau_probe_counts_only_its_shaders() {
        assert!(probe_n(TAAU_PRE).is_some());
        assert!(probe_n(TAAU).is_some());
        assert!(probe_n(MAIN).is_none());
        assert!(probe_n(OUTPUT).is_none());
    }

    /// The pass takes the main pass's colour, depth and motion and the output pass's output.
    #[test]
    fn the_pass_takes_each_texture_from_its_entry() {
        let constants = Constants {
            jitter: [0.25, -0.5],
            reset: true,
            left_out: false,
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
        assert_eq!((pass.jitter, pass.reset), ([0.25, -0.5], true));
        let missing =
            |_: &[Option<Root<Metal>>], at: (usize, usize), _| (at != DEPTH).then_some(());
        assert!(super::pass(constants, &none, &other, missing).is_none());
    }
}
