//! Static x86-64 -> ARM64 recompiler foundation. See `docs/recompiler.md`.

pub mod analyze;
pub mod discover;
pub mod host_lib;
pub mod image;
pub mod lift;
pub mod saved_regs;
pub mod tso_relaxed;
pub mod write_spill;

use std::cell::RefCell;

thread_local! {
    static RO_RANGES: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// Non-writable PE section VA ranges for `BAREMETAL_LIFT_MEM_RO_PLAIN` (set while lifting an image).
pub fn set_ro_ranges(ranges: Vec<(u64, u64)>) {
    RO_RANGES.with(|r| *r.borrow_mut() = ranges);
}

pub(crate) fn va_is_ro(va: u64) -> bool {
    RO_RANGES.with(|r| r.borrow().iter().any(|&(s, e)| va >= s && va < e))
}

fn install_ro_ranges(img: &Image) {
    if !std::env::var_os("BAREMETAL_LIFT_MEM_RO_PLAIN").is_some_and(|v| v != "0" && v != "false") {
        set_ro_ranges(Vec::new());
        return;
    }
    let base = img.info.image_base;
    let ranges = img
        .info
        .sections
        .iter()
        .filter(|s| s.characteristics & image::SCN_WRITE == 0)
        .map(|s| {
            let start = base + s.rva as u64;
            (start, start + s.virtual_size.max(s.file_size) as u64)
        })
        .collect();
    set_ro_ranges(ranges);
}

/// Files a host needs next to a lifted unit: the runtime header and prototype host.
pub const RT_HOST_C: &str = include_str!("rt_host.c");
/// For an image built as a dylib of its own (several images in one process): its `IMG` and unit record.
pub const RT_UNIT_C: &str = include_str!("rt_unit.c");
pub const HARNESS_H: &str = include_str!("harness.h");

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{Context, Result};
use image::{Func, Image};

type Tables = BTreeMap<u64, Vec<u64>>;

fn tables_for(img: &Image, f: &Func, ins: &[iced_x86::Instruction]) -> Tables {
    let base = img.info.image_base;
    // A jump can have several tables (an interpreter's alternative handler tables): its cases are all of theirs.
    let mut m = Tables::new();
    for t in analyze::find_jump_tables(img, f, ins) {
        let v: &mut Vec<u64> = m.entry(base + t.jmp_rva as u64).or_default();
        v.extend(t.targets.iter().map(|&r| base + r as u64).filter(|x| !v.contains(x)).collect::<Vec<_>>());
    }
    m
}

/// Entry-point functions with their chained `.pdata` parts attached (cold blocks and funclets
/// continue a parent through the unwind info's chain pointer). A part whose parent is unknown is dropped.
pub fn group_chained(img: &Image, all: Vec<Func>) -> Vec<(Func, Vec<Func>)> {
    let mut parts: std::collections::HashMap<u32, Vec<Func>> = Default::default();
    let by_begin: std::collections::HashMap<u32, Func> = all.iter().map(|f| (f.begin, *f)).collect();
    for f in all.iter().filter(|f| f.chained) {
        let mut root = *f;
        for _ in 0..8 {
            match img.chain_parent(&root).and_then(|p| by_begin.get(&p)) {
                Some(p) => root = *p,
                None => break,
            }
            if !root.chained {
                break;
            }
        }
        if !root.chained {
            parts.entry(root.begin).or_default().push(*f);
        }
    }
    all.into_iter()
        .filter(|f| !f.chained)
        .map(|f| {
            let mut p = parts.remove(&f.begin).unwrap_or_default();
            p.sort_by_key(|x| x.begin);
            (f, p)
        })
        .collect()
}

/// Decodes a function and its merged parts into one instruction list (parent first).
fn decode_group(img: &Image, f: &Func, parts: &[Func]) -> (Vec<iced_x86::Instruction>, bool) {
    let once = |data: &[(u64, u64)]| {
        let (mut ins, mut bad) = analyze::decode_function_ext(img, f, data);
        for p in parts {
            let (i2, b2) = analyze::decode_function_ext(img, p, data);
            ins.extend(i2);
            bad |= b2;
        }
        (ins, bad)
    };
    let first = once(&[]);
    if parts.is_empty() {
        return first;
    }
    // A part's tables can sit in another part: decode again with every table of the group known to be data.
    let base = img.info.image_base;
    let data: Vec<(u64, u64)> = analyze::find_jump_tables(img, f, &first.0)
        .iter()
        .filter(|t| t.bounded)
        .map(|t| (base + t.table_rva as u64, base + t.table_rva as u64 + (t.targets.len() as u32 * t.entry_size) as u64))
        .collect();
    if data.is_empty() { first } else { once(&data) }
}

fn extra_ranges(img: &Image, parts: &[Func]) -> Vec<(u64, u64)> {
    let base = img.info.image_base;
    parts.iter().map(|p| (base + p.begin as u64, base + p.end as u64)).collect()
}

fn landing_pads(img: &Image, f: &Func) -> Vec<u64> {
    img.landing_pads(f).iter().map(|&r| img.info.image_base + r as u64).collect()
}

/// What code reachable from the functions' own starts jumps to, calls or takes the address of, and the bases of the
/// jump tables (data, though `lea rcx, [table]` takes their address: clang keeps tables in .text after other functions),
/// and the orphan blocks: code right after an unconditional jump or a return that nothing reachable branches to, so
/// only an indirect transfer (an unrecovered table, an EH continuation) can enter it.
fn reachable_targets(img: &Image, groups: &[(Func, Vec<Func>)]) -> (HashSet<u64>, HashSet<u64>, HashSet<u64>) {
    let base = img.info.image_base;
    let threads = worker_count();
    std::thread::scope(|sc| {
        let hs: Vec<_> = groups
            .chunks(groups.len().div_ceil(threads).max(1))
            .map(|part| {
                sc.spawn(move || {
                    let (mut targeted, mut bases, mut orphans) = (HashSet::new(), HashSet::new(), HashSet::new());
                    for (f, parts) in part {
                        let (ins, _) = decode_group(img, f, parts);
                        bases.extend(analyze::find_jump_tables(img, f, &ins).iter().map(|t| base + t.table_rva as u64));
                        let fin = lift::FuncIn {
                            begin_va: base + f.begin as u64,
                            end_va: base + f.end as u64,
                            ins: &ins,
                            tables: tables_for(img, f, &ins),
                            extra: extra_ranges(img, parts),
                            landing_pads: landing_pads(img, f),
                            entries: vec![],
                        };
                        let seen = lift::reachable(&fin);
                        for i in ins.iter().filter(|i| seen.contains(&i.ip())) {
                            if i.op0_kind() == iced_x86::OpKind::NearBranch64 {
                                targeted.insert(i.near_branch_target());
                            } else if i.mnemonic() == iced_x86::Mnemonic::Lea && i.is_ip_rel_memory_operand() {
                                targeted.insert(i.ip_rel_memory_address());
                            }
                        }
                        orphans.extend(orphan_blocks(&ins, &seen));
                    }
                    (targeted, bases, orphans)
                })
            })
            .collect();
        let (mut t, mut b, mut o) = (HashSet::new(), HashSet::new(), HashSet::new());
        for h in hs {
            let (t2, b2, o2) = h.join().unwrap();
            t.extend(t2);
            b.extend(b2);
            o.extend(o2);
        }
        (t, b, o)
    })
}

/// Block starts right after an unconditional jump, a return or a `jmp reg` that nothing in `seen` (the code reachable
/// from the start and the recovered tables) reaches: only an indirect transfer can enter them. Padding (`int3`, `nop`)
/// is none.
fn orphan_blocks(ins: &[iced_x86::Instruction], seen: &HashSet<u64>) -> Vec<u64> {
    use iced_x86::{FlowControl as FC, Mnemonic as M};
    ins.windows(2)
        .filter(|w| {
            w[0].next_ip() == w[1].ip()
                && !seen.contains(&w[1].ip())
                && matches!(w[0].flow_control(), FC::UnconditionalBranch | FC::Return | FC::IndirectBranch)
                && !matches!(w[1].mnemonic(), M::Int3 | M::Nop)
        })
        .map(|w| w[1].ip())
        .collect()
}

/// The direct call, jump and branch targets (and executable `lea [rip + x]` addresses) in each function that land
/// inside another one, not at its start: hand-written CRT routines share their tails, and a jump into the middle of
/// one went to the dispatcher, which has no function there. Keyed by the begin of the function they are in (VAs),
/// for those of its instructions; not for functions with landing pads.
/// A target that gets no entry (its function has landing pads, or it is inside an instruction) stays with the
/// dispatcher; reachable code jumping there is a hard finding of [`check_image`].
/// `extra` (the runtime seeds: targets a run reached through the dispatcher) inside a function always ask for an
/// entry, whether or not code names them; [`check_image`] reports one that gets none.
pub fn inner_entries(img: &Image, groups: &[(Func, Vec<Func>)], extra: &[u32]) -> HashMap<u32, Vec<u64>> {
    let base = img.info.image_base;
    // Every extent (a function and its chained parts) with the group it belongs to, by begin.
    let mut extents: Vec<(u32, u32, usize)> = groups
        .iter()
        .enumerate()
        .flat_map(|(g, (f, parts))| std::iter::once((f.begin, f.end, g)).chain(parts.iter().map(move |p| (p.begin, p.end, g))))
        .collect();
    extents.sort_unstable();
    let group_of = |t: u32| {
        let k = extents.partition_point(|e| e.0 <= t);
        (k > 0 && t < extents[k - 1].1).then(|| extents[k - 1].2)
    };
    let starts: HashSet<u32> = groups.iter().map(|(f, _)| f.begin).collect();
    let mut wanted: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    for (g, (f, parts)) in groups.iter().enumerate() {
        for e in std::iter::once(f).chain(parts.iter()) {
            for t in discover::sweep(img, e.begin, e.end) {
                if starts.contains(&t) {
                    continue;
                }
                match group_of(t) {
                    Some(h) if h != g => {
                        wanted.entry(h).or_default().insert(t);
                    }
                    _ => {}
                }
            }
        }
    }
    // The sweep decodes junk too: keep the targets that reachable code names, and no table base.
    let (targeted, table_bases, orphans) = reachable_targets(img, groups);
    for ts in wanted.values_mut() {
        ts.retain(|&t| {
            let va = base + t as u64;
            targeted.contains(&va) && !table_bases.contains(&va)
        });
    }
    // Backstop for indirect targets no table recovery found (a run's fallback costs a run per address): every orphan
    // block gets an entry. Few (dozens on the title), so the copied bodies cost little.
    for &va in &orphans {
        let t = (va - base) as u32;
        if let Some(g) = group_of(t).filter(|_| !table_bases.contains(&va)) {
            wanted.entry(g).or_default().insert(t);
        }
    }
    // A run reached these, so they are code whatever the static pass saw.
    for &t in extra.iter().filter(|t| !starts.contains(t)) {
        if let Some(g) = group_of(t) {
            wanted.entry(g).or_default().insert(t);
        }
    }
    let mut out = HashMap::new();
    for (g, ts) in wanted {
        let (f, parts) = &groups[g];
        if !landing_pads(img, f).is_empty() {
            continue;
        }
        let (ins, _) = decode_group(img, f, parts);
        let ips: HashSet<u64> = ins.iter().map(|i| i.ip()).collect();
        let at: Vec<u64> = ts.into_iter().map(|t| base + t as u64).filter(|va| ips.contains(va)).collect();
        if !at.is_empty() {
            out.insert(f.begin, at);
        }
    }
    out
}

/// The functions to lift, grouped with their chained parts: [`discover::discover_with`] closed over the code the lifter
/// reaches. Discovery walks each function from its start and stops at a `jmp reg`, so the tail calls in the cases of a
/// switch (reached through its table) were never seen, and a direct jump there went to the dispatcher with no function
/// at the target. Each round adds the direct targets of reachable instructions that lie in no extent, until none is left.
pub fn groups(img: &Image, extra: &[u32]) -> Result<Vec<(Func, Vec<Func>)>> {
    let base = img.info.image_base;
    let mut seeds = extra.to_vec();
    let mut padded = false;
    for _ in 0..12 {
        let groups = group_chained(img, discover::discover_with(img, &seeds)?);
        let mut extents: Vec<(u32, u32)> = groups.iter().flat_map(|(f, p)| std::iter::once((f.begin, f.end)).chain(p.iter().map(|p| (p.begin, p.end)))).collect();
        extents.sort_unstable();
        let covered = |t: u32| {
            let k = extents.partition_point(|e| e.0 <= t);
            k > 0 && t < extents[k - 1].1
        };
        let starts: HashSet<u64> = groups.iter().map(|(f, _)| base + f.begin as u64).collect();
        let is_func = |va: u64| starts.contains(&va);
        let threads = worker_count();
        let found: BTreeSet<u32> = std::thread::scope(|sc| {
            let hs: Vec<_> = groups
                .chunks(groups.len().div_ceil(threads).max(1))
                .map(|part| {
                    sc.spawn(move || {
                        let mut out = BTreeSet::new();
                        for (f, parts) in part {
                            let (ins, _) = decode_group(img, f, parts);
                            let fin = lift::FuncIn {
                                begin_va: base + f.begin as u64,
                                end_va: base + f.end as u64,
                                ins: &ins,
                                tables: tables_for(img, f, &ins),
                                extra: extra_ranges(img, parts),
                                landing_pads: landing_pads(img, f),
                                entries: vec![],
                            };
                            let seen = lift::reachable(&fin);
                            for i in ins.iter().filter(|i| seen.contains(&i.ip())) {
                                if matches!(i.flow_control(), iced_x86::FlowControl::Call | iced_x86::FlowControl::UnconditionalBranch | iced_x86::FlowControl::ConditionalBranch)
                                    && i.op0_kind() == iced_x86::OpKind::NearBranch64
                                {
                                    let t = i.near_branch_target();
                                    let r = t.wrapping_sub(base) as u32;
                                    if !is_func(t) && !fin.contains(t) && img.is_exec(r) && !covered(r) {
                                        out.insert(r);
                                    }
                                }
                                // `lea reg, [rip + f]` of code in no extent: a callback or thunk reached only
                                // through the pointer. Discovery drops such a target when it lies inside the walk
                                // limit of the gap function holding the `lea`, before that function's end is known.
                                if i.mnemonic() == iced_x86::Mnemonic::Lea && i.is_ip_rel_memory_operand() {
                                    let t = i.ip_rel_memory_address();
                                    let r = t.wrapping_sub(base);
                                    if r < u32::MAX as u64
                                        && !is_func(t)
                                        && !fin.contains(t)
                                        && img.is_exec(r as u32)
                                        && !covered(r as u32)
                                        && discover::plausible_start(img, r as u32)
                                    {
                                        out.insert(r as u32);
                                    }
                                }
                            }
                        }
                        out
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        if found.is_empty() {
            // Closed: once, add the starts past padding in what is left (a run reached such functions only through
            // base + offset from data), and close again over their targets.
            if padded {
                return Ok(groups);
            }
            padded = true;
            let pads = discover::padding_starts(img, &extents);
            if pads.is_empty() {
                return Ok(groups);
            }
            seeds.extend(pads);
            continue;
        }
        seeds.extend(found);
    }
    anyhow::bail!("function discovery did not close in 12 rounds")
}

/// A stubbed function: its RVA and why it did not lift.
pub type Stub = (u32, String);

/// BAREMETAL_LIFT_ABI_SPILL=1 (#745): call sites spill only what the Windows x64 ABI lets a callee read
/// ([`saved_regs`]). Read by the lifter, so `lift-all.sh` puts it in the lift's key.
pub fn abi_spill() -> bool {
    std::env::var("BAREMETAL_LIFT_ABI_SPILL").is_ok_and(|v| v == "1")
}

static TSO_RELAXED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// BAREMETAL_LIFT_TSO=relaxed (#745, L4, [`tso_relaxed`]): 128-bit shared accesses are plain, with a barrier only
/// where x86 ordering needs one. Read by the lifter, so `lift-all.sh` keys the lift by it.
pub fn tso_relaxed() -> bool {
    match TSO_RELAXED.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("BAREMETAL_LIFT_TSO").is_ok_and(|v| v == "relaxed"),
    }
}

/// Overrides the environment for [`tso_relaxed`] in this process (the litmus test lifts the same unit both ways).
pub fn set_tso_relaxed(on: bool) {
    TSO_RELAXED.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// BAREMETAL_LIFT_WRITE_SPILL (#745, [`write_spill`]): 1 spills only the registers the function writes; check also
/// compares the others with the `Cpu` and logs a difference. Read by the lifter, so `lift-all.sh` keys the lift by it.
pub fn write_spill() -> write_spill::Mode {
    match std::env::var("BAREMETAL_LIFT_WRITE_SPILL").as_deref() {
        Ok("1") => write_spill::Mode::Narrow,
        Ok("check") => write_spill::Mode::Check,
        _ => write_spill::Mode::Full,
    }
}

/// [`saved_regs::reads_saved`] over the code of `img`, remembered per callee (the lifting threads share it).
struct SavedReads<'a> {
    img: &'a Image<'a>,
    seen: std::sync::Mutex<HashMap<u64, bool>>,
}

impl<'a> SavedReads<'a> {
    fn new(img: &'a Image<'a>) -> Self {
        Self { img, seen: Default::default() }
    }

    fn get(&self, va: u64) -> bool {
        if let Some(&v) = self.seen.lock().unwrap().get(&va) {
            return v;
        }
        let base = self.img.info.image_base;
        let code = |at: u64| {
            let rva = u32::try_from(at.checked_sub(base)?).ok()?;
            self.img.is_exec(rva).then(|| self.img.bytes(rva, 16)).flatten()
        };
        let v = saved_regs::reads_saved(&code, va);
        self.seen.lock().unwrap().insert(va, v);
        v
    }
}

/// Lifts every non-chained `.pdata` function of `img` into one C unit.
pub fn lift_image(img: &Image) -> Result<lift::Unit> {
    lift_image_with_host_lib(img, host_lib::HostLibMode::Off)
}

/// As [`lift_image`], with optional L2 native host replacements (`host_lib`).
pub fn lift_image_with_host_lib(img: &Image, mode: host_lib::HostLibMode) -> Result<lift::Unit> {
    install_ro_ranges(img);
    let funcs = groups(img, &[])?;
    let base = img.info.image_base;
    let starts: HashSet<u64> = funcs.iter().map(|(f, _)| base + f.begin as u64).collect();
    let hl_matches = if mode == host_lib::HostLibMode::Off {
        HashMap::new()
    } else {
        host_lib::scan(img, &funcs, &HashMap::new())
    };
    let decoded: Vec<_> = funcs
        .iter()
        .map(|(f, parts)| {
            let (ins, _) = decode_group(img, f, parts);
            let tables = tables_for(img, f, &ins);
            (f, parts, ins, tables)
        })
        .collect();
    let fins: Vec<lift::FuncIn> = decoded
        .iter()
        .map(|(f, parts, ins, tables)| lift::FuncIn {
            begin_va: base + f.begin as u64,
            end_va: base + f.end as u64,
            ins,
            tables: tables.clone(),
            extra: extra_ranges(img, parts),
            landing_pads: landing_pads(img, f),
            entries: vec![],
        })
        .collect();
    let is_func = |va: u64| starts.contains(&va);
    let saved = SavedReads::new(img);
    let reads = |va: u64| saved.get(va);
    let mut unit = host_lib::lift_unit(
        &lift::Ctx {
            image_base: base,
            is_func: &is_func,
            saved_reads: abi_spill().then_some(&reads as &(dyn Fn(u64) -> bool + Sync)),
        },
        &fins,
        &hl_matches,
        mode,
    );
    unit.c.push_str(&image_id_of(img)?.c_definition());
    Ok(unit)
}

/// The id a lifted unit of `img` records (`rt_image_id`).
fn image_id_of(img: &Image) -> Result<image::ImageId> {
    image::ImageId::of_headers(img.data).context("the image has no PE32+ headers to identify it by")
}

fn unit_name(ext: bool, n_old: &mut usize, n_new: &mut usize) -> String {
    let n = if ext { n_new } else { n_old };
    *n += 1;
    if ext { format!("tu_x{:04}", *n - 1) } else { format!("tu_{:05}", *n - 1) }
}

/// Writes `data` to `path` unless the file already holds exactly that, so an unchanged unit keeps its modification time
/// and a build tool (make) skips recompiling it: a lifter fix rebuilds only the units whose generated C changed.
fn write_if_changed(path: &std::path::Path, data: impl AsRef<[u8]>) -> std::io::Result<()> {
    if std::fs::read(path).is_ok_and(|old| old == data.as_ref()) {
        return Ok(());
    }
    std::fs::write(path, data)
}

/// Bound the recompiler's parallel work when it shares a machine with other runs.
fn worker_count() -> usize {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::env::var("BMVI_LIFT_JOBS")
        .ok()
        .and_then(|value| value.parse::<std::num::NonZeroUsize>().ok())
        .map_or(available, |jobs| jobs.get().min(available))
}

/// Largest amount of x86 code (bytes) one split unit may hold.
pub const UNIT_BYTES: usize = 600_000;

/// Writes the whole image as `tu_*.c` files of `per_unit` functions, plus `table.c`, `rt.h` and
/// `rt_host.c`, into `dir`. Returns (functions, lifted, stubbed, units).
pub fn lift_image_split(
    img: &Image,
    dir: &std::path::Path,
    per_unit: usize,
    extra: &[u32],
) -> Result<(usize, usize, Vec<Stub>, usize)> {
    lift_image_split_with_host_lib(img, dir, per_unit, extra, host_lib::HostLibMode::Off)
}

/// As [`lift_image_split`], with optional L2 native host replacements (`host_lib`).
pub fn lift_image_split_with_host_lib(
    img: &Image,
    dir: &std::path::Path,
    per_unit: usize,
    extra: &[u32],
    host_lib_mode: host_lib::HostLibMode,
) -> Result<(usize, usize, Vec<Stub>, usize)> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    install_ro_ranges(img);
    let funcs = groups(img, extra)?;
    // Functions only the extra seeds found go into units of their own (`tu_x*.c`), so adding seeds to a built title
    // does not move the others between units.
    let plain: HashSet<u32> = if extra.is_empty() {
        HashSet::new()
    } else {
        groups(img, &[])?.iter().map(|(f, _)| f.begin).collect()
    };
    let base = img.info.image_base;
    let entries = inner_entries(img, &funcs, extra);
    eprintln!(
        "{} entries inside {} functions (jumps into the middle of them)",
        entries.values().map(Vec::len).sum::<usize>(),
        entries.len()
    );
    let starts: HashSet<u64> = funcs
        .iter()
        .map(|(f, _)| base + f.begin as u64)
        .chain(entries.values().flatten().copied())
        .collect();
    let is_func = |va: u64| starts.contains(&va);
    let saved = SavedReads::new(img);
    let reads = |va: u64| saved.get(va);
    let ctx = lift::Ctx {
        image_base: base,
        is_func: &is_func,
        saved_reads: abi_spill().then_some(&reads as &(dyn Fn(u64) -> bool + Sync)),
    };
    let hl_matches = if host_lib_mode == host_lib::HostLibMode::Off {
        HashMap::new()
    } else {
        let m = host_lib::scan(img, &funcs, &entries);
        eprintln!("host_lib ({host_lib_mode:?}): {} signature-matched functions", m.len());
        m
    };
    std::fs::create_dir_all(dir)?;
    write_if_changed(&dir.join("rt.h"), lift::RT_HEADER)?;
    if host_lib_mode != host_lib::HostLibMode::Off {
        write_if_changed(&dir.join("rt_host_lib.h"), host_lib::RT_HOST_LIB_H)?;
    }
    write_if_changed(&dir.join("rt_host.c"), RT_HOST_C)?;
    write_if_changed(&dir.join("rt_unit.c"), RT_UNIT_C)?;
    let mut all: Vec<u64> = starts.iter().copied().collect();
    all.sort_unstable();
    let pads: Vec<(u64, u64)> = funcs
        .iter()
        .flat_map(|(f, _)| landing_pads(img, f).into_iter().map(move |p| (base + f.begin as u64, p)))
        .collect();
    let table = lift::table_unit(base, &all, &pads) + &image_id_of(img)?.c_definition();
    write_if_changed(&dir.join("table.c"), table)?;
    // Units are `per_unit` functions, further cut so no unit holds more than UNIT_BYTES of x86 code
    // (a few giant functions would otherwise make one unit take far longer than the rest).
    let (old, new): (Vec<_>, Vec<_>) = funcs.iter().cloned().partition(|(f, _)| extra.is_empty() || plain.contains(&f.begin));
    type Chunk<'a> = (String, &'a [(Func, Vec<Func>)]);
    let mut chunks: Vec<Chunk> = vec![];
    let (mut n_old, mut n_new) = (0, 0);
    for (list, ext) in [(&old, false), (&new, true)] {
    for part in list.chunks(per_unit) {
        let (mut from, mut bytes) = (0, 0usize);
        for (i, (f, parts)) in part.iter().enumerate() {
            let sz = (f.end - f.begin) as usize + parts.iter().map(|p| (p.end - p.begin) as usize).sum::<usize>();
            if i > from && bytes + sz > UNIT_BYTES {
                chunks.push((unit_name(ext, &mut n_old, &mut n_new), &part[from..i]));
                (from, bytes) = (i, 0);
            }
            bytes += sz;
        }
        chunks.push((unit_name(ext, &mut n_old, &mut n_new), &part[from..]));
    }
    }
    let threads = worker_count();
    let (next, lifted, stubbed) = (AtomicUsize::new(0), AtomicUsize::new(0), std::sync::Mutex::new(vec![]));
    std::thread::scope(|sc| -> Result<()> {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| -> Result<()> {
                    loop {
                        let n = next.fetch_add(1, Relaxed);
                        let Some((name, part)) = chunks.get(n) else {
                            return Ok(());
                        };
                        let decoded: Vec<_> = part
                            .iter()
                            .map(|(f, parts)| {
                                let (ins, _) = decode_group(img, f, parts);
                                let tables = tables_for(img, f, &ins);
                                (f, parts, ins, tables)
                            })
                            .collect();
                        let fins: Vec<lift::FuncIn> = decoded
                            .iter()
                            .map(|(f, parts, ins, tables)| lift::FuncIn {
                                begin_va: base + f.begin as u64,
                                end_va: base + f.end as u64,
                                ins,
                                tables: tables.clone(),
                                extra: extra_ranges(img, parts),
                                landing_pads: landing_pads(img, f),
                                entries: entries.get(&f.begin).cloned().unwrap_or_default(),
                            })
                            .collect();
                        let u = host_lib::lift_part(&ctx, &fins, &hl_matches, host_lib_mode);
                        lifted.fetch_add(u.lifted.len(), Relaxed);
                        stubbed.lock().unwrap().extend(u.failed.iter().map(|(va, e)| ((va - base) as u32, e.clone())));
                        write_if_changed(&dir.join(format!("{name}.c")), u.c)?;
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().map_err(|_| anyhow::anyhow!("lift thread panicked"))??;
        }
        Ok(())
    })?;
    // A unit of an earlier lift that this one did not write (fewer units now) would define its functions twice.
    let names: HashSet<String> = chunks.iter().map(|(n, _)| format!("{n}.c")).collect();
    for e in std::fs::read_dir(dir)? {
        let n = e?.file_name().to_string_lossy().into_owned();
        if n.starts_with("tu_") && n.ends_with(".c") && !names.contains(&n) {
            std::fs::remove_file(dir.join(&n))?;
        }
    }
    let mut stubbed = stubbed.into_inner().unwrap();
    stubbed.sort();
    Ok((funcs.len(), lifted.into_inner(), stubbed, chunks.len()))
}

/// How much of an image the current lifter handles, by first blocking reason.
#[derive(Default)]
pub struct Coverage {
    pub total: u64,
    pub lifted: u64,
    pub instructions_in_lifted: u64,
    /// `jmp reg` sites with no recovered table (lifted as dispatcher tail calls) and the functions holding them.
    pub untabled_jmps: u64,
    pub funcs_with_untabled_jmp: u64,
    /// Chained `.pdata` parts merged into their parents.
    pub merged_parts: u64,
    pub blockers: BTreeMap<String, u64>,
    /// Every unsupported instruction reason: (instructions, functions containing it).
    pub unsupported: BTreeMap<String, (u64, u64)>,
}

pub fn coverage(img: &Image) -> Result<Coverage> {
    let funcs = groups(img, &[])?;
    let base = img.info.image_base;
    let starts: HashSet<u64> = funcs.iter().map(|(f, _)| base + f.begin as u64).collect();
    let is_func = |va: u64| starts.contains(&va);
    let ctx = lift::Ctx {
        image_base: base,
        is_func: &is_func,
        saved_reads: None,
    };
    let threads = worker_count();
    let chunk = funcs.len().div_ceil(threads).max(1);
    let mut cov = Coverage::default();
    std::thread::scope(|sc| {
        let hs: Vec<_> = funcs
            .chunks(chunk)
            .map(|part| {
                let ctx = &ctx;
                sc.spawn(move || {
                    let mut c = Coverage::default();
                    for (f, parts) in part {
                        let (ins, bad) = decode_group(img, f, parts);
                        c.total += 1;
                        let tables = tables_for(img, f, &ins);
                        let untabled = ins
                            .iter()
                            .filter(|i| {
                                i.code() == iced_x86::Code::Jmp_rm64
                                    && i.op0_kind() == iced_x86::OpKind::Register
                                    && !tables.contains_key(&i.ip())
                            })
                            .count() as u64;
                        c.untabled_jmps += untabled;
                        c.funcs_with_untabled_jmp += (untabled > 0) as u64;
                        c.merged_parts += parts.len() as u64;
                        let fi = lift::FuncIn {
                            begin_va: base + f.begin as u64,
                            end_va: base + f.end as u64,
                            ins: &ins,
                            tables,
                            extra: extra_ranges(img, parts),
                            landing_pads: landing_pads(img, f),
                            entries: vec![],
                        };
                        match lift::lift_function(ctx, &fi) {
                            Ok(_) if !bad => {
                                c.lifted += 1;
                                c.instructions_in_lifted += ins.len() as u64;
                            }
                            Ok(_) => *c.blockers.entry("decode failure".into()).or_default() += 1,
                            Err(e) => {
                                let mut seen = HashSet::new();
                                for u in lift::unsupported(ctx, &fi) {
                                    let r = u.split_once(": ").map_or(u.as_str(), |x| x.1);
                                    let e = c.unsupported.entry(r.to_string()).or_default();
                                    e.0 += 1;
                                    if seen.insert(r.to_string()) {
                                        e.1 += 1;
                                    }
                                }
                                // "<rva>: <reason>"; bucket by reason.
                                let r = e.split_once(": ").map_or(e.as_str(), |x| x.1);
                                *c.blockers.entry(r.to_string()).or_default() += 1;
                            }
                        }
                    }
                    c
                })
            })
            .collect();
        for h in hs {
            let c = h.join().unwrap();
            cov.total += c.total;
            cov.lifted += c.lifted;
            cov.instructions_in_lifted += c.instructions_in_lifted;
            cov.untabled_jmps += c.untabled_jmps;
            cov.funcs_with_untabled_jmp += c.funcs_with_untabled_jmp;
            cov.merged_parts += c.merged_parts;
            for (k, v) in c.blockers {
                *cov.blockers.entry(k).or_default() += v;
            }
            for (k, v) in c.unsupported {
                let e = cov.unsupported.entry(k).or_default();
                e.0 += v.0;
                e.1 += v.1;
            }
        }
    });
    Ok(cov)
}

/// Where the target of every `jmp reg` with no recovered table comes from, by kind, most common first, with one
/// example RVA each. The register is traced back through plain copies (`mov r, r2`) within its block to the write that
/// made it; `epilogue` means the stack was popped between that write and the jump (a tail call).
pub fn unresolved_jmp_shapes(img: &Image) -> Result<Vec<(String, u64, u32)>> {
    use iced_x86::{Code, FlowControl as FC, InstructionInfoFactory, Mnemonic as M, OpAccess, OpKind, Register};
    let funcs: Vec<Func> = discover::discover(img)?.into_iter().filter(|f| !f.chained).collect();
    let base = img.info.image_base;
    let mut m: BTreeMap<String, (u64, u32)> = BTreeMap::new();
    let mut facts = InstructionInfoFactory::new();
    for f in &funcs {
        let (ins, _) = analyze::decode_function(img, f);
        let tables = tables_for(img, f, &ins);
        let labels: HashSet<u64> = ins
            .iter()
            .filter(|i| matches!(i.flow_control(), FC::ConditionalBranch | FC::UnconditionalBranch) && i.op0_kind() == OpKind::NearBranch64)
            .map(|i| i.near_branch_target())
            .collect();
        for (n, j) in ins.iter().enumerate() {
            if j.code() != Code::Jmp_rm64 || j.op0_kind() != OpKind::Register || tables.contains_key(&j.ip()) {
                continue;
            }
            let mut r = j.op0_register().full_register();
            let mut epi = false;
            let mut kind = String::from("set before the block (a join or the entry: an argument)");
            for k in (0..n).rev() {
                let i = &ins[k];
                if matches!(i.mnemonic(), M::Pop | M::Leave) || (i.mnemonic() == M::Add && i.op0_register() == Register::RSP) {
                    epi = true;
                }
                let writes = facts.info(i).used_registers().iter().any(|u| {
                    u.register().full_register() == r && !matches!(u.access(), OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess)
                });
                if writes {
                    if i.mnemonic() == M::Mov && i.op1_kind() == OpKind::Register {
                        r = i.op1_register().full_register();
                        continue;
                    }
                    kind = match (i.mnemonic(), i.op1_kind()) {
                        (M::Mov, OpKind::Memory) if i.is_ip_rel_memory_operand() => "load of a global [rip+x]".into(),
                        (M::Mov, OpKind::Memory) if i.memory_index() != Register::None => {
                            format!("indexed load [b+{}*i] (table-shaped)", i.memory_index_scale())
                        }
                        (M::Mov, OpKind::Memory) => "load of a field [b+d] (vtable / function pointer)".into(),
                        (M::Lea, _) if i.is_ip_rel_memory_operand() => "lea rip (a known address)".into(),
                        (M::Add, OpKind::Register) => "add of two registers (offset table?)".into(),
                        (mn, _) => format!("other: {mn:?}"),
                    };
                    break;
                }
                if labels.contains(&i.ip()) || matches!(i.flow_control(), FC::UnconditionalBranch | FC::Return | FC::IndirectBranch) {
                    break;
                }
            }
            let e = m.entry(format!("{}{kind}", if epi { "epilogue, " } else { "" })).or_insert((0, (j.ip() - base) as u32));
            e.0 += 1;
        }
    }
    let mut v: Vec<_> = m.into_iter().map(|(k, (n, ex))| (k, n, ex)).collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1));
    Ok(v)
}

/// What the static checks of [`check_image`] found.
#[derive(Default, Debug)]
pub struct CheckReport {
    pub functions: usize,
    /// Functions whose linear decode stopped at bytes that are no instruction (data after the code, as a rule); only
    /// a reachable instruction running into them is an error, and that is in `hard` as a fall-off.
    pub undecodable: Vec<u32>,
    /// Jump tables recovered, and how many had their size from a range check (the rest ran as far as their entries
    /// stayed in code).
    pub tables: usize,
    pub bounded_tables: usize,
    /// `jmp reg` with no recovered table (a tail call or an unrecovered switch: routed through the dispatcher, which
    /// cannot be decided statically).
    pub untabled_jumps: usize,
    /// What traps at run time if it is reached: (RVA, what). The RVA is the key of the known list.
    pub hard: Vec<(u32, String)>,
}

impl CheckReport {
    /// Hard findings whose RVA is not in `known`.
    pub fn hard_errors(&self, known: &HashSet<u32>) -> usize {
        self.hard.iter().filter(|(r, _)| !known.contains(r)).count()
    }

    /// `limit` lines per list.
    pub fn render(&self, limit: usize, known: &HashSet<u32>) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(s, "functions                         {}", self.functions);
        let _ = writeln!(s, "decode stopped at invalid bytes   {} (an error only where code runs into them)", self.undecodable.len());
        let _ = writeln!(s, "jump tables                       {} ({} bounded by a range check)", self.tables, self.bounded_tables);
        let _ = writeln!(s, "jmp reg with no table             {} (dispatcher; not decidable statically)", self.untabled_jumps);
        let mut kinds: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for (r, w) in &self.hard {
            let e = kinds.entry(w.split(':').next().unwrap_or(w)).or_default();
            e.0 += 1;
            e.1 += usize::from(known.contains(r));
        }
        for (k, (n, kn)) in &kinds {
            let _ = writeln!(s, "hard: {k:<40} {n} ({kn} known)");
        }
        for f in self.undecodable.iter().take(limit) {
            let _ = writeln!(s, "  decode stopped: function {f:#x}");
        }
        for (r, w) in self.hard.iter().filter(|(r, _)| !known.contains(r)).take(limit) {
            let _ = writeln!(s, "  {r:#x} {w}");
        }
        s
    }
}

/// Static checks over every function of an image, as `lift-split` (with the same extra seeds) will lift it: overlapping
/// extents, code that runs into bytes that are no instruction or off its function, jump-table cases that land on no
/// instruction, direct transfers to an address with no function or label, jumps into the middle of a function that
/// gets no entry there. Each of these traps at run time if it is reached, so each is a hard finding.
pub fn check_image(img: &Image, extra: &[u32]) -> Result<CheckReport> {
    use iced_x86::FlowControl as FC;
    let groups = groups(img, extra)?;
    let mut r = CheckReport { functions: groups.len(), ..Default::default() };
    let base = img.info.image_base;
    // The targets that get no entry come from a linear sweep (junk included); the ones reachable code jumps to are
    // found below as direct targets with no function.
    let entries = inner_entries(img, &groups, extra);
    let starts: HashSet<u64> = groups
        .iter()
        .map(|(f, _)| base + f.begin as u64)
        .chain(entries.values().flatten().copied())
        .collect();
    let is_func = |va: u64| starts.contains(&va);
    // A runtime seed that is neither a start nor an entry (in a function with landing pads, inside an instruction, in
    // no function) would reach the dispatcher again and stop the run there.
    for &t in extra.iter().filter(|&&t| !is_func(base + t as u64)) {
        r.hard.push((t, "runtime seed with no function or entry".into()));
    }
    let ctx = lift::Ctx { image_base: base, is_func: &is_func, saved_reads: None };
    let mut extents: Vec<(u32, u32)> = groups.iter().flat_map(|(f, p)| std::iter::once((f.begin, f.end)).chain(p.iter().map(|p| (p.begin, p.end)))).collect();
    extents.sort_unstable();
    for w in extents.windows(2) {
        if w[0].1 > w[1].0 {
            r.hard.push((w[1].0, format!("overlap: extents {:#x} and {:#x}", w[0].0, w[1].0)));
        }
    }
    for (f, parts) in &groups {
        let (ins, bad) = decode_group(img, f, parts);
        if bad {
            r.undecodable.push(f.begin);
        }
        let tables = tables_for(img, f, &ins);
        let fin = lift::FuncIn {
            begin_va: base + f.begin as u64,
            end_va: base + f.end as u64,
            ins: &ins,
            tables: tables.clone(),
            extra: extra_ranges(img, parts),
            landing_pads: landing_pads(img, f),
            entries: entries.get(&f.begin).cloned().unwrap_or_default(),
        };
        let ips: HashSet<u64> = ins.iter().map(|i| i.ip()).collect();
        r.tables += tables.len();
        r.bounded_tables += analyze::find_jump_tables(img, f, &ins).iter().filter(|t| t.bounded).count();
        for (j, ts) in &tables {
            // The lifter drops a case inside the function on no instruction; taking it traps.
            for t in ts.iter().filter(|&&t| fin.contains(t) && !ips.contains(&t)) {
                r.hard.push(((t - base) as u32, format!("table case on no instruction: jmp {:#x}", j - base)));
            }
        }
        // Into `int3` padding (after a call that does not return, as a rule) traps on x86 as well.
        for t in lift::fall_offs(&ctx, &fin).into_iter().filter(|&t| img.bytes((t - base) as u32, 1) != Some(&[0xcc][..])) {
            let why = if fin.contains(t) { "undecoded bytes" } else { "the end of the function" };
            r.hard.push(((t - base) as u32, format!("falls off: into {why}, function {:#x}", f.begin)));
        }
        let seen = lift::reachable(&fin);
        for i in ins.iter().filter(|i| seen.contains(&i.ip())) {
            match i.flow_control() {
                FC::IndirectBranch if i.op0_kind() == iced_x86::OpKind::Register && !tables.contains_key(&i.ip()) => r.untabled_jumps += 1,
                FC::Call | FC::UnconditionalBranch | FC::ConditionalBranch if i.op0_kind() == iced_x86::OpKind::NearBranch64 => {
                    let t = i.near_branch_target();
                    if !is_func(t) && !ips.contains(&t) {
                        r.hard.push(((t - base) as u32, format!("direct target with no function or entry: from {:#x}", i.ip() - base)));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;

    /// A block after a `jmp` that no branch names (an interpreter handler of a table not recovered) is an orphan; one
    /// a branch reaches, and the padding after a `ret`, are not.
    #[test]
    fn a_block_only_an_indirect_jump_reaches_is_an_orphan() {
        let ip0 = 0x1_4000_1000u64;
        let mut a = CodeAssembler::new(64).unwrap();
        let (mut named, mut orphan) = (a.create_label(), a.create_label());
        a.test(ecx, ecx).unwrap();
        a.jne(named).unwrap();
        a.jmp(rax).unwrap();
        a.set_label(&mut orphan).unwrap();
        a.and(ecx, 0xff_ffff).unwrap();
        a.jmp(rax).unwrap();
        a.set_label(&mut named).unwrap();
        a.ret().unwrap();
        a.int3().unwrap();
        let r = a.assemble_options(ip0, iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let ins: Vec<_> = iced_x86::Decoder::with_ip(64, &r.inner.code_buffer, ip0, iced_x86::DecoderOptions::NONE).into_iter().collect();
        let f = lift::FuncIn { begin_va: ip0, end_va: ip0 + r.inner.code_buffer.len() as u64, ins: &ins, tables: Tables::new(), extra: vec![], landing_pads: vec![], entries: vec![] };
        assert_eq!(orphan_blocks(&ins, &lift::reachable(&f)), vec![r.label_ip(&orphan).unwrap()]);
    }
}
