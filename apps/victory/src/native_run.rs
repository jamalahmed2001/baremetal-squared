//! `victory run` on macOS (x86-64, the title under Rosetta): no Wine. The
//! image is mapped by `victory_loader::native`, its imports bound against
//! `victory-hle`, and the entry point run on a title thread. Everything the
//! registry does not serve is bound to a logging stub (`--unimplemented`),
//! so loading never stops at a missing export.
//!
//! The DLLs the title ships beside its executable (the C++ runtime, Bink,
//! libHttpClient, ...) are mapped and bound the same way, through the same
//! resolver: our runtime first, then the host, then the other title DLLs.
//! Their `DllMain` runs only with `--execute`, on the title's main thread,
//! before the executable's own TLS callbacks and entry point.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

use anyhow::{Context, Result};
use victory_hle::modules::xmem_physical::{Observer, PoolInfo};
use victory_hle::{HleResolver, HostPolicy};
use victory_loader::native::dll::{self, TitleDll, WithTitleDlls};
use victory_loader::native::{self, NativeImage, teb};
use victory_loader::{BindReport, ImportResolver, Provenance, Resolution, UnimplementedPolicy};
use victory_pe::ImportSymbol;

use crate::{Console, Unimplemented};

/// Remembers who served each import, for the listing.
struct Recording<'a> {
    inner: &'a dyn ImportResolver,
    seen: Mutex<Vec<(String, String, Option<Provenance>)>>,
}

impl<'a> Recording<'a> {
    fn new(inner: &'a dyn ImportResolver) -> Self {
        Recording {
            inner,
            seen: Mutex::default(),
        }
    }

    /// What was resolved since the last call.
    fn take(&self) -> Vec<(String, String, Option<Provenance>)> {
        std::mem::take(&mut *self.seen.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl ImportResolver for Recording<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let resolution = self.inner.resolve(dll, symbol);
        let provenance = match &resolution {
            Resolution::Found { provenance, .. } => Some(*provenance),
            Resolution::Missing => None,
        };
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).push((
            dll.to_owned(),
            symbol.to_string(),
            provenance,
        ));
        resolution
    }
}

/// DLLs our runtime serves are never taken from the title's folder; any
/// other the title ships is (the host has no C++ runtime to offer).
fn title_dll(dll: &str) -> bool {
    !victory_hle::registry().iter().any(|m| m.serves(dll)) && crate::native_arch::has_unit(dll)
}

/// The title DLLs that stubbed imports come from but that were never
/// mapped: not in the title's folder. Lower case, sorted, each once.
fn absent_title_dlls(
    stubbed_from: &[String],
    title: &dyn Fn(&str) -> bool,
    mapped: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let names: std::collections::BTreeSet<String> = stubbed_from
        .iter()
        .map(|d| d.to_ascii_lowercase())
        .filter(|d| title(d) && !mapped(d))
        .collect();
    names.into_iter().collect()
}

/// Binds and finalizes `image`, then prints what was bound (and, with
/// `list`, every import and who served it).
fn bind(
    name: &str,
    image: &NativeImage,
    resolver: &dyn ImportResolver,
    policy: UnimplementedPolicy,
    list: bool,
) -> Result<BindReport> {
    let recording = Recording::new(resolver);
    let report = crate::native_arch::bind(image, &recording, policy)
        .with_context(|| format!("binding {name}"))?;
    println!(
        "bound          {name}: {} hle, {} host, {} title, {} stubbed",
        report.hle,
        report.host,
        report.title,
        report.missing.len()
    );
    let seen = recording.take();
    if list {
        for (dll, symbol, provenance) in &seen {
            let how = match provenance {
                Some(Provenance::Hle) => "native (hle)",
                Some(Provenance::Host) => "native (host)",
                Some(Provenance::Title) => "native (title)",
                None => "STUB",
            };
            println!("  {how:<14} {dll}!{symbol}");
        }
        // Served and stubbed per DLL imported.
        let mut by_dll: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for (dll, _, provenance) in &seen {
            let entry = by_dll.entry(dll).or_default();
            if provenance.is_some() {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
        println!("imports of     {name}, by dll (served, stub):");
        for (dll, (served, stub)) in &by_dll {
            println!("  {dll}: {served}, {stub}");
        }
    }
    if !report.missing.is_empty() {
        let mut by_dll: BTreeMap<&str, usize> = BTreeMap::new();
        for m in &report.missing {
            *by_dll.entry(&m.dll).or_default() += 1;
        }
        println!(
            "unresolved     {name}: {} imports in {} dlls:",
            report.missing.len(),
            by_dll.len()
        );
        for (dll, n) in &by_dll {
            println!("  {dll}: {n}");
        }
    }
    Ok(report)
}

/// The Windows loader lock's shape: one thread at a time, re-entered by the
/// thread that holds it (a `DllMain` that loads another DLL).
#[derive(Default)]
struct LoaderLock {
    owner: Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

/// Records where a title DLL came from, for `GetModuleFileName` and the
/// by-name lookups of `LoadLibrary`.
fn note(dll: &TitleDll) {
    println!("title dll      {} at {:#x}", dll.name, dll.image.base());
    victory_hle::runtime::set_image_path(dll.image.base(), &dll.path);
}

/// `LoadLibrary` of a title DLL nothing imported (or that an import did not
/// need until now): maps it and the title DLLs it needs, binds them, runs
/// their `DllMain` on the calling thread, and returns its base; `None` if
/// the title ships no such DLL.
fn load_late(
    file: &str,
    title_dir: &Path,
    policy: UnimplementedPolicy,
    host: &HostPolicy,
    lock: &LoaderLock,
) -> Result<Option<usize>> {
    use victory_hle::runtime::image_named;
    lock.hold(|| {
        if let Some(base) = image_named(file) {
            return Ok(Some(base));
        }
        let new = dll::map_title_dll(file, title_dir, &title_dll)?;
        let hle = HleResolver::new(host.clone());
        let resolver = WithTitleDlls { inner: &hle };
        for d in &new {
            note(d);
            crate::native_arch::attach(&d.name, &d.image)?;
            if d.image.tls().is_some() {
                tracing::info!(dll = d.name, "populated static TLS for late-loaded DLL");
            }
            bind(&d.name, &d.image, &resolver, policy, false)?;
        }
        for d in &new {
            // SAFETY: bound and finalized above, dependencies first.
            let started = unsafe { native::attach_dll(&d.image, 1, 0) };
            anyhow::ensure!(started, "DllMain of {} returned FALSE", d.name);
            native::register_dll_thread_notices(&d.image);
        }
        Ok(new.last().map(|d| d.image.base()))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    list_imports: bool,
    console: Console,
    title_args: &[String],
    headless: bool,
) -> Result<u32> {
    victory_gpu::clock::initialize();
    // Before the HLE registry is built: MetalFX serves FidelityFX loader imports.
    victory_hle::modules::fidelityfx::enable();
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let bytes = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let hash = blake3::hash(&bytes).to_hex().to_string();
    let known = victory_game::identify(&hash);
    match known {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }
    crate::native_arch::start()?;
    let image = NativeImage::map(&bytes, None)?;
    drop(bytes);
    // The first image attached is the main one.
    crate::native_arch::attach(&exe.file_name().unwrap_or_default().to_string_lossy(), &image)?;
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    // NativeImage is writable until bind() finalizes it. Nothing has run yet.
    if execute {
        use victory_loader::resolution::{Patched, Site};
        if std::env::var_os("VICTORY_NO_HANG_WATCHDOG").is_none_or(|v| v != "0") {
            match known.map(|b| b.hang_watchdog).filter(|p| !p.is_empty()) {
                Some(patches) => {
                    for p in patches {
                        let site = Site {
                            at: p.rva as usize,
                            what: "hang watchdog",
                            bytes: p.original,
                        };
                        // SAFETY: the image is mapped, writable, and not yet executing.
                        let result = unsafe {
                            victory_loader::resolution::write(
                                image.base(),
                                image.info().size_of_image as usize,
                                &site,
                                p.replacement,
                            )
                        };
                        match result {
                            Patched::Done => println!("hang watchdog  off at +{:#x}", p.rva),
                            other => println!("hang watchdog  left on at +{:#x}: {other:?}", p.rva),
                        }
                    }
                }
                None => println!("hang watchdog  left on: unknown build"),
            }
        }
        // SAFETY: before bind/finalize, TLS callbacks, DllMain and the title entry point.
        unsafe {
            victory_loader::resolution::apply_asked(
                image.base(),
                image.info().size_of_image as usize,
            );
        }
    }

    if let Some(tls) = image.tls() {
        teb::register_tls(tls);
    }
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);

    let host = if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    };
    let resolver = HleResolver::new(host.clone());
    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };

    // The title's own DLLs: mapped (dependencies first) before anything is
    // bound, as they bind against each other. Their entry points do not run
    // here, so a dry run runs no title code.
    let dlls = dll::map_title_dlls(image.info(), title_dir, &title_dll)?;
    for d in &dlls {
        note(d);
        crate::native_arch::attach(&d.name, &d.image)?;
    }
    let chain = WithTitleDlls { inner: &resolver };
    let mut stubbed_from = Vec::new();
    for d in &dlls {
        let report = bind(&d.name, &d.image, &chain, policy, list_imports)?;
        stubbed_from.extend(report.missing.into_iter().map(|m| m.dll));
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    let report = bind(&exe_name, &image, &chain, policy, list_imports)?;
    println!(
        "bound          {} hle, {} host, {} title, {} stubbed ({} title dlls)",
        report.hle,
        report.host,
        report.title,
        report.missing.len(),
        dlls.len()
    );
    stubbed_from.extend(report.missing.iter().map(|m| m.dll.clone()));
    let absent = absent_title_dlls(&stubbed_from, &title_dll, &|d| dll::find(d).is_some());
    for name in &absent {
        println!("missing dll    {name}: not in {}", title_dir.display());
    }
    if !absent.is_empty() {
        tracing::warn!(
            dlls = absent.len(),
            dir = %title_dir.display(),
            "title DLLs are not beside the executable, so their imports are stubbed: \
             point victory at the whole game folder"
        );
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(0);
    }

    // The manifest names the title and its storage quota; the console's
    // fixed drives are the package as `G:` and temporary files `T:`.
    let cfg = victory_core::Config::load()?;
    // The on-disk shader, metallib and pipeline cache (docs/native-host.md):
    // on by default on every host, `VICTORY_NO_SHADER_CACHE=1` turns it off.
    // A local `#[cfg(windows)]` gate had disabled it on macOS, so every run
    // re-translated every shader (measured: 542 CPU-seconds, 106k shaders
    // ahead, 65 s to the first 1536 frames).
    victory_gpu::shader_cache::use_native_cache(cfg.cache_subdir("native-shaders")?);
    let manifest = match dll::find_file(title_dir, "MicrosoftGame.config") {
        Some(path) => std::fs::read_to_string(path).unwrap_or_default(),
        None => {
            tracing::warn!(
                dir = %title_dir.display(),
                "MicrosoftGame.config is not beside the executable, so the title ID is 00000000: \
                 point victory at the whole game folder"
            );
            String::new()
        }
    };
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {}",
        title.id,
        storage.display()
    );
    victory_hle::posix::mount_at('G', title_dir);
    // The title sees its executable on the package drive, then its arguments.
    let exe_name_on_g = exe.file_name().unwrap_or_default().to_string_lossy();
    let argv: Vec<String> = std::iter::once(format!("G:\\{exe_name_on_g}"))
        .chain(title_args.iter().cloned())
        .collect();
    victory_hle::posix::set_command_line(&argv);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::posix::mount_at('T', &temp);
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());

    // DLLs the title loads itself (the FidelityFX loader's upscaler, ...).
    let (late_dir, lock): (PathBuf, LoaderLock) = (title_dir.to_owned(), LoaderLock::default());
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        load_late(file, &late_dir, policy, &host, &lock).map_err(|e| format!("{e:#}"))
    }));

    // The image lives as long as the process: title threads outlive `run`.
    let image: &'static NativeImage = Box::leak(Box::new(image));
    connect_gpu();
    // The title's graphics go to a layer: the window's, or one with no window.
    let layer = victory_gpu::native::create_layer(crate::window::WIDTH, crate::window::HEIGHT)
        .map_err(|e| anyhow::anyhow!("no layer to present into: {e}"))?;
    victory_gpu::native::set_layer(layer.as_ptr())
        .map_err(|e| anyhow::anyhow!("no layer to present into: {e}"))?;
    let layer = layer.as_ptr();
    // Debugging aid: VICTORY_FRAME_DUMP (off by default). Utility thread only; never blocks present.
    // Single: <secs>,<file.ppm> | f<N>,<file.ppm>
    // Series: f<N>+<step>x<count>,<dir> → <dir>/f<frame>.ppm (outside the source tree).
    if let Some(plan) = std::env::var("VICTORY_FRAME_DUMP").ok().as_deref().and_then(parse_frame_dump) {
        match &plan {
            FrameDumpPlan::Once { path, .. } => {
                if let Err(e) = victory_core::ensure_outside_repo(path) {
                    tracing::warn!(error = %e, "VICTORY_FRAME_DUMP refused");
                } else {
                    std::thread::spawn(move || run_frame_dump(plan));
                }
            }
            FrameDumpPlan::Series { dir, .. } => {
                if let Err(e) = victory_core::ensure_outside_repo(dir) {
                    tracing::warn!(error = %e, "VICTORY_FRAME_DUMP refused");
                } else {
                    let _ = std::fs::create_dir_all(dir);
                    std::thread::spawn(move || run_frame_dump(plan));
                }
            }
        }
    }
    let launch = Launch(image, dlls);
    let go = move || {
        let launch = launch;
        // SAFETY: imports are bound and the images finalized; from here on we
        // run title code.
        unsafe { native::run_entry_with(launch.0, &launch.1) }
    };
    let code = if headless {
        go()?
    } else {
        // AppKit owns this (the main) thread; the title runs on its own.
        crate::window::run(layer, go)?.unwrap_or(0)
    };
    println!("title exited with {code}");
    Ok(code)
}

enum FrameDumpWhen {
    AfterSecs(u64),
    AtFrame(u64),
}

enum FrameDumpPlan {
    Once {
        when: FrameDumpWhen,
        path: PathBuf,
    },
    Series {
        start: u64,
        step: u64,
        count: u32,
        dir: PathBuf,
    },
}

/// `VICTORY_FRAME_DUMP` value → plan. `None` = ignore (malformed / empty).
fn parse_frame_dump(v: &str) -> Option<FrameDumpPlan> {
    let (spec, dest) = v.split_once(',')?;
    let dest = dest.trim();
    if dest.is_empty() {
        return None;
    }
    let path = PathBuf::from(dest);
    if let Some(rest) = spec.strip_prefix('f').or_else(|| spec.strip_prefix('F')) {
        if let Some((start_s, step_count)) = rest.split_once('+') {
            let (step_s, count_s) = step_count.split_once('x')?;
            let start: u64 = start_s.parse().ok()?;
            let step: u64 = step_s.parse().ok().filter(|&n| n > 0)?;
            let count: u32 = count_s.parse().ok().filter(|&n| n > 0)?;
            return Some(FrameDumpPlan::Series {
                start,
                step,
                count,
                dir: path,
            });
        }
        let n: u64 = rest.parse().ok()?;
        return Some(FrameDumpPlan::Once {
            when: FrameDumpWhen::AtFrame(n),
            path,
        });
    }
    let secs: u64 = spec.parse().ok()?;
    Some(FrameDumpPlan::Once {
        when: FrameDumpWhen::AfterSecs(secs),
        path,
    })
}

fn wait_for_frame(target: u64) {
    // hud().0 is queue::presented (atomic) — no TITLE takes while waiting.
    while victory_gpu::native::hud().0 < target {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

fn write_frame_ppm(path: &Path) {
    let frames = victory_gpu::native::hud().0;
    tracing::warn!(
        frames,
        shaders = ?victory_gpu::native::shader_stats(),
        path = %path.display(),
        "frame dump"
    );
    if let Some((w, h, bgra)) = victory_gpu::native::last_frame() {
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend(bgra.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]));
        match std::fs::write(path, out) {
            Ok(()) => tracing::warn!(w, h, path = %path.display(), frames, "frame saved"),
            Err(e) => tracing::warn!(error = %e, path = %path.display(), frames, "frame dump write failed"),
        }
    } else {
        tracing::warn!(frames, path = %path.display(), "frame dump: no present readback");
    }
}

fn run_frame_dump(plan: FrameDumpPlan) {
    match plan {
        FrameDumpPlan::Once { when, path } => {
            match when {
                FrameDumpWhen::AfterSecs(secs) => {
                    std::thread::sleep(std::time::Duration::from_secs(secs));
                }
                FrameDumpWhen::AtFrame(target) => wait_for_frame(target),
            }
            write_frame_ppm(&path);
        }
        FrameDumpPlan::Series {
            start,
            step,
            count,
            dir,
        } => {
            for i in 0..count {
                let target = start.saturating_add(u64::from(i).saturating_mul(step));
                wait_for_frame(target);
                write_frame_ppm(&dir.join(format!("f{target}.ppm")));
            }
        }
    }
}

/// What the title launch thread takes along: images that live for the process.
struct Launch(&'static NativeImage, Vec<&'static TitleDll>);
// SAFETY: the images are mapped memory that is never freed; the title runs on whichever thread
// starts it.
unsafe impl Send for Launch {}

/// Wires the title-facing graphics objects to the native host: their method tables become
/// bridged ones (the title is Windows x64), the runtime's physical-memory pools feed the GPU's
/// pool table, and fence events signal the title's event handles.
fn connect_gpu() {
    victory_gpu::object::set_bridge(crate::native_arch::gpu_bridge());
    victory_hle::modules::xmem_physical::set_observer(Some(std::sync::Arc::new(PoolFeed(
        victory_gpu::native::pool_observer(),
    ))));
    victory_gpu::native::set_event_hook(victory_hle::posix::set_event);
    // A released pool's mapping stays until the GPU work submitted before has finished.
    victory_gpu::native::set_pool_release_hook(victory_hle::modules::xmem_physical::let_go_of_pool);
}

/// `victory_gpu`'s pool observer behind the runtime's (victory-gpu does not know victory-hle).
struct PoolFeed(std::sync::Arc<dyn victory_gpu::native::memory::PoolObserver>);

fn info(pool: &PoolInfo) -> victory_gpu::native::memory::PoolInfo {
    victory_gpu::native::memory::PoolInfo {
        id: pool.id,
        base: pool.base,
        len: pool.len,
        memory_entry: pool.memory_entry,
    }
}

impl Observer for PoolFeed {
    fn pool_created(&self, pool: &PoolInfo) {
        self.0.pool_created(&info(pool));
    }
    fn pool_released(&self, pool: &PoolInfo) {
        self.0.pool_released(&info(pool));
    }
    fn mapped(&self, at: usize, len: usize, pool: &PoolInfo, offset: usize) {
        self.0.mapped(at, len, &info(pool), offset);
    }
    fn unmapped(&self, at: usize, len: usize) {
        self.0.unmapped(at, len);
    }
    fn wait_mapped_readers(&self, at: usize, len: usize) {
        self.0.wait_mapped_readers(at, len);
    }
    fn holds_released_pools(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameDumpPlan, absent_title_dlls, parse_frame_dump};
    use std::path::PathBuf;

    #[test]
    fn absent_title_dlls_are_named_once_and_runtime_dlls_never() {
        let stubbed_from = [
            "MSVCP140.dll",
            "msvcp140.dll",
            "KERNEL32.dll",
            "Bink2Scarlett.dll",
            "VCRUNTIME140.dll",
        ]
        .map(String::from);
        let ours = |d: &str| d == "kernel32.dll";
        let mapped = |d: &str| d == "vcruntime140.dll";
        assert_eq!(
            absent_title_dlls(&stubbed_from, &|d| !ours(d), &mapped),
            ["bink2scarlett.dll", "msvcp140.dll"]
        );
    }

    #[test]
    fn frame_dump_parses_once_and_series() {
        match parse_frame_dump("f3000,/tmp/one.ppm").unwrap() {
            FrameDumpPlan::Once { path, .. } => assert_eq!(path, PathBuf::from("/tmp/one.ppm")),
            FrameDumpPlan::Series { .. } => panic!("expected Once"),
        }
        match parse_frame_dump("f3000+600x6,/tmp/frames").unwrap() {
            FrameDumpPlan::Series {
                start,
                step,
                count,
                dir,
            } => {
                assert_eq!((start, step, count), (3000, 600, 6));
                assert_eq!(dir, PathBuf::from("/tmp/frames"));
            }
            FrameDumpPlan::Once { .. } => panic!("expected Series"),
        }
        assert!(parse_frame_dump("f3000+0x6,/tmp/x").is_none());
        assert!(parse_frame_dump("f3000+600x0,/tmp/x").is_none());
        assert!(parse_frame_dump("f3000").is_none());
    }

    #[test]
    fn frame_dump_refuses_paths_inside_the_source_tree() {
        let inside = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("frame.ppm");
        assert!(victory_core::ensure_outside_repo(&inside).is_err());
        let outside = PathBuf::from("/tmp/victory-frame-dump-test.ppm");
        assert!(victory_core::ensure_outside_repo(&outside).is_ok());
    }
}
