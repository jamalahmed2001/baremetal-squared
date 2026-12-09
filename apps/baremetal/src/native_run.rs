//! `baremetal run` on macOS (arm64, the title's code recompiled ahead of time with
//! `tools/macos/lift-all.sh`): no Wine. The image is mapped by `baremetal_loader::native`,
//! its imports bound against `baremetal-hle`, and the entry point run on a title thread. Everything the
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
use baremetal_core::trace_counters::totals_clock;
use baremetal_hle::modules::xmem_physical::{Observer, PoolInfo};
use baremetal_hle::{HleResolver, HostPolicy};
use baremetal_loader::native::dll::{self, TitleDll, WithTitleDlls};
use baremetal_loader::native::{self, NativeImage, load_time, teb};
use baremetal_loader::resolution;
use baremetal_loader::{BindReport, ImportResolver, Provenance, Resolution, UnimplementedPolicy};
use baremetal_pe::ImportSymbol;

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
    !baremetal_hle::registry().iter().any(|m| m.serves(dll)) && crate::native_arch::has_unit(dll)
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
    baremetal_hle::runtime::set_image_path(dll.image.base(), &dll.path);
}

/// `LoadLibrary` of a title DLL nothing imported (or that an import did not
/// need until now): maps it and the title DLLs it needs, binds them, runs
/// their `DllMain` on the calling thread, and returns its base; `None` if
/// the title ships no such DLL.
fn load_late(
    file: &str,
    title_dir: &Path,
    policy: UnimplementedPolicy,
    hle: &HleResolver,
    lock: &LoaderLock,
) -> Result<Option<usize>> {
    use baremetal_hle::runtime::image_named;
    lock.hold(|| {
        if let Some(base) = image_named(file) {
            return Ok(Some(base));
        }
        let new = dll::map_title_dll(file, title_dir, &title_dll)?;
        let resolver = WithTitleDlls { inner: hle };
        // Every unit first: a refused one (lifted from another build) must leave no name behind, or the
        // next `LoadLibrary` would find it and report a DLL that was never bound or started.
        for d in &new {
            crate::native_arch::attach(&d.name, &d.image)?;
        }
        for d in &new {
            note(d);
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
    let loading = totals_clock();
    let resolution = execute.then(resolution::Requested::from_switches);
    baremetal_gpu::clock::initialize();
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let bytes = load_time::TOTALS
        .timed(load_time::READ, || std::fs::read(exe))
        .with_context(|| format!("reading {}", exe.display()))?;
    let hash = load_time::TOTALS
        .timed(load_time::HASH, || blake3::hash(&bytes))
        .to_hex()
        .to_string();
    let known = baremetal_game::identify(&hash);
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
    if let Some(resolution) = resolution {
        use baremetal_loader::resolution::{Patched, Site};
        if baremetal_core::switches::NO_HANG_WATCHDOG.on() {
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
                            baremetal_loader::resolution::write(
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
        // The recompiled code was compiled from the file: patches written into the mapped image do
        // not reach it. They take effect only through a lift of the patched copy (`examples/lift_input`).
        println!("patches below  apply to lifted code only if the lift was made with examples/lift_input");
        // `BAREMETAL_DESC_SITES` (#536) on the arm64 host: the instrument was compiled in by the
        // lift (`lift_input` verified the site map, `lift-split --desc-sites` emitted a note per
        // store site), so installing is reading what the lift carries, not patching the image.
        // The x86-64 host installs its own patches in the block above.
        #[cfg(target_arch = "aarch64")]
        {
            if matches!(
                baremetal_core::switches::DESC_SITES.var().as_deref(),
                Ok("1") | Ok("check")
            ) {
                match known.and_then(|b| b.descriptor_sites) {
                    Some(map) => match crate::native_arch::install_desc_sites(map.stores.len()) {
                        Ok(()) => println!(
                            "desc sites     {} stores + {} bulk imports announce writes (lifted)",
                            map.stores.len(),
                            map.bulk.len()
                        ),
                        Err(why) => println!("desc sites     off: {why}"),
                    },
                    None => println!("desc sites     off: this build's site map is not known"),
                }
            }
        }
        // SAFETY: before bind/finalize, TLS callbacks, DllMain and the title entry point.
        unsafe {
            resolution::apply_requested(
                image.base(),
                image.info().size_of_image as usize,
                resolution,
            );
        }
    }

    if let Some(tls) = image.tls() {
        teb::register_tls(tls);
    }
    baremetal_hle::runtime::set_main_image(image.base());
    baremetal_hle::runtime::set_image_path(image.base(), exe);

    let host = if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    };
    let resolver =
        baremetal_hle::runtime::NATIVE_TITLE_RESOLVER.get_or_init(|| HleResolver::new(host));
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
    let chain = WithTitleDlls { inner: resolver };
    let mut stubbed_from = Vec::new();
    let binding = totals_clock();
    for d in &dlls {
        let report = bind(&d.name, &d.image, &chain, policy, list_imports)?;
        stubbed_from.extend(report.missing.into_iter().map(|m| m.dll));
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    let report = bind(&exe_name, &image, &chain, policy, list_imports)?;
    load_time::TOTALS.add_since(load_time::IMPORTS, binding);
    load_time::TOTALS.add_since(load_time::TOTAL, loading);
    if let Some(line) = load_time::TOTALS.line() {
        tracing::warn!("{line}");
    }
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
             point baremetal at the whole game folder"
        );
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(0);
    }

    // The manifest names the title and its storage quota; the console's
    // fixed drives are the package as `G:` and temporary files `T:`.
    let cfg = baremetal_core::Config::load()?;
    baremetal_gpu::shader_cache::use_native_cache(cfg.cache_subdir("native-shaders")?);
    let manifest = match dll::find_file(title_dir, "MicrosoftGame.config") {
        Some(path) => std::fs::read_to_string(path).unwrap_or_default(),
        None => {
            tracing::warn!(
                dir = %title_dir.display(),
                "MicrosoftGame.config is not beside the executable, so the title ID is 00000000: \
                 point baremetal at the whole game folder"
            );
            String::new()
        }
    };
    let title = baremetal_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {}",
        title.id,
        storage.display()
    );
    baremetal_hle::posix::mount_at('G', title_dir);
    // The title sees its executable on the package drive, then its arguments.
    let exe_name_on_g = exe.file_name().unwrap_or_default().to_string_lossy();
    let argv: Vec<String> = std::iter::once(format!("G:\\{exe_name_on_g}"))
        .chain(title_args.iter().cloned())
        .collect();
    baremetal_hle::posix::set_command_line(&argv);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    baremetal_hle::posix::mount_at('T', &temp);
    baremetal_hle::runtime::set_title(baremetal_hle::runtime::Title { storage, ..title });
    baremetal_hle::console::set(match console {
        Console::SeriesX => baremetal_hle::console::Console::SeriesX,
        Console::SeriesS => baremetal_hle::console::Console::SeriesS,
    });
    println!("console        {}", baremetal_hle::console::current().name());

    // DLLs the title loads itself (the FidelityFX loader's upscaler, ...).
    let (late_dir, lock): (PathBuf, LoaderLock) = (title_dir.to_owned(), LoaderLock::default());
    baremetal_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        load_late(file, &late_dir, policy, resolver, &lock).map_err(|e| format!("{e:#}"))
    }));

    // The image lives as long as the process: title threads outlive `run`.
    let image: &'static NativeImage = Box::leak(Box::new(image));
    connect_gpu();
    // The title's graphics go to a layer: the window's, or one with no window.
    let layer = baremetal_gpu::native::create_layer(crate::window::WIDTH, crate::window::HEIGHT)
        .map_err(|e| anyhow::anyhow!("no layer to present into: {e}"))?;
    baremetal_gpu::native::set_layer(layer.as_ptr())
        .map_err(|e| anyhow::anyhow!("no layer to present into: {e}"))?;
    let layer = layer.as_ptr();
    // Debugging aid: BAREMETAL_FRAME_DUMP=<seconds>,<file.ppm> saves the last frame presented and
    // logs the frame count and the shader work refused so far, once.
    if let Some((secs, path)) = baremetal_core::switches::FRAME_DUMP.var()
        .ok()
        .and_then(|v| {
            v.split_once(',')
                .map(|(s, p)| (s.parse::<u64>().ok(), p.to_owned()))
        })
        .and_then(|(s, p)| Some((s?, p)))
    {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            tracing::warn!(
                frames = baremetal_gpu::native::frames_presented(),
                shaders = ?baremetal_gpu::native::shader_stats(),
                "frame dump"
            );
            if let Some((w, h, bgra)) = baremetal_gpu::native::last_frame() {
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                out.extend(bgra.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]));
                let _ = std::fs::write(&path, out);
                tracing::warn!(w, h, path, "frame saved");
            }
        });
    }
    let engagement_menu = known
        .and_then(|build| build.engagement_menu)
        .map(|menu| (image.base(), menu));
    let launch = Launch(image, dlls);
    let go = move || {
        let launch = launch;
        baremetal_gpu::native::cpu_watch::start();
        // Shaders first, the window showing how far: the title's timers start with it.
        crate::warm::before_title();
        // SAFETY: imports are bound and the images finalized; from here on we
        // run title code.
        unsafe { native::run_entry_with(launch.0, &launch.1) }
    };
    let code = if headless {
        go()?
    } else {
        // AppKit owns this (the main) thread; the title runs on its own.
        crate::window::run(layer, engagement_menu, go)?.unwrap_or(0)
    };
    println!("title exited with {code}");
    Ok(code)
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
    baremetal_gpu::object::set_bridge(crate::native_arch::gpu_bridge());
    baremetal_hle::modules::xmem_physical::set_observer(Some(std::sync::Arc::new(PoolFeed(
        baremetal_gpu::native::pool_observer(),
    ))));
    baremetal_gpu::native::set_event_hook(baremetal_hle::posix::set_event);
    // A released pool's mapping stays until the GPU work submitted before has finished.
    baremetal_gpu::native::set_pool_release_hook(baremetal_hle::modules::xmem_physical::let_go_of_pool);
}

/// `baremetal_gpu`'s pool observer behind the runtime's (baremetal-gpu does not know baremetal-hle).
struct PoolFeed(std::sync::Arc<dyn baremetal_gpu::native::memory::PoolObserver>);

fn info(pool: &PoolInfo) -> baremetal_gpu::native::memory::PoolInfo {
    baremetal_gpu::native::memory::PoolInfo {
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
    fn holds_released_pools(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::absent_title_dlls;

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
}

/// The site map and its installer exist only on the x86-64 host, whose loader
/// patches the title's code; the recompiled arm64 host has no sites to check.
#[cfg(all(test, target_arch = "x86_64"))]
mod descriptor_site_tests {
    use super::*;

    /// The descriptor-site map must match the user's copy of the title before it
    /// can announce anything (#536): `BAREMETAL_TEST_GAME_EXE` names the
    /// executable (`game_scarlett_master.exe`); the test skips when unset.
    /// Mapping verifies every store's bytes; `install` patches the mapped
    /// image, which nothing runs.
    #[test]
    fn the_known_builds_site_map_matches_its_executable() {
        let Ok(exe) = std::env::var("BAREMETAL_TEST_GAME_EXE") else {
            return;
        };
        let bytes = std::fs::read(&exe).unwrap_or_else(|e| panic!("reading {exe}: {e}"));
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let Some(build) = baremetal_game::identify(&hash) else {
            panic!("the executable at {exe} is not a build the site map knows: {hash}");
        };
        let Some(map) = build.descriptor_sites else {
            panic!("build {} has no descriptor site map", build.label);
        };
        let image = NativeImage::map(&bytes, None).expect("mapping the executable");
        let stores: Vec<baremetal_loader::native::descriptor_sites::Store> = map
            .stores
            .iter()
            .map(|s| baremetal_loader::native::descriptor_sites::Store {
                rva: s.rva,
                original: s.original,
                base: s.base,
                index: s.index,
                disp: s.disp,
            })
            .collect();
        let bulk: Vec<baremetal_loader::native::descriptor_sites::Bulk> = map
            .bulk
            .iter()
            .map(|b| baremetal_loader::native::descriptor_sites::Bulk {
                kind: match b.kind {
                    baremetal_game::BulkKind::Memcpy => {
                        baremetal_loader::native::descriptor_sites::BulkKind::Memcpy
                    }
                    baremetal_game::BulkKind::Memmove => {
                        baremetal_loader::native::descriptor_sites::BulkKind::Memmove
                    }
                    baremetal_game::BulkKind::Memset => {
                        baremetal_loader::native::descriptor_sites::BulkKind::Memset
                    }
                },
                thunk: b.thunk,
                thunk_original: b.thunk_original,
                iat: b.iat,
            })
            .collect();
        assert_eq!(stores.len(), 32, "the map holds every record-copying store");
        assert_eq!(bulk.len(), 3, "and the three bulk-copy imports");
        match baremetal_loader::native::descriptor_sites::install(&image, &stores, &bulk)
            .expect("installing the site map")
        {
            baremetal_loader::native::descriptor_sites::Installed::On { stores } => {
                assert_eq!(stores, 32, "every record-copying store was patched");
            }
            baremetal_loader::native::descriptor_sites::Installed::Off(why) => {
                panic!("the site map does not match this executable: {why}")
            }
        }
    }
}
