//! `baremetal`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

#[cfg(test)]
#[allow(dead_code)]
#[path = "../build_git.rs"]
mod build_git;
mod census;
mod console;
#[cfg(target_os = "macos")]
mod host_alloc;
mod inspect;
#[cfg(target_os = "macos")]
mod native_arch;
#[cfg(target_os = "macos")]
mod native_run;
mod run;
mod shader;
mod translate_native;
mod visual_guard;
#[cfg(target_os = "macos")]
mod warm;
#[cfg(target_os = "macos")]
mod window;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use console::{Console, ConsoleRequest};

#[derive(Parser)]
#[command(
    name = "baremetal",
    version,
    about = "Run an Xbox Series title natively on macOS"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout. Shader packs
    /// among the paths are listed last, their stages named from the
    /// containers found.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found (and per pack pipeline).
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
        /// Instead list the effects of shader databases: technique, pass,
        /// shaders (name, container hash, engine hash) and pass state.
        #[arg(long)]
        effects: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`BAREMETAL_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader. With
        /// `--cache`: then make every pipeline of the title's shader pack
        /// into the host pipeline library `run` reads (on this GPU and
        /// driver; a second time only what is not there yet).
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (native default: 4; Windows: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Only translate into the shader cache `run` reads (the warm-up):
        /// every container found, once, nothing else checked or listed
        /// (with `--pipelines`, then the shader pack's pipelines).
        #[arg(long, conflicts_with_all = ["validate", "list"])]
        cache: bool,
        /// Native host: link the mesh + pixel pairs listed in this file (one `mesh pixel` pair
        /// of 16-digit container hashes a line, `-` for no pixel stage) from the containers in
        /// the given folder, and print each mesh program's Metal output footprint and how it
        /// was made to fit. `BAREMETAL_MESH_PAIRS_OUT=<dir>` also writes the linked DXIL.
        #[arg(long, conflicts_with_all = ["validate", "pipelines", "cache"])]
        mesh_pairs: Option<PathBuf>,
        /// Native host: make the host pipelines of the shader sets listed in this file from the
        /// containers in the given folder, without the title. A line is a set as the run's log
        /// names it (`vertex <hash> pixel <hash>`, `vertex <hash>` or `compute <hash>`), with
        /// `rect` after it when the set draws rectangle lists. The input layout and the targets
        /// are stand-ins (see `baremetal_gpu::native::offline`).
        #[arg(long, conflicts_with_all = ["validate", "pipelines", "cache", "mesh_pairs"])]
        sets: Option<PathBuf>,
        /// With `--cache` on macOS: also replay a `BAREMETAL_PSO_MANIFEST` file into the Metal
        /// pipeline archive after translating kept containers.
        #[arg(long, requires = "cache")]
        manifest: Option<PathBuf>,
    },
    /// Offline PSO archive prewarm from a runtime `BAREMETAL_PSO_MANIFEST` file and/or all kept compute shaders.
    #[cfg(target_os = "macos")]
    Prewarm {
        /// Manifest of `compute` / `render` / `mesh` lines recorded at runtime.
        #[arg(long, required_unless_present = "all_compute")]
        manifest: Option<PathBuf>,
        /// Discover and archive every kept compute shader (`HwStage::Cs`) in `native-shaders/containers/`.
        #[arg(long)]
        all_compute: bool,
        /// Worker threads (default: available parallelism).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// macOS native host: load and bind, print every import as served
        /// or stubbed, and exit without running the entry point.
        #[arg(long, conflicts_with = "execute")]
        list_imports: bool,
        /// The console model the title sees.
        /// On a Mac, Automatic selects Series X with at least 32 GB of memory and 14 Apple GPU cores.
        #[arg(long, value_enum, default_value_t = ConsoleRequest::Automatic)]
        console: ConsoleRequest,
        /// macOS native host: no window; frames are presented to an offscreen layer.
        #[arg(long)]
        headless: bool,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config {
        /// Fail closed if banned/rejected visual flags are set in the environment or a launcher script.
        #[arg(long)]
        check_visual: bool,
        /// Optional launcher shell script to lint with `--check-visual`.
        #[arg(long, requires = "check_visual")]
        launcher: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

/// Registers [`save_pipelines_before_exit`] with libc's `atexit`, for the ways this process ends
/// through `exit`: the title's `ExitProcess`, `TerminateProcess` and CRT `exit`, and `main`
/// returning. The title's archive sits in a static that is never dropped (#217). The signal stop
/// and the fatal-fault stop call it themselves: a fault ends in `abort()`, which runs no `atexit`
/// handler.
#[cfg(target_os = "macos")]
fn save_pipelines_at_exit() {
    unsafe extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn at_exit() {
        shutdown_gpu();
        save_pipelines_before_exit();
    }
    // SAFETY: libSystem's `atexit` with a function that never unwinds (it only waits on a channel).
    unsafe { atexit(at_exit) };
}

/// Adds and writes what the pipeline archives still have queued, waiting at most 8 s (5 s of adds,
/// then the write) on a thread of its own, so an exit cannot hang on it (#217). Pipelines still
/// queued after that are lost and compiled again next run. Once per process, whichever exit path
/// gets there first. The run's totals are logged first ([`log_run_totals`]).
#[cfg(target_os = "macos")]
fn save_pipelines_before_exit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        log_run_totals();
        baremetal_gpu::pipeline::flush_first_binds();
        save_pipelines_now();
    });
}

/// `BAREMETAL_TRACE_FRAME_TIME`: what the whole run did, once at exit (#2): DirectStorage's
/// totals and the largest footprint the process had (the kernel's maximum, not a sample).
#[cfg(target_os = "macos")]
fn log_run_totals() {
    if !baremetal_core::trace_counters::totals_on() {
        return;
    }
    if let Some(line) = baremetal_hle::modules::dstorage::TOTALS.line() {
        tracing::warn!("{line}");
    }
    let peak_mb = baremetal_platform::mem::footprint_peak() >> 20;
    tracing::warn!("run totals: peak_footprint_mb={peak_mb}");
}

#[cfg(target_os = "macos")]
fn save_pipelines_now() {
    let (tx, rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new().name("save-pipelines".into()).spawn(move || {
        let _ = tx.send(baremetal_gpu::save_pipeline_archives(std::time::Duration::from_secs(5)));
    });
    match spawned.ok().map(|_| rx.recv_timeout(std::time::Duration::from_secs(8))) {
        Some(Ok(0)) => {}
        Some(Ok(left)) => tracing::warn!(left, "pipelines still queued for the archive at exit"),
        _ => tracing::warn!("the pipeline archive was not written within 8 s; exiting without it"),
    }
}

/// Drain once even if a window quit races a signal or the title returning.
#[cfg(target_os = "macos")]
fn shutdown_gpu() {
    static SHUTDOWN: std::sync::Once = std::sync::Once::new();
    finish_shutdown(
        &SHUTDOWN,
        || {
            let (in_flight, left) =
                baremetal_gpu::stop_gpu(std::time::Duration::from_secs(3), std::time::Duration::from_secs(20));
            tracing::warn!(in_flight, left, "stopped the GPU's work; exiting");
        },
        save_pipelines_before_exit,
        baremetal_gpu::native::silent::flush,
    );
}

#[cfg(any(target_os = "macos", test))]
fn finish_shutdown(
    once: &std::sync::Once,
    drain: impl FnOnce(),
    save: impl FnOnce(),
    flush: impl FnOnce(),
) {
    once.call_once(|| {
        drain();
        save();
        flush();
    });
}

#[test]
fn shutdown_drains_before_saving_and_only_once() {
    let once = std::sync::Once::new();
    let steps = std::cell::RefCell::new(Vec::new());
    for _ in 0..2 {
        finish_shutdown(
            &once,
            || steps.borrow_mut().push("drain"),
            || steps.borrow_mut().push("save"),
            || steps.borrow_mut().push("flush"),
        );
    }
    assert_eq!(*steps.borrow(), ["drain", "save", "flush"]);
}

/// SIGTERM, SIGINT and SIGHUP (and a fatal fault of the title) stop the process after its GPU work is woken and drained
/// (`baremetal_gpu::stop_gpu`), not in the middle of it: a process killed while its command buffers
/// sleep on events can leave the GPU memory they hold allocated until a reboot. The signals are
/// blocked here, before any other thread starts (threads inherit the mask), and taken by a thread
/// of their own with `sigwait`, so the stop runs as ordinary code, not in a signal handler.
#[cfg(target_os = "macos")]
fn stop_gpu_on_signals() {
    unsafe extern "C" {
        fn pthread_sigmask(how: i32, set: *const u32, old: *mut u32) -> i32;
        fn sigwait(set: *const u32, sig: *mut i32) -> i32;
    }
    const SIG_BLOCK: i32 = 1;
    const SIG_UNBLOCK: i32 = 2;
    let set: u32 = [1u32 /* SIGHUP */, 2 /* SIGINT */, 15 /* SIGTERM */]
        .iter()
        .fold(0, |set, sig| set | 1 << (sig - 1));
    // SAFETY: libSystem's documented calls with a valid set (`sigset_t` is 32 bits on macOS).
    if unsafe { pthread_sigmask(SIG_BLOCK, &set, std::ptr::null_mut()) } != 0 {
        return;
    }
    // A fatal fault of the title (its watchdog's, say) stops the GPU's work the same way.
    baremetal_loader::native::seh::set_fatal_hook(|| {
        tracing::warn!("stopping on a fatal fault: waking and draining the GPU's queued work first");
        baremetal_gpu::native::silent::flush();
        // The fault may come from host code holding a lock the drain needs: drain on another
        // thread and wait at most 6 s for it (5 s of drain), so the exit cannot hang.
        let (tx, rx) = std::sync::mpsc::channel();
        let spawned = std::thread::Builder::new().name("stop-on-fault".into()).spawn(move || {
            let _ = tx.send(baremetal_gpu::stop_gpu(std::time::Duration::from_secs(3), std::time::Duration::from_secs(5)));
        });
        match spawned.ok().map(|_| rx.recv_timeout(std::time::Duration::from_secs(6))) {
            Some(Ok((in_flight, left))) => tracing::warn!(in_flight, left, "stopped the GPU's work"),
            _ => tracing::warn!("the GPU's work did not stop within 6 s; exiting without it"),
        }
        // The fault ends in `abort()`, which runs no `atexit` handler: save here (#217 review).
        save_pipelines_before_exit();
    });
    let spawned = std::thread::Builder::new().name("stop-on-signal".into()).spawn(move || {
        let mut sig = 0;
        // SAFETY: as above; `sig` receives the signal taken.
        if unsafe { sigwait(&set, &mut sig) } != 0 {
            return;
        }
        // A second signal stops the process at once, should the drain or the exit hang.
        // SAFETY: as above.
        unsafe { pthread_sigmask(SIG_UNBLOCK, &set, std::ptr::null_mut()) };
        tracing::warn!(signal = sig, "stopping: waking and draining the GPU's queued work first");
        // A command buffer still running on the GPU gets up to 20 s in all: run-native.sh's
        // `timeout` gives a run 30 s past its --seconds stop.
        shutdown_gpu();
        std::process::exit(128 + sig);
    });
    if spawned.is_err() {
        // No thread to take them: leave the signals their default action.
        // SAFETY: as above; no other thread has started yet.
        unsafe { pthread_sigmask(SIG_UNBLOCK, &set, std::ptr::null_mut()) };
    }
}

/// The project was called victory: a `VICTORY_X` switch still sets `BAREMETAL_X` unless that
/// is set, so older scripts and notes keep working.
fn old_switch_names() {
    for (key, value) in std::env::vars_os() {
        let Some(rest) = key.to_str().and_then(|k| k.strip_prefix("VICTORY_")) else { continue };
        let new = format!("BAREMETAL_{rest}");
        if std::env::var_os(&new).is_none() {
            // SAFETY: first thing in `main`, before any other thread starts.
            unsafe { std::env::set_var(new, value) };
        }
    }
}

/// Host Rust allocations: system allocator, or mimalloc with `BAREMETAL_MIMALLOC=1` (#1083).
#[cfg(target_os = "macos")]
#[global_allocator]
static ALLOC: host_alloc::HostAlloc = host_alloc::HostAlloc;

/// Self-targeting `TASK_OVERRIDE_QOS_POLICY` when `BAREMETAL_SELF_QOS=1` (off: no call).
#[cfg(target_os = "macos")]
fn apply_self_qos_override() {
    let Some(tiers) = baremetal_core::switches::self_qos_requested() else {
        return;
    };
    #[repr(C)]
    struct TaskQosPolicy {
        task_latency_qos_tier: i32,
        task_throughput_qos_tier: i32,
    }
    unsafe extern "C" {
        fn mach_task_self() -> u32;
        fn task_policy_set(task: u32, flavor: u32, policy_info: *mut i32, count: u32) -> i32;
    }
    const TASK_OVERRIDE_QOS_POLICY: u32 = 9;
    const TASK_QOS_POLICY_COUNT: u32 = 2;
    let mut info = TaskQosPolicy {
        task_latency_qos_tier: tiers.latency,
        task_throughput_qos_tier: tiers.throughput,
    };
    // Raise process QoS so GPU-bound waits do not pin P-cores at the DVFS floor.
    let kr = unsafe {
        task_policy_set(
            mach_task_self(),
            TASK_OVERRIDE_QOS_POLICY,
            (&raw mut info as *mut TaskQosPolicy).cast(),
            TASK_QOS_POLICY_COUNT,
        )
    };
    tracing::info!(
        succeeded = kr == 0,
        latency_tier = tiers.latency,
        throughput_tier = tiers.throughput,
        "self-targeting TASK_OVERRIDE_QOS_POLICY"
    );
}

fn main() -> Result<()> {
    old_switch_names();
    baremetal_core::logging::init("info");
    #[cfg(target_os = "macos")]
    tracing::info!(
        mimalloc = host_alloc::uses_mimalloc(),
        switch = baremetal_core::switches::MIMALLOC.on(),
        "host allocator"
    );
    #[cfg(target_os = "macos")]
    apply_self_qos_override();
    #[cfg(target_os = "macos")]
    {
        baremetal_hle::set_pre_exit_hook(shutdown_gpu);
        baremetal_hle::set_wait_flush_hook(|| {
            baremetal_gpu::flush_mtl4_open_batches_now();
        });
        stop_gpu_on_signals();
    }
    let cli = Cli::parse();
    #[cfg(target_os = "macos")]
    save_pipelines_at_exit();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
            effects,
        } => shader::run(paths, verbose || disasm, disasm, effects),
        Command::Translate {
            paths,
            jobs,
            pipelines,
            cache: true,
            manifest,
            ..
        } => {
            // The native host's warm-up goes from the containers earlier runs
            // kept, and its Metal libraries and pipelines are made in the run.
            #[cfg(target_os = "macos")]
            {
                anyhow::ensure!(!pipelines, "--pipelines needs a Windows host for now");
                anyhow::ensure!(
                    paths.is_empty(),
                    "on a Mac the warm-up translates the containers earlier runs kept, not files: give no paths"
                );
                if let Some(manifest) = manifest {
                    return warm::manifest(&manifest, jobs);
                }
                warm::native(jobs)
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = manifest;
                anyhow::ensure!(!pipelines, "pipeline warm-up needs a Windows host");
                translate_native::run(paths, false, jobs, true)
            }
        }
        #[cfg(target_os = "macos")]
        Command::Prewarm {
            manifest,
            all_compute,
            jobs,
        } => {
            if let Some(manifest) = manifest {
                warm::manifest(&manifest, jobs)?;
            }
            if all_compute {
                warm::all_compute(jobs)?;
            }
            Ok(())
        }
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            cache: false,
            mesh_pairs,
            sets,
            manifest: _,
        } => {
            {
                if let Some(pairs) = mesh_pairs {
                    return translate_native::mesh_pairs(&pairs, paths);
                }
                #[cfg(target_os = "macos")]
                if let Some(sets) = sets {
                    return translate_native::sets(&sets, paths);
                }
                #[cfg(not(target_os = "macos"))]
                anyhow::ensure!(sets.is_none(), "--sets needs Metal");
                anyhow::ensure!(!validate && !pipelines, "DXIL validation and pipeline checks need a Windows host");
                translate_native::run(paths, list, jobs, false)
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            list_imports,
            console,
            headless,
            title_args,
        } => {
            let code = run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                list_imports,
                console.resolve(),
                &title_args,
                headless,
            )?;
            #[cfg(target_os = "macos")]
            if execute {
                shutdown_gpu();
            }
            if code != 0 {
                // Preserve all 32 bits of the Windows process status.
                std::process::exit(code as i32);
            }
            Ok(())
        }
        Command::Config {
            check_visual,
            launcher,
        } => {
            if check_visual {
                check_visual_config(launcher.as_deref())
            } else {
                show_config()
            }
        }
    }
}

fn check_visual_config(launcher: Option<&std::path::Path>) -> Result<()> {
    let violations = match launcher {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| anyhow::anyhow!("reading launcher {}: {e}", path.display()))?;
            visual_guard::check_launcher_script(&text)
        }
        None => {
            let vars: std::collections::HashMap<String, String> = std::env::vars().collect();
            visual_guard::check_env(&vars)
        }
    };
    if violations.is_empty() {
        if let Some(path) = launcher {
            println!("visual-guard PASS: {}", path.display());
        } else {
            println!("visual-guard PASS: environment");
        }
        return Ok(());
    }
    for v in &violations {
        eprintln!("visual-guard VIOLATION: {v}");
    }
    anyhow::bail!(
        "visual-guard failed with {} banned/rejected visual flag violation(s)",
        violations.len()
    );
}

fn show_config() -> Result<()> {
    let cfg = baremetal_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    println!("fidelityfx  : {}", status(&cfg.fidelityfx_dir));
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = baremetal_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = baremetal_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see baremetal.example.toml)"
    );
    Ok(all)
}

#[cfg(test)]
mod build_git_tests {
    use super::build_git;
    use std::fs;
    use std::path::PathBuf;

    fn unique_temp(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "baremetal-build-git-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn linked_worktree_watches_common_branch_ref_and_packed_refs() {
        let root = unique_temp("worktree");
        let common = root.join("main-repo/.git");
        let worktree_git = common.join("worktrees/feature");
        let worktree_checkout = root.join("wt/apps/baremetal");
        fs::create_dir_all(common.join("refs/heads/feat")).unwrap();
        fs::create_dir_all(worktree_git.join("logs")).unwrap();
        fs::create_dir_all(&worktree_checkout).unwrap();

        fs::write(
            root.join("wt/.git"),
            format!("gitdir: {}\n", worktree_git.display()),
        )
        .unwrap();
        fs::write(worktree_git.join("commondir"), "../..\n").unwrap();
        fs::write(worktree_git.join("HEAD"), "ref: refs/heads/feat/hud\n").unwrap();
        fs::write(worktree_git.join("logs/HEAD"), "reflog\n").unwrap();
        fs::write(
            common.join("refs/heads/feat/hud"),
            "e20c939000000000000000000000000000000000\n",
        )
        .unwrap();
        fs::write(
            common.join("packed-refs"),
            "# pack-refs with: peeled fully-peeled sorted\n1111111000000000000000000000000000000000 refs/heads/dev\n",
        )
        .unwrap();

        let watched = build_git::watch_paths(&worktree_checkout);
        assert!(watched.iter().all(|p| p.exists()));
        assert!(watched.iter().any(|p| p.ends_with("HEAD") && !p.ends_with("logs/HEAD")));
        assert!(watched.iter().any(|p| p.ends_with("logs/HEAD")));
        assert!(watched.iter().any(|p| p.ends_with("refs/heads/feat/hud")));
        assert!(watched.iter().any(|p| p.ends_with("packed-refs")));
        assert_eq!(build_git::branch(&worktree_checkout), "feat/hud");
        assert_eq!(
            build_git::commit_from_files(&worktree_checkout).as_deref(),
            Some("e20c939")
        );

        // Advancing the branch ref without touching the worktree's HEAD updates
        // a watched file and resolves the new short commit (#29).
        fs::write(
            common.join("refs/heads/feat/hud"),
            "41d6563000000000000000000000000000000000\n",
        )
        .unwrap();
        assert_eq!(
            build_git::commit_from_files(&worktree_checkout).as_deref(),
            Some("41d6563")
        );

        fs::write(worktree_git.join("HEAD"), "41d6563000000000000000000000000000000000\n").unwrap();
        assert_eq!(build_git::branch(&worktree_checkout), "detached");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn packed_branch_watches_existing_ancestor_dir_and_resolves_packed_ref() {
        let root = unique_temp("packed");
        let git = root.join(".git");
        let sub = root.join("apps/baremetal");
        fs::create_dir_all(git.join("refs/heads")).unwrap();
        fs::create_dir_all(&sub).unwrap();
        fs::write(git.join("HEAD"), "ref: refs/heads/dev\n").unwrap();
        fs::write(
            git.join("packed-refs"),
            "abcdef0123456789abcdef0123456789abcdef01 refs/heads/dev\n",
        )
        .unwrap();

        let watched = build_git::watch_paths(&sub);
        assert!(watched.iter().all(|p| p.exists()));
        assert!(watched.contains(&git.join("HEAD")));
        assert!(watched.contains(&git.join("refs/heads")));
        assert!(watched.contains(&git.join("packed-refs")));
        assert_eq!(
            build_git::commit_from_files(&sub).as_deref(),
            Some("abcdef0")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn binary_carries_current_git_commit_env() {
        let commit = env!("BAREMETAL_GIT_COMMIT");
        assert!(!commit.is_empty());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn prewarm_cli_accepts_manifest_or_all_compute() {
        use crate::{Cli, Command};
        use clap::Parser;

        let cli = Cli::try_parse_from(["baremetal", "prewarm", "--all-compute"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Prewarm {
                manifest: None,
                all_compute: true,
                jobs: None,
            }
        ));

        let cli = Cli::try_parse_from(["baremetal", "prewarm", "--manifest", "m.txt"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Prewarm {
                manifest: Some(_),
                all_compute: false,
                jobs: None,
            }
        ));

        let cli = Cli::try_parse_from([
            "baremetal",
            "prewarm",
            "--manifest",
            "m.txt",
            "--all-compute",
            "--jobs",
            "4",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Command::Prewarm {
                manifest: Some(_),
                all_compute: true,
                jobs: Some(4),
            }
        ));

        assert!(Cli::try_parse_from(["baremetal", "prewarm"]).is_err());
    }
}

#[cfg(test)]
mod switch_rules_tests;
