//! How `baremetal run` reaches the title's code: it runs recompiled (`baremetal-recomp`, lifted outside the
//! repo with `tools/macos/lift-all.sh`) behind `baremetal-rt`, in the arm64 process.

use anyhow::Result;
use baremetal_loader::native::NativeImage;
use baremetal_loader::{BindReport, ImportResolver, UnimplementedPolicy};

/// The recompiled title lives in `$BAREMETAL_LIFT_DIR`: `rt/librt.dylib` (the runtime, built `-DRT_MULTI`) and, per image,
/// `<name>/lib<name>.dylib` where `<name>` is the file name in lower case without `.exe` or `.dll`.
mod imp {
    use std::path::PathBuf;

    use anyhow::Context;

    use super::*;

    fn dir() -> Result<PathBuf> {
        baremetal_core::switches::LIFT_DIR.var_os()
            .map(PathBuf::from)
            .context("BAREMETAL_LIFT_DIR names the folder of the recompiled title (see docs/recompiler.md)")
    }

    fn unit_of(file: &str) -> Option<PathBuf> {
        let lower = file.to_ascii_lowercase();
        let stem = lower
            .strip_suffix(".dll")
            .or_else(|| lower.strip_suffix(".exe"))
            .unwrap_or(&lower);
        let unit = dir().ok()?.join(stem).join(format!("lib{stem}.dylib"));
        unit.is_file().then_some(unit)
    }

    pub fn has_unit(dll: &str) -> bool {
        unit_of(dll).is_some()
    }

    /// Loads the runtime and gives the loader its way into recompiled code. Once.
    pub fn start() -> Result<()> {
        baremetal_rt::open(&dir()?.join("rt/librt.dylib"))?;
        baremetal_rt::set_fallback(unresolved)?;
        baremetal_hle::arm64::install();
        Ok(())
    }

    /// Attached images, `(base, len, stem)`, for [`unresolved`].
    static IMAGES: std::sync::Mutex<Vec<(u64, u64, String)>> = std::sync::Mutex::new(Vec::new());

    /// The descriptor-site notes of the main image's lift (`BAREMETAL_DESC_SITES`, #536), read
    /// when it is attached: the store sites the lifted code announces through
    /// [`install_desc_sites`]. `usize::MAX` until then, 0 for a lift without the site map.
    static DESC_SITES_IN_LIFT: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(usize::MAX);

    /// `BAREMETAL_DESC_SITES` on the arm64 host (#536): the lift's store-site notes announce
    /// through the runtime's hook and the bulk-copy imports resolve to the wrappers. `stores` is
    /// the build's site map; `Err(why)` leaves the whole feature off, as on the x86-64 host whose
    /// install refuses a map that does not match.
    pub fn install_desc_sites(stores: usize) -> Result<(), String> {
        let lifted = DESC_SITES_IN_LIFT.load(std::sync::atomic::Ordering::Acquire);
        if lifted == 0 {
            return Err("the lift was made without the site map (run lift-all.sh with BAREMETAL_DESC_SITES=1 or check)".into());
        }
        if lifted != stores {
            return Err(format!("the lift carries {lifted} store sites, the build's map has {stores}"));
        }
        baremetal_rt::install_desc_note(note_desc_write).map_err(|e| e.to_string())?;
        baremetal_loader::native::descriptor_sites::set_installed();
        Ok(())
    }

    /// The runtime's descriptor note (`rt_desc_note`): a store site's write, handed to the host's
    /// write generations (#536).
    unsafe extern "C" fn note_desc_write(dst: u64, len: u64) {
        baremetal_core::desc_writes::note_range(dst as usize, len as usize);
    }

    /// A dispatch target the lifter has no function for. Code there cannot run (no interpreter), so: log it and the
    /// lifted function that dispatched (the runtime's host return address, by symbol), append `<stem> <rva> caller <stem>+<rva>` to `$BAREMETAL_LIFT_DIR/runtime-seeds.txt`
    /// (`lift-all.sh` feeds the file back to `lift-split` as extra seeds) and exit. The lock keeps other threads that
    /// hit one at the same time from writing or exiting half-way.
    unsafe extern "C" fn unresolved(_c: *mut baremetal_rt::Cpu, target: u64) {
        use std::io::Write;
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let images = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        let name = |a: u64| {
            images
                .iter()
                .find(|(b, l, _)| a.wrapping_sub(*b) < *l)
                .map(|(b, _, s)| (s.as_str(), a - b))
        };
        // Not guest [rsp]: after a jump (a switch case) that is a local, not a return address.
        let ret = baremetal_rt::unresolved_caller();
        let at = |a: u64| name(a).map_or(format!("{a:#x}"), |(s, r)| format!("{s}+{r:#x}"));
        eprintln!(
            "rt fallback: no lifted function at {} (dispatched from lifted function {})",
            at(target),
            at(ret)
        );
        if let (Some((stem, rva)), Ok(d)) = (name(target), dir()) {
            let path = d.join("runtime-seeds.txt");
            let line = format!("{stem} {rva:#x} caller {}\n", at(ret));
            match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                Ok(mut f) => {
                    let _ = f.write_all(line.as_bytes());
                    eprintln!(
                        "rt fallback: seed appended to {}; relift with lift-all.sh",
                        path.display()
                    );
                }
                Err(e) => eprintln!("rt fallback: cannot write {}: {e}", path.display()),
            }
        }
        // Exit code 86: a missed function, not a crash. `_exit` skips atexit work other threads may be inside.
        unsafe extern "C" {
            fn _exit(code: i32) -> !;
        }
        // SAFETY: plain process exit.
        unsafe { _exit(86) }
    }

    /// Attaches the recompiled code of the mapped image `file`. The first image attached is the main one. Fails if
    /// the unit was lifted from another build of the file (a stale lift folder).
    pub fn attach(file: &str, image: &NativeImage) -> Result<()> {
        let unit = unit_of(file)
            .with_context(|| format!("no recompiled unit for {file} in BAREMETAL_LIFT_DIR"))?;
        // SAFETY: the image is mapped (headers at its base) and stays mapped for the life of the process;
        // `attach_unit` checks that the unit was lifted from it.
        unsafe { baremetal_rt::attach_unit(&unit, image.base() as *mut u8, image.len())? };
        let first = IMAGES.lock().map_or(true, |m| m.is_empty());
        // The main image's lift: the descriptor-site notes it carries (#536), for `install_desc_sites`.
        if first {
            let noted = baremetal_rt::desc_sites(&unit)? as usize;
            DESC_SITES_IN_LIFT.store(noted, std::sync::atomic::Ordering::Release);
        }
        let stem = unit
            .parent()
            .and_then(|p| p.file_name())
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        IMAGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            image.base() as u64,
            image.len() as u64,
            stem,
        ));
        Ok(())
    }

    /// The image stays writable (lifted code does not execute it, but writes its data).
    pub fn bind(
        image: &NativeImage,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        baremetal_hle::arm64::bind_imports(image, resolver, policy)
    }

    pub fn gpu_bridge() -> baremetal_gpu::object::Bridge {
        baremetal_hle::arm64::gpu_bridge()
    }
}

pub use imp::*;
