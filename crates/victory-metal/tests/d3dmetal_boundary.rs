//! D3DMetal load boundary: arm64 host cannot `dlopen` the x86_64 GPTK framework.
//! Set `VICTORY_D3DMETAL_FRAMEWORK` to probe; otherwise no-op. Never vendors D3DMetal.

#![cfg(target_os = "macos")]

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 0x2;

fn resolve_binary(path: PathBuf) -> PathBuf {
    if path.is_dir() {
        let cand = path.join("D3DMetal");
        if cand.exists() {
            return cand;
        }
        let cand = path.join("Versions/Current/D3DMetal");
        if cand.exists() {
            return cand;
        }
    }
    path
}

#[test]
fn d3dmetal_cannot_load_into_native_arm64_host() {
    let Some(raw) = std::env::var_os("VICTORY_D3DMETAL_FRAMEWORK") else {
        eprintln!("skipped: set VICTORY_D3DMETAL_FRAMEWORK to probe D3DMetal load");
        return;
    };
    let bin = resolve_binary(PathBuf::from(raw));
    assert!(bin.is_file(), "D3DMetal binary missing: {}", bin.display());

    let c_path = CString::new(bin.to_str().expect("utf8 path")).unwrap();
    // SAFETY: path is NUL-terminated; we only observe success/failure.
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
    if !handle.is_null() {
        unsafe { dlclose(handle) };
        panic!(
            "D3DMetal loaded into this process — expected architecture refusal on arm64 native \
             (got a handle; host is not isolating the translator)"
        );
    }
    let err = unsafe {
        let p = dlerror();
        if p.is_null() {
            "unknown dlopen failure".to_string()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    assert!(
        err.contains("incompatible architecture") || err.contains("mach-o"),
        "expected arch mismatch, got: {err}"
    );
    println!("d3dmetal_boundary: dlopen_fail ok err={err}");
}
