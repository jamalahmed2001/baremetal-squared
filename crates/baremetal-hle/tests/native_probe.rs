//! The native macOS host end to end, with no game data: a freestanding PE
//! (tests/fixtures/native-probe, built by tools/macos/build-native-probe.sh)
//! is mapped into this process, relocated, bound against baremetal-hle's
//! registry. Running its code needs the lifted path (`baremetal-rt`'s tests).
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use baremetal_loader::native::NativeImage;

fn probe_exe() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("native-probe.exe");
        let status = Command::new(root.join("tools/macos/build-native-probe.sh"))
            .arg(&out)
            .status()
            .expect("running build-native-probe.sh");
        assert!(status.success(), "building the native probe failed");
        out
    })
}

/// Maps the probe at an address nothing is mapped at (found, not assumed:
/// where a process keeps its own mappings differs between macOS versions),
/// and returns that address too.
fn map_elsewhere(bytes: &[u8]) -> (NativeImage, usize) {
    use baremetal_platform::mem;
    // The probe tests run in parallel and would pick the same free address.
    static LOOKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _turn = LOOKING.lock().unwrap_or_else(|e| e.into_inner());
    // Other tests' threads allocate meanwhile and can take the address
    // between the release and the map: look again.
    for _ in 0..50 {
        // SAFETY: reserved and released at once; the image maps there next.
        let at = unsafe {
            let p = mem::reserve(None, 1 << 20).unwrap();
            mem::release(p, 1 << 20).unwrap();
            p as usize
        };
        if let Ok(image) = NativeImage::map(bytes, Some(at)) {
            return (image, at);
        }
    }
    panic!("no free address to map the probe at");
}

fn probe_bytes() -> Vec<u8> {
    std::fs::read(probe_exe()).expect("reading the probe")
}

#[test]
fn an_image_maps_and_relocates_at_another_base() {
    let bytes = probe_bytes();
    let preferred = NativeImage::map(&bytes, None).unwrap();
    let (moved, at) = map_elsewhere(&bytes);
    assert_eq!(moved.base(), at);
    // The TLS directory is all absolute addresses, so each is rebased.
    let (a, b) = (preferred.tls().unwrap(), moved.tls().unwrap());
    assert_eq!(a.start - preferred.base(), b.start - moved.base());
    assert_eq!(a.index_at - preferred.base(), b.index_at - moved.base());
    assert!(b.end > b.start && b.end < moved.base() + moved.len());
    // Sections landed where their RVAs say: the entry point's bytes are code.
    let entry = moved.entry().unwrap();
    assert_eq!(moved.export("probe_main"), Some(entry));
    // SAFETY: inside the mapping.
    let first = unsafe { (entry as *const u8).read() };
    assert_ne!(first, 0);
    // SAFETY: nothing runs from these images.
    unsafe {
        preferred.unmap();
        moved.unmap();
    }
}

#[test]
fn finalize_gives_sections_their_protections() {
    let (image, _) = map_elsewhere(&probe_bytes());
    image.finalize().unwrap();
    use baremetal_platform::mem::{Protect, query};
    let entry = image.entry().unwrap();
    assert_eq!(query(entry).unwrap().protect, Protect::READ_EXECUTE);
    // The headers share a page with .text where the host's page is larger
    // than the PE's 4 KiB, and then take its protection.
    let headers = query(image.base()).unwrap().protect;
    if baremetal_platform::mem::page_size() == 4096 {
        assert_eq!(headers, Protect::READ, "headers");
    } else {
        assert_eq!(headers, Protect::READ_EXECUTE);
    }
    let tls = image.tls().unwrap();
    assert_eq!(query(tls.start).unwrap().protect, Protect::READ_WRITE);
    // SAFETY: nothing runs from this image.
    unsafe { image.unmap() };
}

