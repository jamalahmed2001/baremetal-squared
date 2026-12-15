//! Attaching lifted units and binding imports: a unit lifted from another build of its image is refused, and
//! registration from several threads at once loses nothing (#166).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Barrier, OnceLock};

use baremetal_loader::native::NativeImage;
use baremetal_rt::{Binding, Cpu};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// The runtime (`-DRT_MULTI`), opened once for the tests of this file: one host per process.
fn runtime() -> &'static Path {
    static RT: OnceLock<PathBuf> = OnceLock::new();
    RT.get_or_init(|| {
        let path = common::runtime_dylib();
        baremetal_rt::open(&path).expect("open");
        path
    })
}

/// An entry point of the runtime, by name.
fn rt_sym(name: &str) -> *mut c_void {
    let path = CString::new(runtime().to_str().unwrap()).unwrap();
    let name = CString::new(name).unwrap();
    // SAFETY: the runtime is open already, so this dlopen only adds a reference.
    let f = unsafe { dlsym(dlopen(path.as_ptr(), 2 | 8), name.as_ptr()) };
    assert!(!f.is_null());
    f
}

/// A mapped image that stays mapped for the process (the runtime may keep it registered).
fn map(pe: &[u8]) -> &'static NativeImage {
    Box::leak(Box::new(NativeImage::map(pe, None).expect("map")))
}

/// The unit of `common::build_unit(name, ..)` built again without its `rt_image_id`: what a lifter from before the
/// check made.
fn unit_without_id(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let c = std::fs::read_to_string(dir.join("unit.c")).unwrap();
    let old: String = c
        .lines()
        .filter(|l| !l.starts_with("const RtImageId rt_image_id"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert!(old.len() < c.len(), "the lifted unit defines rt_image_id");
    std::fs::write(dir.join("unit_old.c"), old).unwrap();
    let out = dir.join("libold.dylib");
    common::run(
        Command::new("clang")
            .args([
                "-arch",
                "arm64",
                "-O1",
                "-Wno-unused",
                "-dynamiclib",
                "-Wl,-undefined,dynamic_lookup",
                "-I",
            ])
            .arg(&dir)
            .arg(dir.join("unit_old.c"))
            .arg(dir.join("rt_unit.c"))
            .arg("-o")
            .arg(&out),
    );
    out
}

#[test]
fn a_unit_lifted_from_another_build_of_the_image_is_refused() {
    runtime();
    let (pe_b, unit_b) = common::build_unit("attach_b", "multi_pb.c", &[], &[]);
    let (pe_c, _) = common::build_unit("attach_c", "multi_pc.c", &["pb"], &[]);
    let (own, other) = (map(&pe_b), map(&pe_c));

    // SAFETY: the image stays mapped; a refused unit runs nothing.
    let err = unsafe { baremetal_rt::attach_unit(&unit_b, other.base() as *mut u8, other.len()) }
        .expect_err("a unit lifted from another image was attached");
    assert!(
        format!("{err:#}").contains("another build of the image"),
        "{err:#}"
    );

    let old = unit_without_id("attach_b");
    // SAFETY: as above.
    let err = unsafe { baremetal_rt::attach_unit(&old, own.base() as *mut u8, own.len()) }
        .expect_err("a unit with no image id was attached");
    assert!(format!("{err:#}").contains("no rt_image_id"), "{err:#}");

    // SAFETY: the image stays mapped for the process.
    unsafe { baremetal_rt::attach_unit(&unit_b, own.base() as *mut u8, own.len()) }
        .expect("its own image");
    assert!(baremetal_rt::contains(own.base() as u64 + 0x1000));
}

/// `RtEntry` and `RtUnit` (rt.h).
#[repr(C)]
struct RtEntry {
    rva: u32,
    func: unsafe extern "C" fn(*mut Cpu),
    pad: u32,
}
#[repr(C)]
struct RtUnit {
    img: *mut *mut u8,
    tab: *const RtEntry,
    n: *const u32,
}

unsafe extern "C" fn hit(c: *mut Cpu) {
    // SAFETY: the Cpu the test dispatched with.
    unsafe { (*c).r[0] = 1 };
}

unsafe extern "C" fn missed(c: *mut Cpu, _target: u64) {
    // SAFETY: as above.
    unsafe { (*c).r[0] = 2 };
}

#[test]
fn images_registered_from_several_threads_at_once_are_all_found() {
    runtime();
    // SAFETY: the entry points' C signatures (rt.h).
    let (image_add, dispatch) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut u8, u64, *const RtUnit)>(
                rt_sym("rt_image_add"),
            ),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Cpu, u64)>(rt_sym(
                "rt_dispatch",
            )),
        )
    };
    baremetal_rt::set_fallback(missed).unwrap();
    // Images that exist only as address ranges (dispatch never reads them), each with a table big enough that
    // building its hash takes a while, so the registrations overlap.
    const IMAGES: usize = 24;
    const ENTRIES: u32 = 20_000;
    const SIZE: u64 = 0x1000_0000;
    let base = |i: usize| (0x5000_0000_0000 + i as u64 * 0x1_0000_0000) as *mut u8;
    let units: Vec<usize> = (0..IMAGES)
        .map(|_| {
            let tab: &'static [RtEntry] = Box::leak(
                (0..ENTRIES)
                    .map(|k| RtEntry {
                        rva: k * 16,
                        func: hit,
                        pad: 0,
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            let unit = RtUnit {
                img: Box::leak(Box::new(std::ptr::null_mut())),
                tab: tab.as_ptr(),
                n: Box::leak(Box::new(ENTRIES)),
            };
            Box::leak(Box::new(unit)) as *const RtUnit as usize
        })
        .collect();
    let barrier = Barrier::new(IMAGES);
    std::thread::scope(|s| {
        for (i, &unit) in units.iter().enumerate() {
            let barrier = &barrier;
            s.spawn(move || {
                barrier.wait();
                // SAFETY: a unit record and table that live for the process.
                unsafe { image_add(base(i), SIZE, unit as *const RtUnit) };
            });
        }
    });
    let lost: Vec<usize> = (0..IMAGES)
        .filter(|&i| {
            // SAFETY: Cpu is plain data.
            let mut c: Cpu = unsafe { std::mem::zeroed() };
            // SAFETY: the target is a function of image `i`'s table (`hit`), or the fallback (`missed`).
            unsafe { dispatch(&mut c, base(i) as u64 + 16 * 7) };
            c.r[0] != 1
        })
        .collect();
    assert!(
        lost.is_empty(),
        "images not found after registering: {lost:?}"
    );
}

unsafe extern "C" fn nothing(_: *mut Cpu) {}

#[test]
fn imports_bound_from_several_threads_at_once_each_get_their_own_thunk() {
    runtime();
    // SAFETY: `const char *rt_import_name(u64)` (rt_host.c).
    let name_of = unsafe {
        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u64) -> *const c_char>(rt_sym(
            "rt_import_name",
        ))
    };
    const THREADS: usize = 8;
    const EACH: usize = 1500;
    let barrier = Barrier::new(THREADS);
    let bound: Vec<(String, u64)> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..THREADS)
            .map(|t| {
                let barrier = &barrier;
                s.spawn(move || {
                    barrier.wait();
                    (0..EACH)
                        .map(|k| {
                            let name = format!("race_{t}_{k}");
                            let thunk = baremetal_rt::import_thunk(&name, Binding::Raw(nothing))
                                .expect("bind");
                            (name, thunk)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        threads
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let distinct: HashSet<u64> = bound.iter().map(|b| b.1).collect();
    assert_eq!(
        distinct.len(),
        bound.len(),
        "imports bound at the same time got the same thunk"
    );
    for (name, thunk) in &bound {
        // SAFETY: a thunk of the runtime; the name it returns is NUL-terminated and owned by the runtime.
        let got = unsafe { CStr::from_ptr(name_of(*thunk)) }.to_str().unwrap();
        assert_eq!(got, name, "the thunk at {thunk:#x}");
    }
}
