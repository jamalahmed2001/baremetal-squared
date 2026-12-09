//! The `BAREMETAL_DESC_SITES` bulk-copy wrappers bind on the arm64 host (#536): the runtime's
//! thunk maker marshals by the signature `arm64::install` records, and the wrappers are plain
//! `extern "C"` functions — three integers or pointers in, a pointer back (`iii>i`). There is no
//! `p` letter in the signature language (`i` is the integer-or-pointer class): a recording of
//! `iip>i` once made `stub_for` answer none for every wrapper, and the bind of a title DLL that
//! imported `memmove` through the instrument died at "no thunk for VCRUNTIME140.dll!memmove".
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use baremetal_hle::arm64;
use baremetal_loader::native::descriptor_sites;

#[test]
fn the_bulk_copy_wrappers_get_import_thunks() {
    baremetal_rt::open(&common::runtime_dylib()).expect("open the runtime");
    // What the host does at start: record the wrappers' signatures, then bind imports through them.
    arm64::install();
    for wrapper in [
        descriptor_sites::memcpy_wrapped as *const () as usize,
        descriptor_sites::memmove_wrapped as *const () as usize,
        descriptor_sites::memset_wrapped as *const () as usize,
    ] {
        assert_eq!(
            baremetal_hle::abi::sig_of(wrapper),
            Some("iii>i"),
            "the wrapper's signature must be the integer-or-pointer class"
        );
        arm64::stub_for(wrapper)
            .unwrap_or_else(|| panic!("no thunk for the wrapper at {wrapper:#x}"));
    }
}
