//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `baremetal census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(target_os = "macos")]
pub mod apu;
pub mod audio;
#[cfg(target_os = "macos")]
pub mod bvh_builder;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(target_os = "macos")]
pub mod dstorage;
#[cfg(target_os = "macos")]
mod read_cache;
pub mod gameinput;
pub mod kernel;
pub mod rpcrt4;
pub mod speech;
pub mod storage;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(target_os = "macos")]
pub mod xmem;
#[cfg(target_os = "macos")]
pub mod xmem_blocks;
#[cfg(target_os = "macos")]
pub mod xmem_physical;
#[cfg(target_os = "macos")]
mod xmem_posix;
#[cfg(target_os = "macos")]
pub(crate) mod xmem_released;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

/// Method-table slots that take a float by value: the arm64 host calls a slot as eight integers unless told.
#[cfg(target_os = "macos")]
pub(crate) fn note_methods() {
    gameinput::note_methods();
}

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    #[cfg(target_os = "macos")]
    all.push(apu::module());
    #[cfg(target_os = "macos")]
    all.push(dstorage::module());
    all.push(rpcrt4::module());
    #[cfg(target_os = "macos")]
    all.push(xmem::module());
    all
}
