//! Host and process CPU accounting on macOS, used to tell external CPU contention apart from
//! baremetal's own threads (`baremetal_gpu::native::cpu_watch`).

#[path = "macos/cpu.rs"]
mod imp;

pub use imp::*;
