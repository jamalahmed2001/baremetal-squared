//! Shared logical frame id from Metal `frame_time` (one per recorded frame; not a parallel counter).
//! Put-off must not call [`record_frame`]. Declare `mod frame_time` in `lib.rs` before call sites use this.

#[cfg(target_os = "macos")]
pub use baremetal_metal::frame_time::{abandon_frame, logical_frame, record_frame};
