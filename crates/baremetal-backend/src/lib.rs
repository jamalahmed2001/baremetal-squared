//! The seam between baremetal-gpu and a host GPU API: traits only, no platform code.
//! `baremetal-metal` implements them on Metal; baremetal-gpu's native host is generic over them.

pub mod backend;
#[cfg(test)]
mod backend_tests;
pub mod dxil;
pub mod guest_descriptor;
pub mod resources;
#[cfg(test)]
mod resources_tests;
