//! Shared plumbing for every baremetal crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`switch`]: on/off `BAREMETAL_*` environment switches (`env_on!`).
//! * [`switches`]: the registry of every `BAREMETAL_*` switch (`docs/switches.md`).
//! * [`desc_writes`]: record-time write announces for descriptor heaps (#536).
//! * [`trace_counters`]: counters one crate keeps for another's trace.

pub mod config;
pub mod display;
pub mod desc_writes;
pub mod fast_hash;
pub mod frame_overlap;
pub mod logging;
pub mod policy;
pub mod switch;
pub mod switches;
pub mod trace_counters;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
pub use switch::{env_flag, env_on};
