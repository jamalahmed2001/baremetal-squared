//! The title's ray traversal on the host's ray-tracing hardware
//! (`BAREMETAL_HW_RT=vrt1` or `3`).
//!
//! The title walks its own structures: each trace program holds a
//! short-stack loop around `image_bvh64_intersect_ray` or
//! `image_bvh_intersect_ray`. In place of the console builder's structures
//! the host writes a small image into title memory for each structure it
//! built ([`abi`], contract C3): a stub naming the host structure, an empty
//! root box and, for a top level, the RDNA2 instance nodes.
//!
//! The lifted node test (`emit/rayquery.rs` / `emit/lower/bvh.rs`) keeps the
//! title's loop as it is and hands it the candidates of a DXIL `RayQuery`
//! instead of the nodes of a structure, through the four dwords of the node
//! test alone:
//!
//! ```text
//! node                         the lifted node test returns
//! top-level image root         TraceRayInline(host top level, the ray); step
//! top-level mark               commit the candidate if the title kept it; step
//!   step:                      Proceed(): [the candidate's instance node, mark, -, -] | [-, -, -, -]
//! bottom-level image root      a candidate waits: [the candidate's triangle node, -, -, -]
//! the candidate's triangle     [t * den, den, u * den, v * den]
//! any other node / non-VRT1    the console's node test
//! ```
//!
//! [`census`] says which node tests are lifted and why the others are not.

pub(crate) type FxHashMap<K, V> = std::collections::HashMap<K, V>;
pub(crate) type FxHashSet<T> = std::collections::HashSet<T>;

pub mod abi;
pub mod census;
pub mod flags;
pub mod taint;

#[cfg(test)]
mod rays_tests;
