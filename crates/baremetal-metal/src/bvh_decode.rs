//! Xbox / RDNA2 BVH4 node decode for completed snapshots (#745); Metal build is `bvh_metal`.

use std::collections::HashSet;

pub(crate) const NODE_UNIT: usize = 64;
/// Version 6 layout from the rehydration and DXR work (434d4c3 and 932beb4).
pub(crate) const VERSION: u32 = 6;
pub(crate) const BOTTOM_LEVEL: u32 = 0x8000_0000;
pub(crate) const PACKED_OR_UNSUPPORTED: u32 = 0x01fd_0000;
pub(crate) const POINTER_BITS: u32 = (1 << 29) - 1;
pub(crate) const MAX_NODES: usize = 65536;
/// Triangle `k` of a leaf uses these vertex slots (five vertices in the node).
pub(crate) const TRIANGLE_VERTICES: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Build,
    Check,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fallback {
    Disabled,
    UnsupportedDevice,
    UnsupportedNode,
    UnsupportedHeader,
    VisitedNode,
    OutOfBounds,
    InvalidGeometry,
    TooManyNodes,
    Empty,
    MissingBottomLevel,
    MetalBuildFailed,
}

pub(crate) struct Snapshot<'a> {
    pub bytes: &'a [u8],
    pub root: u32,
}

impl<'a> Snapshot<'a> {
    pub fn read(bytes: &'a [u8], bottom: bool) -> Result<Self, Fallback> {
        let header = bytes.get(..NODE_UNIT).ok_or(Fallback::OutOfBounds)?;
        let flags = word(header, 0);
        if flags & 0xffff != VERSION
            || (flags & BOTTOM_LEVEL != 0) != bottom
            || flags & PACKED_OR_UNSUPPORTED != 0
            || word(header, 44) != 0
        {
            return Err(Fallback::UnsupportedHeader);
        }
        let extent = (word(header, 4) as usize + 1) * NODE_UNIT;
        let bytes = bytes.get(..extent).ok_or(Fallback::OutOfBounds)?;
        Ok(Self {
            bytes,
            root: word(header, 48) & POINTER_BITS,
        })
    }
}

/// Decoded BLAS triangle geometry ready for a Metal primitive AS.
#[derive(Default)]
pub(crate) struct Geometry {
    pub triangles: Vec<[[f32; 3]; 3]>,
    pub nodes: Vec<u32>,
}

/// One TLAS instance leaf (kind 6): row-major 3×4 transform + BLAS address.
#[derive(Clone, Debug)]
pub(crate) struct Instance {
    pub ptr: u32,
    /// Guest sort key at byte 112 (stable instance order).
    pub index: u32,
    pub blas_address: u64,
    pub blas_root: u32,
    /// Row-major 3×4 (D3D12 / Xbox layout).
    pub transform: [f32; 12],
    pub id_mask: u32,
    pub offset_flags: u32,
}

pub(crate) fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index..index + 4].try_into().unwrap())
}

/// Walk a completed snapshot, calling `leaf` for every non-box node.
pub(crate) fn walk(
    snapshot: Snapshot<'_>,
    mode: Mode,
    mut leaf: impl FnMut(u32, &[u8]) -> Result<(), Fallback>,
) -> Result<(), Fallback> {
    let mut visited = HashSet::new();
    let mut pending = vec![snapshot.root];
    while let Some(ptr) = pending.pop() {
        if visited.len() == MAX_NODES {
            return Err(Fallback::TooManyNodes);
        }
        if !visited.insert(ptr) {
            return Err(Fallback::VisitedNode);
        }
        let kind = (ptr & 7) as usize;
        let len = match kind {
            0..=4 => 64,
            5 | 6 => 128,
            _ => return Err(Fallback::UnsupportedNode),
        };
        let offset = (ptr & !7) as usize * 8;
        if offset < NODE_UNIT {
            return Err(Fallback::OutOfBounds);
        }
        let node = snapshot
            .bytes
            .get(offset..offset + len)
            .ok_or(Fallback::OutOfBounds)?;
        if !matches!(kind, 4 | 5) {
            leaf(ptr, node)?;
            continue;
        }
        for child in (0..4).rev() {
            let next = word(node, child * 4);
            // A sign bit marks an inactive child. Bits above the pointer belong to traversal.
            if next as i32 <= 0 {
                continue;
            }
            if mode == Mode::Check {
                check_box(kind, node, child)?;
            }
            pending.push(next & POINTER_BITS);
        }
    }
    Ok(())
}

/// Decode triangle leaves from a bottom-level snapshot.
pub(crate) fn decode_bottom(snapshot: Snapshot<'_>, mode: Mode) -> Result<Geometry, Fallback> {
    let mut out = Geometry::default();
    walk(snapshot, mode, |ptr, node| {
        let indices = TRIANGLE_VERTICES
            .get((ptr & 7) as usize)
            .ok_or(Fallback::UnsupportedNode)?;
        let tri =
            indices.map(|v| std::array::from_fn(|a| f32::from_bits(word(node, v * 12 + a * 4))));
        if !tri.iter().flatten().all(|v| v.is_finite()) {
            return Err(Fallback::InvalidGeometry);
        }
        out.triangles.push(tri);
        out.nodes.push(ptr);
        Ok(())
    })?;
    if out.triangles.is_empty() {
        return Err(Fallback::Empty);
    }
    Ok(out)
}

/// Decode instance leaves from a top-level snapshot (kind 6 only).
pub(crate) fn decode_top(snapshot: Snapshot<'_>, mode: Mode) -> Result<Vec<Instance>, Fallback> {
    let mut out = Vec::new();
    walk(snapshot, mode, |ptr, node| {
        if ptr & 7 != 6 {
            return Err(Fallback::UnsupportedNode);
        }
        out.push(decode_instance(ptr, node)?);
        Ok(())
    })?;
    if out.is_empty() {
        return Err(Fallback::Empty);
    }
    out.sort_unstable_by_key(|i| i.index);
    if out.windows(2).any(|w| w[0].index == w[1].index) {
        return Err(Fallback::InvalidGeometry);
    }
    Ok(out)
}

/// Decode one kind-6 instance node (128 bytes).
pub(crate) fn decode_instance(ptr: u32, node: &[u8]) -> Result<Instance, Fallback> {
    if node.len() < 128 {
        return Err(Fallback::OutOfBounds);
    }
    let transform: [f32; 12] = std::array::from_fn(|i| f32::from_bits(word(node, i * 4)));
    if !transform.iter().all(|v| v.is_finite()) {
        return Err(Fallback::InvalidGeometry);
    }
    Ok(Instance {
        ptr,
        index: word(node, 112),
        blas_address: u64::from(word(node, 60)) << 8,
        blas_root: word(node, 56),
        transform,
        id_mask: word(node, 48),
        offset_flags: word(node, 52),
    })
}

/// Axis-aligned bounds of decoded triangle geometry (finite vertices only).
pub(crate) fn geometry_bounds(geometry: &Geometry) -> Option<([f32; 3], [f32; 3])> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for tri in &geometry.triangles {
        for v in tri {
            any = true;
            for a in 0..3 {
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
    }
    any.then_some((lo, hi))
}

fn check_box(kind: usize, node: &[u8], child: usize) -> Result<(), Fallback> {
    for axis in 0..3 {
        let valid = if kind == 5 {
            let start = 16 + child * 24 + axis * 4;
            let lo = f32::from_bits(word(node, start));
            let hi = f32::from_bits(word(node, start + 12));
            lo.is_finite() && hi.is_finite() && lo <= hi
        } else {
            let start = 16 + child * 12;
            let half = |i: usize| {
                u16::from_le_bytes(node[start + i * 2..start + i * 2 + 2].try_into().unwrap())
            };
            let sort_key = |bits: u16| {
                if bits & 0x7fff == 0 {
                    0x8000
                } else if bits & 0x8000 != 0 {
                    !bits
                } else {
                    bits ^ 0x8000
                }
            };
            let (lo, hi) = (half(axis), half(axis + 3));
            [lo, hi].iter().all(|bits| bits & 0x7c00 != 0x7c00) && sort_key(lo) <= sort_key(hi)
        };
        if !valid {
            return Err(Fallback::InvalidGeometry);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const INVALID: u32 = u32::MAX;

    fn tree() -> [u8; 256] {
        let mut bytes = [0u8; 256];
        for (offset, value) in [(0, BOTTOM_LEVEL | VERSION), (4, 3), (48, 13)] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (i, word) in [24, INVALID, INVALID, INVALID].into_iter().enumerate() {
            bytes[64 + i * 4..68 + i * 4].copy_from_slice(&word.to_le_bytes());
        }
        for (i, value) in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .into_iter()
            .enumerate()
        {
            bytes[192 + i * 4..196 + i * 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn decodes_triangle_and_instance_nodes() {
        let bytes = tree();
        let shape = decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Check).unwrap();
        assert_eq!(shape.nodes, [24]);
        assert_eq!(
            shape.triangles,
            [[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
        );
        let (lo, hi) = geometry_bounds(&shape).unwrap();
        assert_eq!(lo, [0.0, 0.0, 0.0]);
        assert_eq!(hi, [1.0, 1.0, 0.0]);

        let mut scene = [0u8; 192];
        for (offset, value) in [
            (0, VERSION),
            (4, 2),
            (48, 14),
            (64, 1.0f32.to_bits()),
            (84, 1.0f32.to_bits()),
            (104, 1.0f32.to_bits()),
            (76, 2.0f32.to_bits()),
            (112, 0xff00_0007),
            (120, 13u32),
            (124, 1),
        ] {
            scene[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let instances = decode_top(Snapshot::read(&scene, false).unwrap(), Mode::Build).unwrap();
        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].ptr, 14);
        assert_eq!(instances[0].blas_address, 256);
        assert_eq!(instances[0].id_mask & 0x00ff_ffff, 7);
        assert_eq!(instances[0].transform[3], 2.0);
    }

    #[test]
    fn refuses_unsound_snapshots() {
        let mut bytes = tree();
        assert_eq!(
            Snapshot::read(&bytes[..240], true).err(),
            Some(Fallback::OutOfBounds)
        );
        bytes[48] = 14;
        assert_eq!(
            decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Build).err(),
            Some(Fallback::UnsupportedNode),
        );
        bytes[48] = 13;
        bytes[80..84].copy_from_slice(&1.0f32.to_le_bytes());
        assert_eq!(
            decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Check).err(),
            Some(Fallback::InvalidGeometry),
        );
        bytes[64..68].copy_from_slice(&13u32.to_le_bytes());
        assert_eq!(
            decode_bottom(Snapshot::read(&bytes, true).unwrap(), Mode::Build).err(),
            Some(Fallback::VisitedNode),
        );
    }
}
