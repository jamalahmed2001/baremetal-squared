//! Drain Stage-4 BVH build requests into `BvhMetalCache` (PoolTable → MTLBuffer).

use super::hw_rt::{
    self, HwRtBlasBuild, HwRtCommand, HwRtGeometry, HwRtInstance, HwRtTlasBuild, geometry_supported,
    index_stride, metal_vertex_format,
};
use super::title::Title;
use baremetal_metal::bvh_metal::{LiveInstance, LiveTriangleGeom};
use baremetal_metal::metal::{Buffer, Metal};

type MetalTitle = Title<Metal>;

/// Apply pending Xbox BVH builds to the Metal AS cache. No-op when HW RT is off.
pub(crate) fn drain(title: &mut MetalTitle) {
    if !hw_rt::enabled() {
        return;
    }
    let pending = hw_rt::take_pending();
    if pending.is_empty() {
        return;
    }
    for cmd in pending {
        match cmd {
            HwRtCommand::Blas(b) => {
                let _ = feed_blas(title, &b);
            }
            HwRtCommand::Tlas(t) => {
                let _ = feed_tlas(title, &t);
            }
            HwRtCommand::Copy { dst, src, .. } => {
                title.host.backend.hw_rt_copy_as(dst, src);
            }
        }
    }
}

fn content_hash_blas(b: &HwRtBlasBuild) -> u64 {
    let mut h = b.dest_va ^ u64::from(b.flags);
    for g in &b.geometries {
        h ^= g
            .vertex_va
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ g.index_va
            ^ (u64::from(g.vertex_count) << 32)
            ^ u64::from(g.index_count);
    }
    h
}

fn content_hash_tlas(t: &HwRtTlasBuild) -> u64 {
    let mut h = t
        .dest_va
        .wrapping_add((t.instances.len() as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
    for i in t.instances.iter().take(8) {
        h ^= i.blas_va ^ (u64::from(i.instance_id) << 32);
    }
    h
}

fn resolve_buf(title: &MetalTitle, va: u64, len: u64) -> Option<(std::rc::Rc<Buffer>, usize)> {
    let (buf, ptr) = title.host.resolve(va, len.max(1)).ok()?;
    let offset = (ptr as usize).checked_sub(buf.title_base() as usize)?;
    Some((buf, offset))
}

fn geom_len(g: &HwRtGeometry) -> u64 {
    let stride = g.vertex_stride.max(1);
    let verts = u64::from(g.vertex_count).saturating_mul(stride);
    let idx = match index_stride(g.index_format) {
        Some(2) => u64::from(g.index_count).saturating_mul(2),
        Some(4) => u64::from(g.index_count).saturating_mul(4),
        _ => 0,
    };
    verts.max(idx).max(12)
}

fn feed_blas(title: &mut MetalTitle, build: &HwRtBlasBuild) -> Result<(), ()> {
    let supported: Vec<&HwRtGeometry> = build
        .geometries
        .iter()
        .filter(|g| geometry_supported(g))
        .collect();
    if supported.is_empty() {
        return Err(());
    }
    let mut resolved = Vec::with_capacity(supported.len());
    for g in &supported {
        let (vbuf, voff) = resolve_buf(title, g.vertex_va, geom_len(g)).ok_or(())?;
        let index = if index_stride(g.index_format).unwrap_or(0) > 0 && g.index_count >= 3 {
            Some(resolve_buf(title, g.index_va, geom_len(g)).ok_or(())?)
        } else {
            None
        };
        resolved.push((*g, vbuf, voff, index));
    }
    let geoms: Vec<LiveTriangleGeom<'_>> = resolved
        .iter()
        .map(|(g, vbuf, voff, index)| LiveTriangleGeom {
            vertex: vbuf.metal_buffer(),
            vertex_offset: *voff,
            vertex_stride: g.vertex_stride as usize,
            vertex_count: g.vertex_count,
            vertex_format: metal_vertex_format(g.vertex_format).unwrap_or(30),
            index: index.as_ref().map(|(b, o)| (b.metal_buffer(), *o)),
            index_stride: index_stride(g.index_format).unwrap_or(0),
            index_count: g.index_count,
            opaque: g.flags & 1 != 0,
        })
        .collect();
    title
        .host
        .backend
        .hw_rt_ensure_blas(build.dest_va, content_hash_blas(build), &geoms)
        .map_err(|_| ())
}

fn feed_tlas(title: &mut MetalTitle, build: &HwRtTlasBuild) -> Result<(), ()> {
    let instances: Vec<LiveInstance> = build.instances.iter().map(live_instance).collect();
    if instances.is_empty() {
        return Err(());
    }
    title
        .host
        .backend
        .hw_rt_ensure_tlas(build.dest_va, content_hash_tlas(build), &instances)
        .map_err(|_| ())
}

fn live_instance(i: &HwRtInstance) -> LiveInstance {
    LiveInstance {
        transform: i.transform,
        instance_id: i.instance_id,
        mask: i.mask,
        contribution: i.contribution,
        flags: i.flags,
        blas_va: i.blas_va,
    }
}
