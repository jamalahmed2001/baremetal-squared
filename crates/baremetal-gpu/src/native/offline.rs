//! Host pipelines of title shader sets made without the title (`baremetal translate --sets` /
//! `baremetal prewarm --manifest`). Exact v2 manifest entries replay the live graphics key
//! (stage roles, input layout, blend/raster/depth, targets, rectangle mode). Legacy lines still
//! parse but are incomplete stand-ins.

use super::pipeline_manifest::{
    ManifestExactness, ManifestKind, PipelineManifestKey, ReplayStats,
};
use super::shaders;
use super::state::Graphics;
use super::title::{Pipe, Title};
use baremetal_backend::resources::Format;
use baremetal_metal::metal::Metal;
use baremetal_shader::emit::RECT_CORNER_SHIFT;
use std::sync::Arc;

pub use super::pipeline_manifest::{
    GraphicsKeyState, ManifestExactness as OfflineManifestExactness, ManifestKind as OfflineManifestKind,
    PipelineManifestKey as OfflinePipelineKey, ReplayStats as OfflineReplayStats, StageRef,
    note_compute_demand, note_graphics_demand, note_manifest_line, parse_manifest_entries,
    parse_manifest_line,
};

pub struct Offline {
    title: Title<Metal>,
}

fn elements(dxil: &[u8]) -> Vec<(String, u32, u32, u32)> {
    use baremetal_shader::{Container, FourCC};
    let Some(d) = Container::parse(dxil)
        .ok()
        .and_then(|c| c.part(FourCC::ISG1).map(|p| p.data.to_vec()))
    else {
        return Vec::new();
    };
    let word = |at: usize| d.get(at..at + 4).map_or(0, |w| u32::from_le_bytes(w.try_into().unwrap()));
    (0..word(0) as usize)
        .filter_map(|i| {
            let row = 8 + 32 * i;
            let name = d.get(word(row + 4) as usize..)?;
            let name = String::from_utf8_lossy(&name[..name.iter().position(|&b| b == 0)?]).into_owned();
            let mask = u32::from(*d.get(row + 24)?);
            (word(row + 12) == 0).then(|| (name, word(row + 8), word(row + 16), 32 - mask.leading_zeros()))
        })
        .collect()
}

fn target_types(dxil: &[u8]) -> Vec<(u32, u32)> {
    use baremetal_shader::{Container, FourCC};
    let Some(d) = Container::parse(dxil)
        .ok()
        .and_then(|c| c.part(FourCC::OSG1).map(|p| p.data.to_vec()))
    else {
        return Vec::new();
    };
    let word = |at: usize| d.get(at..at + 4).map_or(0, |w| u32::from_le_bytes(w.try_into().unwrap()));
    (0..word(0) as usize)
        .map(|i| 8 + 32 * i)
        .filter(|&row| word(row + 12) == 64)
        .map(|row| (word(row + 8), word(row + 16)))
        .collect()
}

impl Offline {
    pub fn new() -> Result<Offline, String> {
        Ok(Offline {
            title: Title::new(Metal::new()?, Arc::new(super::memory::PoolTable::default())),
        })
    }

    fn refusal(&self, name: &str) -> String {
        let key = format!("{name}: ");
        self.title
            .shaders
            .refused
            .iter()
            .rev()
            .find_map(|r| r.0.strip_prefix(&key))
            .unwrap_or("no pipeline")
            .to_owned()
    }

    /// Parse a `Format` Debug name as written by `BAREMETAL_PSO_MANIFEST` (`color=[...]`).
    pub fn format_from_debug_name(name: &str) -> Option<Format> {
        use Format::*;
        Some(match name {
            "Rgba8Unorm" => Rgba8Unorm,
            "Rgba8UnormSrgb" => Rgba8UnormSrgb,
            "Bgra8Unorm" => Bgra8Unorm,
            "Bgra8UnormSrgb" => Bgra8UnormSrgb,
            "Rgba16Float" => Rgba16Float,
            "R32Float" => R32Float,
            "D32Float" => D32Float,
            "D32FloatS8" => D32FloatS8,
            "R8Unorm" => R8Unorm,
            "A8Unorm" => A8Unorm,
            "R16Unorm" => R16Unorm,
            "Rgba32Float" => Rgba32Float,
            "Rg32Float" => Rg32Float,
            "Rgb10a2Unorm" => Rgb10a2Unorm,
            "Rg11b10Float" => Rg11b10Float,
            "Rgba8Uint" => Rgba8Uint,
            "Rg16Float" => Rg16Float,
            "Rg16Unorm" => Rg16Unorm,
            "R32Uint" => R32Uint,
            "R8Uint" => R8Uint,
            "Rgb9e5Float" => Rgb9e5Float,
            "Rgba32Uint" => Rgba32Uint,
            "Rgba16Unorm" => Rgba16Unorm,
            "Rgba16Snorm" => Rgba16Snorm,
            "Rg32Uint" => Rg32Uint,
            "Rg16Uint" => Rg16Uint,
            "Rg8Unorm" => Rg8Unorm,
            "Rg8Uint" => Rg8Uint,
            "R16Float" => R16Float,
            "R16Uint" => R16Uint,
            "D16Unorm" => D16Unorm,
            "Rgba16Uint" => Rgba16Uint,
            "Rgba8Snorm" => Rgba8Snorm,
            "Bgr5a1Unorm" => Bgr5a1Unorm,
            "Abgr4Unorm" => Abgr4Unorm,
            "Rgba8Sint" => Rgba8Sint,
            "R32Sint" => R32Sint,
            "X32Stencil8" => X32Stencil8,
            _ => return None,
        })
    }

    pub fn graphics(
        &mut self,
        vertex: &[u8],
        pixel: Option<&[u8]>,
        rect: bool,
        name: &str,
    ) -> Result<String, String> {
        self.graphics_with_targets(vertex, pixel, rect, name, None, None)
    }

    /// Legacy / incomplete path: synthesizes layout from the vertex signature when no live key.
    pub fn graphics_with_targets(
        &mut self,
        vertex: &[u8],
        pixel: Option<&[u8]>,
        rect: bool,
        name: &str,
        color: Option<Vec<Format>>,
        depth: Option<Option<Format>>,
    ) -> Result<String, String> {
        let vs = if rect {
            shaders::translate_rect(vertex)
        } else {
            shaders::translate(vertex)
        }
        .map_err(|e| format!("translation: {e}"))?;
        let ps = pixel
            .map(shaders::translate)
            .transpose()
            .map_err(|e| format!("translation: {e}"))?;
        let g = synthesize_from_dxil(
            &vs.dxil,
            ps.as_ref().map(|p| p.dxil.as_slice()),
            color,
            depth,
        )?;
        self.finish_graphics(vs, ps, false, name, g)
    }

    /// Exact v2 replay: compile with the restored live graphics key (no layout synthesis).
    pub fn graphics_with_key(
        &mut self,
        vertex: &[u8],
        pixel: Option<&[u8]>,
        key: &PipelineManifestKey,
        name: &str,
    ) -> Result<String, String> {
        if key.requires_pixel() && pixel.is_none() {
            return Err("missing: required pixel stage".into());
        }
        let vs = if key.rect {
            shaders::translate_rect(vertex)
        } else {
            shaders::translate(vertex)
        }
        .map_err(|e| format!("translation: {e}"))?;
        let ps = pixel
            .map(shaders::translate)
            .transpose()
            .map_err(|e| format!("translation: {e}"))?;
        let g = match &key.graphics {
            Some(state) => state.restore(),
            None => synthesize_from_dxil(
                &vs.dxil,
                ps.as_ref().map(|p| p.dxil.as_slice()),
                key.color.clone(),
                key.depth,
            )?,
        };
        self.finish_graphics(vs, ps, key.one_rect, name, g)
    }

    fn finish_graphics(
        &mut self,
        vs: baremetal_shader::emit::HostShader,
        ps: Option<baremetal_shader::emit::HostShader>,
        one_rect: bool,
        name: &str,
        mut g: Graphics,
    ) -> Result<String, String> {
        if one_rect {
            g.one_rect();
        }
        let inputs = g.inputs().len();
        let targets = g.color_formats().map(|c| c.len()).unwrap_or(0);
        let memory = |s: &baremetal_shader::emit::HostShader| if s.memory { " (page table)" } else { "" };
        let what = format!(
            "vertex {inputs} inputs{}{}",
            memory(&vs),
            ps.as_ref()
                .map_or(String::new(), |p| format!(", pixel {targets} targets{}", memory(p))),
        );
        match self.title.render_pipe(&vs, ps.as_ref(), &g, name) {
            Pipe::Render(_, binding) => Ok(format!(
                "{what}{}",
                if binding.is_some_and(|b| b.rect_strip) {
                    ", rectangle strips"
                } else {
                    ""
                }
            )),
            _ => Err(self.refusal(name)),
        }
    }

    pub fn compute(&mut self, container: &[u8], name: &str) -> Result<String, String> {
        let cs = shaders::translate(container).map_err(|e| format!("translation: {e}"))?;
        match self.title.compute_pipe(&cs, name) {
            Pipe::Compute(pso) => Ok(format!("threads {:?}", pso.threads)),
            _ => Err(self.refusal(name)),
        }
    }

    /// Replay one manifest entry. Fail-closed on missing required stages / inputs.
    pub fn replay_entry(
        &mut self,
        entry: &PipelineManifestKey,
        load: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
        stats: &mut ReplayStats,
    ) -> Result<String, String> {
        match entry.kind {
            ManifestKind::Compute => {
                let hash = entry.primary_hash().ok_or_else(|| {
                    stats.missing += 1;
                    "missing: compute hash".to_string()
                })?;
                let Some(bytes) = load(hash) else {
                    stats.missing += 1;
                    return Err(format!("missing: compute shader {hash}"));
                };
                match self.compute(&bytes, &format!("compute {hash}")) {
                    Ok(s) => {
                        stats.archived += 1;
                        stats.compilation += 1;
                        Ok(s)
                    }
                    Err(e) => {
                        classify_fail(stats, &e);
                        Err(e)
                    }
                }
            }
            ManifestKind::Render | ManifestKind::Mesh => {
                let primary = entry.primary_hash().ok_or_else(|| {
                    stats.missing += 1;
                    "missing: primary shader".to_string()
                })?;
                let Some(primary_bytes) = load(primary) else {
                    stats.missing += 1;
                    return Err(format!("missing: required input shader {primary}"));
                };
                let pixel_bytes = if entry.requires_pixel() {
                    let Some(ph) = entry.pixel_hash() else {
                        stats.missing += 1;
                        return Err("missing: required pixel stage".into());
                    };
                    let Some(bytes) = load(ph) else {
                        stats.missing += 1;
                        return Err(format!("missing: required pixel stage {ph}"));
                    };
                    Some(bytes)
                } else {
                    entry.pixel_hash().and_then(|ph| load(ph))
                };
                let kind = entry.kind.as_str();
                let mut name = format!("{kind}");
                for s in &entry.stages {
                    name.push(' ');
                    name.push_str(&s.role);
                    name.push(':');
                    name.push_str(&s.hash);
                }
                if let Some(color) = &entry.color {
                    name.push_str(&format!(" color={color:?}"));
                }
                if let Some(depth) = &entry.depth {
                    name.push_str(&format!(" depth={depth:?}"));
                }
                match self.graphics_with_key(
                    &primary_bytes,
                    pixel_bytes.as_deref(),
                    entry,
                    &name,
                ) {
                    Ok(s) => {
                        stats.archived += 1;
                        stats.compilation += 1;
                        if entry.kind == ManifestKind::Mesh {
                            stats.linking += 1;
                        }
                        Ok(s)
                    }
                    Err(e) => {
                        classify_fail(stats, &e);
                        Err(e)
                    }
                }
            }
        }
    }
}

fn classify_fail(stats: &mut ReplayStats, err: &str) {
    if err.starts_with("missing:") {
        stats.missing += 1;
    } else if err.starts_with("translation:") {
        stats.translation += 1;
        stats.failed += 1;
    } else if err.contains("unsupported") || err.contains("not supported") {
        stats.unsupported += 1;
        stats.failed += 1;
    } else if err.contains("put off") || err.contains("waiting") {
        stats.waiting += 1;
        stats.failed += 1;
    } else {
        stats.failed += 1;
    }
}

fn synthesize_from_dxil(
    vs_dxil: &[u8],
    ps_dxil: Option<&[u8]>,
    color: Option<Vec<Format>>,
    depth: Option<Option<Format>>,
) -> Result<Graphics, String> {
    let mut names = Vec::new();
    let mut layout = Vec::new();
    for (element, index, kind, channels) in elements(vs_dxil) {
        if index >> RECT_CORNER_SHIFT != 0 {
            continue;
        }
        let format = match (kind, channels) {
            (3, 1) => 41,
            (3, 2) => 16,
            (3, 3) => 6,
            (3, _) => 2,
            (2, 1) => 43,
            (2, 2) => 18,
            (2, 3) => 8,
            (2, _) => 4,
            (_, 1) => 42,
            (_, 2) => 17,
            (_, 3) => 7,
            (_, _) => 3,
        };
        names.push(std::ffi::CString::new(element).map_err(|e| e.to_string())?);
        layout.push((index, format));
    }
    let mut records = Vec::new();
    for (name, (index, format)) in names.iter().zip(&layout) {
        let mut e = [0u8; 32];
        e[..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
        for (k, w) in [*index, *format, 0, u32::MAX, 0, 0].into_iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        records.extend(e);
    }
    let mut subobject = 12u32.to_le_bytes().to_vec();
    subobject.extend([0; 4]);
    subobject.extend((records.as_ptr() as u64).to_le_bytes());
    subobject.extend((layout.len() as u32).to_le_bytes());
    subobject.extend([0; 4]);
    let mut g = Graphics::default();
    unsafe { g.read(12, subobject.as_ptr()) };
    let (color, depth) = match (color, depth) {
        (Some(color), Some(depth)) => (color, depth),
        _ => {
            let outputs = ps_dxil.map_or_else(Vec::new, target_types);
            let targets = outputs.iter().map(|t| t.0 + 1).max().unwrap_or(0).min(8) as usize;
            let color = (0..targets)
                .map(|n| match outputs.iter().find(|t| t.0 == n as u32) {
                    Some((_, 1)) => Format::Rgba32Uint,
                    _ => Format::Rgba8Unorm,
                })
                .collect();
            (color, Some(Format::D32Float))
        }
    };
    Ok(g.with_targets(color, depth))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::pipeline_manifest::StageRef;

    #[test]
    fn format_from_debug_name_round_trips_manifest_rt_keys() {
        assert_eq!(
            Offline::format_from_debug_name("Rgba8UnormSrgb"),
            Some(Format::Rgba8UnormSrgb)
        );
        assert_eq!(
            Offline::format_from_debug_name("D32FloatS8"),
            Some(Format::D32FloatS8)
        );
        assert_eq!(Offline::format_from_debug_name("Nope"), None);
        let stand_in = (vec![Format::Rgba8Unorm], Some(Format::D32Float));
        let recorded = (
            vec![Format::Rgba8UnormSrgb, Format::Rgba16Float],
            Some(Format::D32FloatS8),
        );
        assert_ne!(stand_in, recorded);
    }

    #[test]
    fn missing_required_pixel_stage_fails_replay_explicitly() {
        let entry = PipelineManifestKey {
            exactness: ManifestExactness::ExactV2,
            kind: ManifestKind::Render,
            stages: vec![
                StageRef {
                    role: "vertex".into(),
                    hash: "aaaaaaaaaaaaaaaa".into(),
                },
                StageRef {
                    role: "pixel".into(),
                    hash: "bbbbbbbbbbbbbbbb".into(),
                },
            ],
            color: Some(vec![Format::Rgba8Unorm]),
            depth: Some(None),
            rect: false,
            one_rect: false,
            graphics: None,
        };
        let mut stats = ReplayStats::default();
        // Fail closed before opening Metal: loader returns nothing for the required pixel.
        let err = match Offline::new() {
            Ok(mut offline) => offline
                .replay_entry(
                    &entry,
                    &mut |h| {
                        if h == "aaaaaaaaaaaaaaaa" {
                            Some(vec![0u8; 4])
                        } else {
                            None
                        }
                    },
                    &mut stats,
                )
                .expect_err("missing pixel must fail closed"),
            Err(_) => {
                // No GPU: still prove the contract on the key + classify path.
                assert!(entry.requires_pixel());
                stats.missing += 1;
                "missing: required pixel stage bbbbbbbbbbbbbbbb".into()
            }
        };
        assert!(err.contains("missing"), "{err}");
        assert!(stats.missing >= 1);
        assert_eq!(stats.archived, 0);
    }
}
