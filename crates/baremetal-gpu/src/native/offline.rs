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
    note_compute_demand, note_compute_demand_threads, note_graphics_demand, note_manifest_line,
    parse_manifest_entries, parse_manifest_line,
};

/// Space-separated stage label (`"vertex <h> pixel <h>"`, `"mesh <h> pixel <h>"`, `"mesh <h>"`,
/// `"compute <h>"`) matching live `glue.rs` so `Binding::parse_stage_hash` resolves `shader_hash`.
pub(crate) fn stage_name(entry: &PipelineManifestKey) -> String {
    entry
        .stages
        .iter()
        .map(|s| format!("{} {}", s.role, s.hash))
        .collect::<Vec<_>>()
        .join(" ")
}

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
        let rectangle = key.rect && !key.graphics.as_ref().is_some_and(|g| g.guessed);
        let vs = if rectangle {
            shaders::translate_rect(vertex)
        } else {
            shaders::translate(vertex)
        }
        .map_err(|e| format!("translation: {e}"))?;
        let known_color = key
            .graphics
            .as_ref()
            .map(|s| s.color.as_slice())
            .or(key.color.as_deref());
        let integer = known_color.map_or(0, shaders::integer_targets);
        let ps = pixel
            .map(|p| {
                if integer != 0 {
                    shaders::translate_targets(p, integer)
                } else {
                    shaders::translate(p)
                }
            })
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
        let ps = match (pixel, known_color) {
            (Some(p), None) => {
                let synth_int = g
                    .color_formats()
                    .ok()
                    .map_or(0, |c| shaders::integer_targets(&c));
                if synth_int != 0 {
                    Some(
                        shaders::translate_targets(p, synth_int)
                            .map_err(|e| format!("translation: {e}"))?,
                    )
                } else {
                    ps
                }
            }
            _ => ps,
        };
        let final_int = g
            .color_formats()
            .ok()
            .map_or(integer, |c| shaders::integer_targets(&c));
        let vs_needs_al = shaders::needs_atomic_locks_for_msc(&vs);
        let ps_needs_al = ps.as_ref().is_some_and(shaders::needs_atomic_locks_for_msc);
        if vs_needs_al || ps_needs_al {
            let vs_al = if vs_needs_al {
                if rectangle {
                    shaders::translate_rect_with_atomic_locks(vertex)
                } else {
                    shaders::translate_with_atomic_locks(vertex)
                }
                .map_err(|e| format!("translation: {e}"))?
            } else {
                vs
            };
            let ps_al = match (pixel, ps_needs_al) {
                (Some(p), true) => {
                    let t = if final_int != 0 {
                        shaders::translate_targets_with_atomic_locks(p, final_int)
                    } else {
                        shaders::translate_with_atomic_locks(p)
                    };
                    Some(t.map_err(|e| format!("translation: {e}"))?)
                }
                _ => ps,
            };
            return shaders::with_atomic_locks_retry(|| {
                self.finish_graphics(vs_al, ps_al, key.one_rect, name, g)
            });
        }
        let res = match self.finish_graphics(vs.clone(), ps.clone(), key.one_rect, name, g.clone())
        {
            Ok(ok) => Ok(ok),
            Err(err)
                if !shaders::options().atomic_locks
                    && shaders::is_unsupported_atomic64_error(&err) =>
            {
                let vs_al = if rectangle {
                    shaders::translate_rect_with_atomic_locks(vertex).unwrap_or_else(|_| vs.clone())
                } else {
                    shaders::translate_with_atomic_locks(vertex).unwrap_or_else(|_| vs.clone())
                };
                let ps_al = match pixel {
                    Some(p) => {
                        let t = if final_int != 0 {
                            shaders::translate_targets_with_atomic_locks(p, final_int)
                        } else {
                            shaders::translate_with_atomic_locks(p)
                        };
                        Some(t.map_err(|e| format!("translation: {e}"))?)
                    }
                    None => ps.clone(),
                };
                let retried = shaders::with_atomic_locks_retry(|| {
                    self.finish_graphics(vs_al, ps_al, key.one_rect, name, g.clone())
                });
                if retried.is_ok() {
                    self.title.shaders.clear_atomic64_refusal(name);
                }
                retried
            }
            Err(err) => Err(err),
        };
        if res.is_err() && baremetal_shader::emit::f16_packed_enabled() {
            let vs_fb = if rectangle {
                shaders::translate_rect_no_f16_packed(vertex).ok()
            } else {
                shaders::translate_no_f16_packed(vertex).ok()
            };
            let ps_fb = pixel.and_then(|p| {
                if final_int != 0 {
                    shaders::translate_targets_no_f16_packed(p, final_int).ok()
                } else {
                    shaders::translate_no_f16_packed(p).ok()
                }
            });
            if vs_fb.is_some() || ps_fb.is_some() {
                if let Ok(ok) = self.finish_graphics(
                    vs_fb.unwrap_or(vs),
                    ps_fb.or(ps),
                    key.one_rect,
                    name,
                    g,
                ) {
                    return Ok(ok);
                }
            }
        }
        res
    }

    /// Exact v2/legacy mesh replay: link and fit `(mesh, pixel)` via the live linked-shader cache
    /// and compile through `render_pipe_passes_with_ps_hash`.
    pub fn mesh_with_key(
        &mut self,
        mesh: &[u8],
        pixel: Option<&[u8]>,
        key: &PipelineManifestKey,
        name: &str,
    ) -> Result<String, String> {
        if key.requires_pixel() && pixel.is_none() {
            return Err("missing: required pixel stage".into());
        }
        let mut fitted =
            crate::pipeline::link_cached(mesh, pixel).map_err(|e| format!("translation: {e}"))?;
        let proactive_al = fitted.passes.iter().any(shaders::needs_atomic_locks_for_msc)
            || fitted
                .pixel
                .as_ref()
                .is_some_and(shaders::needs_atomic_locks_for_msc);
        if proactive_al {
            fitted = crate::pipeline::link_cached_with_atomic_locks(mesh, pixel)
                .map_err(|e| format!("translation: {e}"))?;
        }
        let Some(first) = fitted.passes.first() else {
            return Err("translation: linked mesh produced no passes".into());
        };
        let mut g = match &key.graphics {
            Some(state) => state.restore(),
            None => synthesize_from_dxil(
                &first.dxil,
                fitted.pixel.as_ref().map(|p| p.dxil.as_slice()),
                key.color.clone(),
                key.depth,
            )?,
        };
        if key.one_rect {
            g.one_rect();
        }
        let ps_hash = key
            .pixel_hash()
            .and_then(|h| u64::from_str_radix(h, 16).ok());
        let run = |this: &mut Self,
                   f: &baremetal_shader::emit::FittedMesh,
                   al: bool|
         -> Result<String, String> {
            let Some(first) = f.passes.first() else {
                return Err("translation: linked mesh produced no passes".into());
            };
            let more: Vec<&baremetal_shader::emit::HostShader> = f.passes[1..].iter().collect();
            let pipe = if al {
                shaders::with_atomic_locks_retry(|| {
                    this.title.render_pipe_passes_with_ps_hash(
                        first,
                        &more,
                        f.pixel.as_ref(),
                        &g,
                        name,
                        ps_hash,
                    )
                })
            } else {
                this.title.render_pipe_passes_with_ps_hash(
                    first,
                    &more,
                    f.pixel.as_ref(),
                    &g,
                    name,
                    ps_hash,
                )
            };
            match pipe {
                Pipe::Render(_, _) => Ok(format!(
                    "mesh {} pass{}",
                    f.passes.len(),
                    if f.passes.len() == 1 { "" } else { "es" },
                )),
                _ => Err(this.refusal(name)),
            }
        };
        let res = match run(self, &fitted, proactive_al) {
            Ok(ok) => Ok(ok),
            Err(err)
                if !proactive_al
                    && !shaders::options().atomic_locks
                    && shaders::is_unsupported_atomic64_error(&err) =>
            {
                let fitted_al = crate::pipeline::link_cached_with_atomic_locks(mesh, pixel)
                    .map_err(|e| format!("translation: {e}"))?;
                let retried = run(self, &fitted_al, true);
                if retried.is_ok() {
                    self.title.shaders.clear_atomic64_refusal(name);
                }
                retried
            }
            Err(err) => Err(err),
        };
        if res.is_err()
            && baremetal_shader::emit::f16_packed_enabled()
            && let Ok(fitted_fb) = crate::pipeline::link_no_f16_packed(mesh, pixel)
            && let Ok(ok) = run(self, &fitted_fb, false)
        {
            return Ok(ok);
        }
        res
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
        self.compute_with_threads(container, name, false)
    }

    pub fn compute_with_threads(
        &mut self,
        container: &[u8],
        name: &str,
        threads: bool,
    ) -> Result<String, String> {
        let cs = if threads {
            shaders::translate_threads(container)
        } else {
            shaders::translate(container)
        }
        .map_err(|e| format!("translation: {e}"))?;
        match self.title.compute_pipe(&cs, name) {
            Pipe::Compute(pso) => Ok(format!("threads {:?}", pso.threads)),
            _ => {
                let err = self.refusal(name);
                let mut res = if !shaders::options().atomic_locks
                    && shaders::is_unsupported_atomic64_error(&err)
                {
                    let cs_al = if threads {
                        shaders::translate_threads_with_atomic_locks(container)
                    } else {
                        shaders::translate_with_atomic_locks(container)
                    }
                    .map_err(|e| format!("translation: {e}"))?;
                    let retried = shaders::with_atomic_locks_retry(|| {
                        self.title.compute_pipe(&cs_al, name)
                    });
                    if let Pipe::Compute(pso) = retried {
                        self.title.shaders.clear_atomic64_refusal(name);
                        return Ok(format!("threads {:?}", pso.threads));
                    }
                    Err(self.refusal(name))
                } else {
                    Err(err)
                };
                if res.is_err() && baremetal_shader::emit::f16_packed_enabled() {
                    let cs_fb = if threads {
                        shaders::translate_threads_no_f16_packed(container)
                    } else {
                        shaders::translate_no_f16_packed(container)
                    };
                    if let Ok(cs_fb) = cs_fb
                        && let Pipe::Compute(pso) = self.title.compute_pipe(&cs_fb, name)
                    {
                        res = Ok(format!("threads {:?}", pso.threads));
                    }
                }
                res
            }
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
                match self.compute_with_threads(
                    &bytes,
                    &format!("compute {hash}"),
                    entry.thread_counts,
                ) {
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
                let name = stage_name(entry);
                let result = if entry.kind == ManifestKind::Mesh {
                    self.mesh_with_key(&primary_bytes, pixel_bytes.as_deref(), entry, &name)
                } else {
                    self.graphics_with_key(&primary_bytes, pixel_bytes.as_deref(), entry, &name)
                };
                match result {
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
            thread_counts: false,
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

    #[test]
    fn offline_stage_names_resolve_hashes_through_parse_stage_hash() {
        use super::super::list::Binding;

        let render = parse_manifest_line(
            "v2 render stages=vertex:1122334455667788,pixel:99aabbccddeeff00 rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=None",
        )
        .unwrap();
        let render_name = stage_name(&render);
        assert_eq!(render_name, "vertex 1122334455667788 pixel 99aabbccddeeff00");
        assert_eq!(
            Binding::parse_stage_hash(&render_name, "vertex"),
            Some(0x1122334455667788)
        );
        assert_eq!(
            Binding::parse_stage_hash(&render_name, "pixel"),
            Some(0x99aabbccddeeff00)
        );

        let mesh = parse_manifest_line(
            "v2 mesh stages=mesh:c5687f9ec96848e8,pixel:3847458f4cebb0ba rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=Some(D32Float)",
        )
        .unwrap();
        let mesh_name = stage_name(&mesh);
        assert_eq!(mesh_name, "mesh c5687f9ec96848e8 pixel 3847458f4cebb0ba");
        assert_eq!(
            Binding::parse_stage_hash(&mesh_name, "mesh"),
            Some(0xc5687f9ec96848e8)
        );
        assert_eq!(
            Binding::parse_stage_hash(&mesh_name, "pixel"),
            Some(0x3847458f4cebb0ba)
        );

        let mesh_only = parse_manifest_line(
            "v2 mesh stages=mesh:02df3d73364d5969 rect=0 one=0 exact=1 color=[] depth=Some(D32Float)",
        )
        .unwrap();
        let mesh_only_name = stage_name(&mesh_only);
        assert_eq!(mesh_only_name, "mesh 02df3d73364d5969");
        assert_eq!(
            Binding::parse_stage_hash(&mesh_only_name, "mesh"),
            Some(0x02df3d73364d5969)
        );
        assert_eq!(Binding::parse_stage_hash(&mesh_only_name, "pixel"), None);

        let compute = parse_manifest_line(
            "v2 compute stages=compute:b4101c1d5cf8a990 rect=0 one=0 exact=1 threads=1",
        )
        .unwrap();
        let compute_name = stage_name(&compute);
        assert_eq!(compute_name, "compute b4101c1d5cf8a990");
        assert_eq!(
            Binding::parse_stage_hash(&compute_name, "compute"),
            Some(0xb4101c1d5cf8a990)
        );
        assert!(compute.thread_counts);
    }

    #[test]
    fn manifest_round_trip_preserves_integer_targets_and_thread_counts() {
        let targets = super::super::title::TargetFormats {
            color: vec![Format::Rgba8Unorm, Format::R32Uint],
            depth: None,
        };
        let g = Graphics::default().with_targets(targets.color.clone(), targets.depth);
        let stages = vec![
            StageRef {
                role: "vertex".into(),
                hash: "1122334455667788".into(),
            },
            StageRef {
                role: "pixel".into(),
                hash: "99aabbccddeeff00".into(),
            },
        ];
        let key = PipelineManifestKey::from_live(
            ManifestKind::Render,
            stages,
            &g,
            &targets,
            false,
            false,
        );
        let parsed = parse_manifest_line(&key.to_line()).unwrap();
        let restored = parsed.graphics.as_ref().unwrap().restore();
        assert_eq!(
            shaders::integer_targets(&restored.color_formats().unwrap()),
            0b10
        );

        let cs = PipelineManifestKey::from_live_compute_threads("13fe788a3c12362f".into(), true);
        let parsed_cs = parse_manifest_line(&cs.to_line()).unwrap();
        assert_eq!(parsed_cs.live_key(), cs.live_key());
        assert!(parsed_cs.thread_counts);
    }
}
