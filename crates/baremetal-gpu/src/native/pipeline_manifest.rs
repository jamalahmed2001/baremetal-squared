//! Full live pipeline keys for `BAREMETAL_PSO_MANIFEST` (v2) and legacy incomplete lines.

use super::state::{self, Graphics, Input};
use super::title::TargetFormats;
use baremetal_backend::resources::{
    Blend, BlendFactor, BlendOp, ColorState, Compare, Cull, Format, Raster, StencilFace, StencilOp,
    StencilState,
};

fn hex_encode(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 0xf) as usize] as char);
    }
    s
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut chars = s.as_bytes().chunks_exact(2);
    for pair in chars.by_ref() {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Whether a parsed manifest entry carries the full live key (v2) or an incomplete legacy line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestExactness {
    /// Older `render|mesh|compute HASH… color=… depth=…` lines: positional stages, no layout/state.
    Legacy,
    /// `v2 …` lines with stage roles and the live graphics key fields.
    ExactV2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestKind {
    Compute,
    Render,
    Mesh,
}

impl ManifestKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Render => "render",
            Self::Mesh => "mesh",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "compute" => Some(Self::Compute),
            "render" => Some(Self::Render),
            "mesh" => Some(Self::Mesh),
            _ => None,
        }
    }
}

/// One shader stage with an explicit role (not positional).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageRef {
    pub role: String,
    pub hash: String,
}

/// Graphics fields that participate in the live pipeline key / Metal archive descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphicsKeyState {
    pub inputs: Vec<Input>,
    pub color: Vec<Format>,
    pub depth: Option<Format>,
    pub samples: u32,
    pub topology_type: u32,
    pub one_rect: bool,
    pub guessed: bool,
    pub independent_blend: bool,
    pub color_state: Vec<ColorState>,
    pub cull: Cull,
    pub raster: Raster,
    pub depth_test: Option<(bool, Compare)>,
    pub stencil: Option<StencilState>,
    /// `format!("{graphics:?}")` of the specialized live state; part of the in-process library key.
    pub graphics_debug: String,
}

impl GraphicsKeyState {
    /// Capture the specialized graphics state a draw would compile with.
    pub fn capture(g: &Graphics, one_rect: bool) -> Self {
        let color = g.color_formats().unwrap_or_default();
        let depth = g.depth_format().ok().flatten();
        let color_state = g.color_state();
        let independent_blend = color_state.len() > 1 && color_state.windows(2).any(|w| w[0] != w[1]);
        Self {
            inputs: g.inputs().to_vec(),
            color,
            depth,
            samples: g.samples,
            topology_type: g.topology_type,
            one_rect,
            guessed: g.is_guessed(),
            independent_blend,
            color_state,
            cull: g.cull(),
            raster: g.raster(),
            depth_test: g.depth_test(),
            stencil: g.stencil(),
            graphics_debug: {
                let mut g = g.clone();
                if one_rect {
                    g.one_rect();
                }
                format!("{g:?}")
            },
        }
    }

    /// Rebuild a [`Graphics`] that yields the same Metal descriptor fields as the capture.
    pub fn restore(&self) -> Graphics {
        let mut g = if self.guessed {
            Graphics::guess_base()
        } else {
            Graphics::default()
        };
        apply_blend(&mut g, self.raster.alpha_to_coverage, self.independent_blend, &self.color_state);
        apply_raster(&mut g, self.cull, &self.raster);
        apply_depth_stencil(&mut g, self.depth_test, self.stencil.as_ref());
        apply_inputs(&mut g, &self.inputs);
        g.topology_type = self.topology_type;
        g.samples = self.samples.max(1);
        let mut g = g.with_targets(self.color.clone(), self.depth);
        if self.one_rect {
            g.one_rect();
        }
        g
    }
}

/// Full manifest record: v2 exact key or a legacy incomplete entry.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineManifestKey {
    pub exactness: ManifestExactness,
    pub kind: ManifestKind,
    pub stages: Vec<StageRef>,
    pub color: Option<Vec<Format>>,
    pub depth: Option<Option<Format>>,
    pub rect: bool,
    pub one_rect: bool,
    pub thread_counts: bool,
    pub graphics: Option<GraphicsKeyState>,
}

impl PipelineManifestKey {
    /// Stable live-key fingerprint: stages with roles, graphics Debug, targets, rect/thread modes.
    pub fn live_key(&self) -> String {
        let stages = self
            .stages
            .iter()
            .map(|s| format!("{}:{}", s.role, s.hash))
            .collect::<Vec<_>>()
            .join("+");
        let color = self
            .color
            .as_ref()
            .map(|c| format!("{c:?}"))
            .unwrap_or_else(|| "None".into());
        let depth = match &self.depth {
            None => "unset".into(),
            Some(d) => format!("{d:?}"),
        };
        let gdebug = self
            .graphics
            .as_ref()
            .map(|g| g.graphics_debug.as_str())
            .unwrap_or("");
        format!(
            "{}|{stages}|color={color}|depth={depth}|rect={}|one={}|threads={}|g={gdebug}",
            self.kind.as_str(),
            self.rect as u8,
            self.one_rect as u8,
            self.thread_counts as u8,
        )
    }

    /// Whether a pixel stage is required (render/mesh with a recorded pixel role or legacy dual hash).
    pub fn requires_pixel(&self) -> bool {
        match self.kind {
            ManifestKind::Compute => false,
            ManifestKind::Render | ManifestKind::Mesh => {
                self.stages.iter().any(|s| s.role == "pixel")
                    || (self.exactness == ManifestExactness::Legacy && self.stages.len() >= 2)
            }
        }
    }

    /// Primary (vertex/mesh/compute) hash.
    pub fn primary_hash(&self) -> Option<&str> {
        match self.kind {
            ManifestKind::Compute => self.stages.iter().find(|s| s.role == "compute").map(|s| s.hash.as_str())
                .or_else(|| self.stages.first().map(|s| s.hash.as_str())),
            ManifestKind::Render => self.stages.iter().find(|s| s.role == "vertex").map(|s| s.hash.as_str())
                .or_else(|| self.stages.first().map(|s| s.hash.as_str())),
            ManifestKind::Mesh => self.stages.iter().find(|s| s.role == "mesh").map(|s| s.hash.as_str())
                .or_else(|| self.stages.first().map(|s| s.hash.as_str())),
        }
    }

    pub fn pixel_hash(&self) -> Option<&str> {
        self.stages.iter().find(|s| s.role == "pixel").map(|s| s.hash.as_str()).or_else(|| {
            if self.exactness == ManifestExactness::Legacy && self.stages.len() >= 2 {
                Some(self.stages[1].hash.as_str())
            } else {
                None
            }
        })
    }

    pub fn to_line(&self) -> String {
        match self.exactness {
            ManifestExactness::Legacy => self.to_legacy_line(),
            ManifestExactness::ExactV2 => self.to_v2_line(),
        }
    }

    fn to_legacy_line(&self) -> String {
        let hashes = self
            .stages
            .iter()
            .map(|s| s.hash.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let mut line = format!("{} {hashes}", self.kind.as_str());
        if let Some(color) = &self.color {
            line.push_str(&format!(" color={color:?}"));
        }
        if let Some(depth) = &self.depth {
            line.push_str(&format!(" depth={depth:?}"));
        }
        line
    }

    fn to_v2_line(&self) -> String {
        let stages = self
            .stages
            .iter()
            .map(|s| format!("{}:{}", s.role, s.hash))
            .collect::<Vec<_>>()
            .join(",");
        let mut line = format!(
            "v2 {} stages={} rect={} one={} exact=1",
            self.kind.as_str(),
            stages,
            self.rect as u8,
            self.one_rect as u8
        );
        if self.thread_counts {
            line.push_str(" threads=1");
        }
        if let Some(color) = &self.color {
            line.push_str(&format!(" color={color:?}"));
        }
        if let Some(depth) = &self.depth {
            line.push_str(&format!(" depth={depth:?}"));
        }
        if let Some(g) = &self.graphics {
            line.push_str(&format!(" samples={}", g.samples));
            line.push_str(&format!(" topo={}", g.topology_type));
            line.push_str(&format!(" guessed={}", g.guessed as u8));
            line.push_str(&format!(" indep={}", g.independent_blend as u8));
            line.push_str(&format!(" inputs={}", encode_inputs(&g.inputs)));
            line.push_str(&format!(" blend={}", encode_color_state(&g.color_state)));
            line.push_str(&format!(" raster={}", encode_raster(g.cull, &g.raster)));
            line.push_str(&format!(" ds={}", encode_depth_stencil(g.depth_test, g.stencil.as_ref())));
            line.push_str(&format!(" gdebug={}", hex_encode(g.graphics_debug.as_bytes())));
        }
        line
    }

    /// Build an exact v2 key from live stages + specialized graphics.
    pub fn from_live(
        kind: ManifestKind,
        stages: Vec<StageRef>,
        graphics: &Graphics,
        targets: &TargetFormats,
        rect: bool,
        one_rect: bool,
    ) -> Self {
        let mut g = if graphics.targets_match(&targets.color, targets.depth) {
            graphics.clone()
        } else {
            super::console_state::graphics_state_for(graphics, targets.color.clone(), targets.depth)
        };
        if rect && one_rect {
            g.one_rect();
        }
        let state = GraphicsKeyState::capture(&g, false);
        Self {
            exactness: ManifestExactness::ExactV2,
            kind,
            stages,
            color: Some(targets.color.clone()),
            depth: Some(targets.depth),
            rect,
            one_rect: rect && one_rect,
            thread_counts: false,
            graphics: Some(GraphicsKeyState {
                one_rect: rect && one_rect,
                ..state
            }),
        }
    }

    pub fn from_live_compute(hash: String) -> Self {
        Self::from_live_compute_threads(hash, false)
    }

    pub fn from_live_compute_threads(hash: String, thread_counts: bool) -> Self {
        Self {
            exactness: ManifestExactness::ExactV2,
            kind: ManifestKind::Compute,
            stages: vec![StageRef {
                role: "compute".into(),
                hash,
            }],
            color: None,
            depth: None,
            rect: false,
            one_rect: false,
            thread_counts,
            graphics: None,
        }
    }
}

/// Parse all manifest entries (legacy + v2), collapsing duplicate live keys.
pub fn parse_manifest_entries(text: &str) -> Vec<PipelineManifestKey> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let Some(entry) = parse_manifest_line(line) else {
            continue;
        };
        if !seen.insert(entry.live_key()) {
            continue;
        }
        out.push(entry);
    }
    out
}

pub fn parse_manifest_line(line: &str) -> Option<PipelineManifestKey> {
    let parts = manifest_tokens(line);
    let first = parts.first().copied()?;
    if first == "v2" {
        return parse_v2_line(&parts[1..]);
    }
    parse_legacy_line(&parts)
}

fn parse_legacy_line(parts: &[&str]) -> Option<PipelineManifestKey> {
    let kind = ManifestKind::parse(parts.first().copied()?)?;
    let mut hashes = Vec::new();
    let mut color = None;
    let mut depth = None;
    for part in parts.iter().skip(1) {
        if let Some(rest) = part.strip_prefix("color=") {
            let names = parse_color_list(rest)?;
            color = Some(
                names
                    .into_iter()
                    .map(|n| format_from_name(&n))
                    .collect::<Option<Vec<_>>>()?,
            );
            continue;
        }
        if let Some(rest) = part.strip_prefix("depth=") {
            depth = Some(parse_depth_value(rest)?);
            continue;
        }
        if part.contains('=') {
            continue;
        }
        if is_shader_hash(part) {
            hashes.push(part.to_ascii_lowercase());
        }
    }
    if hashes.is_empty() {
        return None;
    }
    let stages = match kind {
        ManifestKind::Compute => vec![StageRef {
            role: "compute".into(),
            hash: hashes[0].clone(),
        }],
        ManifestKind::Render => {
            let mut s = vec![StageRef {
                role: "vertex".into(),
                hash: hashes[0].clone(),
            }];
            if let Some(p) = hashes.get(1) {
                s.push(StageRef {
                    role: "pixel".into(),
                    hash: p.clone(),
                });
            }
            s
        }
        ManifestKind::Mesh => {
            let mut s = vec![StageRef {
                role: "mesh".into(),
                hash: hashes[0].clone(),
            }];
            if let Some(p) = hashes.get(1) {
                s.push(StageRef {
                    role: "pixel".into(),
                    hash: p.clone(),
                });
            }
            s
        }
    };
    Some(PipelineManifestKey {
        exactness: ManifestExactness::Legacy,
        kind,
        stages,
        color,
        depth,
        rect: false,
        one_rect: false,
        thread_counts: false,
        graphics: None,
    })
}

fn parse_v2_line(parts: &[&str]) -> Option<PipelineManifestKey> {
    let kind = ManifestKind::parse(parts.first().copied()?)?;
    let mut stages = Vec::new();
    let mut color = None;
    let mut depth = None;
    let mut rect = false;
    let mut one_rect = false;
    let mut thread_counts = false;
    let mut samples = 1u32;
    let mut topology_type = 0u32;
    let mut guessed = false;
    let mut independent_blend = false;
    let mut inputs = Vec::new();
    let mut color_state = Vec::new();
    let mut cull = Cull::Back;
    let mut raster = Raster::default();
    let mut depth_test = None;
    let mut stencil = None;
    let mut graphics_debug = String::new();
    let mut has_graphics = false;

    for part in parts.iter().skip(1) {
        if let Some(rest) = part.strip_prefix("stages=") {
            for piece in rest.split(',') {
                let (role, hash) = piece.split_once(':')?;
                if !is_shader_hash(hash) {
                    return None;
                }
                stages.push(StageRef {
                    role: role.to_string(),
                    hash: hash.to_ascii_lowercase(),
                });
            }
            continue;
        }
        if let Some(rest) = part.strip_prefix("color=") {
            let names = parse_color_list(rest)?;
            color = Some(
                names
                    .into_iter()
                    .map(|n| format_from_name(&n))
                    .collect::<Option<Vec<_>>>()?,
            );
            continue;
        }
        if let Some(rest) = part.strip_prefix("depth=") {
            depth = Some(parse_depth_value(rest)?);
            continue;
        }
        if let Some(rest) = part.strip_prefix("rect=") {
            rect = rest != "0";
            continue;
        }
        if let Some(rest) = part.strip_prefix("one=") {
            one_rect = rest != "0";
            continue;
        }
        if let Some(rest) = part.strip_prefix("threads=") {
            thread_counts = rest != "0";
            continue;
        }
        if let Some(rest) = part.strip_prefix("samples=") {
            samples = rest.parse().ok()?;
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("topo=") {
            topology_type = rest.parse().ok()?;
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("guessed=") {
            guessed = rest != "0";
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("indep=") {
            independent_blend = rest != "0";
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("inputs=") {
            inputs = decode_inputs(rest)?;
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("blend=") {
            color_state = decode_color_state(rest)?;
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("raster=") {
            let (c, r) = decode_raster(rest)?;
            cull = c;
            raster = r;
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("ds=") {
            let (d, s) = decode_depth_stencil(rest)?;
            depth_test = d;
            stencil = s;
            has_graphics = true;
            continue;
        }
        if let Some(rest) = part.strip_prefix("gdebug=") {
            let bytes = hex_decode(rest)?;
            graphics_debug = String::from_utf8(bytes).ok()?;
            has_graphics = true;
            continue;
        }
        if part.starts_with("exact=") {
            continue;
        }
    }
    if stages.is_empty() {
        return None;
    }
    let graphics = if has_graphics && kind != ManifestKind::Compute {
        let color_for_g = color.clone().unwrap_or_default();
        let depth_for_g = depth.flatten();
        Some(GraphicsKeyState {
            inputs,
            color: color_for_g,
            depth: depth_for_g,
            samples: samples.max(1),
            topology_type,
            one_rect,
            guessed,
            independent_blend,
            color_state,
            cull,
            raster,
            depth_test,
            stencil,
            graphics_debug,
        })
    } else {
        None
    };
    Some(PipelineManifestKey {
        exactness: ManifestExactness::ExactV2,
        kind,
        stages,
        color,
        depth,
        rect,
        one_rect,
        thread_counts,
        graphics,
    })
}

fn is_shader_hash(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_color_list(raw: &str) -> Option<Vec<String>> {
    let inner = raw.strip_prefix('[')?.strip_suffix(']')?;
    if inner.is_empty() {
        return Some(Vec::new());
    }
    Some(
        inner
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
    )
}

fn parse_depth_value(raw: &str) -> Option<Option<Format>> {
    if raw == "None" {
        return Some(None);
    }
    let name = raw.strip_prefix("Some(")?.strip_suffix(')')?;
    Some(Some(format_from_name(name)?))
}

fn format_from_name(name: &str) -> Option<Format> {
    super::offline::Offline::format_from_debug_name(name)
}

fn manifest_tokens(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = line;
    while !rest.is_empty() {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            break;
        }
        if let Some(after) = trimmed.strip_prefix("color=[") {
            let Some(end) = after.find(']') else {
                out.push(trimmed);
                break;
            };
            out.push(&trimmed[..("color=[".len() + end + 1)]);
            rest = &after[end + 1..];
            continue;
        }
        let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        out.push(&trimmed[..end]);
        rest = &trimmed[end..];
    }
    out
}

fn encode_inputs(inputs: &[Input]) -> String {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    for e in inputs {
        let name = e.name.as_bytes();
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(&e.index.to_le_bytes());
        bytes.extend_from_slice(&e.format.to_le_bytes());
        bytes.extend_from_slice(&e.slot.to_le_bytes());
        bytes.extend_from_slice(&e.offset.to_le_bytes());
        bytes.push(u8::from(e.per_instance));
    }
    hex_encode(&bytes)
}

fn decode_inputs(hex_s: &str) -> Option<Vec<Input>> {
    let bytes = hex_decode(hex_s)?;
    let mut at = 0;
    let take_u32 = |at: &mut usize| -> Option<u32> {
        let w = u32::from_le_bytes(bytes.get(*at..*at + 4)?.try_into().ok()?);
        *at += 4;
        Some(w)
    };
    let n = take_u32(&mut at)? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let name_len = take_u32(&mut at)? as usize;
        let name = String::from_utf8(bytes.get(at..at + name_len)?.to_vec()).ok()?;
        at += name_len;
        let index = take_u32(&mut at)?;
        let format = take_u32(&mut at)?;
        let slot = take_u32(&mut at)?;
        let offset = take_u32(&mut at)?;
        let per_instance = *bytes.get(at)? != 0;
        at += 1;
        out.push(Input {
            name,
            index,
            format,
            slot,
            offset,
            per_instance,
        });
    }
    Some(out)
}

fn encode_color_state(states: &[ColorState]) -> String {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(states.len() as u32).to_le_bytes());
    for s in states {
        bytes.push(s.write_mask);
        match s.blend {
            None => bytes.push(0),
            Some(b) => {
                bytes.push(1);
                for f in [b.src, b.dst, b.src_alpha, b.dst_alpha] {
                    bytes.push(blend_factor_u8(f));
                }
                bytes.push(blend_op_u8(b.op));
                bytes.push(blend_op_u8(b.op_alpha));
            }
        }
    }
    hex_encode(&bytes)
}

fn decode_color_state(hex_s: &str) -> Option<Vec<ColorState>> {
    let bytes = hex_decode(hex_s)?;
    let n = u32::from_le_bytes(bytes.get(0..4)?.try_into().ok()?) as usize;
    let mut at = 4;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let write_mask = *bytes.get(at)?;
        at += 1;
        let has = *bytes.get(at)?;
        at += 1;
        let blend = if has == 0 {
            None
        } else {
            let src = blend_factor_from_u8(*bytes.get(at)?)?;
            let dst = blend_factor_from_u8(*bytes.get(at + 1)?)?;
            let src_alpha = blend_factor_from_u8(*bytes.get(at + 2)?)?;
            let dst_alpha = blend_factor_from_u8(*bytes.get(at + 3)?)?;
            let op = blend_op_from_u8(*bytes.get(at + 4)?)?;
            let op_alpha = blend_op_from_u8(*bytes.get(at + 5)?)?;
            at += 6;
            Some(Blend {
                src,
                dst,
                op,
                src_alpha,
                dst_alpha,
                op_alpha,
            })
        };
        out.push(ColorState { blend, write_mask });
    }
    Some(out)
}

fn encode_raster(cull: Cull, r: &Raster) -> String {
    let mut bytes = Vec::new();
    bytes.push(match cull {
        Cull::None => 1,
        Cull::Front => 2,
        Cull::Back => 3,
        Cull::All => 4,
    });
    bytes.push(u8::from(r.front_ccw));
    bytes.push(u8::from(r.wireframe));
    bytes.push(u8::from(r.depth_clip));
    bytes.push(u8::from(r.conservative));
    for f in [r.depth_bias.0, r.depth_bias.1, r.depth_bias.2] {
        bytes.extend_from_slice(&f.to_bits().to_le_bytes());
    }
    if r.alpha_to_coverage {
        bytes.push(1);
    }
    hex_encode(&bytes)
}

fn decode_raster(hex_s: &str) -> Option<(Cull, Raster)> {
    let bytes = hex_decode(hex_s)?;
    let cull = match *bytes.first()? {
        1 => Cull::None,
        2 => Cull::Front,
        4 => Cull::All,
        _ => Cull::Back,
    };
    let front_ccw = *bytes.get(1)? != 0;
    let wireframe = *bytes.get(2)? != 0;
    let depth_clip = *bytes.get(3)? != 0;
    let conservative = *bytes.get(4)? != 0;
    let f = |at: usize| -> Option<f32> {
        Some(f32::from_bits(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?)))
    };
    Some((
        cull,
        Raster {
            front_ccw,
            wireframe,
            depth_clip,
            depth_bias: (f(5)?, f(9)?, f(13)?),
            conservative,
            alpha_to_coverage: bytes.get(17).is_some_and(|&b| b != 0),
        },
    ))
}

fn encode_depth_stencil(depth: Option<(bool, Compare)>, stencil: Option<&StencilState>) -> String {
    let mut bytes = Vec::new();
    match depth {
        None => bytes.push(0),
        Some((write, cmp)) => {
            bytes.push(1);
            bytes.push(u8::from(write));
            bytes.push(compare_u8(cmp));
        }
    }
    match stencil {
        None => bytes.push(0),
        Some(s) => {
            bytes.push(1);
            bytes.push(s.read_mask);
            bytes.push(s.write_mask);
            bytes.push(s.back_masks.0);
            bytes.push(s.back_masks.1);
            for face in [s.front, s.back] {
                bytes.push(stencil_op_u8(face.fail));
                bytes.push(stencil_op_u8(face.depth_fail));
                bytes.push(stencil_op_u8(face.pass));
                bytes.push(compare_u8(face.compare));
            }
        }
    }
    hex_encode(&bytes)
}

fn decode_depth_stencil(hex_s: &str) -> Option<(Option<(bool, Compare)>, Option<StencilState>)> {
    let bytes = hex_decode(hex_s)?;
    let mut at = 0;
    let depth = if *bytes.get(at)? == 0 {
        at += 1;
        None
    } else {
        let write = *bytes.get(at + 1)? != 0;
        let cmp = compare_from_u8(*bytes.get(at + 2)?)?;
        at += 3;
        Some((write, cmp))
    };
    let stencil = if *bytes.get(at)? == 0 {
        None
    } else {
        let read_mask = *bytes.get(at + 1)?;
        let write_mask = *bytes.get(at + 2)?;
        let back_masks = (*bytes.get(at + 3)?, *bytes.get(at + 4)?);
        at += 5;
        let face = |at: &mut usize| -> Option<StencilFace> {
            let fail = stencil_op_from_u8(*bytes.get(*at)?)?;
            let depth_fail = stencil_op_from_u8(*bytes.get(*at + 1)?)?;
            let pass = stencil_op_from_u8(*bytes.get(*at + 2)?)?;
            let compare = compare_from_u8(*bytes.get(*at + 3)?)?;
            *at += 4;
            Some(StencilFace {
                fail,
                depth_fail,
                pass,
                compare,
            })
        };
        let front = face(&mut at)?;
        let back = face(&mut at)?;
        Some(StencilState {
            read_mask,
            write_mask,
            back_masks,
            front,
            back,
        })
    };
    Some((depth, stencil))
}

fn blend_factor_u8(f: BlendFactor) -> u8 {
    use BlendFactor::*;
    match f {
        Zero => 1,
        One => 2,
        SrcColor => 3,
        InvSrcColor => 4,
        SrcAlpha => 5,
        InvSrcAlpha => 6,
        DestAlpha => 7,
        InvDestAlpha => 8,
        DestColor => 9,
        InvDestColor => 10,
        SrcAlphaSat => 11,
        Constant => 14,
        InvConstant => 15,
        Src1Color => 16,
        InvSrc1Color => 17,
        Src1Alpha => 18,
        InvSrc1Alpha => 19,
        AlphaFactor => 20,
        InvAlphaFactor => 21,
    }
}

fn blend_factor_from_u8(v: u8) -> Option<BlendFactor> {
    Some(state::blend_factor(v as u32))
}

fn blend_op_u8(o: BlendOp) -> u8 {
    match o {
        BlendOp::Add => 1,
        BlendOp::Subtract => 2,
        BlendOp::ReverseSubtract => 3,
        BlendOp::Min => 4,
        BlendOp::Max => 5,
    }
}

fn blend_op_from_u8(v: u8) -> Option<BlendOp> {
    Some(state::blend_op(v as u32))
}

fn compare_u8(c: Compare) -> u8 {
    match c {
        Compare::Never => 1,
        Compare::Less => 2,
        Compare::Equal => 3,
        Compare::LessEqual => 4,
        Compare::Greater => 5,
        Compare::NotEqual => 6,
        Compare::GreaterEqual => 7,
        Compare::Always => 8,
    }
}

fn compare_from_u8(v: u8) -> Option<Compare> {
    Some(state::compare(v as u32))
}

fn stencil_op_u8(o: StencilOp) -> u8 {
    match o {
        StencilOp::Keep => 1,
        StencilOp::Zero => 2,
        StencilOp::Replace => 3,
        StencilOp::IncrementClamp => 4,
        StencilOp::DecrementClamp => 5,
        StencilOp::Invert => 6,
        StencilOp::IncrementWrap => 7,
        StencilOp::DecrementWrap => 8,
    }
}

fn stencil_op_from_u8(v: u8) -> Option<StencilOp> {
    Some(state::stencil_op(v as u32))
}

fn apply_blend(g: &mut Graphics, alpha_to_coverage: bool, independent: bool, states: &[ColorState]) {
    let mut buf = vec![0u8; 4 + 8 + 8 * 40];
    buf[0..4].copy_from_slice(&8u32.to_le_bytes());
    buf[4..8].copy_from_slice(&u32::from(alpha_to_coverage).to_le_bytes());
    buf[8..12].copy_from_slice(&u32::from(independent).to_le_bytes());
    for i in 0..8 {
        let s = states
            .get(i)
            .copied()
            .unwrap_or_else(|| states.first().copied().unwrap_or_default());
        let base = 12 + i * 40;
        let (enable, src, dst, op, sa, da, oa, mask) = match s.blend {
            None => (0, 2, 1, 1, 2, 1, 1, s.write_mask as u32),
            Some(b) => (
                1,
                blend_factor_u8(b.src) as u32,
                blend_factor_u8(b.dst) as u32,
                blend_op_u8(b.op) as u32,
                blend_factor_u8(b.src_alpha) as u32,
                blend_factor_u8(b.dst_alpha) as u32,
                blend_op_u8(b.op_alpha) as u32,
                s.write_mask as u32,
            ),
        };
        let vals = [enable, 0, src, dst, op, sa, da, oa, 0, mask];
        for (k, v) in vals.into_iter().enumerate() {
            buf[base + k * 4..base + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    unsafe { g.read(8, buf.as_ptr()) };
}

fn apply_raster(g: &mut Graphics, cull: Cull, r: &Raster) {
    let fill = if r.wireframe { 2u32 } else { 3 };
    let cull_u = match cull {
        Cull::None => 1,
        Cull::Front => 2,
        Cull::Back => 3,
        Cull::All => 4,
    };
    // bias in Graphics is (i32 constant, f32 clamp, f32 slope); Raster is (constant f32, slope, clamp).
    let constant = r.depth_bias.0 as i32;
    let slope = r.depth_bias.1;
    let clamp = r.depth_bias.2;
    let mut buf = [0u8; 4 + 44];
    buf[0..4].copy_from_slice(&10u32.to_le_bytes());
    let data = [
        fill,
        cull_u,
        u32::from(r.front_ccw),
        constant as u32,
        clamp.to_bits(),
        slope.to_bits(),
        u32::from(r.depth_clip),
        0,
        0,
        0,
        u32::from(r.conservative),
    ];
    for (i, w) in data.into_iter().enumerate() {
        buf[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    unsafe { g.read(10, buf.as_ptr()) };
}

fn apply_depth_stencil(g: &mut Graphics, depth: Option<(bool, Compare)>, stencil: Option<&StencilState>) {
    let mut buf = [0u8; 4 + 52];
    buf[0..4].copy_from_slice(&11u32.to_le_bytes());
    let (depth_enable, depth_write, depth_func) = match depth {
        None => (0u32, 0u32, 2u32),
        Some((write, cmp)) => (1, u32::from(write), compare_u8(cmp) as u32),
    };
    let (stencil_enable, masks, faces) = match stencil {
        None => (0u32, 0xffu32 | (0xff << 8), [[1u32, 1, 1, 8]; 2]),
        Some(s) => {
            let masks = s.read_mask as u32 | ((s.write_mask as u32) << 8);
            let enc = |f: StencilFace| {
                [
                    stencil_op_u8(f.fail) as u32,
                    stencil_op_u8(f.depth_fail) as u32,
                    stencil_op_u8(f.pass) as u32,
                    compare_u8(f.compare) as u32,
                ]
            };
            (1, masks, [enc(s.front), enc(s.back)])
        }
    };
    let head = [depth_enable, depth_write, depth_func, stencil_enable, masks];
    for (i, w) in head.into_iter().enumerate() {
        buf[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    for (face_i, face) in faces.into_iter().enumerate() {
        for (k, w) in face.into_iter().enumerate() {
            let at = 4 + 20 + face_i * 16 + k * 4;
            buf[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    unsafe { g.read(11, buf.as_ptr()) };
}

fn apply_inputs(g: &mut Graphics, inputs: &[Input]) {
    if inputs.is_empty() {
        let mut buf = [0u8; 24];
        buf[0..4].copy_from_slice(&12u32.to_le_bytes());
        unsafe { g.read(12, buf.as_ptr()) };
        return;
    }
    let names: Vec<std::ffi::CString> = inputs
        .iter()
        .filter_map(|e| std::ffi::CString::new(e.name.as_str()).ok())
        .collect();
    if names.len() != inputs.len() {
        return;
    }
    let mut records = Vec::with_capacity(inputs.len() * 32);
    for (name, e) in names.iter().zip(inputs) {
        let mut rec = [0u8; 32];
        rec[..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
        // D3D12_INPUT_ELEMENT_DESC: semantic index, format, slot, offset, class (1 = per-instance).
        for (k, w) in [e.index, e.format, e.slot, e.offset, u32::from(e.per_instance), 0]
            .into_iter()
            .enumerate()
        {
            rec[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        records.extend_from_slice(&rec);
    }
    let mut subobject = Vec::with_capacity(24);
    subobject.extend_from_slice(&12u32.to_le_bytes());
    subobject.extend_from_slice(&[0u8; 4]);
    subobject.extend_from_slice(&(records.as_ptr() as u64).to_le_bytes());
    subobject.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    subobject.extend_from_slice(&[0u8; 4]);
    unsafe { g.read(12, subobject.as_ptr()) };
    drop((names, records, subobject));
}

/// Seed the in-process seen set from lines already on disk.
/// Fail closed: unreadable/missing files yield an empty set so append still proceeds.
fn seed_seen_from_manifest(path: &std::path::Path) -> std::collections::HashSet<String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return std::collections::HashSet::new();
    };
    text.lines().map(str::to_owned).collect()
}

/// Append `line` once: seed `seen` from the file on first use, then skip duplicates.
fn note_manifest_line_at(
    path: &std::path::Path,
    line: String,
    seen: &mut Option<std::collections::HashSet<String>>,
) {
    let set = seen.get_or_insert_with(|| seed_seen_from_manifest(path));
    if !set.insert(line.clone()) {
        return;
    }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{line}");
    }
}

/// Append a deduplicated manifest line when `BAREMETAL_PSO_MANIFEST` is set.
pub fn note_manifest_line(line: String) {
    let Some(path) = manifest_path() else {
        return;
    };
    use std::sync::Mutex;
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    note_manifest_line_at(&path, line, &mut seen);
}

fn manifest_path() -> Option<std::path::PathBuf> {
    use std::sync::OnceLock;
    static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let v = std::env::var("BAREMETAL_PSO_MANIFEST").ok()?;
        let v = v.trim();
        if v.is_empty() || v == "0" {
            return None;
        }
        Some(std::path::PathBuf::from(v))
    })
    .clone()
}

/// Whether manifest capture is enabled (for cheap early-outs on the draw path).
pub fn manifest_enabled() -> bool {
    manifest_path().is_some()
}

/// Record first-demand (and successful) pipeline keys off the hot path; deduplicated by live key.
pub fn note_graphics_demand(
    kind: ManifestKind,
    stages: Vec<StageRef>,
    graphics: &Graphics,
    targets: &TargetFormats,
    rect: bool,
    one_rect: bool,
) {
    if !manifest_enabled() {
        return;
    }
    let key = PipelineManifestKey::from_live(kind, stages, graphics, targets, rect, one_rect);
    note_manifest_line(key.to_line());
}

pub fn note_compute_demand(hash: String) {
    note_compute_demand_threads(hash, false);
}

pub fn note_compute_demand_threads(hash: String, thread_counts: bool) {
    if !manifest_enabled() {
        return;
    }
    note_manifest_line(PipelineManifestKey::from_live_compute_threads(hash, thread_counts).to_line());
}

/// Outcome counters for offline / warm replay of one manifest.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplayStats {
    pub archived: usize,
    pub missing: usize,
    pub unsupported: usize,
    pub failed: usize,
    pub translation: usize,
    pub linking: usize,
    pub archive_lookup: usize,
    pub compilation: usize,
    pub readiness: usize,
    pub waiting: usize,
}

/// Whether a manifest entry is a graphics (render/mesh) first-bind that the put_off storm covers.
/// Compute is excluded: `before_title` already prepares those.
pub fn is_prewarm_gfx_entry(kind: ManifestKind) -> bool {
    matches!(kind, ManifestKind::Render | ManifestKind::Mesh)
}

/// Graphics entries selected by the put_off/first-bind rule (render + mesh), not by hash or scene.
pub fn select_prewarm_gfx_entries(entries: &[PipelineManifestKey]) -> Vec<&PipelineManifestKey> {
    entries
        .iter()
        .filter(|e| is_prewarm_gfx_entry(e.kind))
        .collect()
}

/// How many manifest entries the graphics off-frame path must cover.
pub fn prewarm_gfx_manifest_coverage(entries: &[PipelineManifestKey]) -> usize {
    select_prewarm_gfx_entries(entries).len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_backend::resources::Format;

    fn sample_graphics(with_input: bool, one: bool) -> Graphics {
        let mut g = Graphics::default();
        if with_input {
            let name = std::ffi::CString::new("POSITION").unwrap();
            let mut rec = [0u8; 32];
            rec[..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
            for (k, w) in [0u32, 2, 0, 0, 0, 0].into_iter().enumerate() {
                rec[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
            }
            let mut sub = Vec::new();
            sub.extend_from_slice(&12u32.to_le_bytes());
            sub.extend_from_slice(&[0u8; 4]);
            sub.extend_from_slice(&(rec.as_ptr() as u64).to_le_bytes());
            sub.extend_from_slice(&1u32.to_le_bytes());
            sub.extend_from_slice(&[0u8; 4]);
            unsafe { g.read(12, sub.as_ptr()) };
            drop((name, rec, sub));
        }
        let mut g = g.with_targets(vec![Format::Rgba8Unorm], Some(Format::D32Float));
        g.topology_type = 3;
        g.samples = 1;
        if one {
            g.one_rect();
        }
        g
    }

    #[test]
    fn v2_round_trip_preserves_live_key_for_graphics_rect_variants() {
        let targets = TargetFormats {
            color: vec![Format::Rgba8Unorm],
            depth: Some(Format::D32Float),
        };
        let stages = vec![
            StageRef {
                role: "vertex".into(),
                hash: "aaaaaaaaaaaaaaaa".into(),
            },
            StageRef {
                role: "pixel".into(),
                hash: "bbbbbbbbbbbbbbbb".into(),
            },
        ];
        for (rect, one) in [(false, false), (true, false), (true, true)] {
            let g = sample_graphics(true, false);
            let key = PipelineManifestKey::from_live(
                ManifestKind::Render,
                stages.clone(),
                &g,
                &targets,
                rect,
                one,
            );
            let line = key.to_line();
            assert!(line.starts_with("v2 render"), "{line}");
            let parsed = parse_manifest_line(&line).expect("parse v2");
            assert_eq!(parsed.exactness, ManifestExactness::ExactV2);
            assert_eq!(parsed.live_key(), key.live_key());
            assert_eq!(parsed.rect, rect);
            assert_eq!(parsed.one_rect, rect && one);
            assert_eq!(parsed.stages, stages);
        }
    }

    #[test]
    fn identical_shaders_different_layouts_or_rect_produce_different_keys() {
        let targets = TargetFormats {
            color: vec![Format::Rgba8UnormSrgb],
            depth: None,
        };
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
        let g_a = sample_graphics(false, false);
        let g_b = sample_graphics(true, false);
        let a = PipelineManifestKey::from_live(ManifestKind::Render, stages.clone(), &g_a, &targets, false, false);
        let b = PipelineManifestKey::from_live(ManifestKind::Render, stages.clone(), &g_b, &targets, false, false);
        let c = PipelineManifestKey::from_live(ManifestKind::Render, stages.clone(), &g_a, &targets, true, false);
        let d = PipelineManifestKey::from_live(ManifestKind::Render, stages, &g_a, &targets, true, true);
        assert_ne!(a.live_key(), b.live_key(), "input layout must affect the key");
        assert_ne!(a.live_key(), c.live_key(), "rectangle mode must affect the key");
        assert_ne!(c.live_key(), d.live_key(), "one-rect must affect the key");
        // Replay restore keeps layout distinction.
        let ga = a.graphics.as_ref().unwrap().restore();
        let gb = b.graphics.as_ref().unwrap().restore();
        assert_ne!(ga.inputs().len(), gb.inputs().len());
    }

    #[test]
    fn mesh_and_compute_v2_round_trip() {
        let mesh = PipelineManifestKey {
            exactness: ManifestExactness::ExactV2,
            kind: ManifestKind::Mesh,
            stages: vec![
                StageRef {
                    role: "mesh".into(),
                    hash: "c5687f9ec96848e8".into(),
                },
                StageRef {
                    role: "pixel".into(),
                    hash: "3847458f4cebb0ba".into(),
                },
            ],
            color: Some(vec![Format::Rgba8Unorm]),
            depth: Some(Some(Format::D32Float)),
            rect: false,
            one_rect: false,
            thread_counts: false,
            graphics: Some(GraphicsKeyState::capture(
                &Graphics::default().with_targets(vec![Format::Rgba8Unorm], Some(Format::D32Float)),
                false,
            )),
        };
        let parsed = parse_manifest_line(&mesh.to_line()).unwrap();
        assert_eq!(parsed.live_key(), mesh.live_key());
        assert_eq!(parsed.kind, ManifestKind::Mesh);

        let compute = PipelineManifestKey::from_live_compute("b4101c1d5cf8a990".into());
        let parsed = parse_manifest_line(&compute.to_line()).unwrap();
        assert_eq!(parsed.live_key(), compute.live_key());
        assert_eq!(parsed.stages[0].role, "compute");
    }

    #[test]
    fn legacy_lines_parse_as_incomplete_and_remain_readable() {
        let line = "render 43cfb5b69105e332 0ce887704e52e51d color=[Rgba8Unorm] depth=None";
        let e = parse_manifest_line(line).unwrap();
        assert_eq!(e.exactness, ManifestExactness::Legacy);
        assert!(!e.to_line().starts_with("v2"));
        assert_eq!(e.stages[0].role, "vertex");
        assert_eq!(e.stages[1].role, "pixel");
        assert!(e.requires_pixel());
        assert!(e.graphics.is_none());
    }

    #[test]
    fn missing_required_pixel_is_detectable_for_fail_closed_replay() {
        let e = PipelineManifestKey {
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
        assert!(e.requires_pixel());
        assert_eq!(e.pixel_hash(), Some("bbbbbbbbbbbbbbbb"));
    }

    #[test]
    fn alpha_to_coverage_round_trips_through_restore_and_v2_manifest() {
        let mut g = Graphics::default();
        let mut blend = vec![0u8; 4 + 8 + 8 * 40];
        blend[0..4].copy_from_slice(&8u32.to_le_bytes());
        blend[4..8].copy_from_slice(&1u32.to_le_bytes());
        // SAFETY: `blend` holds a complete D3D12_BLEND_DESC subobject (type 8).
        unsafe { g.read(8, blend.as_ptr()) };
        assert!(g.raster().alpha_to_coverage);

        let targets = TargetFormats {
            color: vec![Format::Rgba8Unorm],
            depth: Some(Format::D32Float),
        };
        let stages = vec![
            StageRef {
                role: "vertex".into(),
                hash: "aaaaaaaaaaaaaaaa".into(),
            },
            StageRef {
                role: "pixel".into(),
                hash: "bbbbbbbbbbbbbbbb".into(),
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
        assert!(key.graphics.as_ref().unwrap().raster.alpha_to_coverage);
        let restored = key.graphics.as_ref().unwrap().restore();
        assert!(
            restored.raster().alpha_to_coverage,
            "GraphicsKeyState::restore must preserve alpha_to_coverage"
        );

        let parsed = parse_manifest_line(&key.to_line()).expect("parse v2 with alpha_to_coverage");
        assert!(parsed.graphics.as_ref().unwrap().restore().raster().alpha_to_coverage);
    }

    #[test]
    fn compute_threads_flag_round_trips_and_defaults_false() {
        let plain = PipelineManifestKey::from_live_compute("b4101c1d5cf8a990".into());
        assert!(!plain.thread_counts);
        assert!(!plain.to_line().contains("threads="));
        let parsed_plain = parse_manifest_line(&plain.to_line()).unwrap();
        assert!(!parsed_plain.thread_counts);

        let threaded =
            PipelineManifestKey::from_live_compute_threads("b4101c1d5cf8a990".into(), true);
        assert!(threaded.thread_counts);
        assert!(threaded.to_line().contains("threads=1"), "{}", threaded.to_line());
        let parsed_threaded = parse_manifest_line(&threaded.to_line()).unwrap();
        assert!(parsed_threaded.thread_counts);
        assert_eq!(parsed_threaded.live_key(), threaded.live_key());
        assert_ne!(parsed_plain.live_key(), parsed_threaded.live_key());

        let old_v2 = parse_manifest_line(
            "v2 compute stages=compute:b4101c1d5cf8a990 rect=0 one=0 exact=1",
        )
        .unwrap();
        assert!(!old_v2.thread_counts);
        let legacy = parse_manifest_line("compute b4101c1d5cf8a990").unwrap();
        assert!(!legacy.thread_counts);
    }

    #[test]
    fn first_demand_note_is_deduplicated_by_live_key() {
        // Recording helper must accept repeated identical keys without growing uniqueness set twice.
        // Exercised via parse dedup (same as file-level SEEN set keying on live_key).
        let text = "\
v2 compute stages=compute:b4101c1d5cf8a990 rect=0 one=0 exact=1
v2 compute stages=compute:b4101c1d5cf8a990 rect=0 one=0 exact=1
compute b4101c1d5cf8a990
";
        let entries = parse_manifest_entries(text);
        // v2 and legacy compute of the same hash are different exactness keys but same stages —
        // live_key includes kind+stages; legacy has empty gdebug so keys differ. Both kept once each.
        assert!(entries.len() >= 1);
        assert_eq!(
            entries
                .iter()
                .filter(|e| e.primary_hash() == Some("b4101c1d5cf8a990"))
                .count(),
            entries
                .iter()
                .filter(|e| e.primary_hash() == Some("b4101c1d5cf8a990"))
                .map(|e| e.live_key())
                .collect::<std::collections::HashSet<_>>()
                .len()
        );
    }

    fn read_manifest_body(path: &std::path::Path) -> String {
        std::fs::read_to_string(path).unwrap_or_default()
    }

    #[test]
    fn note_manifest_skips_line_already_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.txt");
        let existing = "v2 compute stages=compute:aaaaaaaaaaaaaaaa rect=0 one=0 exact=1";
        std::fs::write(&path, format!("{existing}\n")).unwrap();
        let mut seen = None;
        note_manifest_line_at(&path, existing.to_string(), &mut seen);
        assert_eq!(read_manifest_body(&path), format!("{existing}\n"));
    }

    #[test]
    fn note_manifest_appends_new_line_once_and_skips_repeat() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.txt");
        let existing = "v2 compute stages=compute:bbbbbbbbbbbbbbbb rect=0 one=0 exact=1";
        std::fs::write(&path, format!("{existing}\n")).unwrap();
        let fresh = "v2 compute stages=compute:cccccccccccccccc rect=0 one=0 exact=1";
        let mut seen = None;
        note_manifest_line_at(&path, fresh.to_string(), &mut seen);
        note_manifest_line_at(&path, fresh.to_string(), &mut seen);
        assert_eq!(
            read_manifest_body(&path),
            format!("{existing}\n{fresh}\n")
        );
    }

    #[test]
    fn note_manifest_still_appends_when_existing_file_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        // Missing path cannot be read; fail closed seeds empty and still appends.
        let path = dir.path().join("missing").join("manifest.txt");
        let line = "v2 compute stages=compute:dddddddddddddddd rect=0 one=0 exact=1";
        let mut seen = None;
        note_manifest_line_at(&path, line.to_string(), &mut seen);
        assert_eq!(read_manifest_body(&path), format!("{line}\n"));
    }

    #[test]
    fn prewarm_gfx_selects_render_and_mesh_not_compute() {
        let text = "\
v2 compute stages=compute:aaaaaaaaaaaaaaaa rect=0 one=0 exact=1
v2 render stages=vertex:bbbbbbbbbbbbbbbb,pixel:cccccccccccccccc rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=None
v2 mesh stages=mesh:dddddddddddddddd,pixel:eeeeeeeeeeeeeeee rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=None
compute ffffffffffffffff
";
        let entries = parse_manifest_entries(text);
        assert_eq!(entries.len(), 4);
        let gfx = select_prewarm_gfx_entries(&entries);
        assert_eq!(prewarm_gfx_manifest_coverage(&entries), 2);
        assert_eq!(gfx.len(), 2);
        assert!(gfx.iter().all(|e| is_prewarm_gfx_entry(e.kind)));
        assert!(gfx.iter().any(|e| e.kind == ManifestKind::Render));
        assert!(gfx.iter().any(|e| e.kind == ManifestKind::Mesh));
        assert!(!is_prewarm_gfx_entry(ManifestKind::Compute));
    }
}
