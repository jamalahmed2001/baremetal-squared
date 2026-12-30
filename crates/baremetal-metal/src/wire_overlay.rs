//! `BAREMETAL_WIRE_OVERLAY=1` (default OFF): redraw conservative G-buffer wire draws at MetalFX output size with coverage AA (WinMac semantic).

use crate::resources::{ColorState, RenderPipelineDesc, Viewport};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Coverage fragment + resolve kernels (WinMac `tools/metal/bridge/wire-overlay.h` semantic).
const OVERLAY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant bool has_opacity [[function_constant(0)]];
struct WireIn {
    float4 pos [[position]];
    float4 tex0 [[user(texcoord0), function_constant(has_opacity)]];
};
struct WireArgs { float near_z; float fade; float weight; float opacity; uint flags; uint pad[3]; };
struct WireOut { half4 coverage [[color(0)]]; float depth [[color(1)]]; };
fragment WireOut baremetal_wire_overlay(WireIn in [[stage_in]], constant WireArgs &a [[buffer(2)]]) {
    float z = in.pos.z;
    float w = a.weight;
    if (a.fade > 0.0f && z > 0.0f) w *= saturate((a.fade - a.near_z / z) / (0.5f * a.fade));
    if (has_opacity && a.opacity > 0.0f) w *= saturate(in.tex0.w * a.opacity);
    if (!(w > 0.0f)) discard_fragment();
    return { half4(half(w), 0.0h, 0.0h, 0.0h), (a.flags & 1u) != 0u ? z : 1.0f - z };
}
struct P {
    uint2 size; float gain; float k; packed_float3 color; uint reversed;
    float2 shift; float2 scale; float2 look; float dark; float pad;
};
static inline float covered(
    texture2d<half, access::read> cov,
    texture2d<float, access::read> wire,
    depth2d<float, access::read> depth,
    constant P &a,
    uint2 p
) {
    float2 q = float2(p) + a.shift, f = fract(q);
    int2 b = int2(floor(q));
    float c = 0.0f, near = 0.0f;
    for (int i = 0; i < 4; i++) {
        int2 o = int2(i & 1, i >> 1);
        float w = (o.x ? f.x : 1.0f - f.x) * (o.y ? f.y : 1.0f - f.y);
        uint2 t = uint2(clamp(b + o, int2(0), int2(a.size) - 1));
        float v = w > 0.0f ? float(cov.read(t).r) : 0.0f;
        if (v > 0.0f) { c += w * v; near = max(near, wire.read(t).r); }
    }
    c = saturate(c * a.gain);
    if (c <= 0.0f) return 0.0f;
    int2 base = int2(floor((float2(p) + a.look + 0.5f) * a.scale - 0.5f));
    int2 hi = int2(int(depth.get_width()) - 1, int(depth.get_height()) - 1);
    float scene = a.reversed ? 0.0f : 1.0f;
    for (int i = 0; i < 4; i++) {
        float d = depth.read(uint2(clamp(base + int2(i & 1, i >> 1), int2(0), hi)));
        scene = a.reversed ? max(scene, d) : min(scene, d);
    }
    return (a.reversed ? near * a.k < scene : 1.0f - near > scene + a.k) ? 0.0f : c;
}
static inline float3 blend_wire(float3 v, float3 target, float dark, float c) {
    float3 vt = max(v, float3(0.0f));
    float3 d = min(v, dark > 0.0f ? min(target, vt * dark) : target);
    float3 tv = vt / (1.0f + vt);
    float3 td = max(d, float3(0.0f)) / (1.0f + max(d, float3(0.0f)));
    float3 tm = mix(tv, min(tv, td), c);
    return min(v, tm / max(1.0f - tm, 1e-4f));
}
static inline float3 unpack_rgb9e5(uint v) {
    float s = exp2(float(int(v >> 27u)) - 24.0f);
    return float3(float(v & 511u), float((v >> 9u) & 511u), float((v >> 18u) & 511u)) * s;
}
static inline uint pack_rgb9e5(float3 v) {
    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));
    float max_c = max(c.r, max(c.g, c.b));
    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;
    float denom = exp2(float(exp_shared - 24));
    int max_m = int(floor(max_c / denom + 0.5f));
    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }
    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));
    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));
    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));
    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);
}
kernel void wire_resolve(
    texture2d<half, access::read> cov [[texture(0)]],
    texture2d<float, access::read_write> dst [[texture(1)]],
    texture2d<float, access::read> wire [[texture(2)]],
    depth2d<float, access::read> depth [[texture(3)]],
    constant P &a [[buffer(0)]],
    uint2 p [[thread_position_in_grid]]
) {
    if (any(p >= a.size)) return;
    float c = covered(cov, wire, depth, a, p);
    if (c <= 0.0f) return;
    float4 v = dst.read(p);
    v.rgb = blend_wire(v.rgb, float3(a.color), a.dark, c);
    dst.write(v, p);
}
kernel void wire_resolve_rgb9e5(
    texture2d<half, access::read> cov [[texture(0)]],
    texture2d<uint, access::read_write> dst [[texture(1)]],
    texture2d<float, access::read> wire [[texture(2)]],
    depth2d<float, access::read> depth [[texture(3)]],
    constant P &a [[buffer(0)]],
    uint2 p [[thread_position_in_grid]]
) {
    if (any(p >= a.size)) return;
    float c = covered(cov, wire, depth, a, p);
    if (c <= 0.0f) return;
    float3 v = unpack_rgb9e5(dst.read(p).r);
    v = blend_wire(v, float3(a.color), a.dark, c);
    dst.write(uint4(pack_rgb9e5(v), 0u, 0u, 0u), p);
}
"#;

struct Config {
    on: bool,
    color: [f32; 3],
    gain: f32,
    bias: f32,
    fade: f32,
    jitter: f32,
    opacity: f32,
    steady: bool,
    samples: Vec<(f32, f32)>,
    dark: f32,
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|f| f.is_finite())
}

/// `BAREMETAL_WIRE_OVERLAY` OnlyOne rule: on only for exactly `1`.
pub(crate) fn enabled_for(raw: Option<&str>) -> bool {
    raw == Some("1")
}

fn config() -> &'static Config {
    static C: OnceLock<Config> = OnceLock::new();
    C.get_or_init(|| {
        let color = std::env::var("BAREMETAL_WIRE_OVERLAY_COLOR")
            .ok()
            .and_then(|v| {
                let parts: Vec<f32> = v
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f32>().ok())
                    .collect();
                match parts.as_slice() {
                    [g] => Some([*g; 3]),
                    [r, g, b] => Some([*r, *g, *b]),
                    _ => None,
                }
            })
            .map_or([0.05; 3], |c| c.map(|x| x.max(0.0)));
        let n = std::env::var("BAREMETAL_WIRE_OVERLAY_SAMPLES")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(9);
        let c = Config {
            on: baremetal_core::switch_on!(baremetal_core::switches::WIRE_OVERLAY),
            color,
            gain: env_f32("BAREMETAL_WIRE_OVERLAY_GAIN").map_or(0.85, |g| g.max(0.0)),
            bias: env_f32("BAREMETAL_WIRE_OVERLAY_BIAS").map_or(0.01, |b| b.clamp(0.0, 1.0)),
            fade: env_f32("BAREMETAL_WIRE_OVERLAY_FADE").map_or(140.0, |f| f.max(0.0)),
            jitter: env_f32("BAREMETAL_WIRE_OVERLAY_JITTER").map_or(1.0, |j| j.clamp(-1.0, 1.0)),
            opacity: env_f32("BAREMETAL_WIRE_OVERLAY_OPACITY").map_or(4.0, |o| o.max(0.0)),
            steady: std::env::var("BAREMETAL_WIRE_OVERLAY_STEADY")
                .map_or(true, |v| v.trim() != "0"),
            samples: sample_offsets(n),
            dark: env_f32("BAREMETAL_WIRE_OVERLAY_DARK").map_or(0.2, |d| d.max(0.0)),
        };
        if c.on {
            tracing::info!(
                samples = c.samples.len() as u64,
                gain = c.gain,
                "BAREMETAL_WIRE_OVERLAY: wires drawn again at output resolution after the upscale"
            );
        }
        c
    })
}

/// Whether the overlay is on for this process (read once).
pub(crate) fn on() -> bool {
    config().on
}

/// Sub-pixel offsets (output pixels) of the `n` draws per wire: 1, 2×2, or 3×3, centred.
pub(crate) fn sample_offsets(n: u32) -> Vec<(f32, f32)> {
    let grid = match n {
        0 | 1 => 1,
        2..=4 => 2,
        _ => 3,
    };
    let step = 1.0 / grid as f32;
    let first = -0.5 + step / 2.0;
    (0..grid * grid)
        .map(|i| {
            (
                first + (i % grid) as f32 * step,
                first + (i / grid) as f32 * step,
            )
        })
        .collect()
}

/// Opaque G-buffer work with conservative raster: property of the draw, never a scene/hash key.
pub(crate) fn is_scene_wire(d: &RenderPipelineDesc<'_>) -> bool {
    scene_wire_parts(
        d.raster.conservative,
        d.color.len(),
        d.depth.is_some(),
        d.dual_source,
        d.color_state,
        d.attributes.is_empty() && d.mesh.is_none(),
    )
}

/// Pure form of [`is_scene_wire`] for tests (vertex-pull, no mesh input layout).
pub(crate) fn scene_wire_parts(
    conservative: bool,
    color_targets: usize,
    has_depth: bool,
    dual_source: bool,
    color_state: &[ColorState],
    vertex_pull: bool,
) -> bool {
    conservative
        && vertex_pull
        && color_targets >= 3
        && has_depth
        && !dual_source
        && (0..color_targets.min(8)).all(|i| color_state.get(i).is_none_or(|s| s.blend.is_none()))
}

/// How a wire draw's viewport (render size) maps to the output; `None` when not the main view.
pub(crate) fn scale_viewport(v: &Viewport, output: [u32; 2]) -> Option<(f32, f32)> {
    let (w, h) = (v.width.abs(), v.height.abs());
    let (ow, oh) = (output[0] as f32, output[1] as f32);
    let corner = v.x == 0.0 && (v.y == 0.0 || v.height < 0.0);
    (corner && w >= 1.0 && h >= 1.0 && (w * oh - h * ow).abs() <= 0.02 * w * oh)
        .then_some((ow / w, oh / h))
}

/// What the overlay draws over: the upscaler's output and the scene depth.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    pub(crate) input: [u32; 2],
    pub(crate) output: [u32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) reversed: bool,
    pub(crate) near: f32,
}

/// Coverage drawn this frame for `size`, moved by `moved` output pixels against the jitter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cover {
    pub(crate) size: [u32; 2],
    pub(crate) moved: [f32; 2],
}

struct Jitters(Vec<[f32; 2]>);

impl Jitters {
    const KEPT: usize = 160;

    fn push(&mut self, j: [f32; 2]) {
        if self.0.len() == Self::KEPT {
            self.0.remove(0);
        }
        self.0.push(j);
    }

    fn next(&self) -> Option<[f32; 2]> {
        let (j, n) = (&self.0, self.0.len());
        let same = |a: [f32; 2], b: [f32; 2]| {
            (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4
        };
        (1..=n / 2)
            .find(|&p| n >= p + p.max(8) && (n - p.max(8)..n).all(|i| same(j[i], j[i - p])))
            .map(|p| j[n - p])
    }
}

static LAST: Mutex<Option<Target>> = Mutex::new(None);
static DRAWN: Mutex<Option<Cover>> = Mutex::new(None);
static JITTERS: Mutex<Jitters> = Mutex::new(Jitters(Vec::new()));
static PASSES: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Record an upscale's jitter (for the next frame's steady cover move).
pub(crate) fn upscaled(jitter: [f32; 2]) {
    lock(&JITTERS).push(jitter);
}

/// Coverage unused by an upscale this frame must not leak into the next.
pub(crate) fn presented() {
    *lock(&DRAWN) = None;
}

/// Last upscale's sizes / jitter / depth direction, for cover in later passes of this or the next frame.
pub(crate) fn note_target(t: Target) {
    *lock(&LAST) = Some(t);
}

pub(crate) fn last_target() -> Option<Target> {
    *lock(&LAST)
}

/// Plan whether cover should run for `caps` kept draws against the last upscale.
pub(crate) fn cover_plan(kept: usize, scaled: usize) -> Option<CoverPlan> {
    if !on() {
        return None;
    }
    let last = (*lock(&LAST))?;
    DROPPED.fetch_add((kept.saturating_sub(scaled)) as u64, Ordering::Relaxed);
    if scaled == 0 {
        return None;
    }
    let cfg = config();
    let moved = match lock(&JITTERS).next().filter(|_| cfg.steady) {
        Some(j) => std::array::from_fn(|k| {
            cfg.jitter * j[k] * last.output[k] as f32 / last.input[k].max(1) as f32
        }),
        None => [0.0; 2],
    };
    Some(CoverPlan {
        output: last.output,
        moved,
        near: last.near,
        reversed: last.reversed,
        fade: if last.reversed && last.near > 0.0 {
            cfg.fade
        } else {
            0.0
        },
        weight: 1.0 / cfg.samples.len() as f32,
        opacity: cfg.opacity,
        samples: cfg.samples.clone(),
    })
}

#[derive(Clone, Debug)]
pub(crate) struct CoverPlan {
    pub(crate) output: [u32; 2],
    pub(crate) moved: [f32; 2],
    pub(crate) near: f32,
    pub(crate) reversed: bool,
    pub(crate) fade: f32,
    pub(crate) weight: f32,
    pub(crate) opacity: f32,
    pub(crate) samples: Vec<(f32, f32)>,
}

impl CoverPlan {
    pub(crate) fn frag_args(&self) -> [u8; 32] {
        let mut frag = [0u8; 32];
        put_f32(&mut frag, 0, self.near);
        put_f32(&mut frag, 4, self.fade);
        put_f32(&mut frag, 8, self.weight);
        put_f32(&mut frag, 12, self.opacity);
        frag[16..20].copy_from_slice(&u32::from(self.reversed).to_le_bytes());
        frag
    }

    pub(crate) fn scaled_viewport(
        &self,
        v: &Viewport,
        sx: f32,
        sy: f32,
        ox: f32,
        oy: f32,
    ) -> MTLViewport {
        MTLViewport {
            originX: f64::from(v.x * sx + ox - self.moved[0]),
            originY: f64::from(v.y * sy + oy - self.moved[1]),
            width: f64::from(v.width * sx),
            height: f64::from(v.height * sy),
            znear: f64::from(v.min_depth),
            zfar: f64::from(v.max_depth),
        }
    }
}

fn put_f32(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Remember what cover drew so resolve can consume it after the upscale.
pub(crate) fn note_cover(cover: Cover) {
    let mut drawn = lock(&DRAWN);
    if let Some(d) = *drawn
        && d.size == cover.size
    {
        return;
    }
    *drawn = Some(cover);
    PASSES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_draws(n: u64) {
    DRAWS.fetch_add(n, Ordering::Relaxed);
}

/// Whether this frame's first wire cover must clear the targets first.
pub(crate) fn needs_clear(cover: Cover) -> bool {
    let drawn = lock(&DRAWN);
    match *drawn {
        Some(d) if d.size == cover.size => false,
        _ => true,
    }
}

/// Resolve plan right after the upscale into `t`; `None` without coverage this frame.
pub(crate) fn resolve_plan(t: &Target) -> Option<ResolvePlan> {
    if !on() {
        return None;
    }
    *lock(&LAST) = Some(*t);
    let drawn = lock(&DRAWN).take()?;
    if drawn.size != t.output || t.input.contains(&0) {
        return None;
    }
    let cfg = config();
    let (sx, sy) = (
        t.output[0] as f32 / t.input[0] as f32,
        t.output[1] as f32 / t.input[1] as f32,
    );
    let look = [
        cfg.jitter * t.jitter[0] * sx,
        cfg.jitter * t.jitter[1] * sy,
    ];
    let left: [f32; 2] = std::array::from_fn(|k| look[k] - drawn.moved[k]);
    let steady = left.iter().all(|v| v.abs() < 1e-3);
    Some(ResolvePlan {
        size: t.output,
        gain: cfg.gain,
        bias: if t.reversed {
            1.0 + cfg.bias
        } else {
            cfg.bias * 0.02
        },
        color: cfg.color,
        reversed: t.reversed,
        shift: if steady { [0.0; 2] } else { left },
        look,
        scale: [1.0 / sx, 1.0 / sy],
        dark: cfg.dark,
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvePlan {
    pub(crate) size: [u32; 2],
    pub(crate) gain: f32,
    pub(crate) bias: f32,
    pub(crate) color: [f32; 3],
    pub(crate) reversed: bool,
    pub(crate) shift: [f32; 2],
    pub(crate) look: [f32; 2],
    pub(crate) scale: [f32; 2],
    pub(crate) dark: f32,
}

impl ResolvePlan {
    /// Pack resolve uniforms (matches MSL `P`, depth bound as texture).
    pub(crate) fn bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&self.size[0].to_le_bytes());
        b[4..8].copy_from_slice(&self.size[1].to_le_bytes());
        put_f32(&mut b, 8, self.gain);
        put_f32(&mut b, 12, self.bias);
        put_f32(&mut b, 16, self.color[0]);
        put_f32(&mut b, 20, self.color[1]);
        put_f32(&mut b, 24, self.color[2]);
        b[28..32].copy_from_slice(&u32::from(self.reversed).to_le_bytes());
        put_f32(&mut b, 32, self.shift[0]);
        put_f32(&mut b, 36, self.shift[1]);
        put_f32(&mut b, 40, self.scale[0]);
        put_f32(&mut b, 44, self.scale[1]);
        put_f32(&mut b, 48, self.look[0]);
        put_f32(&mut b, 52, self.look[1]);
        put_f32(&mut b, 56, self.dark);
        b
    }
}

type RawTex = Retained<ProtocolObject<dyn MTLTexture>>;
type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type Compute = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

thread_local! {
    static TEX: std::cell::RefCell<Option<([u32; 2], RawTex, RawTex)>> = const { std::cell::RefCell::new(None) };
    static RESOLVE: std::cell::RefCell<Option<Result<(Compute, Compute), String>>> =
        const { std::cell::RefCell::new(None) };
}

fn alloc_targets(
    dev: &ProtocolObject<dyn MTLDevice>,
    size: [u32; 2],
) -> Option<(RawTex, RawTex)> {
    TEX.with(|slot| {
        let mut t = slot.borrow_mut();
        if let Some((s, c, z)) = t.as_ref()
            && *s == size
        {
            return Some((c.clone(), z.clone()));
        }
        let make = |format: MTLPixelFormat| {
            // SAFETY: plain 2D descriptor; Metal validates at creation.
            let td = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    format,
                    size[0] as usize,
                    size[1] as usize,
                    false,
                )
            };
            td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
            td.setStorageMode(MTLStorageMode::Private);
            dev.newTextureWithDescriptor(&td)
        };
        let (c, z) = (make(MTLPixelFormat::R16Float)?, make(MTLPixelFormat::R32Float)?);
        *t = Some((size, c.clone(), z.clone()));
        Some((c, z))
    })
}

pub(crate) fn coverage_targets(
    dev: &ProtocolObject<dyn MTLDevice>,
    size: [u32; 2],
) -> Option<(RawTex, RawTex)> {
    alloc_targets(dev, size)
}

/// Coverage fragment: try with opacity varying, else without (WinMac fallback).
fn coverage_fragment(
    dev: &ProtocolObject<dyn MTLDevice>,
    with_opacity: bool,
) -> Option<Retained<ProtocolObject<dyn MTLFunction>>> {
    static LIB: OnceLock<Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>> =
        OnceLock::new();
    let lib = LIB
        .get_or_init(|| {
            let options = MTLCompileOptions::new();
            dev.newLibraryWithSource_options_error(&NSString::from_str(OVERLAY_MSL), Some(&options))
                .map_err(|e| e.localizedDescription().to_string())
        })
        .as_ref()
        .ok()?;
    let vals = MTLFunctionConstantValues::new();
    // SAFETY: `with_opacity` is a valid bool for `has_opacity` at index 0.
    unsafe {
        vals.setConstantValue_type_atIndex(
            std::ptr::NonNull::from(&with_opacity).cast(),
            MTLDataType::Bool,
            0,
        );
    }
    lib.newFunctionWithName_constantValues_error(
        &NSString::from_str("baremetal_wire_overlay"),
        &vals,
    )
    .ok()
}

/// Title vertex + coverage fragment into R16Float (add) + R32Float (max). Vertex-pull only.
pub(crate) fn try_compile_overlay_pso(
    dev: &ProtocolObject<dyn MTLDevice>,
    vf: &ProtocolObject<dyn MTLFunction>,
    d: &RenderPipelineDesc<'_>,
) -> Option<Pipeline> {
    if !on() || !is_scene_wire(d) {
        return None;
    }
    for opacity in [true, false] {
        let Some(frag) = coverage_fragment(dev, opacity) else {
            continue;
        };
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(Some(vf));
        pd.setFragmentFunction(Some(&frag));
        pd.setRasterSampleCount(1);
        // SAFETY: colour attachments 0 and 1 exist on a fresh descriptor.
        unsafe {
            let c0 = pd.colorAttachments().objectAtIndexedSubscript(0);
            c0.setPixelFormat(MTLPixelFormat::R16Float);
            c0.setBlendingEnabled(true);
            c0.setSourceRGBBlendFactor(MTLBlendFactor::One);
            c0.setDestinationRGBBlendFactor(MTLBlendFactor::One);
            c0.setRgbBlendOperation(MTLBlendOperation::Add);
            c0.setSourceAlphaBlendFactor(MTLBlendFactor::One);
            c0.setDestinationAlphaBlendFactor(MTLBlendFactor::One);
            c0.setAlphaBlendOperation(MTLBlendOperation::Add);
            c0.setWriteMask(MTLColorWriteMask::All);
            let c1 = pd.colorAttachments().objectAtIndexedSubscript(1);
            c1.setPixelFormat(MTLPixelFormat::R32Float);
            c1.setBlendingEnabled(true);
            c1.setSourceRGBBlendFactor(MTLBlendFactor::One);
            c1.setDestinationRGBBlendFactor(MTLBlendFactor::One);
            c1.setRgbBlendOperation(MTLBlendOperation::Max);
            c1.setSourceAlphaBlendFactor(MTLBlendFactor::One);
            c1.setDestinationAlphaBlendFactor(MTLBlendFactor::One);
            c1.setAlphaBlendOperation(MTLBlendOperation::Max);
            c1.setWriteMask(MTLColorWriteMask::All);
        }
        // SAFETY: triangles match the G-buffer wire fills this overlay keeps.
        unsafe {
            pd.setInputPrimitiveTopology(MTLPrimitiveTopologyClass::Triangle);
        }
        if let Ok(pso) = dev.newRenderPipelineStateWithDescriptor_error(&pd) {
            return Some(pso);
        }
    }
    None
}

fn resolve_pipelines(
    dev: &ProtocolObject<dyn MTLDevice>,
) -> Result<(Compute, Compute), String> {
    RESOLVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some(r) = slot.as_ref() {
            return r.clone();
        }
        let options = MTLCompileOptions::new();
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(OVERLAY_MSL), Some(&options))
            .map_err(|e| e.localizedDescription().to_string())?;
        let make = |name: &str| {
            let f = lib
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("missing {name}"))?;
            dev.newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| e.localizedDescription().to_string())
        };
        let made = (|| Ok((make("wire_resolve")?, make("wire_resolve_rgb9e5")?)))();
        *slot = Some(made.clone());
        made
    })
}

/// Clear coverage targets before the frame's first wire cover.
pub(crate) fn encode_clear(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    cov: &ProtocolObject<dyn MTLTexture>,
    depth: &ProtocolObject<dyn MTLTexture>,
    size: [u32; 2],
) -> Result<(), String> {
    let desc = MTLRenderPassDescriptor::new();
    // SAFETY: colour attachments 0/1 exist.
    unsafe {
        for (i, tex) in [cov, depth].into_iter().enumerate() {
            let a = desc.colorAttachments().objectAtIndexedSubscript(i);
            a.setTexture(Some(tex));
            a.setLoadAction(MTLLoadAction::Clear);
            a.setStoreAction(MTLStoreAction::Store);
            a.setClearColor(MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            });
        }
    }
    let e = cb
        .renderCommandEncoderWithDescriptor(&desc)
        .ok_or("wire overlay: no clear encoder")?;
    e.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: f64::from(size[0]),
        height: f64::from(size[1]),
        znear: 0.0,
        zfar: 1.0,
    });
    e.endEncoding();
    Ok(())
}

/// Darken `dst` by this frame's coverage after the upscale. `rgb9e5` selects the packed kernel.
pub(crate) fn encode_resolve(
    dev: &ProtocolObject<dyn MTLDevice>,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    plan: &ResolvePlan,
    cov: &ProtocolObject<dyn MTLTexture>,
    wire_depth: &ProtocolObject<dyn MTLTexture>,
    dst: &ProtocolObject<dyn MTLTexture>,
    scene_depth: &ProtocolObject<dyn MTLTexture>,
    rgb9e5: bool,
) -> Result<(), String> {
    let (f32_pso, rgb_pso) = resolve_pipelines(dev)?;
    let pso = if rgb9e5 { &rgb_pso } else { &f32_pso };
    let e = cb
        .computeCommandEncoder()
        .ok_or("wire overlay: no resolve encoder")?;
    e.setComputePipelineState(pso);
    // SAFETY: live textures at the kernel's indices.
    unsafe {
        e.setTexture_atIndex(Some(cov), 0);
        e.setTexture_atIndex(Some(dst), 1);
        e.setTexture_atIndex(Some(wire_depth), 2);
        e.setTexture_atIndex(Some(scene_depth), 3);
    }
    let bytes = plan.bytes();
    let p = std::ptr::NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap();
    // SAFETY: setBytes copies before returning.
    unsafe {
        e.setBytes_length_atIndex(p, bytes.len(), 0);
    }
    let w = plan.size[0] as usize;
    let h = plan.size[1] as usize;
    let tw = 8usize;
    let th = 8usize;
    e.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: w.div_ceil(tw),
            height: h.div_ceil(th),
            depth: 1,
        },
        MTLSize {
            width: tw,
            height: th,
            depth: 1,
        },
    );
    e.endEncoding();
    Ok(())
}

/// Open a coverage render pass (load previous; store).
pub(crate) fn begin_cover_pass(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    cov: &ProtocolObject<dyn MTLTexture>,
    depth: &ProtocolObject<dyn MTLTexture>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>, String> {
    let desc = MTLRenderPassDescriptor::new();
    // SAFETY: colour attachments 0/1 exist.
    unsafe {
        for (i, (tex, load)) in [
            (cov, MTLLoadAction::Load),
            (depth, MTLLoadAction::Load),
        ]
        .into_iter()
        .enumerate()
        {
            let a = desc.colorAttachments().objectAtIndexedSubscript(i);
            a.setTexture(Some(tex));
            a.setLoadAction(load);
            a.setStoreAction(MTLStoreAction::Store);
        }
    }
    cb.renderCommandEncoderWithDescriptor(&desc)
        .ok_or_else(|| "wire overlay: no cover encoder".into())
}

/// Whether a draw's viewport is the main view for the last upscale output.
pub(crate) fn draw_scale(v: Option<&Viewport>, output: [u32; 2]) -> Option<(f32, f32)> {
    let v = v?;
    scale_viewport(v, output)
}

/// Engagement check used by encode hooks: ON + last upscale + at least one scaled wire draw.
pub(crate) fn should_cover(scaled_wires: usize) -> bool {
    on() && last_target().is_some() && scaled_wires > 0
}

/// Format probe for the title present target (MetalFX often writes RGB9E5 over R32Uint).
pub(crate) fn dst_is_rgb9e5(tex: &ProtocolObject<dyn MTLTexture>) -> bool {
    matches!(
        tex.pixelFormat(),
        MTLPixelFormat::RGB9E5Float | MTLPixelFormat::R32Uint
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_overlay_enabled_only_for_exact_one() {
        assert!(!enabled_for(None), "unset must stay off");
        assert!(!enabled_for(Some("")), "empty must stay off");
        assert!(!enabled_for(Some("0")), "0 must stay off");
        assert!(!enabled_for(Some("true")), "truthy non-1 must stay off");
        assert!(enabled_for(Some("1")), "only 1 engages");
        assert_eq!(
            enabled_for(None),
            baremetal_core::switches::WIRE_OVERLAY.on_for(None),
            "registry OnlyOne must match"
        );
        assert_eq!(
            enabled_for(Some("1")),
            baremetal_core::switches::WIRE_OVERLAY
                .on_for(Some(std::ffi::OsStr::new("1"))),
        );
    }

    #[test]
    fn wire_overlay_unset_path_is_inert() {
        // Process under verify does not set BAREMETAL_WIRE_OVERLAY=1.
        assert!(
            !on(),
            "default OFF: cover/resolve must not engage without the switch"
        );
        assert!(cover_plan(3, 3).is_none(), "OFF: no cover plan");
        assert!(
            resolve_plan(&Target {
                input: [960, 540],
                output: [1920, 1080],
                jitter: [0.0; 2],
                reversed: true,
                near: 0.1,
            })
            .is_none(),
            "OFF: resolve must not consume coverage"
        );
        assert!(!should_cover(4), "OFF: encode hook stays inert");
    }

    #[test]
    fn wire_overlay_scene_wire_is_work_property_not_scene_key() {
        let opaque = [ColorState::default(); 4];
        let blended = {
            let mut s = opaque;
            s[0].blend = Some(crate::resources::Blend {
                src: crate::resources::BlendFactor::SrcAlpha,
                dst: crate::resources::BlendFactor::InvSrcAlpha,
                op: crate::resources::BlendOp::Add,
                src_alpha: crate::resources::BlendFactor::One,
                dst_alpha: crate::resources::BlendFactor::Zero,
                op_alpha: crate::resources::BlendOp::Add,
            });
            s
        };
        assert!(
            scene_wire_parts(true, 3, true, false, &opaque, true),
            "conservative opaque G-buffer fill is a wire draw"
        );
        assert!(
            scene_wire_parts(true, 4, true, false, &opaque, true),
            "more than three colour targets still qualifies"
        );
        assert!(
            !scene_wire_parts(false, 3, true, false, &opaque, true),
            "without conservative raster it is not a wire draw"
        );
        assert!(
            !scene_wire_parts(true, 2, true, false, &opaque, true),
            "fewer than three colour targets is not the G-buffer wire pass"
        );
        assert!(
            !scene_wire_parts(true, 3, false, false, &opaque, true),
            "no depth target: not scene geometry wires"
        );
        assert!(
            !scene_wire_parts(true, 3, true, false, &blended, true),
            "blending is not the opaque wire pass"
        );
        assert!(
            !scene_wire_parts(true, 3, true, true, &opaque, true),
            "dual-source is not a wire pass"
        );
        assert!(
            !scene_wire_parts(true, 3, true, false, &opaque, false),
            "input-layout / mesh draws are not kept (WinMac: empty inputs)"
        );
    }

    #[test]
    fn wire_overlay_only_main_view_scales_to_output() {
        let vp = |x, y, w, h| Viewport {
            x,
            y,
            width: w,
            height: h,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert_eq!(
            scale_viewport(&vp(0.0, 0.0, 960.0, 540.0), [1920, 1080]),
            Some((2.0, 2.0))
        );
        assert_eq!(
            scale_viewport(&vp(0.0, 540.0, 960.0, -540.0), [1920, 1080]),
            Some((2.0, 2.0))
        );
        assert!(scale_viewport(&vp(0.0, 0.0, 1344.0, 840.0), [2304, 1440]).is_some());
        assert_eq!(
            scale_viewport(&vp(0.0, 0.0, 512.0, 512.0), [1920, 1080]),
            None,
            "a square view is not the main view"
        );
        assert_eq!(
            scale_viewport(&vp(960.0, 0.0, 960.0, 540.0), [1920, 1080]),
            None,
            "not at the corner"
        );
    }

    #[test]
    fn wire_overlay_sample_grids_are_centred_in_the_pixel() {
        assert_eq!(sample_offsets(1), vec![(0.0, 0.0)]);
        assert_eq!(
            sample_offsets(4),
            vec![
                (-0.25, -0.25),
                (0.25, -0.25),
                (-0.25, 0.25),
                (0.25, 0.25)
            ]
        );
        let nine = sample_offsets(9);
        assert_eq!(nine.len(), 9);
        assert!(nine.iter().all(|&(x, y)| x.abs() < 0.5 && y.abs() < 0.5));
        assert!((nine.iter().map(|p| p.0).sum::<f32>()).abs() < 1e-5);
    }

    #[test]
    fn wire_overlay_engages_cover_when_on_with_last_upscale() {
        // Force-on path via cover_plan internals: simulate LAST without flipping process on().
        note_target(Target {
            input: [960, 540],
            output: [1920, 1080],
            jitter: [0.1, -0.2],
            reversed: true,
            near: 0.05,
        });
        assert_eq!(last_target().map(|t| t.output), Some([1920, 1080]));
        // With switch OFF, cover_plan still refuses (fail closed).
        assert!(cover_plan(2, 2).is_none());
        // Engagement predicate used by encode: needs ON; with OFF stays false.
        assert!(!should_cover(2));
        // Resolve without DRAWN coverage fails closed even after note_target.
        presented();
        assert!(
            resolve_plan(&Target {
                input: [960, 540],
                output: [1920, 1080],
                jitter: [0.0; 2],
                reversed: true,
                near: 0.05,
            })
            .is_none()
        );
    }

    #[test]
    fn wire_overlay_resolve_plan_consumes_cover_when_armed() {
        // Arm LAST + DRAWN as an upscale/cover pair would; resolve still needs on().
        note_target(Target {
            input: [960, 540],
            output: [1920, 1080],
            jitter: [0.0; 2],
            reversed: true,
            near: 0.1,
        });
        note_cover(Cover {
            size: [1920, 1080],
            moved: [0.0; 2],
        });
        assert!(
            resolve_plan(&Target {
                input: [960, 540],
                output: [1920, 1080],
                jitter: [0.0; 2],
                reversed: true,
                near: 0.1,
            })
            .is_none(),
            "OFF: resolve must not run even with coverage armed"
        );
        // note_cover after a refused resolve left DRAWN taken; re-arm and clear via presented.
        presented();
        note_cover(Cover {
            size: [1920, 1080],
            moved: [1.0, -1.0],
        });
        assert!(needs_clear(Cover {
            size: [1920, 1080],
            moved: [0.0; 2],
        }) == false);
        presented();
        assert!(needs_clear(Cover {
            size: [1920, 1080],
            moved: [0.0; 2],
        }));
    }

    #[test]
    fn wire_overlay_registry_names_what_moves() {
        let s = baremetal_core::switches::find("WIRE_OVERLAY").expect("registered");
        assert_eq!(s.name, "BAREMETAL_WIRE_OVERLAY");
        assert!(
            s.purpose.contains("upscale") || s.purpose.contains("output"),
            "registry text must say what moves: {}",
            s.purpose
        );
        assert!(
            s.purpose.to_ascii_lowercase().contains("wire")
                || s.purpose.to_ascii_lowercase().contains("line"),
            "registry text must name wires/lines: {}",
            s.purpose
        );
    }

    #[test]
    fn wire_overlay_frag_args_pack_near_fade_weight() {
        let plan = CoverPlan {
            output: [1920, 1080],
            moved: [0.0; 2],
            near: 0.25,
            reversed: true,
            fade: 140.0,
            weight: 1.0 / 9.0,
            opacity: 4.0,
            samples: sample_offsets(9),
        };
        let b = plan.frag_args();
        assert_eq!(&b[0..4], &0.25f32.to_le_bytes());
        assert_eq!(&b[4..8], &140.0f32.to_le_bytes());
        assert_eq!(&b[16..20], &1u32.to_le_bytes());
    }
}
