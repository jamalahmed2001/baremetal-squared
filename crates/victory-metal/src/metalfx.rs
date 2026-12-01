//! MetalFX temporal (FidelityFX HLE) and spatial present upscale (`VICTORY_METALFX`).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLDevice, MTLPixelFormat, MTLTexture, MTLTextureUsage};
use objc2_metal_fx::{
    MTLFXSpatialScaler, MTLFXSpatialScalerBase, MTLFXSpatialScalerColorProcessingMode,
    MTLFXSpatialScalerDescriptor, MTLFXTemporalScaler, MTLFXTemporalScalerBase,
    MTLFXTemporalScalerDescriptor,
};

/// Host window content size (`apps/victory` WIDTH/HEIGHT).
pub const WINDOW: (u32, u32) = (1920, 1080);

/// `VICTORY_METALFX=<scale|check>`: off unless set. `check` keeps live bilinear present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PresentScale {
    Off,
    On { scale: f32 },
    Check { scale: f32 },
}

impl PresentScale {
    pub fn scale(self) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::On { scale } | Self::Check { scale } => Some(scale),
        }
    }

    pub fn live_upscale(self) -> bool {
        matches!(self, Self::On { .. })
    }
}

/// Parse `VICTORY_METALFX` once. Unset / empty / bad value → [`PresentScale::Off`].
pub fn present_scale() -> PresentScale {
    static MODE: OnceLock<PresentScale> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_METALFX") {
        Ok(spec) => parse_present_scale(&spec).unwrap_or_else(|| {
            eprintln!(
                "VIctory: VICTORY_METALFX={spec}: expected 0.5..1.0 or check (off)"
            );
            PresentScale::Off
        }),
        Err(_) => PresentScale::Off,
    })
}

pub fn parse_present_scale(spec: &str) -> Option<PresentScale> {
    let spec = spec.trim();
    if spec.eq_ignore_ascii_case("check") {
        return Some(PresentScale::Check {
            scale: 2.0 / 3.0,
        });
    }
    let scale = spec.parse::<f32>().ok().filter(|s| (0.5..=1.0).contains(s))?;
    Some(PresentScale::On { scale })
}

/// Largest title display mode ≤ `round(window * scale)`, else the rounded size.
pub fn title_output_for_scale(scale: f32) -> (u32, u32) {
    let (ww, wh) = WINDOW;
    let want = (
        ((ww as f32) * scale).round().max(1.0) as u32,
        ((wh as f32) * scale).round().max(1.0) as u32,
    );
    const MODES: [(u32, u32); 5] = [
        (1280, 720),
        (1664, 936),
        (1920, 1080),
        (2560, 1440),
        (3840, 2160),
    ];
    MODES
        .iter()
        .copied()
        .filter(|&(w, h)| w <= want.0 && h <= want.1)
        .max_by_key(|&(w, h)| (w as u64) * (h as u64))
        .unwrap_or(want)
}

/// Per-frame inputs for one temporal upscale.
#[derive(Clone, Copy, Debug)]
pub struct UpscaleParams {
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub render: [u32; 2],
    pub reset: bool,
    pub pre_exposure: f32,
    pub depth_reversed: bool,
    pub auto_exposure: bool,
}

struct Scaler {
    scaler: Retained<ProtocolObject<dyn MTLFXTemporalScaler>>,
    color_fmt: MTLPixelFormat,
    depth_fmt: MTLPixelFormat,
    motion_fmt: MTLPixelFormat,
    output_fmt: MTLPixelFormat,
    input: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
    reactive: bool,
}

// SAFETY: scalers are only touched under `SCALERS`'s mutex (one encode at a time).
unsafe impl Send for Scaler {}
unsafe impl Sync for Scaler {}

static SCALERS: OnceLock<Mutex<HashMap<usize, Scaler>>> = OnceLock::new();

fn table() -> &'static Mutex<HashMap<usize, Scaler>> {
    SCALERS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Whether this device can run MetalFX temporal scaling.
pub fn supported(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    // SAFETY: class method on the system framework.
    unsafe { MTLFXTemporalScalerDescriptor::supportsDevice(device) }
}

/// Builds (or rebuilds) a temporal scaler for `id` from the formats and sizes of the first
/// dispatch. `reactive` enables the optional reactive-mask path (macOS 14.4+).
pub fn ensure(
    id: usize,
    device: &ProtocolObject<dyn MTLDevice>,
    color: MTLPixelFormat,
    depth: MTLPixelFormat,
    motion: MTLPixelFormat,
    output: MTLPixelFormat,
    input: [u32; 2],
    output_size: [u32; 2],
    auto_exposure: bool,
    reactive: bool,
) -> Result<(), String> {
    let mut map = table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = map.get(&id)
        && s.color_fmt == color
        && s.depth_fmt == depth
        && s.motion_fmt == motion
        && s.output_fmt == output
        && s.input == input
        && s.output == output_size
        && s.auto_exposure == auto_exposure
        && s.reactive == reactive
    {
        return Ok(());
    }
    // SAFETY: class constructors and property setters on a fresh descriptor.
    let desc = unsafe { MTLFXTemporalScalerDescriptor::new() };
    unsafe {
        desc.setColorTextureFormat(color);
        desc.setDepthTextureFormat(depth);
        desc.setMotionTextureFormat(motion);
        desc.setOutputTextureFormat(output);
        desc.setInputWidth(input[0] as usize);
        desc.setInputHeight(input[1] as usize);
        desc.setOutputWidth(output_size[0] as usize);
        desc.setOutputHeight(output_size[1] as usize);
        desc.setAutoExposureEnabled(auto_exposure);
        desc.setRequiresSynchronousInitialization(true);
        desc.setInputContentPropertiesEnabled(true);
        let min = MTLFXTemporalScalerDescriptor::supportedInputContentMinScaleForDevice(device);
        let max = MTLFXTemporalScalerDescriptor::supportedInputContentMaxScaleForDevice(device);
        desc.setInputContentMinScale(min);
        desc.setInputContentMaxScale(max);
        if reactive {
            desc.setReactiveMaskTextureEnabled(true);
            // Reactive masks are typically R8; the title's format is applied if present.
            desc.setReactiveMaskTextureFormat(MTLPixelFormat::R8Unorm);
        }
    }
    // SAFETY: creates the effect for this device.
    let scaler = unsafe { desc.newTemporalScalerWithDevice(device) }
        .ok_or_else(|| "MetalFX: newTemporalScalerWithDevice returned nil".to_string())?;
    map.insert(
        id,
        Scaler {
            scaler,
            color_fmt: color,
            depth_fmt: depth,
            motion_fmt: motion,
            output_fmt: output,
            input,
            output: output_size,
            auto_exposure,
            reactive,
        },
    );
    Ok(())
}

pub fn destroy(id: usize) {
    table().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
}

/// Encodes one temporal upscale into `cb`. Textures must match the scaler formats/sizes.
#[allow(clippy::too_many_arguments)]
pub fn encode(
    id: usize,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    color: &ProtocolObject<dyn MTLTexture>,
    depth: &ProtocolObject<dyn MTLTexture>,
    motion: &ProtocolObject<dyn MTLTexture>,
    output: &ProtocolObject<dyn MTLTexture>,
    exposure: Option<&ProtocolObject<dyn MTLTexture>>,
    reactive: Option<&ProtocolObject<dyn MTLTexture>>,
    params: UpscaleParams,
) -> Result<(), String> {
    let map = table().lock().unwrap_or_else(|e| e.into_inner());
    let s = map
        .get(&id)
        .ok_or_else(|| format!("MetalFX: no scaler for context {id:#x}"))?;
    // SAFETY: frame properties and encode on the live scaler; textures outlive the encode.
    unsafe {
        s.scaler.setColorTexture(Some(color));
        s.scaler.setDepthTexture(Some(depth));
        s.scaler.setMotionTexture(Some(motion));
        s.scaler.setOutputTexture(Some(output));
        if !params.auto_exposure {
            s.scaler.setExposureTexture(exposure);
        } else {
            s.scaler.setExposureTexture(None);
        }
        if s.reactive {
            s.scaler.setReactiveMaskTexture(reactive);
        }
        s.scaler.setInputContentWidth(params.render[0] as usize);
        s.scaler.setInputContentHeight(params.render[1] as usize);
        s.scaler.setJitterOffsetX(params.jitter[0]);
        s.scaler.setJitterOffsetY(params.jitter[1]);
        s.scaler.setMotionVectorScaleX(params.motion_scale[0]);
        s.scaler.setMotionVectorScaleY(params.motion_scale[1]);
        s.scaler.setReset(params.reset);
        s.scaler.setPreExposure(params.pre_exposure);
        s.scaler.setDepthReversed(params.depth_reversed);
        s.scaler.encodeToCommandBuffer(cb);
        // Drop retains so the next frame can bind different textures.
        s.scaler.setColorTexture(None);
        s.scaler.setDepthTexture(None);
        s.scaler.setMotionTexture(None);
        s.scaler.setOutputTexture(None);
        s.scaler.setExposureTexture(None);
        if s.reactive {
            s.scaler.setReactiveMaskTexture(None);
        }
    }
    Ok(())
}

/// Present-path spatial scaler (one instance; rebuilt when formats/sizes change).
struct Spatial {
    scaler: Retained<ProtocolObject<dyn MTLFXSpatialScaler>>,
    color_fmt: MTLPixelFormat,
    output_fmt: MTLPixelFormat,
    input: [u32; 2],
    output: [u32; 2],
}

// SAFETY: touched only under `SPATIAL`'s mutex.
unsafe impl Send for Spatial {}
unsafe impl Sync for Spatial {}

static SPATIAL: OnceLock<Mutex<Option<Spatial>>> = OnceLock::new();
static SPATIAL_FAILED: OnceLock<()> = OnceLock::new();

fn spatial_slot() -> &'static Mutex<Option<Spatial>> {
    SPATIAL.get_or_init(|| Mutex::new(None))
}

/// Whether this device can run MetalFX spatial scaling.
pub fn spatial_supported(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    // SAFETY: class method on the system framework.
    unsafe { MTLFXSpatialScalerDescriptor::supportsDevice(device) }
}

/// True after a failed create; present stays on bilinear and does not retry.
pub fn spatial_disabled() -> bool {
    SPATIAL_FAILED.get().is_some()
}

fn mark_spatial_failed(why: &str) {
    if SPATIAL_FAILED.set(()).is_ok() {
        tracing::warn!(error = %why, "VICTORY_METALFX: spatial scaler unavailable; presenting unscaled");
    }
}

/// Builds (or rebuilds) the present spatial scaler. On failure, marks the feature disabled.
pub fn spatial_ensure(
    device: &ProtocolObject<dyn MTLDevice>,
    color: MTLPixelFormat,
    output: MTLPixelFormat,
    input: [u32; 2],
    output_size: [u32; 2],
) -> Result<(), String> {
    if spatial_disabled() {
        return Err("VICTORY_METALFX: spatial scaler previously failed".into());
    }
    if input[0] == 0 || input[1] == 0 || output_size[0] == 0 || output_size[1] == 0 {
        return Err("VICTORY_METALFX: zero size".into());
    }
    if input == output_size {
        return Ok(());
    }
    if !spatial_supported(device) {
        let why = "device does not support MTLFXSpatialScaler".to_string();
        mark_spatial_failed(&why);
        return Err(why);
    }
    {
        let slot = spatial_slot().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = slot.as_ref()
            && s.color_fmt == color
            && s.output_fmt == output
            && s.input == input
            && s.output == output_size
        {
            return Ok(());
        }
    }
    // SAFETY: class constructors and property setters on a fresh descriptor.
    let desc = unsafe { MTLFXSpatialScalerDescriptor::new() };
    unsafe {
        desc.setColorTextureFormat(color);
        desc.setOutputTextureFormat(output);
        desc.setInputWidth(input[0] as usize);
        desc.setInputHeight(input[1] as usize);
        desc.setOutputWidth(output_size[0] as usize);
        desc.setOutputHeight(output_size[1] as usize);
        desc.setColorProcessingMode(MTLFXSpatialScalerColorProcessingMode::Perceptual);
    }
    // SAFETY: creates the effect for this device.
    let scaler = match unsafe { desc.newSpatialScalerWithDevice(device) } {
        Some(s) => s,
        None => {
            let why = "newSpatialScalerWithDevice returned nil".to_string();
            mark_spatial_failed(&why);
            return Err(why);
        }
    };
    let reported = (
        unsafe { scaler.inputWidth() } as u32,
        unsafe { scaler.inputHeight() } as u32,
        unsafe { scaler.outputWidth() } as u32,
        unsafe { scaler.outputHeight() } as u32,
    );
    if reported != (input[0], input[1], output_size[0], output_size[1]) {
        let why = format!(
            "spatial scaler sizes {:?} != configured {:?}→{:?}",
            reported,
            input,
            output_size
        );
        mark_spatial_failed(&why);
        return Err(why);
    }
    *spatial_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(Spatial {
        scaler,
        color_fmt: color,
        output_fmt: output,
        input,
        output: output_size,
    });
    Ok(())
}

/// Usages the live scaler needs on its colour / output textures (`None` if none built).
pub fn spatial_texture_usage() -> Option<(MTLTextureUsage, MTLTextureUsage)> {
    let slot = spatial_slot().lock().unwrap_or_else(|e| e.into_inner());
    let s = slot.as_ref()?;
    // SAFETY: property reads on the live scaler.
    Some(unsafe { (s.scaler.colorTextureUsage(), s.scaler.outputTextureUsage()) })
}

/// Encodes one spatial upscale into `cb`.
pub fn spatial_encode(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    color: &ProtocolObject<dyn MTLTexture>,
    output: &ProtocolObject<dyn MTLTexture>,
) -> Result<(), String> {
    if spatial_disabled() {
        return Err("VICTORY_METALFX: spatial scaler previously failed".into());
    }
    let slot = spatial_slot().lock().unwrap_or_else(|e| e.into_inner());
    let s = slot
        .as_ref()
        .ok_or_else(|| "VICTORY_METALFX: no spatial scaler".to_string())?;
    let iw = color.width() as u32;
    let ih = color.height() as u32;
    // SAFETY: frame properties and encode; textures outlive the encode.
    unsafe {
        s.scaler.setColorTexture(Some(color));
        s.scaler.setOutputTexture(Some(output));
        s.scaler.setInputContentWidth(iw as usize);
        s.scaler.setInputContentHeight(ih as usize);
        s.scaler.encodeToCommandBuffer(cb);
        s.scaler.setColorTexture(None);
        s.scaler.setOutputTexture(None);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;

    #[test]
    fn device_reports_metalfx_support() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        assert!(supported(ProtocolObject::from_ref(&*dev)));
    }

    #[test]
    fn scaler_creates_for_typical_fsr_formats() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let device = ProtocolObject::from_ref(&*dev);
        if !supported(device) {
            return;
        }
        ensure(
            1,
            device,
            MTLPixelFormat::RGBA16Float,
            MTLPixelFormat::Depth32Float,
            MTLPixelFormat::RG16Float,
            MTLPixelFormat::RGBA16Float,
            [1280, 720],
            [1920, 1080],
            true,
            false,
        )
        .unwrap();
        destroy(1);
    }

    #[test]
    fn present_scale_parses() {
        assert_eq!(
            parse_present_scale("0.67"),
            Some(PresentScale::On { scale: 0.67 })
        );
        assert_eq!(
            parse_present_scale("check"),
            Some(PresentScale::Check {
                scale: 2.0 / 3.0
            })
        );
        assert_eq!(parse_present_scale("0.4"), None);
        assert_eq!(parse_present_scale(""), None);
    }

    #[test]
    fn title_output_picks_mode_under_scale() {
        assert_eq!(title_output_for_scale(0.67), (1280, 720));
        assert_eq!(title_output_for_scale(1.0), (1920, 1080));
        assert_eq!(title_output_for_scale(0.5), (960, 540));
    }

    #[test]
    fn spatial_scaler_creates_for_present_formats() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let device = ProtocolObject::from_ref(&*dev);
        if !spatial_supported(device) {
            return;
        }
        spatial_ensure(
            device,
            MTLPixelFormat::RGBA8Unorm,
            MTLPixelFormat::BGRA8Unorm,
            [1280, 720],
            [1920, 1080],
        )
        .expect("spatial scaler for present formats");
        let slot = spatial_slot().lock().unwrap_or_else(|e| e.into_inner());
        let s = slot.as_ref().expect("scaler stored");
        assert_eq!(s.input, [1280, 720]);
        assert_eq!(s.output, [1920, 1080]);
        assert_eq!(unsafe { s.scaler.outputWidth() }, 1920);
        assert_eq!(unsafe { s.scaler.outputHeight() }, 1080);
    }
}
