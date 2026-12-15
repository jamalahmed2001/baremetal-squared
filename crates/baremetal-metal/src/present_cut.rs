//! Hard cuts for frame interpolation at present (`BAREMETAL_PRESENT_INTERPOLATION`, #153): a
//! midpoint between two pictures of different scenes (the intro video, a cutscene's camera cut)
//! is both of them at once, a double image.
//!
//! Each real picture is shrunk on the GPU to a 32 by 18 grid of mean luminances (8 by 8 taps a
//! cell). The mean absolute difference of two grids is the metric: 0 for the same picture, a few
//! hundredths for a pan of 48 pixels at 1080p, tenths for another scene (`present_cut_tests`).
//! Above [`CUT`] the same command buffer copies the real picture over the generated one, by an
//! indirect draw that has no vertices when there is no cut, so the picture shown first is the real
//! one and the CPU never waits. The CPU reads the difference a frame later, counts the cut and
//! drops MetalFX's history for the next encode ([`crate::present_pair::PresentPair::cut`]).
//! Cost: two tiny dispatches and an empty draw a frame.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The grid: 16 by 9 like the pictures, cells of 60 pixels at 1080p.
const CELLS: [usize; 2] = [32, 18];

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant uint CW = 32, CH = 18, TAPS = 8;
kernel void cut_luma(texture2d<float, access::read> t [[texture(0)]],
                     device float *luma [[buffer(0)]],
                     uint2 cell [[thread_position_in_grid]]) {
    if (cell.x >= CW || cell.y >= CH) return;
    float2 size = float2(t.get_width(), t.get_height());
    float sum = 0.0;
    for (uint j = 0; j < TAPS; j++) {
        for (uint i = 0; i < TAPS; i++) {
            float2 p = (float2(cell) + (float2(i, j) + 0.5) / float(TAPS)) / float2(CW, CH) * size;
            float3 c = t.read(uint2(p)).rgb;
            sum += clamp(dot(c, float3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        }
    }
    luma[cell.y * CW + cell.x] = sum / float(TAPS * TAPS);
}
struct Args { uint vertex_count; uint instance_count; uint vertex_start; uint base_instance; };
kernel void cut_compare(device const float *now [[buffer(0)]],
                        device const float *before [[buffer(1)]],
                        device float *diff [[buffer(2)]],
                        device Args *args [[buffer(3)]],
                        constant float &threshold [[buffer(4)]],
                        uint id [[thread_position_in_grid]]) {
    if (id != 0) return;
    float sum = 0.0;
    for (uint i = 0; i < CW * CH; i++) sum += abs(now[i] - before[i]);
    float d = sum / float(CW * CH);
    *diff = d;
    *args = Args { d > threshold ? 3u : 0u, 1u, 0u, 0u };
}
struct Out { float4 position [[position]]; float2 uv; };
vertex Out cut_vertex(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}
fragment float4 cut_fragment(Out in [[stage_in]], texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge);
    return t.sample(s, in.uv);
}
"#;

/// The GPU side of the cut detection of one surface.
pub(crate) struct CutDetector {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    luma_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    compare_pipe: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The hold's copy, made for the output's format.
    copy: Option<(MTLPixelFormat, Retained<ProtocolObject<dyn MTLRenderPipelineState>>)>,
    /// The grid of each picture slot (the interpolator's two pictures).
    luma: [Buffer; 2],
    /// The difference found at the frame of each slot, read by the CPU a frame later.
    diff: [Buffer; 2],
    /// The indirect draw of the hold: three vertices at a cut, none otherwise.
    args: Buffer,
}

impl CutDetector {
    pub(crate) fn new(dev: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let library = dev
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let compute = |name: &str| {
            let f = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("no {name}"))?;
            dev.newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| e.localizedDescription().to_string())
        };
        let shared = MTLResourceOptions::StorageModeShared;
        let buffer = |len: usize| {
            dev.newBufferWithLength_options(len, shared)
                .ok_or("no cut buffer")
        };
        let grid = CELLS[0] * CELLS[1] * 4;
        Ok(Self {
            luma_pipe: compute("cut_luma")?,
            compare_pipe: compute("cut_compare")?,
            library,
            copy: None,
            luma: [buffer(grid)?, buffer(grid)?],
            diff: [buffer(4)?, buffer(4)?],
            args: buffer(16)?,
        })
    }

    /// Encodes the grid of `picture` into slot `slot` (0 or 1).
    pub(crate) fn luma(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        picture: &ProtocolObject<dyn MTLTexture>,
        slot: usize,
    ) -> Option<()> {
        let e = cb.computeCommandEncoder()?;
        e.setComputePipelineState(&self.luma_pipe);
        // SAFETY: the kernel's texture 0 and buffer 0 (a grid of floats).
        unsafe {
            e.setTexture_atIndex(Some(picture), 0);
            e.setBuffer_offset_atIndex(Some(&self.luma[slot]), 0, 0);
        }
        let size = |w, h| MTLSize {
            width: w,
            height: h,
            depth: 1,
        };
        e.dispatchThreads_threadsPerThreadgroup(size(CELLS[0], CELLS[1]), size(32, 1));
        e.endEncoding();
        Some(())
    }

    /// Encodes the difference of slot `slot`'s grid from the other one's, and the hold's draw.
    pub(crate) fn compare(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>, slot: usize) -> Option<()> {
        let e = cb.computeCommandEncoder()?;
        e.setComputePipelineState(&self.compare_pipe);
        let threshold = crate::present_pair::CUT;
        // SAFETY: the kernel's buffers 0 to 3 and its constant threshold (4 bytes).
        unsafe {
            e.setBuffer_offset_atIndex(Some(&self.luma[slot]), 0, 0);
            e.setBuffer_offset_atIndex(Some(&self.luma[slot ^ 1]), 0, 1);
            e.setBuffer_offset_atIndex(Some(&self.diff[slot]), 0, 2);
            e.setBuffer_offset_atIndex(Some(&self.args), 0, 3);
            e.setBytes_length_atIndex(NonNull::from(&threshold).cast(), 4, 4);
        }
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        e.dispatchThreads_threadsPerThreadgroup(one, one);
        e.endEncoding();
        Some(())
    }

    /// Encodes the copy of `picture` over `output` (a render target of the same size) that draws
    /// only when the last [`Self::compare`] found a cut.
    pub(crate) fn hold(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        picture: &ProtocolObject<dyn MTLTexture>,
        output: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<(), String> {
        let format = output.pixelFormat();
        let pipe = match &self.copy {
            Some((f, p)) if *f == format => p.clone(),
            _ => {
                let p = self.copy_pipeline(&cb.device(), format)?;
                self.copy = Some((format, p.clone()));
                p
            }
        };
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: colour attachment 0 always exists.
        let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        a.setTexture(Some(output));
        a.setLoadAction(MTLLoadAction::Load);
        a.setStoreAction(MTLStoreAction::Store);
        let e = cb
            .renderCommandEncoderWithDescriptor(&pass)
            .ok_or("no render encoder")?;
        e.setRenderPipelineState(&pipe);
        // SAFETY: the fragment's texture 0; the args buffer holds one draw's four counts.
        unsafe {
            e.setFragmentTexture_atIndex(Some(picture), 0);
            e.drawPrimitives_indirectBuffer_indirectBufferOffset(
                MTLPrimitiveType::Triangle,
                &self.args,
                0,
            );
        }
        e.endEncoding();
        Ok(())
    }

    fn copy_pipeline(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
        format: MTLPixelFormat,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        let d = MTLRenderPipelineDescriptor::new();
        let f = |n: &str| self.library.newFunctionWithName(&NSString::from_str(n));
        d.setVertexFunction(f("cut_vertex").as_deref());
        d.setFragmentFunction(f("cut_fragment").as_deref());
        // SAFETY: colour attachment 0 always exists.
        unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(format);
        dev.newRenderPipelineStateWithDescriptor_error(&d)
            .map_err(|e| e.localizedDescription().to_string())
    }

    /// The difference found at slot `slot`'s last compare; read once its command buffer is done.
    pub(crate) fn diff(&self, slot: usize) -> f32 {
        // SAFETY: a shared buffer of one float the completed compare wrote.
        unsafe { self.diff[slot].contents().cast::<f32>().read() }
    }
}

#[cfg(test)]
#[path = "present_cut_tests.rs"]
mod tests;
