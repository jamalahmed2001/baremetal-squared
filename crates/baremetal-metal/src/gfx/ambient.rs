use super::*;
use objc2_foundation::NSString;
use std::rc::Rc;

type State = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type RawTexture = Retained<ProtocolObject<dyn MTLTexture>>;

const CELLS: usize = 64 * 36;
const POINTS: usize = 160 * 90;
/// Cap on the constant fallback ambient intensity when sky tracking is requested (`sky_gain > 0`)
/// but no sky texture has been captured yet, preventing a flat `0.6` exposure blowout.
const SKY_ABSENT_MAX_LEVEL: f32 = 0.25;
#[path = "ambient_shader.rs"]
mod shader;
use shader::SOURCE;

#[derive(Default)]
pub(crate) struct Ambient {
    sky: Option<RawTexture>,
    dummy: Option<RawTexture>,
    estimate: Option<(RawBuffer, RawBuffer)>,
    libraries: [Option<Result<Library, String>>; 2],
    pipelines: std::collections::HashMap<(&'static str, bool), Result<State, String>>,
    reported: std::collections::HashSet<(&'static str, bool)>,
    refused: std::collections::HashSet<&'static str>,
    sky_missing_warned: bool,
}

const PRECOMPILE_PIPELINES: [(&str, bool); 13] = [
    ("scale_alpha_light", false),
    ("keep_radiance", false),
    ("update_mean", false),
    ("place_cells", false),
    ("place_cells", true),
    ("gather_light", false),
    ("gather_light", true),
    ("raise_light", false),
    ("raise_light", true),
    ("bound_air", false),
    ("hold_reflections", false),
    ("constant_light", false),
    ("constant_light", true),
];

fn compile_ambient_library(
    dev: &ProtocolObject<dyn MTLDevice>,
    depth: bool,
) -> Result<Library, String> {
    let source = NSString::from_str(&format!(
        "#define AMBIENT_DEPTH {}\n{SOURCE}",
        u8::from(depth)
    ));
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    dev.newLibraryWithSource_options_error(&source, Some(&options))
        .map_err(|e| e.localizedDescription().to_string())
}

fn compile_ambient_pipeline(
    dev: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &'static str,
) -> Result<State, String> {
    let function = library
        .newFunctionWithName(&NSString::from_str(name))
        .ok_or_else(|| format!("missing ambient kernel {name}"))?;
    dev.newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| e.localizedDescription().to_string())
}

type CachedAmbient = (
    [Result<Library, String>; 2],
    std::collections::HashMap<(&'static str, bool), Result<State, String>>,
);

impl Ambient {
    /// Pre-compiles both `AMBIENT_DEPTH` MSL libraries and all ambient compute pipelines
    /// eagerly during `Metal::new()` (cached per `MTLDevice::registryID()` so repeated
    /// `Metal::new()` calls in tests pay the compile once).
    pub(crate) fn precompile(dev: &ProtocolObject<dyn MTLDevice>) -> Self {
        use std::sync::Mutex;
        static CACHE: Mutex<Option<std::collections::HashMap<u64, crate::archive::Sendable<CachedAmbient>>>> =
            Mutex::new(None);
        let reg_id = dev.registryID();
        let (libraries, pipelines) = {
            let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
            let map = guard.get_or_insert_with(Default::default);
            if let Some(cached) = map.get(&reg_id) {
                (cached.0.0.clone(), cached.0.1.clone())
            } else {
                drop(guard);
                let lib0 = compile_ambient_library(dev, false);
                let lib1 = compile_ambient_library(dev, true);
                let libs = [lib0, lib1];
                let mut pipes = std::collections::HashMap::with_capacity(PRECOMPILE_PIPELINES.len());
                for &(name, depth) in &PRECOMPILE_PIPELINES {
                    let res = match &libs[usize::from(depth)] {
                        Ok(lib) => compile_ambient_pipeline(dev, lib, name),
                        Err(e) => Err(e.clone()),
                    };
                    pipes.insert((name, depth), res);
                }
                let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
                let map = guard.get_or_insert_with(Default::default);
                map.insert(reg_id, crate::archive::Sendable((libs.clone(), pipes.clone())));
                (libs, pipes)
            }
        };
        let [lib0, lib1] = libraries;
        Self {
            libraries: [Some(lib0), Some(lib1)],
            pipelines,
            ..Default::default()
        }
    }

    pub(super) fn note_refused(&mut self, stage: AmbientStage, error: &str) {
        if self.refused.insert(stage.label()) {
            tracing::warn!(stage = stage.label(), %error, "native ambient pass skipped");
        }
    }

    fn pipeline(
        &mut self,
        metal: &Metal,
        name: &'static str,
        depth: bool,
    ) -> Result<State, String> {
        let library = &mut self.libraries[usize::from(depth)];
        let library = library
            .get_or_insert_with(|| compile_ambient_library(&metal.dev, depth))
            .as_ref()
            .map_err(Clone::clone)?;
        self.pipelines
            .entry((name, depth))
            .or_insert_with(|| compile_ambient_pipeline(&metal.dev, library, name))
            .clone()
    }

    fn dummy(&mut self, metal: &Metal) -> Result<RawTexture, String> {
        if let Some(texture) = &self.dummy {
            return Ok(texture.clone());
        }
        // The kernels skip these reads when the corresponding input is absent.
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Float,
                1,
                1,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        let texture = metal
            .dev
            .newTextureWithDescriptor(&desc)
            .ok_or("no ambient dummy texture")?;
        self.dummy = Some(texture.clone());
        Ok(texture)
    }

    fn buffers(&mut self, metal: &Metal) -> Result<&(RawBuffer, RawBuffer), String> {
        if self.estimate.is_none() {
            let zeroed = |vectors: usize| {
                let bytes = vec![0u8; vectors * 16];
                // SAFETY: Metal copies all bytes before returning.
                unsafe {
                    metal.dev.newBufferWithBytes_length_options(
                        NonNull::from(bytes.as_slice()).cast(),
                        bytes.len(),
                        MTLResourceOptions::StorageModeShared
                            | MTLResourceOptions::HazardTrackingModeUntracked,
                    )
                }
                .ok_or("no ambient estimate buffer")
            };
            // Radiance, slow mean, cell positions, floor, and one point-validity vector.
            self.estimate = Some((zeroed(2 * CELLS + 3)?, zeroed(3 * POINTS)?));
        }
        Ok(self.estimate.as_ref().unwrap())
    }
}

fn sky_slice(image: &Texture) -> Result<RawTexture, String> {
    let texture = &image.tex;
    if texture.pixelFormat() != MTLPixelFormat::RGBA16Float {
        return Err("ambient sky is not RGBA16Float".into());
    }
    match texture.textureType() {
        MTLTextureType::Type2D => Ok(texture.clone()),
        MTLTextureType::Type2DArray => {
            // SAFETY: the first mip and array slice are inside the texture.
            unsafe {
                texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                    texture.pixelFormat(),
                    MTLTextureType::Type2D,
                    NSRange::new(0, 1),
                    NSRange::new(0, 1),
                )
            }
            .ok_or("no first slice of the ambient sky".into())
        }
        _ => Err("ambient sky is not a 2D image".into()),
    }
}

fn pass_image(stage: AmbientStage, image: &Texture) -> Result<RawTexture, String> {
    let texture = &image.tex;
    let format = texture.pixelFormat();
    match stage {
        AmbientStage::Keep
            if texture.textureType() == MTLTextureType::Type2D
                && format == MTLPixelFormat::RG11B10Float =>
        {
            return Ok(texture.clone());
        }
        AmbientStage::Air | AmbientStage::Alpha
            if texture.textureType() == MTLTextureType::Type3D
                && format == MTLPixelFormat::RG11B10Float => {}
        AmbientStage::Raise | AmbientStage::Hold
            if texture.textureType() == MTLTextureType::Type2D
                && matches!(
                    format,
                    MTLPixelFormat::R32Uint
                        | MTLPixelFormat::RGB9E5Float
                        | MTLPixelFormat::R32Float
                ) => {}
        _ => {
            return Err(format!(
                "ambient {} cannot use {:?} {:?}",
                stage.label(),
                texture.textureType(),
                format
            ));
        }
    }
    if !texture.usage().contains(MTLTextureUsage::ShaderWrite) {
        return Err(format!(
            "ambient {} requires a writable texture",
            stage.label()
        ));
    }
    if format == MTLPixelFormat::R32Uint {
        return Ok(texture.clone());
    }
    texture
        .newTextureViewWithPixelFormat(MTLPixelFormat::R32Uint)
        .ok_or("no R32Uint view for ambient output".into())
}

/// Thread-safe, pre-resolved ambient pass ready to encode on any Metal encode worker.
pub(super) struct PreparedAmbient {
    label: &'static str,
    data: Vec<u32>,
    buffers: Option<(
        crate::encode_parallel::SendObj<dyn MTLBuffer>,
        crate::encode_parallel::SendObj<dyn MTLBuffer>,
    )>,
    image: crate::encode_parallel::SendObj<dyn MTLTexture>,
    depth: crate::encode_parallel::SendObj<dyn MTLTexture>,
    sky: crate::encode_parallel::SendObj<dyn MTLTexture>,
    steps: Vec<(
        crate::encode_parallel::SendObj<dyn MTLComputePipelineState>,
        [usize; 3],
        [usize; 3],
    )>,
}

impl PreparedAmbient {
    pub(super) fn encode(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        order: Option<&Order<'_>>,
        timed: Option<&MTLComputePassDescriptor>,
    ) -> Result<(), String> {
        let encoder = match timed {
            Some(d) => cb.computeCommandEncoderWithDescriptor(d),
            None => cb.computeCommandEncoder(),
        }
        .ok_or("no ambient compute encoder")?;
        encoder.setLabel(Some(&NSString::from_str(self.label)));
        if let Some(order) = order {
            order.wait_compute(&encoder);
        }
        // SAFETY: Metal copies the inline constants; textures and buffers are retained in `self`.
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::from(self.data.as_slice()).cast(),
                size_of_val(self.data.as_slice()),
                0,
            );
            if let Some((cells, points)) = &self.buffers {
                encoder.setBuffer_offset_atIndex(Some(&*cells.0), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(&*points.0), 0, 2);
            }
            encoder.setTexture_atIndex(Some(&*self.image.0), 0);
            encoder.setTexture_atIndex(Some(&*self.depth.0), 1);
            encoder.setTexture_atIndex(Some(&*self.sky.0), 2);
        }
        for (i, (pipeline, grid, group)) in self.steps.iter().enumerate() {
            if i != 0 {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            encoder.setComputePipelineState(&*pipeline.0);
            encoder.dispatchThreads_threadsPerThreadgroup(size(*grid), size(*group));
        }
        if let Some(order) = order {
            order.update_compute(&encoder);
        }
        encoder.endEncoding();
        Ok(())
    }
}

impl Metal {
    pub(super) fn prepare_ambient(
        &self,
        pass: &AmbientPass<Rc<Texture>>,
    ) -> Result<Option<PreparedAmbient>, String> {
        let mut ambient = self.ambient.borrow_mut();
        if matches!(pass.stage, AmbientStage::Sky) {
            ambient.sky = Some(sky_slice(&pass.image)?);
            if ambient.reported.insert((pass.stage.label(), false)) {
                tracing::info!(stage = pass.stage.label(), "native ambient pass encoded");
            }
            return Ok(None);
        }
        let image = pass_image(pass.stage, &pass.image)?;
        let grid = [image.width(), image.height(), image.depth()];
        let dims = [grid[0] as u32, grid[1] as u32];
        let depth_source = pass.depth.as_ref().map(|t| &t.tex);
        let depth = depth_source.filter(|d| {
            d.textureType() == MTLTextureType::Type2D
                && [d.width(), d.height()] == [grid[0], grid[1]]
                && matches!(
                    d.pixelFormat(),
                    MTLPixelFormat::R32Float
                        | MTLPixelFormat::Depth32Float
                        | MTLPixelFormat::Depth32Float_Stencil8
                )
        });
        let is_depth = depth.is_some_and(|d| super::is_depth(d.pixelFormat()));
        let sky = ambient.sky.clone();

        type Step = (&'static str, [usize; 3], [usize; 3]);
        let steps: &[Step] = match pass.stage {
            AmbientStage::Sky => unreachable!(),
            AmbientStage::Keep => &[
                ("keep_radiance", [64, 36, 1], [8, 4, 1]),
                ("update_mean", [1, 1, 1], [1, 1, 1]),
            ],
            AmbientStage::Raise | AmbientStage::Hold
                if matches!(pass.constants, AmbientConstants::Constant(_)) =>
            {
                &[("constant_light", grid, [8, 8, 1])]
            }
            AmbientStage::Raise if depth.is_some() && pass.gather => &[
                ("place_cells", [64, 36, 1], [8, 4, 1]),
                ("gather_light", [160, 96, 1], [8, 8, 1]),
                ("raise_light", grid, [8, 8, 1]),
            ],
            AmbientStage::Raise => &[("raise_light", grid, [8, 8, 1])],
            AmbientStage::Air => &[("bound_air", grid, [8, 8, 2])],
            AmbientStage::Alpha => &[("scale_alpha_light", grid, [8, 8, 2])],
            AmbientStage::Hold => &[("hold_reflections", grid, [8, 8, 1])],
        };
        let pipelines = steps
            .iter()
            .map(|&(name, _, _)| {
                let reads_depth = matches!(
                    name,
                    "place_cells" | "gather_light" | "raise_light" | "constant_light"
                );
                ambient.pipeline(self, name, is_depth && reads_depth)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let dummy = ambient.dummy(self)?;
        let mut constants = pass.constants;
        let mut sky_missing_gain = 0.0f32;
        let data: Vec<u32> = match &mut constants {
            AmbientConstants::VolumeScale(words) => words.to_vec(),
            AmbientConstants::Estimate(words) => {
                words[7..9].copy_from_slice(&dims);
                words[9] = u32::from(depth.is_none());
                words[11] = grid[2] as u32;
                if let Some(sky) = &sky {
                    words[26..28].copy_from_slice(&[sky.width() as u32, sky.height() as u32]);
                } else {
                    let sky_gain = f32::from_bits(words[20]);
                    if sky_gain > 0.0 {
                        sky_missing_gain = sky_gain;
                        for word in &mut words[23..26] {
                            *word = f32::from_bits(*word).min(SKY_ABSENT_MAX_LEVEL).to_bits();
                        }
                    }
                    words[20] = 0;
                }
                words.to_vec()
            }
            AmbientConstants::Constant(words) => {
                words[13..15].copy_from_slice(&dims);
                if depth.is_none() {
                    words[4] = 0;
                }
                if let Some(sky) = &sky {
                    words[15..17].copy_from_slice(&[sky.width() as u32, sky.height() as u32]);
                } else {
                    let sky_gain = f32::from_bits(words[8]);
                    if sky_gain > 0.0 {
                        sky_missing_gain = sky_gain;
                        words[0] = f32::from_bits(words[0]).min(SKY_ABSENT_MAX_LEVEL).to_bits();
                    }
                    words[8] = 0;
                }
                words.to_vec()
            }
        };
        if matches!(pass.stage, AmbientStage::Raise)
            && sky_missing_gain > 0.0
            && !ambient.sky_missing_warned
        {
            ambient.sky_missing_warned = true;
            tracing::warn!(
                stage = pass.stage.label(),
                sky_gain = sky_missing_gain,
                fallback_max_level = SKY_ABSENT_MAX_LEVEL,
                "native ambient sky texture missing while sky_gain > 0; clamping constant fallback"
            );
        }
        let buffers = if matches!(pass.constants, AmbientConstants::Estimate(_)) {
            let (c, p) = ambient.buffers(self)?;
            Some((
                crate::encode_parallel::SendObj(c.retain()),
                crate::encode_parallel::SendObj(p.retain()),
            ))
        } else {
            None
        };
        if ambient
            .reported
            .insert((pass.stage.label(), depth.is_some()))
        {
            tracing::info!(
                stage = pass.stage.label(),
                ?grid,
                depth = depth.is_some(),
                input_depth = ?depth_source.map(|t| (t.width(), t.height(), t.textureType(), t.pixelFormat())),
                "native ambient pass encoded"
            );
        }
        let depth_tex = depth.map(|d| d.retain()).unwrap_or_else(|| dummy.clone());
        let sky_tex = sky.unwrap_or(dummy);
        let prepared_steps = steps
            .iter()
            .zip(pipelines)
            .map(|(&(_, g, grp), p)| (crate::encode_parallel::SendObj(p), g, grp))
            .collect();
        Ok(Some(PreparedAmbient {
            label: pass.stage.label(),
            data,
            buffers,
            image: crate::encode_parallel::SendObj(image),
            depth: crate::encode_parallel::SendObj(depth_tex),
            sky: crate::encode_parallel::SendObj(sky_tex),
            steps: prepared_steps,
        }))
    }

    pub(super) fn encode_ambient(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &AmbientPass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) -> Result<(), String> {
        if let Some(prepared) = self.prepare_ambient(pass)? {
            let timed = self.samples.borrow_mut().as_mut().and_then(|s| {
                s.compute(
                    crate::pass_timing::key("ambient", prepared.label, prepared.steps.len(), &[]),
                    MTLDispatchType::Serial,
                )
            });
            prepared.encode(cb, order, timed.as_deref())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(metal: &Metal, format: Format, dim: TexDim) -> Rc<Texture> {
        let mut desc = TextureDesc::d2(format, 8, 8);
        desc.dim = dim;
        desc.depth_or_layers = if dim == TexDim::D2 { 1 } else { 2 };
        desc.unordered_access = !format.is_depth();
        desc.render_target = format.is_depth();
        Rc::new(
            metal
                .create_texture(&desc)
                .expect("ambient fixture texture"),
        )
    }

    fn packed_pixel(metal: &Metal, texture: &Texture) -> u32 {
        let mut bytes = vec![0; 8 * 8 * texture.tex.depth() * 4];
        metal.read_texture(texture, 0, 0, &mut bytes, 8 * 4, 8 * 8 * 4);
        u32::from_le_bytes(bytes[..4].try_into().unwrap())
    }

    fn unpack(pixel: u32) -> [f32; 3] {
        let scale = 2.0f32.powi((pixel >> 27) as i32 - 24);
        [0, 9, 18].map(|shift| ((pixel >> shift) & 511) as f32 * scale)
    }

    #[test]
    fn alpha_light_scales_and_clears_the_entire_volume() {
        let metal = Metal::new().unwrap();
        let image = texture(&metal, Format::Rg11b10Float, TexDim::D3);
        let white = 0x781e03c0u32.to_le_bytes();
        metal.upload_texture(&image, 0, 0, &white.repeat(8 * 8 * 2), 32, 256);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        for (serial, scale, expected) in [(1, 0.25f32, 0x681a0340u32), (2, 0.0f32, 0)] {
            let pass = AmbientPass {
                stage: AmbientStage::Alpha,
                image: image.clone(),
                depth: None,
                constants: AmbientConstants::VolumeScale([scale.to_bits()]),
                gather: false,
            };
            metal.submit_passes(&queue, &PassSubmission {
                waits: &[],
                passes: &[Pass::Ambient(&pass)],
                signals: &[(&fence, serial)],
            }).unwrap();
            assert!(metal.wait(&fence, serial, 5_000));
            let mut bytes = vec![0; 8 * 8 * 2 * 4];
            metal.read_texture(&image, 0, 0, &mut bytes, 32, 256);
            assert_eq!(bytes, expected.to_le_bytes().repeat(8 * 8 * 2));
        }
    }

    #[test]
    fn ambient_estimate_applies_floor_air_and_reflections_in_gpu_order() {
        let metal = Metal::new().unwrap().with_residency_sets(true);
        let radiance = texture(&metal, Format::Rg11b10Float, TexDim::D2);
        let light = texture(&metal, Format::Rgb9e5Float, TexDim::D2);
        let air = texture(&metal, Format::Rg11b10Float, TexDim::D3);
        let reflection = texture(&metal, Format::R32Uint, TexDim::D2);
        let depth = texture(&metal, Format::R32Float, TexDim::D2);
        metal.upload_texture(&radiance, 0, 0, &[0; 8 * 8 * 4], 32, 0);
        metal.upload_texture(&light, 0, 0, &[0; 8 * 8 * 4], 32, 0);
        metal.upload_texture(&reflection, 0, 0, &[0; 8 * 8 * 4], 32, 0);
        metal.upload_texture(&depth, 0, 0, &0.5f32.to_le_bytes().repeat(8 * 8), 32, 0);
        // All channels encode 1.0.
        let white = 0x781e03c0u32.to_le_bytes();
        metal.upload_texture(&air, 0, 0, &white.repeat(8 * 8 * 2), 32, 256);

        let mut words = [0; 29];
        for (index, value) in [
            (0, 1.0f32),
            (2, 0.6),
            (3, 0.1),
            (4, 0.45),
            (5, 0.04),
            (10, 1.5),
            (15, 0.5),
            (16, 0.2),
            (17, 1.2),
            (18, 0.2),
            (19, 2.5),
            (23, 0.0625),
            (24, 0.0625),
            (25, 0.0625),
            (28, 0.25),
        ] {
            words[index] = value.to_bits();
        }
        let pass = |stage, image, depth| AmbientPass {
            stage,
            image,
            depth,
            constants: AmbientConstants::Estimate(words),
            gather: true,
        };
        let keep = pass(AmbientStage::Keep, radiance, None);
        let raise = pass(AmbientStage::Raise, light.clone(), Some(depth));
        let bound = pass(AmbientStage::Air, air.clone(), None);
        let hold = pass(AmbientStage::Hold, reflection.clone(), None);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    waits: &[],
                    passes: &[
                        Pass::Ambient(&raise),
                        Pass::Ambient(&keep),
                        Pass::Ambient(&raise),
                        Pass::Ambient(&bound),
                        Pass::Ambient(&hold),
                    ],
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 5000));
        assert_eq!(unpack(packed_pixel(&metal, &light)), [0.0625; 3]);
        assert_eq!(unpack(packed_pixel(&metal, &reflection)), [0.015625; 3]);
        // 0.09375: exponent 11, mantissa 32/16 for the 6-/5-bit channels.
        assert_eq!(packed_pixel(&metal, &air), 0x5c1702e0);
    }

    #[test]
    fn ambient_constant_uses_first_sky_slice_and_supports_a_depth_attachment() {
        let metal = Metal::new().unwrap().with_residency_sets(false);
        let sky = texture(&metal, Format::Rgba16Float, TexDim::D2Array);
        let light = texture(&metal, Format::R32Uint, TexDim::D2);
        let depth = texture(&metal, Format::D32FloatS8, TexDim::D2);
        // Half precision 1.0 in each channel of the first slice.
        metal.upload_texture(
            &sky,
            0,
            0,
            &0x3c00u16.to_le_bytes().repeat(8 * 8 * 4),
            64,
            0,
        );
        metal.upload_texture(&sky, 0, 1, &[0; 8 * 8 * 8], 64, 0);
        let mut words = [0; 17];
        words[4..8].copy_from_slice(&[1.0f32, 0.6, 0.1, 0.45].map(f32::to_bits));
        words[8] = 0.25f32.to_bits();
        words[12] = 1.0f32.to_bits();
        let marker = AmbientPass {
            stage: AmbientStage::Sky,
            image: sky,
            depth: None,
            constants: AmbientConstants::Constant(words),
            gather: false,
        };
        let clear_depth = Pass::Render(RenderPass {
            color: vec![],
            depth: Some(DepthTarget {
                texture: depth.as_ref(),
                clear: Some(0.5),
                clear_stencil: None,
            }),
            draws: vec![],
            barrier_before: false,
            discard_color_mask: 0,
            discard_depth: false,
        });
        let raise = AmbientPass {
            stage: AmbientStage::Raise,
            image: light.clone(),
            depth: Some(depth.clone()),
            constants: AmbientConstants::Constant(words),
            gather: false,
        };
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    waits: &[],
                    passes: &[clear_depth, Pass::Ambient(&marker), Pass::Ambient(&raise)],
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 5000));
        assert_eq!(unpack(packed_pixel(&metal, &light)), [0.25; 3]);
    }

    /// `BAREMETAL_AMBIENT_KEEP=1` (held below 0): the constant pass keeps the title's own light
    /// where it is brighter than the stand-in, and lifts it to the stand-in where it is darker;
    /// without it the stand-in replaces the light.
    #[test]
    fn ambient_constant_keep_is_a_floor_under_the_title_light() {
        let metal = Metal::new().unwrap().with_residency_sets(false);
        // Shared-exponent words: 256 in each 9-bit mantissa, exponent 16 is 1.0, 12 is 0.0625.
        let packed = |exponent: u32| exponent << 27 | 256 << 18 | 256 << 9 | 256;
        let run = |title: u32, held: f32| {
            let light = texture(&metal, Format::R32Uint, TexDim::D2);
            metal.upload_texture(&light, 0, 0, &title.to_le_bytes().repeat(8 * 8), 8 * 4, 0);
            let mut words = [0; 17];
            // Level 0.25 of a white tint, not shaded, not following the sky.
            words[..4].copy_from_slice(&[0.25f32, 1.0, 1.0, 1.0].map(f32::to_bits));
            words[10] = held.to_bits();
            words[12] = 1.0f32.to_bits();
            words[13..15].copy_from_slice(&[8, 8]);
            let raise = AmbientPass {
                stage: AmbientStage::Raise,
                image: light.clone(),
                depth: None,
                constants: AmbientConstants::Constant(words),
                gather: false,
            };
            let queue = metal.create_queue().unwrap();
            let fence = metal.create_fence(0).unwrap();
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Ambient(&raise)],
                        signals: &[(&fence, 1)],
                    },
                )
                .unwrap();
            assert!(metal.wait(&fence, 1, 5000));
            unpack(packed_pixel(&metal, &light))
        };
        assert_eq!(run(packed(16), -1.0), [1.0; 3], "brighter title light kept");
        assert_eq!(
            run(packed(12), -1.0),
            [0.25; 3],
            "darker title light lifted to the floor"
        );
        assert_eq!(
            run(packed(16), 0.0),
            [0.25; 3],
            "without keep the stand-in replaces it"
        );
        // Cap 2 (held -3): 1.0 is scaled to 2 x 0.25.
        assert_eq!(
            run(packed(16), -3.0),
            [0.5; 3],
            "kept light capped at twice the stand-in"
        );
    }

    #[test]
    fn ambient_pipelines_are_precompiled_in_metal_new() {
        let metal = Metal::new().unwrap();
        let ambient = metal.ambient.borrow();
        assert!(ambient.libraries[0].as_ref().is_some_and(Result::is_ok));
        assert!(ambient.libraries[1].as_ref().is_some_and(Result::is_ok));
        for &(name, depth) in &PRECOMPILE_PIPELINES {
            assert!(
                ambient.pipelines.get(&(name, depth)).is_some_and(Result::is_ok),
                "ambient pipeline ({name}, depth={depth}) was not precompiled"
            );
        }
    }

    #[test]
    fn ambient_sky_absent_fallback_clamps_level_and_marks_warning_once() {
        let metal = Metal::new().unwrap().with_residency_sets(false);
        let light = texture(&metal, Format::R32Uint, TexDim::D2);
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();

        let submit_constant = |serial: u64, level: f32, sky_gain: f32| {
            let mut words = [0; 17];
            words[..4].copy_from_slice(&[level, 1.0, 1.0, 1.0].map(f32::to_bits));
            words[8] = sky_gain.to_bits();
            words[12] = 1.0f32.to_bits();
            let raise = AmbientPass {
                stage: AmbientStage::Raise,
                image: light.clone(),
                depth: None,
                constants: AmbientConstants::Constant(words),
                gather: false,
            };
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[Pass::Ambient(&raise)],
                        signals: &[(&fence, serial)],
                    },
                )
                .unwrap();
            assert!(metal.wait(&fence, serial, 5000));
            unpack(packed_pixel(&metal, &light))
        };

        // Explicit sky-off (gain == 0): keeps requested level and does not warn.
        assert_eq!(submit_constant(1, 0.5, 0.0), [0.5; 3]);
        assert!(!metal.ambient.borrow().sky_missing_warned);

        // Sky requested (gain > 0) while sky is absent: clamps 0.6 down to SKY_ABSENT_MAX_LEVEL
        // and latches the one-shot warning flag.
        assert_eq!(submit_constant(2, 0.6, 0.36), [SKY_ABSENT_MAX_LEVEL; 3]);
        assert!(metal.ambient.borrow().sky_missing_warned);

        // Lower explicit level stays lower rather than being raised.
        assert_eq!(submit_constant(3, 0.125, 0.36), [0.125; 3]);
        assert!(metal.ambient.borrow().sky_missing_warned);
    }

    #[test]
    fn ambient_estimate_sky_absent_fallback_clamps_floor_and_marks_warning() {
        let metal = Metal::new().unwrap().with_residency_sets(false);
        let radiance = texture(&metal, Format::Rg11b10Float, TexDim::D2);
        let light = texture(&metal, Format::Rgb9e5Float, TexDim::D2);
        metal.upload_texture(&radiance, 0, 0, &[0; 8 * 8 * 4], 32, 0);
        metal.upload_texture(&light, 0, 0, &[0; 8 * 8 * 4], 32, 0);

        let mut words = [0; 29];
        for (index, value) in [
            (0, 1.0f32),
            (5, 0.04),
            (20, 0.36),
            (22, 0.4),
            (23, 0.5),
            (24, 0.5),
            (25, 0.5),
        ] {
            words[index] = value.to_bits();
        }
        let keep = AmbientPass {
            stage: AmbientStage::Keep,
            image: radiance,
            depth: None,
            constants: AmbientConstants::Estimate(words),
            gather: false,
        };
        let raise = AmbientPass {
            stage: AmbientStage::Raise,
            image: light.clone(),
            depth: None,
            constants: AmbientConstants::Estimate(words),
            gather: false,
        };
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        metal
            .submit_passes(
                &queue,
                &PassSubmission {
                    waits: &[],
                    passes: &[Pass::Ambient(&keep), Pass::Ambient(&raise)],
                    signals: &[(&fence, 1)],
                },
            )
            .unwrap();
        assert!(metal.wait(&fence, 1, 5000));
        assert_eq!(
            unpack(packed_pixel(&metal, &light)),
            [SKY_ABSENT_MAX_LEVEL; 3]
        );
        assert!(metal.ambient.borrow().sky_missing_warned);
    }
}
