use super::*;
use objc2_foundation::NSString;
use std::rc::Rc;

type State = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type RawTexture = Retained<ProtocolObject<dyn MTLTexture>>;

const CELLS: usize = 64 * 36;
const POINTS: usize = 160 * 90;
#[path = "ambient_shader.rs"]
mod shader;
use shader::SOURCE;

#[derive(Default)]
pub(crate) struct Ambient {
    sky_once: bool,
    sky: Option<RawTexture>,
    dummy: Option<RawTexture>,
    estimate: Option<(RawBuffer, RawBuffer)>,
    libraries: [Option<Result<Library, String>>; 2],
    pipelines: baremetal_core::fast_hash::FxHashMap<(&'static str, bool), Result<State, String>>,
    reported: baremetal_core::fast_hash::FxHashSet<(&'static str, bool)>,
    refused: baremetal_core::fast_hash::FxHashSet<&'static str>,
}

impl Ambient {
    pub(crate) fn new() -> Self {
        Self {
            sky_once: baremetal_core::switches::AMBIENT_SKY_ONCE.on(),
            ..Self::default()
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
            .get_or_insert_with(|| {
                let source = NSString::from_str(&format!(
                    "#define AMBIENT_DEPTH {}\n{SOURCE}",
                    u8::from(depth)
                ));
                let options = MTLCompileOptions::new();
                #[allow(deprecated)]
                options.setFastMathEnabled(false);
                metal
                    .dev
                    .newLibraryWithSource_options_error(&source, Some(&options))
                    .map_err(|e| e.localizedDescription().to_string())
            })
            .as_ref()
            .map_err(Clone::clone)?;
        self.pipelines
            .entry((name, depth))
            .or_insert_with(|| {
                let function = library
                    .newFunctionWithName(&NSString::from_str(name))
                    .ok_or_else(|| format!("missing ambient kernel {name}"))?;
                metal
                    .dev
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|e| e.localizedDescription().to_string())
            })
            .clone()
    }

    /// Each pass owns its scratch so other passes and queues can use a different sky.
    fn prepare_sky(&mut self, metal: &Metal, depth: bool) -> Option<([State; 2], RawBuffer)> {
        let sky = self.pipeline(metal, "constant_sky", false).ok()?;
        let light = self.pipeline(metal, "constant_light_prepared", depth).ok()?;
        let result = metal.dev.newBufferWithLength_options(
            size_of::<[f32; 4]>(),
            MTLResourceOptions::StorageModePrivate,
        )?;
        Some(([sky, light], result))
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
                        MTLResourceOptions::StorageModeShared,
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

impl Metal {
    pub(super) fn encode_ambient(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &AmbientPass<Rc<Texture>>,
        order: Option<&Order<'_>>,
    ) -> Result<(), String> {
        let mut ambient = self.ambient.borrow_mut();
        if matches!(pass.stage, AmbientStage::Sky) {
            ambient.sky = Some(sky_slice(&pass.image)?);
            if ambient.reported.insert((pass.stage.label(), false)) {
                tracing::info!(stage = pass.stage.label(), "native ambient pass encoded");
            }
            return Ok(());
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
        // The command buffer retains the scratch. Use the inline kernel if preparation fails.
        let prepared = match pass.constants {
            AmbientConstants::Constant(words)
                if ambient.sky_once
                    && matches!(pass.stage, AmbientStage::Raise | AmbientStage::Hold)
                    && sky.is_some()
                    && f32::from_bits(words[8]) > 0.0 =>
            {
                ambient.prepare_sky(self, is_depth)
            }
            _ => None,
        };

        type Step = (&'static str, [usize; 3], [usize; 3]);
        let steps: &[Step] = match pass.stage {
            AmbientStage::Sky => unreachable!(),
            AmbientStage::Keep => &[
                ("keep_radiance", [64, 36, 1], [8, 4, 1]),
                ("update_mean", [1, 1, 1], [1, 1, 1]),
            ],
            AmbientStage::Raise | AmbientStage::Hold if prepared.is_some() => &[
                ("constant_sky", [1, 1, 1], [1, 1, 1]),
                ("constant_light_prepared", grid, [8, 8, 1]),
            ],
            AmbientStage::Raise | AmbientStage::Hold
                if matches!(pass.constants, AmbientConstants::Constant(_)) =>
            {
                &[("constant_light", grid, [8, 8, 1])]
            }
            AmbientStage::Raise if depth.is_some() && pass.gather => &[
                ("place_cells", [64, 36, 1], [8, 4, 1]),
                ("gather_light", [160, 90, 1], [8, 2, 1]),
                ("raise_light", grid, [8, 8, 1]),
            ],
            AmbientStage::Raise => &[("raise_light", grid, [8, 8, 1])],
            AmbientStage::Air => &[("bound_air", grid, [8, 8, 2])],
            AmbientStage::Alpha => &[("scale_alpha_light", grid, [8, 8, 2])],
            AmbientStage::Hold => &[("hold_reflections", grid, [8, 8, 1])],
        };
        let (pipelines, sky_result) = match prepared {
            Some((pipelines, result)) => (Vec::from(pipelines), Some(result)),
            None => (
                steps
                    .iter()
                    .map(|&(name, _, _)| {
                        let reads_depth = matches!(
                            name,
                            "place_cells" | "gather_light" | "raise_light" | "constant_light"
                        );
                        ambient.pipeline(self, name, is_depth && reads_depth)
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                None,
            ),
        };
        let dummy = ambient.dummy(self)?;
        let mut constants = pass.constants;
        let data: &[u32] = match &mut constants {
            AmbientConstants::VolumeScale(words) => words,
            AmbientConstants::Estimate(words) => {
                words[7..9].copy_from_slice(&dims);
                words[9] = u32::from(depth.is_none());
                words[11] = grid[2] as u32;
                if let Some(sky) = &sky {
                    words[26..28].copy_from_slice(&[sky.width() as u32, sky.height() as u32]);
                } else {
                    words[20] = 0;
                }
                words
            }
            AmbientConstants::Constant(words) => {
                words[13..15].copy_from_slice(&dims);
                if depth.is_none() {
                    words[4] = 0;
                }
                if let Some(sky) = &sky {
                    words[15..17].copy_from_slice(&[sky.width() as u32, sky.height() as u32]);
                } else {
                    words[8] = 0;
                }
                words
            }
        };
        let buffers = if matches!(pass.constants, AmbientConstants::Estimate(_)) {
            Some(ambient.buffers(self)?)
        } else {
            None
        };

        let timed = self.samples.borrow_mut().as_mut().and_then(|samples| {
            let programs = [(pass.stage.label().to_owned(), steps.len())];
            samples.compute(
                crate::pass_timing::key("ambient", "dispatches", steps.len(), &programs),
                MTLDispatchType::Serial,
            )
        });
        let encoder = match &timed {
            Some(descriptor) => cb.computeCommandEncoderWithDescriptor(descriptor),
            None => cb.computeCommandEncoder(),
        }
        .ok_or("no ambient compute encoder")?;
        encoder.setLabel(Some(&NSString::from_str(pass.stage.label())));
        if let Some(order) = order {
            order.wait_compute(&encoder);
        }
        // SAFETY: Metal copies the inline constants. Textures and buffers live through encoding.
        unsafe {
            encoder.setBytes_length_atIndex(NonNull::from(data).cast(), size_of_val(data), 0);
            if let Some((cells, points)) = buffers {
                encoder.setBuffer_offset_atIndex(Some(cells), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(points), 0, 2);
            }
            if let Some(sky_result) = &sky_result {
                encoder.setBuffer_offset_atIndex(Some(sky_result), 0, 3);
            }
            encoder.setTexture_atIndex(Some(&image), 0);
            encoder.setTexture_atIndex(Some(depth.unwrap_or(&dummy)), 1);
            encoder.setTexture_atIndex(Some(sky.as_ref().unwrap_or(&dummy)), 2);
        }
        for (i, ((_, grid, group), pipeline)) in steps.iter().zip(pipelines).enumerate() {
            if i != 0 {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            encoder.setComputePipelineState(&pipeline);
            encoder.dispatchThreads_threadsPerThreadgroup(size(*grid), size(*group));
        }
        if let Some(order) = order {
            order.update_compute(&encoder);
        }
        encoder.endEncoding();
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
        let reflection = texture(&metal, Format::R32Uint, TexDim::D2);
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
        let raise = AmbientPass {
            stage: AmbientStage::Raise,
            image: light.clone(),
            depth: Some(depth.clone()),
            constants: AmbientConstants::Constant(words),
            gather: false,
        };
        // Hold uses a different sky gain in the same command buffer.
        words[8] = 0.5f32.to_bits();
        words[10] = 0.5f32.to_bits();
        let hold = AmbientPass {
            stage: AmbientStage::Hold,
            image: reflection.clone(),
            depth: None,
            constants: AmbientConstants::Constant(words),
            gather: false,
        };
        let queue = metal.create_queue().unwrap();
        let fence = metal.create_fence(0).unwrap();
        let run = |serial, sky_once| {
            metal.ambient.borrow_mut().sky_once = sky_once;
            // Shared exponent 16 and mantissas 256 encode white.
            let white = (16u32 << 27) | (256 << 18) | (256 << 9) | 256;
            metal.upload_texture(&reflection, 0, 0, &white.to_le_bytes().repeat(64), 32, 0);
            metal
                .submit_passes(
                    &queue,
                    &PassSubmission {
                        waits: &[],
                        passes: &[
                            Pass::Render(RenderPass {
                                color: vec![],
                                depth: Some(DepthTarget {
                                    texture: depth.as_ref(),
                                    clear: Some(0.5),
                                    clear_stencil: None,
                                }),
                                draws: vec![],
                                barrier_before: false,
                            }),
                            Pass::Ambient(&marker),
                            Pass::Ambient(&raise),
                            Pass::Ambient(&hold),
                        ],
                        signals: &[(&fence, serial)],
                    },
                )
                .unwrap();
            assert!(metal.wait(&fence, serial, 5000));
            [&light, &reflection].map(|target| {
                let mut pixels = vec![0; 8 * 8 * 4];
                metal.read_texture(target, 0, 0, &mut pixels, 32, 0);
                pixels
            })
        };
        let inline = run(1, false);
        assert_eq!(unpack(packed_pixel(&metal, &light)), [0.25; 3]);
        assert_eq!(unpack(packed_pixel(&metal, &reflection)), [0.25; 3]);
        assert_eq!(run(2, true), inline, "raise and hold match at every pixel");
        let ambient = metal.ambient.borrow();
        assert!(ambient.pipelines[&("constant_sky", false)].is_ok());
        assert!(ambient.pipelines[&("constant_light_prepared", true)].is_ok());
        assert!(ambient.pipelines[&("constant_light_prepared", false)].is_ok());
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
}
