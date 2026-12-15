//! Native render-target and depth-stencil attachment resolution.

use super::*;

impl<B: PresentBackend + super::super::host::DescriptorBackend> Title<B> {
    /// Resolves a render-target view to its attachment and its effective format. The base
    /// attachment can use the texture itself. A narrowed view also supplies the mip's extent.
    #[cfg(target_os = "macos")]
    pub(crate) fn target_of(
        &mut self,
        record: crate::descriptor::RtvRecord,
    ) -> Option<(Rc<B::Texture>, Format)> {
        let key = record.resource as usize;
        self.realize(key);
        let key = self.owner_of(key);
        let t = self.textures.get_mut(&key)?;
        let desc = t.info.desc()?;
        let (mip, slice, layers) = record.native_rtv_subresource(
            t.info.dimension,
            t.info.depth_or_layers,
            desc.mips,
            t.info.layout.desc.samples,
        )?;
        let base = (mip, slice, layers) == (0, 0, 1);
        let own = desc.format;
        let extended = baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS);
        let requested = crate::resource::pc_format(record.format());
        let twin = format(requested).filter(|&f| {
            srgb_twin(own) == Some(f)
                || (extended
                    && own != f
                    && own.color_castable(f)
                    && crate::resource::family(crate::resource::pc_format(t.info.format))
                        == crate::resource::family(requested))
        });
        // The legacy path can fall back to the resource format on the same subresource.
        for format in twin.into_iter().chain([own]) {
            if base && format == own {
                return Some((t.texture.clone(), own));
            }
            let view = ViewDesc {
                format,
                dim: None,
                mips: if base && !extended {
                    (0, usize::MAX)
                } else {
                    (mip, 1)
                },
                slices: if base && !extended {
                    (0, usize::MAX)
                } else {
                    (slice, layers)
                },
                swizzle: ViewDesc::IDENTITY,
            };
            if let Some((_, texture)) = t.target_views.iter().find(|(cached, _)| *cached == view) {
                return Some((texture.clone(), format));
            }
            let made = if layers > 1 {
                self.host
                    .backend
                    .create_layered_target_view(&t.texture, &view)
            } else {
                self.host.backend.create_texture_view(&t.texture, &view)
            };
            match made {
                Ok(texture) => {
                    let texture = Rc::new(texture);
                    t.target_views.push((view, texture.clone()));
                    return Some((texture, format));
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?view, "no host view for a render target view");
                    if extended {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Both clears and draws bind this exact depth subresource.
    pub(crate) fn depth_target_of(
        &mut self,
        record: crate::descriptor::RtvRecord,
    ) -> Option<(Rc<B::Texture>, Format)> {
        let key = record.resource as usize;
        self.realize(key);
        let key = self.owner_of(key);
        let t = self.textures.get_mut(&key)?;
        let desc = t.info.desc()?;
        if !desc.format.is_depth()
            || (record.format() != 0 && format(record.format()) != Some(desc.format))
        {
            return None;
        }
        let (mip, slice, count) = record.native_dsv_subresource(
            t.info.dimension,
            t.info.depth_or_layers,
            desc.mips,
            t.info.layout.desc.samples,
        )?;
        if (mip, slice, count) == (0, 0, 1) {
            return Some((t.texture.clone(), desc.format));
        }
        let view = ViewDesc {
            format: desc.format,
            dim: None,
            mips: (mip, 1),
            slices: (slice, count),
            swizzle: ViewDesc::IDENTITY,
        };
        if let Some((_, texture)) = t.target_views.iter().find(|(cached, _)| *cached == view) {
            return Some((texture.clone(), desc.format));
        }
        let texture = if count == 1 {
            self.host.backend.create_texture_view(&t.texture, &view)
        } else {
            self.host
                .backend
                .create_layered_target_view(&t.texture, &view)
        };
        let texture = Rc::new(texture.ok()?);
        t.target_views.push((view, texture.clone()));
        Some((texture, desc.format))
    }
}
