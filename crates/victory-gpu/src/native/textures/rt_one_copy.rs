//! Colour RTs over title pages (`VICTORY_RT_ONE_COPY`), stitch-pinned like TEXTURE_OVER_MEMORY.
//! Exact LINEAR title layouts only; tiled/MSAA/depth/UAV/non-page-aligned refused (counted).

use super::*;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use victory_formats::texture::Swizzle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::native) enum Mode {
    Off,
    On,
    Check,
}

pub(super) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_RT_ONE_COPY").ok().as_deref() {
        Some("1") => Mode::On,
        Some("check") => Mode::Check,
        _ => Mode::Off,
    })
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::native) fn with_test_mode<T>(mode: Mode, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Mode>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_MODE.set(self.0);
        }
    }
    let _restore = Restore(TEST_MODE.replace(Some(mode)));
    f()
}

static REFUSED_N: AtomicU64 = AtomicU64::new(0);
static REFUSED_BYTES: AtomicU64 = AtomicU64::new(0);
static ACCEPTED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn refusal_stats() -> (u64, u64, u64) {
    (
        REFUSED_N.load(Ordering::Relaxed),
        REFUSED_BYTES.load(Ordering::Relaxed) >> 20,
        ACCEPTED_BYTES.load(Ordering::Relaxed) >> 20,
    )
}

fn refuse(info: &TextureInfo) {
    REFUSED_N.fetch_add(1, Ordering::Relaxed);
    REFUSED_BYTES.fetch_add(info.size as u64, Ordering::Relaxed);
}

/// Pitch of a colour RT backed by a stitch over title pages.
#[derive(Clone, Copy)]
pub(super) struct Mapping {
    pitch: usize,
    version: u64,
    len: usize,
}

impl Mapping {
    pub(super) fn pitch(self) -> usize {
        self.pitch
    }

    pub(super) fn len(self) -> usize {
        self.len
    }

    fn current(self, pools: &PoolTable, info: &TextureInfo) -> bool {
        pools.with_linear_mapping(info.memory as u64, self.len as u64, |_, _, version| {
            version == self.version
        }) == Some(true)
    }
}

/// Exact LINEAR colour RT only; tiled / MSAA / depth / UAV / multi-mip refused.
fn row_pitch(info: &TextureInfo, desc: &TextureDesc, dropped: usize) -> Option<usize> {
    if dropped != 0
        || info.flags & super::RENDER_TARGET == 0
        || info.flags & (super::DEPTH_STENCIL | super::UNORDERED_ACCESS) != 0
        || !desc.render_target
        || desc.format.is_depth()
        || info.dimension != Dimension::Tex2d
        || info.depth_or_layers != 1
        || info.layout.desc.swizzle != Swizzle::LINEAR
        || info.layout.desc.dimension != Dimension::Tex2d
        || info.layout.desc.depth != 1
        || info.layout.desc.mips != 1
        || info.layout.desc.samples != 1
        || info.layout.slices != 1
        || info.layout.mips.len() != 1
        || desc.dim != TexDim::D2
        || desc.depth_or_layers != 1
        || desc.mips != 1
        || desc.width != info.width as usize
        || desc.height != info.height.max(1) as usize
    {
        return None;
    }
    let (blocks, bytes_per_block) = desc.format.block();
    let mip = &info.layout.mips[0];
    let bytes_per_element = info.layout.desc.element_bytes as usize;
    if blocks != 1
        || bytes_per_block != bytes_per_element
        || info.layout.desc.block != 1
        || mip.offset != 0
        || mip.tail.is_some()
        || mip.depth != 1
        || mip.width as usize != desc.width
        || mip.height as usize != desc.height
    {
        return None;
    }
    let pitch = (mip.pitch as usize).checked_mul(bytes_per_element)?;
    (pitch >= desc.format.row_bytes(desc.width) && pitch.checked_mul(desc.height)? <= info.size)
        .then_some(pitch)
}

fn candidate<B: ResourceBackend>(
    backend: &B,
    pools: &PoolTable,
    info: &TextureInfo,
    desc: &TextureDesc,
    dropped: usize,
) -> Option<(B::Texture, Mapping)> {
    let pitch = row_pitch(info, desc, dropped)?;
    let alignment = backend.linear_alignment(desc.format);
    if alignment == 0 || !pitch.is_multiple_of(alignment) {
        return None;
    }
    let len = pitch.checked_mul(desc.height)?;
    pools.with_linear_mapping(info.memory as u64, len as u64, |pool, ptr, version| {
        let page = victory_metal::mem::page_size().max(16 * 1024);
        let offset = ptr as usize % page;
        let start = (ptr as usize).checked_sub(offset)?;
        let span = (offset.checked_add(len)?).checked_next_multiple_of(page)?;
        if !offset.is_multiple_of(alignment)
            || start < pool.base
            || start.checked_add(span)? > pool.base.checked_add(pool.len)?
        {
            return None;
        }
        // Pin pages via stitch (same as TEXTURE_OVER_MEMORY); Metal owns them until buffer drop.
        let (buffer, alias) = backend
            .wrap_title_span(span, &[(0, start as *mut u8, span)])
            .ok()?;
        let at = alias.wrapping_add(offset).cast_const();
        let texture = backend
            .create_texture_over_memory(&buffer, at, desc, pitch)
            .ok()?;
        Some((
            texture,
            Mapping {
                pitch,
                version,
                len,
            },
        ))
    })?
}

impl<B: PresentBackend + super::super::host::DescriptorBackend> Title<B> {
    /// Colour RT over stitch-pinned title pages; `None` keeps the host copy (fail closed).
    pub(super) fn over_title_memory(
        &self,
        info: &TextureInfo,
        desc: &TextureDesc,
        dropped: usize,
    ) -> Option<(Rc<B::Texture>, Mapping)> {
        if !B::TEXTURE_OVER_MEMORY {
            return None;
        }
        let mode = mode();
        if mode == Mode::Off {
            return None;
        }
        // Count only colour RTs that asked for the path but failed the exact-linear gate.
        if info.flags & super::RENDER_TARGET != 0
            && !desc.format.is_depth()
            && row_pitch(info, desc, dropped).is_none()
        {
            refuse(info);
            return None;
        }
        let (texture, mapping) = match candidate(&self.host.backend, &self.host.memory(), info, desc, dropped)
        {
            Some(v) => v,
            None => {
                if info.flags & super::RENDER_TARGET != 0 && !desc.format.is_depth() {
                    refuse(info);
                }
                return None;
            }
        };
        if mode == Mode::Check {
            tracing::debug!(?desc, pitch = mapping.pitch, "VICTORY_RT_ONE_COPY=check: eligible, keeping copy");
            return None;
        }
        ACCEPTED_BYTES.fetch_add(mapping.len as u64, Ordering::Relaxed);
        Some((Rc::new(texture), mapping))
    }

    /// Remap: remake only when the GPU/heaps no longer name the texture (fail closed otherwise).
    pub(super) fn refresh_rt_one_copy(&mut self, key: usize, pools: &PoolTable) {
        let Some(t) = self.textures.get(&key) else {
            return;
        };
        let Some(mapping) = t.rt_one else {
            return;
        };
        if mapping.current(pools, &t.info) {
            return;
        }
        if self.host.texture_in_use(key) || Rc::strong_count(&t.texture) > 2 {
            // Keep the stitch-backed texture; do not drop while GPU/heaps still name it.
            return;
        }
        let info = t.info.clone();
        self.host.evict_texture(key);
        self.texture_released(key);
        self.pending.insert(key, info);
        self.realize(key);
    }

    pub(crate) fn is_rt_one_copy(&self, key: usize) -> bool {
        self.textures.get(&key).is_some_and(|t| t.rt_one.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Layout};

    #[test]
    fn flag_off_skips_rt_one_copy() {
        with_test_mode(Mode::Off, || {
            assert_eq!(mode(), Mode::Off);
        });
    }

    #[test]
    fn check_mode_is_distinct_from_on() {
        with_test_mode(Mode::Check, || assert_eq!(mode(), Mode::Check));
        with_test_mode(Mode::On, || assert_eq!(mode(), Mode::On));
    }

    #[test]
    fn tiled_colour_rt_is_refused() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_R_X,
        })
        .unwrap();
        let info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            flags: super::super::RENDER_TARGET,
            size: layout.size as usize,
            layout,
            memory: std::ptr::null(),
        };
        let mut desc = info.desc().unwrap();
        desc.render_target = true;
        assert_eq!(row_pitch(&info, &desc, 0), None);
    }

    #[test]
    fn linear_colour_rt_pitch_matches_title_mip() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 61,
            height: 32,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 61,
            height: 32,
            depth_or_layers: 1,
            flags: super::super::RENDER_TARGET,
            size: layout.size as usize,
            layout,
            memory: std::ptr::null(),
        };
        let mut desc = info.desc().unwrap();
        desc.render_target = true;
        assert_eq!(row_pitch(&info, &desc, 0), Some(256));
    }
}
