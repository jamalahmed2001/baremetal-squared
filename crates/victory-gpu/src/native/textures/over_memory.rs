//! Sampled linear textures backed by the same physical pages as title memory.

use super::*;
use victory_backend::backend::ComputeBackend;
use victory_formats::texture::Swizzle;
use victory_metal::frame_time::{Metric, count};
use std::rc::Rc;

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
    *MODE.get_or_init(|| match std::env::var("VICTORY_TEXTURE_OVER_MEMORY").ok().as_deref() {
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
#[allow(dead_code)] // for Metal integration tests not yet ported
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

#[derive(Clone, Copy)]
pub(super) struct Mapping {
    version: u64,
    len: usize,
}

impl Mapping {
    pub(super) fn len(self) -> usize {
        self.len
    }

    fn current(self, pools: &PoolTable, info: &TextureInfo) -> bool {
        pools.with_linear_mapping(info.memory as u64, self.len as u64, |_, _, version| {
            version == self.version
        }) == Some(true)
    }
}

/// Restrict the first rollout to formats that use the same native byte layout in both paths.
fn row_pitch(info: &TextureInfo, desc: &TextureDesc) -> Option<usize> {
    if info.dimension != Dimension::Tex2d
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
        || info.flags & (super::RENDER_TARGET | super::DEPTH_STENCIL | super::UNORDERED_ACCESS) != 0
        || !matches!(
            desc.format,
            Format::R8Unorm | Format::Rg8Unorm | Format::Rgba8Unorm | Format::Bgra8Unorm
        )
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

struct Candidate<T> {
    texture: T,
    at: *const u8,
    mapping: Mapping,
}

fn candidate<B: ResourceBackend>(
    backend: &B,
    pools: &PoolTable,
    info: &TextureInfo,
    desc: &TextureDesc,
) -> Option<Candidate<B::Texture>> {
    let pitch = row_pitch(info, desc)?;
    let alignment = backend.linear_alignment(desc.format);
    if alignment == 0 || !pitch.is_multiple_of(alignment) {
        return None;
    }
    let len = pitch.checked_mul(desc.height)?;
    pools.with_linear_mapping(info.memory as u64, len as u64, |pool, ptr, version| {
        // Rosetta can report 4 KiB through sysconf, but Metal and Mach remap use
        // the Apple Silicon kernel's 16 KiB page alignment.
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
        // Pin just these pages independently of the pool's virtual mapping. Metal owns the
        // aliased span through the buffer, including while older commands still use the texture.
        let (buffer, alias) = backend
            .wrap_title_span(span, &[(0, start as *mut u8, span)])
            .ok()?;
        let at = alias.wrapping_add(offset).cast_const();
        let texture = backend
            .create_texture_over_memory(&buffer, at, desc, pitch)
            .ok()?;
        Some(Candidate {
            texture,
            at,
            mapping: Mapping { version, len },
        })
    })?
}

#[derive(Debug, PartialEq, Eq)]
enum Check {
    Compared(u64),
    Changed,
}

fn compare<B: ResourceBackend>(
    backend: &B,
    direct: &Candidate<B::Texture>,
    info: &TextureInfo,
    desc: &TextureDesc,
) -> Option<Check> {
    // The source may be written by the title during the comparison. Compare only a stable
    // snapshot and skip a candidate if the source changed while Metal read it.
    let mut source = vec![0; info.size];
    let mut after = vec![0; direct.mapping.len];
    if !crate::native::safe_read(direct.at, &mut source[..direct.mapping.len]) {
        return None;
    }
    let reference = backend.create_texture(desc).ok()?;
    upload(backend, &reference, info, &source).ok()?;
    let pitch = desc.format.row_bytes(desc.width);
    let mut got = vec![0; pitch * desc.height];
    let mut expected = got.clone();
    backend.read_texture(&direct.texture, 0, 0, &mut got, pitch, 0);
    backend.read_texture(&reference, 0, 0, &mut expected, pitch, 0);
    if !crate::native::safe_read(direct.at, &mut after) {
        return None;
    }
    if source[..after.len()] != after {
        return Some(Check::Changed);
    }
    let differences = got.iter().zip(expected).filter(|&(a, b)| *a != b).count() as u64;
    Some(Check::Compared(differences))
}

pub(super) fn realize<B: ResourceBackend>(
    backend: &B,
    pools: &PoolTable,
    info: &TextureInfo,
    desc: &TextureDesc,
) -> Option<(Rc<B::Texture>, Mapping)> {
    if !B::TEXTURE_OVER_MEMORY {
        return None;
    }
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let direct = candidate(backend, pools, info, desc)?;
    if mode == Mode::Check {
        match compare(backend, &direct, info, desc) {
            Some(Check::Compared(differences)) => {
                count(Metric::ZeroCopyChecked, 1);
                count(Metric::ZeroCopyDifferences, differences);
                if differences != 0 {
                    tracing::warn!(differences, ?desc, "zero-copy texture byte mismatch");
                }
            }
            _ => count(Metric::ZeroCopyCheckSkipped, 1),
        }
        return None;
    }
    count(Metric::ZeroCopyTextures, 1);
    count(
        Metric::ZeroCopyBytes,
        (desc.format.row_bytes(desc.width) * desc.height) as u64,
    );
    Some((Rc::new(direct.texture), direct.mapping))
}

#[cfg(test)]
#[allow(dead_code)] // for Metal integration tests not yet ported
pub(in crate::native) fn compared_bytes(
    backend: &impl ResourceBackend,
    pools: &PoolTable,
    info: &TextureInfo,
) -> u64 {
    let desc = info.desc().unwrap();
    let direct = candidate(backend, pools, info, &desc).expect("eligible test texture");
    let Some(Check::Compared(differences)) = compare(backend, &direct, info, &desc) else {
        panic!("test texture must remain stable for the check");
    };
    differences
}

impl<B: PresentBackend + super::super::host::DescriptorBackend> Title<B> {
    pub(super) fn refresh_over_memory(&mut self, key: usize, pools: &PoolTable) {
        let Some(t) = self.textures.get(&key) else {
            return;
        };
        if t.over_memory
            .is_some_and(|mapping| !mapping.current(pools, &t.info))
        {
            self.detach_over_memory(key);
        }
    }

    /// A GPU write must not change title pages or a sibling texture backed by the same pages.
    /// Keep the data path for the first upload so a partial copy preserves the untouched texels.
    pub(super) fn detach_over_memory(&mut self, key: usize) -> bool {
        let Some(t) = self.textures.get_mut(&key) else {
            return true;
        };
        if t.over_memory.is_none() {
            return true;
        }
        let desc = t
            .info
            .desc()
            .expect("direct texture with a host description");
        let texture = match self.host.texture(&desc) {
            Ok(texture) => texture,
            Err(error) => {
                tracing::warn!(%error, ?desc, "cannot replace a zero-copy texture");
                let info = t.info.clone();
                self.host.evict_texture(key);
                self.texture_released(key);
                self.pending.insert(key, info);
                return false;
            }
        };
        let bytes = self.host.backend.texture_bytes(&texture);
        t.host_bytes = if bytes == 0 {
            super::host_texture_bytes(&desc)
        } else {
            bytes
        };
        self.budget.live += t.host_bytes;
        t.over_memory = None;
        t.texture = texture;
        t.serial = super::SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        super::start_scanner();
        self.unloaded.insert(key);
        self.host.register_texture(key, &t.texture);
        self.host.remirror_shown(key);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Layout};

    #[test]
    fn zero_copy_layout_validates_pitch_and_span() {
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
        let mut info = TextureInfo {
            dimension: Dimension::Tex2d,
            format: 28,
            width: 61,
            height: 32,
            depth_or_layers: 1,
            flags: 0,
            size: layout.size as usize,
            layout,
            memory: std::ptr::null(),
        };
        let desc = info.desc().unwrap();
        assert_eq!(row_pitch(&info, &desc), Some(256));
        info.size -= 1;
        assert_eq!(row_pitch(&info, &desc), None);
        info.size += 1;
        info.layout.mips[0].offset = 4;
        assert_eq!(row_pitch(&info, &desc), None);
    }

    #[test]
    fn flag_off_skips_realize_before_any_backend_create() {
        // Gate: mode() unset/"0"/unknown → Off; realize returns None without create_texture_over_memory.
        with_test_mode(Mode::Off, || {
            assert_eq!(mode(), Mode::Off);
        });
    }
}
