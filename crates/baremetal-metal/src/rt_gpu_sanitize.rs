//! `BAREMETAL_RT_GPU_SANITIZE` (default ON when `BAREMETAL_HW_RT=vrt1`): GPU pass
//! that sanitizes Float3 BLAS vertices right before build/refit.
//!
//! Dynamic/skinned Float3 (format 6 / Metal 30) can contain NaN/Inf before skinning
//! settles; feeding them to Apple9 AS degrades BVH quality. Kernels in
//! `rt_gpu_sanitize.metal` (`vf6_scan` + `vf6_write`) collapse bad triangles to a
//! finite point so Metal never drops a NaN triangle permanently.

use std::sync::OnceLock;

/// The kernels (compiled at runtime from source).
pub const MSL: &str = include_str!("rt_gpu_sanitize.metal");
pub const SCAN_FUNCTION: &str = "vf6_scan";
pub const WRITE_FUNCTION: &str = "vf6_write";

pub const VERTICES_INDEX: u8 = 0;
pub const INDICES_INDEX: u8 = 1;
pub const OUT_VERTICES_INDEX: u8 = 2;
pub const OUT_INDICES_INDEX: u8 = 3;
pub const RECORDS_INDEX: u8 = 4;
pub const PARAMS_INDEX: u8 = 5;

pub const THREADS: u64 = 64;
const GROUPS_X: u64 = 65_535;
const BIND_ALIGN: u64 = 16;

/// Finite coordinate past this magnitude is bad.
pub const LIMIT: f32 = 1e18;

pub const RECORD_WORDS: usize = 8;
pub const RECORD_BYTES: u64 = (RECORD_WORDS * 4) as u64;
const FIRST_GOOD: usize = 4;
const NO_VERTEX: u32 = u32::MAX;

pub const FLAG_STABLE_INDICES: u32 = 1;
#[allow(dead_code)] // shared with MSL; used when vertex stream already written
pub const FLAG_SKIP_VERTICES: u32 = 2;

/// Scratch output buffer growth quantum (keeps `currentAllocatedSize` flat).
pub const OUT_QUANTUM: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Count,
    Fix,
}

/// `BAREMETAL_RT_GPU_SANITIZE`: unset → Fix when `hw_rt_vrt1`, else Off; `0` off; `1`/`on` fix; `count` count-only.
pub fn mode_for(value: Option<&str>, hw_rt_vrt1: bool) -> Result<Mode, String> {
    let default = if hw_rt_vrt1 { Mode::Fix } else { Mode::Off };
    match value.map(str::trim) {
        None | Some("") => Ok(default),
        Some(v) if v.eq_ignore_ascii_case("0") || v.eq_ignore_ascii_case("off") => Ok(Mode::Off),
        Some(v) if v.eq_ignore_ascii_case("count") => Ok(Mode::Count),
        Some(v)
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("fix") =>
        {
            Ok(Mode::Fix)
        }
        Some(other) => Err(other.to_owned()),
    }
}

/// Process-wide mode (cached). `hw_rt_vrt1` from `BAREMETAL_HW_RT=vrt1`/`3`.
pub fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.get() {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let vrt1 = matches!(
            std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
            Some("vrt1") | Some("3")
        );
        let value = std::env::var("BAREMETAL_RT_GPU_SANITIZE").ok();
        mode_for(value.as_deref(), vrt1).unwrap_or_else(|value| {
            tracing::warn!(
                value,
                vrt1,
                "BAREMETAL_RT_GPU_SANITIZE not understood (0, count, 1): using default"
            );
            if vrt1 { Mode::Fix } else { Mode::Off }
        })
    })
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub fn arm_mode_for_test(m: Mode) {
    TEST_MODE.with(|c| c.set(Some(m)));
}

#[cfg(test)]
pub fn disarm_mode_for_test() {
    TEST_MODE.with(|c| c.set(None));
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Params {
    pub vertex_skip: u32,
    pub vertex_stride: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub index_skip: u32,
    pub index_kind: u32,
    pub out_vertex_skip: u32,
    pub out_index_skip: u32,
    pub limit_bits: u32,
    pub record_skip: u32,
    pub flags: u32,
}

pub const PARAMS_BYTES: usize = 48;

impl Params {
    pub fn bytes(&self) -> [u8; PARAMS_BYTES] {
        let words = [
            self.vertex_skip,
            self.vertex_stride,
            self.vertex_count,
            self.triangle_count,
            self.index_skip,
            self.index_kind,
            self.out_vertex_skip,
            self.out_index_skip,
            self.limit_bits,
            self.record_skip,
            self.flags,
            0,
        ];
        let mut out = [0; PARAMS_BYTES];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..][..4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexKind {
    None,
    U16,
    U32,
}

impl IndexKind {
    pub fn from_stride(index_stride: u32) -> Self {
        match index_stride {
            4 => Self::U32,
            2 => Self::U16,
            _ => Self::None,
        }
    }

    pub fn bytes(self) -> u64 {
        match self {
            Self::None => 0,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    fn word(self) -> u32 {
        match self {
            Self::None => 0,
            Self::U16 => 1,
            Self::U32 => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Misaligned,
    TooLarge,
    Short,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub vertex_offset: u64,
    pub vertex_stride: u64,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub index: IndexKind,
    pub index_offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub vertex_bind: u64,
    pub index_bind: u64,
    pub out_vertex_bind: u64,
    pub out_index_bind: u64,
    pub record_bind: u64,
    pub params: Params,
    pub groups: [u64; 3],
}

impl Source {
    pub fn out_vertex_bytes(&self) -> u64 {
        u64::from(self.vertex_count) * 12
    }

    pub fn out_index_bytes(&self) -> u64 {
        u64::from(self.triangle_count) * 3 * self.index.bytes()
    }

    pub fn job(
        &self,
        record: u64,
        out: Option<(u64, u64)>,
        limit: f32,
        flags: u32,
    ) -> Result<Job, Refused> {
        let index_align = self.index.bytes().max(2);
        if !self.vertex_offset.is_multiple_of(4)
            || !self.vertex_stride.is_multiple_of(4)
            || self.vertex_stride < 12
            || !record.is_multiple_of(4)
            || (self.index != IndexKind::None && !self.index_offset.is_multiple_of(index_align))
            || out.is_some_and(|(v, i)| !v.is_multiple_of(4) || !i.is_multiple_of(index_align))
        {
            return Err(Refused::Misaligned);
        }
        if self.index == IndexKind::None
            && u64::from(self.triangle_count) * 3 > u64::from(self.vertex_count)
        {
            return Err(Refused::Short);
        }
        let bind = |offset: u64| (offset - offset % BIND_ALIGN, offset % BIND_ALIGN);
        let (vertex_bind, vertex_skip) = bind(self.vertex_offset);
        let (index_bind, index_skip) = bind(self.index_offset);
        let (record_bind, record_skip) = bind(record);
        let (out_vertex, out_index) = out.unwrap_or((0, 0));
        let (out_vertex_bind, out_vertex_skip) = bind(out_vertex);
        let (out_index_bind, out_index_skip) = bind(out_index);
        let stride = self.vertex_stride / 4;
        let last_vertex = (vertex_skip / 4) + u64::from(self.vertex_count) * stride;
        let last_index = index_skip / 2 + u64::from(self.triangle_count) * 3 * 2;
        let last_out = out_vertex_skip / 4 + u64::from(self.vertex_count) * 3;
        if last_vertex > u64::from(u32::MAX)
            || last_index > u64::from(u32::MAX)
            || last_out > u64::from(u32::MAX)
        {
            return Err(Refused::TooLarge);
        }
        let params = Params {
            vertex_skip: (vertex_skip / 4) as u32,
            vertex_stride: stride as u32,
            vertex_count: self.vertex_count,
            triangle_count: self.triangle_count,
            index_skip: (index_skip / 2) as u32,
            index_kind: self.index.word(),
            out_vertex_skip: (out_vertex_skip / 4) as u32,
            out_index_skip: (out_index_skip / 2) as u32,
            limit_bits: limit.abs().to_bits(),
            record_skip: (record_skip / 4) as u32,
            flags: if self.index == IndexKind::None {
                0
            } else {
                flags
            },
        };
        Ok(Job {
            vertex_bind,
            index_bind,
            out_vertex_bind,
            out_index_bind,
            record_bind,
            params,
            groups: groups(u64::from(self.vertex_count.max(self.triangle_count))),
        })
    }
}

fn groups(threads: u64) -> [u64; 3] {
    let total = threads.div_ceil(THREADS).max(1);
    let x = total.min(GROUPS_X);
    [x, total.div_ceil(x), 1]
}

/// The record a pass starts from (all zero, no good vertex yet).
pub fn record_init() -> [u8; RECORD_BYTES as usize] {
    let mut out = [0; RECORD_BYTES as usize];
    out[FIRST_GOOD * 4..][..4].copy_from_slice(&NO_VERTEX.to_le_bytes());
    out
}

/// Round `need` up to a multiple of [`OUT_QUANTUM`].
pub fn quantize_out(need: usize) -> usize {
    let need = need.max(1);
    need.div_ceil(OUT_QUANTUM).saturating_mul(OUT_QUANTUM)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_defaults_follow_vrt1() {
        assert_eq!(mode_for(None, true), Ok(Mode::Fix));
        assert_eq!(mode_for(None, false), Ok(Mode::Off));
        assert_eq!(mode_for(Some("0"), true), Ok(Mode::Off));
        assert_eq!(mode_for(Some("1"), false), Ok(Mode::Fix));
        assert_eq!(mode_for(Some("count"), true), Ok(Mode::Count));
        assert!(mode_for(Some("yes"), true).is_err());
    }

    #[test]
    fn params_bytes_are_little_endian_words() {
        let p = Params {
            vertex_skip: 1,
            vertex_stride: 3,
            vertex_count: 4,
            triangle_count: 5,
            index_skip: 6,
            index_kind: 1,
            out_vertex_skip: 7,
            out_index_skip: 8,
            limit_bits: LIMIT.abs().to_bits(),
            record_skip: 0,
            flags: FLAG_STABLE_INDICES,
        };
        let b = p.bytes();
        assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_le_bytes(b[40..44].try_into().unwrap()),
            FLAG_STABLE_INDICES
        );
    }

    #[test]
    fn job_refuses_misaligned_and_short() {
        let src = Source {
            vertex_offset: 1,
            vertex_stride: 12,
            vertex_count: 3,
            triangle_count: 1,
            index: IndexKind::None,
            index_offset: 0,
        };
        assert_eq!(src.job(0, None, LIMIT, 0), Err(Refused::Misaligned));
        let short = Source {
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 2,
            triangle_count: 1,
            index: IndexKind::None,
            index_offset: 0,
        };
        assert_eq!(short.job(0, None, LIMIT, 0), Err(Refused::Short));
        let ok = Source {
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            triangle_count: 1,
            index: IndexKind::U16,
            index_offset: 0,
        };
        let job = ok.job(0, Some((0, 0)), LIMIT, FLAG_STABLE_INDICES).unwrap();
        assert_eq!(job.params.vertex_count, 3);
        assert_eq!(job.params.index_kind, 1);
    }

    #[test]
    fn out_quantum_stays_flat() {
        assert_eq!(quantize_out(1), OUT_QUANTUM);
        assert_eq!(quantize_out(OUT_QUANTUM), OUT_QUANTUM);
        assert_eq!(quantize_out(OUT_QUANTUM + 1), OUT_QUANTUM * 2);
    }

    #[test]
    fn record_init_marks_no_good_vertex() {
        let r = record_init();
        assert_eq!(
            u32::from_le_bytes(r[FIRST_GOOD * 4..][..4].try_into().unwrap()),
            NO_VERTEX
        );
    }
}
