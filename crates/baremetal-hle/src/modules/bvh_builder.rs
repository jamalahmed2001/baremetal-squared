//! `XboxBvhBuilder.dll` intercept for `BAREMETAL_HW_RT=1` (default off: zero hooks).

use std::ffi::c_void;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use baremetal_gpu::native::hw_rt;
use baremetal_loader::{ImportResolver, Provenance, Resolution};
use baremetal_pe::ImportSymbol;

pub const BUILDER: &str = "XboxBvhBuilder.dll";

/// The seven exports the executable imports.
pub const NAMES: [&str; 7] = [
    "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
    "??1XboxBvhBuilder@@QEAA@XZ",
    "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
];

const BUILD: usize = 4;
const REHYDRATE: usize = 5;
const COPY: usize = 6;

#[derive(Clone, Copy, Debug, Default)]
struct Builder {
    base: usize,
    exports: [usize; 7],
}

static REAL: RwLock<Builder> = RwLock::new(Builder {
    base: 0,
    exports: [0; 7],
});
static ACTIVE: AtomicBool = AtomicBool::new(false);
static CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SKIPPED_DLL: AtomicU64 = AtomicU64::new(0);

fn armed() -> bool {
    ACTIVE.load(Ordering::Relaxed) && hw_rt::enabled()
}

fn real(slot: usize) -> usize {
    REAL.read().unwrap_or_else(|e| e.into_inner()).exports[slot]
}

extern "system" fn build_batched(
    this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const u8,
) {
    CALLS[0].fetch_add(1, Ordering::Relaxed);
    // MetalX native: take supported builds and skip the software BVH dispatches.
    if armed() && hw_rt::record_bvh_batched_build_on(list, descs, count) {
        SKIPPED_DLL.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let address @ 1.. = real(BUILD) {
        // SAFETY: title DLL export (lifted on macOS via title::call) with the title's arguments.
        unsafe {
            crate::title::call(
                address,
                &[this as u64, list as u64, u64::from(count), descs as u64],
            );
        }
    }
}

extern "system" fn rehydrate(
    this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const u8,
    extra: *const u64,
) -> i32 {
    CALLS[1].fetch_add(1, Ordering::Relaxed);
    if armed() && hw_rt::record_bvh_rehydrate_on(list, descs, count, extra) {
        SKIPPED_DLL.fetch_add(1, Ordering::Relaxed);
        return 0;
    }
    match real(REHYDRATE) {
        0 => 0,
        // SAFETY: title DLL export (lifted on macOS via title::call) with the title's arguments.
        address => unsafe {
            crate::title::call(
                address,
                &[
                    this as u64,
                    list as u64,
                    u64::from(count),
                    descs as u64,
                    extra as u64,
                ],
            ) as u32 as i32
        },
    }
}

extern "system" fn copy(this: *mut c_void, list: *mut c_void, dst: u64, src: u64, mode: u32) {
    CALLS[2].fetch_add(1, Ordering::Relaxed);
    // Compact/clone copies: Metal aliases guest VAs; skip software when armed.
    if armed() && hw_rt::record_bvh_copy_on(list, dst, src, mode) {
        SKIPPED_DLL.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let address @ 1.. = real(COPY) {
        // SAFETY: title DLL export (lifted on macOS via title::call) with the title's arguments.
        unsafe {
            crate::title::call(
                address,
                &[this as u64, list as u64, dst, src, u64::from(mode)],
            );
        }
    }
}

fn hook_for(slot: usize) -> usize {
    match slot {
        BUILD => build_batched as *const () as usize,
        REHYDRATE => rehydrate as *const () as usize,
        COPY => copy as *const () as usize,
        _ => 0,
    }
}

/// Record `XboxBvhBuilder.dll` exports when `BAREMETAL_HW_RT=1`. No-op when off.
pub fn observe(name: &str, image: &baremetal_loader::native::NativeImage) {
    if !name.eq_ignore_ascii_case(BUILDER) {
        return;
    }
    if !hw_rt::enabled() {
        ACTIVE.store(false, Ordering::Relaxed);
        *REAL.write().unwrap_or_else(|e| e.into_inner()) = Builder::default();
        return;
    }
    let builder = Builder {
        base: image.base(),
        exports: NAMES.map(|n| image.export(n).unwrap_or(0)),
    };
    let found = builder.exports.iter().filter(|&&a| a != 0).count();
    let hooked = [BUILD, REHYDRATE, COPY]
        .iter()
        .filter(|&&s| builder.exports[s] != 0)
        .count();
    tracing::info!(
        base = builder.base,
        found,
        hooked,
        "hw_rt: XboxBvhBuilder.dll intercept armed"
    );
    *REAL.write().unwrap_or_else(|e| e.into_inner()) = builder;
    ACTIVE.store(true, Ordering::Relaxed);
}

/// Drop intercept state when the image at `base` is the recorded builder.
pub fn forget(base: usize) {
    let mut builder = REAL.write().unwrap_or_else(|e| e.into_inner());
    if builder.base == base {
        *builder = Builder::default();
        ACTIVE.store(false, Ordering::Relaxed);
    }
}

/// Import resolver wrapper: redirects the three build exports when armed.
pub struct Intercept<'a>(pub &'a dyn ImportResolver);

impl ImportResolver for Intercept<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        if armed()
            && dll.eq_ignore_ascii_case(BUILDER)
            && let ImportSymbol::Name { name, .. } = symbol
            && let Some(slot) = NAMES.iter().position(|&n| n == name.as_str())
            && matches!(slot, BUILD | REHYDRATE | COPY)
            && real(slot) != 0
        {
            return Resolution::Found {
                address: hook_for(slot),
                provenance: Provenance::Hle,
            };
        }
        self.0.resolve(dll, symbol)
    }
}

/// Call counts for the three hooked exports (build, rehydrate, copy).
pub fn calls() -> [u64; 3] {
    std::array::from_fn(|i| CALLS[i].load(Ordering::Relaxed))
}

/// How many hooked calls skipped the software XboxBvhBuilder DLL path.
pub fn skipped_dll() -> u64 {
    SKIPPED_DLL.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_gpu::native::hw_rt::{
        BATCHED_DESC2_BYTES, BUILD_DESC_BYTES, GEOMETRY_DESC_BYTES, INSTANCE_DESC_BYTES,
        HwRtCommand, HwRtInstance, RawBatchedDesc2, RawBuildDesc, dxgi, kind,
        parse_build_from_parts, parse_triangle_geometry,
    };

    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn bvh_builder_export_names_match_metalx() {
        assert_eq!(NAMES.len(), 7);
        assert!(NAMES[BUILD].contains("BuildRaytracingAccelerationStructureBatched2X"));
        assert!(NAMES[REHYDRATE].contains("RehydrateRaytracingAccelerationStructureBatched2X"));
        assert!(NAMES[COPY].contains("CopyRaytracingAccelerationStructure"));
    }

    #[test]
    fn bvh_builder_parse_blas_and_tlas_descriptors() {
        let mut geo = [0u8; GEOMETRY_DESC_BYTES];
        put32(&mut geo, 0, 0);
        put32(&mut geo, 4, 1);
        put64(&mut geo, 8, 0);
        put32(&mut geo, 16, dxgi::R16_UINT);
        put32(&mut geo, 20, dxgi::R32G32B32_FLOAT);
        put32(&mut geo, 24, 3);
        put32(&mut geo, 28, 3);
        put64(&mut geo, 32, 0x1110);
        put64(&mut geo, 40, 0x2220);
        put64(&mut geo, 48, 12);
        let g = parse_triangle_geometry(&geo).unwrap();
        assert_eq!((g.vertex_va, g.index_va, g.vertex_count, g.index_count), (0x2220, 0x1110, 3, 3));

        let mut inst = [0u8; INSTANCE_DESC_BYTES];
        for (i, v) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .into_iter()
            .enumerate()
        {
            put32(&mut inst, i * 4, v.to_bits());
        }
        put32(&mut inst, 48, 0xab00_0005);
        put32(&mut inst, 52, 0x0100_0002);
        put64(&mut inst, 56, 0xDEAD_0001);
        let i = HwRtInstance::parse(&inst).unwrap();
        assert_eq!(i.instance_id, 5);
        assert_eq!(i.mask, 0xab);
        assert_eq!(i.contribution, 2);
        assert_eq!(i.flags, 1);
        assert_eq!(i.blas_va, 0xDEAD_0001);

        let mut build = [0u8; BUILD_DESC_BYTES];
        put64(&mut build, 0, 0xC0_FFEE);
        put32(&mut build, 8, kind::TOP);
        put32(&mut build, 16, 1);
        put64(&mut build, 24, inst.as_ptr() as u64);
        put64(&mut build, 40, 0x5C_0000);
        let raw = RawBuildDesc::parse(&build).unwrap();
        let cmd = parse_build_from_parts(&raw, None, Some(&inst), false).unwrap();
        let HwRtCommand::Tlas(t) = cmd else {
            panic!("{cmd:?}");
        };
        assert_eq!(t.dest_va, 0xC0_FFEE);
        assert_eq!(t.instances[0].blas_va, 0xDEAD_0001);
        assert_eq!(t.instance_count, 1);
        assert_eq!(t.instance_descs_va, inst.as_ptr() as u64);

        let mut batched = [0u8; BATCHED_DESC2_BYTES];
        batched[..BUILD_DESC_BYTES].copy_from_slice(&build);
        let b = RawBatchedDesc2::parse(&batched).unwrap();
        assert_eq!(b.build.dest, 0xC0_FFEE);
        assert_eq!(b.tail, [0, 0]);
    }

    #[test]
    fn bvh_builder_intercept_off_resolves_through() {
        ACTIVE.store(false, Ordering::Relaxed);
        struct Inner;
        impl ImportResolver for Inner {
            fn resolve(&self, _dll: &str, _symbol: &ImportSymbol) -> Resolution {
                Resolution::Found {
                    address: 0x1234,
                    provenance: Provenance::Title,
                }
            }
        }
        let r = Intercept(&Inner).resolve(
            BUILDER,
            &ImportSymbol::Name {
                hint: 0,
                name: NAMES[BUILD].into(),
            },
        );
        assert!(matches!(
            r,
            Resolution::Found {
                address: 0x1234,
                provenance: Provenance::Title
            }
        ));
    }
}
