//! Metal Shader Converter (`libmetalirconverter`) loaded at run time: DXIL container -> metallib.
//!
//! The library is Apple's and not redistributable here, so it is dlopen'ed from a path the user
//! supplies (`BAREMETAL_MSC_DYLIB`). The C API is declared by hand from `metal_irconverter.h`.

use std::ffi::{CStr, CString, c_char, c_void};
use baremetal_backend::backend::{RootLayout, RootParam};

type Create = unsafe extern "C" fn() -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type FromDxil = unsafe extern "C" fn(*const u8, usize, i32) -> *mut c_void;
type Compile =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void, *mut *mut c_void) -> *mut c_void;
type Stage = unsafe extern "C" fn(*const c_void) -> i32;
type GetLib = unsafe extern "C" fn(*const c_void, i32, *mut c_void) -> bool;
type LibSize = unsafe extern "C" fn(*const c_void) -> usize;
type LibBytes = unsafe extern "C" fn(*const c_void, *mut u8) -> usize;
type ErrCode = unsafe extern "C" fn(*mut c_void) -> u32;
type SetEntry = unsafe extern "C" fn(*mut c_void, *const c_char);
type Payload = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type MakeSignature = unsafe extern "C" fn(*const Descriptor, *mut *mut c_void) -> *mut c_void;
type SetSignature = unsafe extern "C" fn(*mut c_void, *const c_void);
type SetFlags = unsafe extern "C" fn(*mut c_void, u32);
type SetDualSource = unsafe extern "C" fn(*mut c_void, u32);
type SetBool = unsafe extern "C" fn(*mut c_void, bool);
/// `IRCompilerSetMinimumGPUFamily(IRCompiler*, IRGPUFamily)`.
type SetFamily = unsafe extern "C" fn(*mut c_void, u32);
/// `IRCompilerSetMinimumDeploymentTarget(IRCompiler*, IROperatingSystem, const char*)`.
type SetDeployment = unsafe extern "C" fn(*mut c_void, u32, *const c_char);
/// `IROperatingSystem_macOS`.
const OS_MACOS: u32 = 0;
const APPLE10: u32 = 1010;

/// `IRDualSourceBlendingConfigurationForceEnabled`: one target's two sources are shader outputs
/// 0 and 1, both `[[color(0)]]` (`index(0)` and `index(1)`).
const DUAL_SOURCE_ON: u32 = 1;
/// `IRCompilerSupportUnAlignedTypedBuffers(IRCompiler*, bool)`, a C++ symbol (no C name in the
/// header) of the converters that have it, D3DMetal 4.0b3's among them. Off by default: a typed
/// buffer load or store indexes the texture buffer from its start and ignores the element offset
/// in the entry's metadata (bits 32-39, `textureViewOffsetInElements`), so a view that starts
/// inside a 16-byte unit reads and writes the elements before its own. On, the shader adds it.
const UNALIGNED_TYPED: &std::ffi::CStr = c"_Z38IRCompilerSupportUnAlignedTypedBuffersP10IRCompilerb";

/// `IRShaderStageMesh`.
pub const STAGE_MESH: i32 = 5;
const STAGE_AMPLIFICATION: i32 = 6;
const REFLECTION_VERSION_1_0: u32 = 1;

/// `IRVersionedMSInfo` (version followed by `IRMSInfo_1_0`). The single-member union
/// is 4-aligned, so flattening it preserves the C layout: 32 bytes, threads at offset 20.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MeshInfo {
    version: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub topology: u32,
    pub payload_bytes: u32,
    pub threads: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AmplificationInfo {
    version: u32,
    threads: [u32; 3],
    payload_bytes: u32,
}

/// Reflected entry point and dispatch limits, kept together with the converted library.
#[derive(Clone, Debug)]
pub struct MeshStage {
    pub entry: String,
    pub info: MeshInfo,
}

/// `IRRootParameter1`: type, a 16-byte union (constants `{register, space, count}`, descriptor
/// `{register, space, flags}`), shader visibility (all).
#[repr(C)]
struct Parameter {
    kind: u32,
    union: [u64; 2],
    visibility: u32,
}

/// `IRVersionedRootSignatureDescriptor` with version 1.1 (`IRRootSignatureDescriptor1`, no static
/// samplers).
#[repr(C)]
struct Descriptor {
    version: u32,
    /// The union that follows is 8-aligned.
    _pad: u32,
    count: u32,
    parameters: *const Parameter,
    samplers: u32,
    static_samplers: *const c_void,
    flags: u32,
}

/// `IRRootSignatureFlagCBVSRVUAVHeapDirectlyIndexed | IRRootSignatureFlagSamplerHeapDirectlyIndexed`.
const HEAPS_DIRECTLY_INDEXED: u32 = 0x400 | 0x800;
/// `IRCompatibilityFlagBoundsCheck`.
const BOUNDS_CHECK: u32 = 1;
/// `IRCompatibilityFlagTextureMinLODClamp`: samples honour the minimum LOD clamp a texture entry
/// carries (`IRDescriptorTableSetTexture`'s `minLODClamp`). Without it the converter ignores it.
const TEXTURE_MIN_LOD_CLAMP: u32 = 1 << 2;
/// `IRCompatibilityFlagSamplerLODBias`: samples add the LOD bias a sampler entry carries
/// (`IRDescriptorTableSetSampler`'s `lodBias`). Without it the converter ignores it.
const SAMPLER_LOD_BIAS: u32 = 1 << 3;
/// `IRCompatibilityFlagSampleNaNToZero` (cleared by `BAREMETAL_METAL_FAST_IR=1` / `safe` when present).
const SAMPLE_NAN_TO_ZERO: u32 = 1 << 5;
/// Bits `BAREMETAL_METAL_FAST_IR=1` clears (includes bounds-check — unsafe for Apple 7/8/9 geometry).
const FAST_IR_CLEAR: u32 = BOUNDS_CHECK | SAMPLE_NAN_TO_ZERO;
/// Bits `BAREMETAL_METAL_FAST_IR=safe` / `2` clears: Apple 9 handles LOD bias / NaN-to-zero natively;
/// bounds-check stays on so OOB mesh/vertex reads cannot return garbage vertices.
const FAST_IR_SAFE_CLEAR: u32 = SAMPLE_NAN_TO_ZERO | SAMPLER_LOD_BIAS;

/// `BAREMETAL_METAL_FAST_IR` mode. Default off (`0` / unset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastIrMode {
    /// Unset / `0`: today's default compatibility mask.
    Off,
    /// `1`: strip bounds-check and sample-NaN-to-zero (−4.1 ms GPU; black bunk shards on Apple 9).
    Full,
    /// `safe` / `2`: keep bounds-check; strip only Apple9-safe redundant flags.
    Safe,
}

/// `BAREMETAL_METAL_FAST_IR`: `1` = full, `safe`/`2` = Apple9-safe, else off. Default off.
fn metal_fast_ir() -> FastIrMode {
    static MODE: std::sync::OnceLock<FastIrMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("BAREMETAL_METAL_FAST_IR").as_deref() {
        Ok("1") => FastIrMode::Full,
        Ok("safe" | "2") => FastIrMode::Safe,
        _ => FastIrMode::Off,
    })
}

/// `BAREMETAL_METAL_MSC_FLAGS=<u32>` (hex `0x…` or decimal): exact `IRCompilerSetCompatibilityFlags`
/// mask, overriding the default and `BAREMETAL_METAL_FAST_IR`. Default unset.
fn metal_msc_flags() -> Option<u32> {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var("BAREMETAL_METAL_MSC_FLAGS").ok()?;
        let t = raw.trim();
        if t.is_empty() {
            return None;
        }
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            u32::from_str_radix(hex, 16).ok()
        } else {
            t.parse().ok()
        }
    })
}

/// Resolve the converter compatibility flags. `custom` is set when `BAREMETAL_METAL_FAST_IR` or
/// `BAREMETAL_METAL_MSC_FLAGS` altered the default — those conversions must enter the IR disk
/// cache under a distinct key so they never collide with today's libraries.
pub(crate) fn resolve_compat_flags(
    bounds_checked: bool,
    fast_ir: FastIrMode,
    msc_flags: Option<u32>,
) -> (u32, bool) {
    let mut flags =
        (if bounds_checked { BOUNDS_CHECK } else { 0 }) | TEXTURE_MIN_LOD_CLAMP | SAMPLER_LOD_BIAS;
    let mut custom = false;
    match fast_ir {
        FastIrMode::Off => {}
        FastIrMode::Full => {
            flags &= !FAST_IR_CLEAR;
            custom = true;
        }
        FastIrMode::Safe => {
            flags &= !FAST_IR_SAFE_CLEAR;
            custom = true;
        }
    }
    if let Some(mask) = msc_flags {
        flags = mask;
        custom = true;
    }
    (flags, custom)
}

fn compat_flags(bounds_checked: bool) -> (u32, bool) {
    resolve_compat_flags(bounds_checked, metal_fast_ir(), metal_msc_flags())
}

fn log_compat_override_once(flags: u32) {
    static TOLD: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    let _ = TOLD.get_or_init(|| {
        tracing::info!(
            flags = format_args!("0x{flags:x}"),
            "metal: MSC compat flags override (BAREMETAL_METAL_FAST_IR / BAREMETAL_METAL_MSC_FLAGS)"
        );
    });
}

impl Parameter {
    fn of(p: &RootParam) -> Parameter {
        // IRRootParameterType: table 0, 32-bit constants 1, CBV 2, SRV 3, UAV 4.
        let (kind, register, space, extra) = match *p {
            RootParam::Constants {
                register,
                space,
                dwords,
            } => (1, register, space, dwords),
            RootParam::Cbv { register, space } => (2, register, space, 0),
            RootParam::Srv { register, space } => (3, register, space, 0),
            RootParam::Uav { register, space } => (4, register, space, 0),
        };
        Parameter {
            kind,
            union: [
                u64::from(register) | u64::from(space) << 32,
                u64::from(extra),
            ],
            visibility: 0,
        }
    }
}

/// Logs a slow conversion (and whether the disk cache had it).
fn note(started: std::time::Instant, dxil: usize, hit: bool) {
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        eprintln!(
            "metal: library conversion {ms} ms (dxil {dxil} bytes, from the disk cache: {hit})"
        );
    }
}

/// `IRResourceLocation`: where the converter puts one resource of a root signature in the
/// top-level argument buffer.
#[repr(C)]
struct Location {
    kind: u32,
    space: u32,
    slot: u32,
    offset: u32,
    size: u64,
    name: *const c_char,
}

type Count = unsafe extern "C" fn(*const c_void) -> usize;
type Locations = unsafe extern "C" fn(*const c_void, *mut Location);

/// The converter's root signature for `l` (destroyed with `IRRootSignatureDestroy`), or the code
/// it refused it with.
///
/// # Safety
/// `h` is the converter's dlopen handle.
unsafe fn make_signature(h: *mut c_void, l: &RootLayout) -> Result<*mut c_void, u32> {
    let params: Vec<Parameter> = l.params.iter().map(Parameter::of).collect();
    // `IRStaticSamplerDescriptor` (`D3D12_STATIC_SAMPLER_DESC`): the layout's ten words,
    // then register n, space 0, visibility all.
    let samplers: Vec<[u32; 13]> = l
        .static_samplers
        .iter()
        .enumerate()
        .map(|(n, w)| {
            let mut d = [0u32; 13];
            d[..10].copy_from_slice(w);
            d[10] = n as u32;
            d
        })
        .collect();
    let d = Descriptor {
        version: 2,
        _pad: 0,
        count: params.len() as u32,
        parameters: params.as_ptr(),
        samplers: samplers.len() as u32,
        static_samplers: samplers.as_ptr().cast(),
        flags: HEAPS_DIRECTLY_INDEXED,
    };
    let mut err = std::ptr::null_mut();
    // SAFETY: the converter's documented C API; `d` and what it points at outlive the call.
    unsafe {
        let signature =
            sym::<MakeSignature>(h, "IRRootSignatureCreateFromDescriptor")(&d, &mut err);
        if signature.is_null() {
            return Err(if err.is_null() {
                0
            } else {
                let code = sym::<ErrCode>(h, "IRErrorGetCode")(err);
                sym::<Destroy>(h, "IRErrorDestroy")(err);
                code
            });
        }
        Ok(signature)
    }
}

pub struct Msc {
    h: *mut c_void,
    /// Which converter this is (its path, size and modification time): part of the library cache's keys.
    id: String,
    /// Whether conversions target this Mac's GPU family and macOS (`BAREMETAL_MSC_TARGET`).
    target: TargetMode,
}

/// What `BAREMETAL_MSC_TARGET` asks of the converter (#745).
#[derive(Clone, Debug, PartialEq, Eq)]
enum TargetMode {
    /// The converter's own minimum GPU family and deployment target, as before.
    Off,
    /// Every conversion targets [`Target`], cached under keys of its own.
    On(Target),
    /// Only the selected DXIL digests use the device's GPU family.
    Variants { dxil: Vec<blake3::Hash>, target: Target },
    /// Conversions are made as with `Off`; each one is also made with [`Target`] and
    /// compared, and the counts are logged ([`check_target`]).
    Check(Target),
}

/// The minimum GPU family and macOS version the converter is told to target (#745). Its header
/// says a newer family or OS "may enable the compiler to emit MetalIR further optimized" for it;
/// what changes is not documented, hence the experiment and its check mode.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Target {
    /// `IRGPUFamily`, whose numbers are `MTLGPUFamily`'s: AppleN is 1000 + N, Metal3 5001.
    family: u32,
    /// The macOS version, `<major>.0.0`; none leaves the converter's own (15.0.0 for 4.0.3).
    macos: Option<CString>,
    /// Both, as the library cache keys hold them.
    key: String,
}

impl Target {
    fn new(family: u32, macos_major: u32) -> Target {
        let macos = format!("{macos_major}.0.0");
        Target {
            family,
            key: format!("min-gpu-family {family} macos {macos}"),
            macos: Some(CString::new(macos).unwrap()),
        }
    }

    /// The family alone, which check mode also compares.
    fn family_only(&self) -> Target {
        Target { family: self.family, macos: None, key: format!("min-gpu-family {}", self.family) }
    }

    /// The default Metal device's newest family the converter knows, and the running macOS.
    /// guess (#745): libraries are cached per Mac and converter and only this OS loads them, so
    /// the OS that runs them is the target, at `.0` so a point update keeps the cache warm. The
    /// header warns that a target newer than the converter's SDK may fail to link: check mode
    /// counts that as a refusal.
    fn of_this_mac() -> Option<Target> {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};
        let dev = MTLCreateSystemDefaultDevice()?;
        let family = newest_family(|f| dev.supportsFamily(MTLGPUFamily(f as isize)))?;
        let (mut buf, mut len) = ([0u8; 32], 32usize);
        // SAFETY: `kern.osproductversion` is a string of at most `len` bytes, written into `buf`.
        let read = unsafe {
            libc::sysctlbyname(c"kern.osproductversion".as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0)
        };
        let version = std::str::from_utf8(buf.get(..len)?).ok().filter(|_| read == 0)?;
        Some(Target::new(family, major_version(version)?))
    }
}

/// The newest `IRGPUFamily` that `supports` reports: Apple10 down to Apple6, else Metal3.
fn newest_family(supports: impl Fn(u32) -> bool) -> Option<u32> {
    (1006..=APPLE10).rev().chain([5001]).find(|&f| supports(f))
}

/// The major number of a version such as `26.7.3` (a sysctl string ends in NUL).
fn major_version(version: &str) -> Option<u32> {
    version.trim_end_matches('\0').split('.').next()?.parse().ok().filter(|&m| m > 0)
}

/// [`TargetMode`] for a `BAREMETAL_MSC_TARGET` value (`None`: unset), `target` giving the
/// device's or why there is none. Unset, empty and `0` are off; `1` is on; `check` checks; another
/// value warns and is off.
fn target_mode(value: Option<&str>, target: impl FnOnce() -> Result<Target, &'static str>) -> TargetMode {
    let mode: fn(Target) -> TargetMode = match value.map(str::trim) {
        None | Some("" | "0") => return TargetMode::Off,
        Some("1") => TargetMode::On,
        Some("check") => TargetMode::Check,
        Some(v) => {
            tracing::warn!("metal: BAREMETAL_MSC_TARGET={v} is not 0, 1 or check: off");
            return TargetMode::Off;
        }
    };
    let t = match target() {
        Ok(t) => t,
        Err(why) => {
            tracing::warn!("metal: BAREMETAL_MSC_TARGET: {why}: off");
            return TargetMode::Off;
        }
    };
    tracing::info!("metal: shader converter target: GPU family {}, macOS {:?} (#745)", t.family, t.macos);
    mode(t)
}

fn apple10_variant_mode(value: Option<&str>, device: impl FnOnce() -> Option<Target>) -> TargetMode {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return TargetMode::Off;
    };
    let Ok(dxil) = value.split(',').map(|s| blake3::Hash::from_hex(s.trim())).collect::<Result<Vec<_>, _>>() else {
        tracing::warn!("metal: Apple-10 experiment expects a comma-separated list of DXIL BLAKE3 hashes");
        return TargetMode::Off;
    };
    let Some(device) = device().filter(|target| target.family == APPLE10) else {
        tracing::warn!("metal: Apple-10 experiment needs an Apple-10 GPU and a converter with minimum family selection");
        return TargetMode::Off;
    };
    TargetMode::Variants { dxil, target: device.family_only() }
}

/// Check mode's counts (#745), per conversion asked for (a library asked for again, from the disk
/// cache or by another pipeline, counts again): compared, identical, changed, refused by the
/// converter with the target only, changed and not loaded by Metal; the changed ones' bytes
/// without and with; identical with the family alone.
type CheckCounts = [std::sync::atomic::AtomicU64; 8];
static CHECKED: CheckCounts = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Check mode: `on` is the conversion with the target of a library converted without it to `off`,
/// `family` the conversion with the family alone. Adds the outcome to `counts`, warns about each
/// refusal, and logs the counts at the first conversion and at every 100th.
fn check_target(counts: &CheckCounts, off: &[u8], on: Result<Vec<u8>, ConvError>, family: Result<Vec<u8>, ConvError>) {
    use std::sync::atomic::Ordering::Relaxed;
    let [total, same, changed, refused, unloaded, off_bytes, on_bytes, family_same] = counts;
    if family.is_ok_and(|f| f == off) {
        family_same.fetch_add(1, Relaxed);
    }
    match on {
        Ok(on) if on == off => _ = same.fetch_add(1, Relaxed),
        Ok(on) => {
            changed.fetch_add(1, Relaxed);
            off_bytes.fetch_add(off.len() as u64, Relaxed);
            on_bytes.fetch_add(on.len() as u64, Relaxed);
            let loaded = objc2_metal::MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "no Metal device".to_string())
                .and_then(|dev| crate::metal::load_library(&dev, &on).map(drop));
            if let Err(e) = loaded {
                unloaded.fetch_add(1, Relaxed);
                tracing::warn!("metal: converter target check: Metal refused a library made with the target: {e}");
            }
        }
        Err(e) => {
            refused.fetch_add(1, Relaxed);
            tracing::warn!("metal: converter target check: refused with the target only: {e}");
        }
    }
    let n = total.fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_multiple_of(100) {
        let [s, c, r, u, ob, nb, f] = [same, changed, refused, unloaded, off_bytes, on_bytes, family_same].map(|a| a.load(Relaxed));
        tracing::info!(
            "metal: converter target check (#745): {n} conversions, {s} identical, {c} changed ({ob} -> {nb} bytes), \
             {r} refused with the target, {u} not loaded by Metal; {f} identical with the family alone"
        );
    }
}

// SAFETY: the handle is a dlopen handle; every conversion makes and destroys its own IR objects.
unsafe impl Send for Msc {}
// SAFETY: as above, no state is shared between calls.
unsafe impl Sync for Msc {}

/// A converter failure: the `IRError` code and the converter's own message.
#[derive(Debug)]
pub struct ConvError {
    pub code: u32,
    pub msg: String,
}

impl std::fmt::Display for ConvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IRError code {}: {}", self.code, self.msg)
    }
}

fn sym<T: Copy>(h: *mut c_void, name: &str) -> T {
    let n = CString::new(name).unwrap();
    // SAFETY: h is a live dlopen handle and T is the function-pointer type of the named C symbol.
    let p = unsafe { libc::dlsym(h, n.as_ptr()) };
    assert!(!p.is_null(), "missing symbol {name}");
    // SAFETY: T is a pointer-sized fn pointer type.
    unsafe { std::mem::transmute_copy(&p) }
}

/// Convert a device or converter lookup into an optional test fixture, preserving its error.
pub fn test_resource<T>(resource: Result<T, impl AsRef<str>>) -> Option<T> {
    resource.inspect_err(|error| skip_or_fail(error.as_ref())).ok()
}

/// The converter for shader tests. Probe the configured library once per test process, including
/// overrides that the dynamic loader resolves by name. Each caller applies the current skip policy.
pub fn converter_for_test() -> Option<&'static Msc> {
    static CONVERTER: std::sync::OnceLock<Result<Msc, String>> = std::sync::OnceLock::new();
    test_resource(CONVERTER.get_or_init(Msc::try_open_default).as_ref())
}

/// Where Apple's installer puts the converter (universal binary); `BAREMETAL_MSC_DYLIB` overrides.
pub const DEFAULT_DYLIB: &str = "/usr/local/lib/libmetalirconverter.dylib";

/// Note a skipped GPU test, or fail it when `BAREMETAL_REQUIRE_GPU` is on (nightly and `verify.sh full`),
/// so a missing converter cannot turn the suite into silent passes. Unset, empty or `0` is off.
pub fn skip_or_fail(what: &str) {
    let on = std::env::var("BAREMETAL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    assert!(!on, "BAREMETAL_REQUIRE_GPU is set but {what}");
    eprintln!("skipped: {what}");
}

/// The converter to load, and whether `BAREMETAL_MSC_DYLIB` named it (an empty value counts as
/// unset, as in `native-setup.sh`).
fn dylib_path(var: Option<String>) -> (String, bool) {
    match var.filter(|v| !v.is_empty()) {
        Some(v) => (v, true),
        None => (DEFAULT_DYLIB.into(), false),
    }
}

/// The start-up line naming the loaded converter (`id`: its path, size and modification time),
/// and a warning when it is not the installed default. The library exposes no version to log:
/// its Mach-O current version is 0.0.0 and the C API has no version call.
fn load_note(path: &str, from_var: bool, id: &str) -> (String, Option<String>) {
    let source = if from_var { "BAREMETAL_MSC_DYLIB" } else { "the installed default" };
    let note = format!("metal: shader converter {id} (from {source})");
    let warn = (path != DEFAULT_DYLIB).then(|| {
        format!(
            "metal: the shader converter is not {DEFAULT_DYLIB}; a copy other than Apple's package \
             may convert shaders differently (a non-Apple copy drew no loading-screen art, #295)"
        )
    });
    (note, warn)
}

/// An export that Apple's converter has from 3.0 on (function constants), and no earlier release
/// has: 1.0, 1.1 and 2.1 lack it, 3.0 and 4.0 beta 3 export it. The C API has no version call,
/// so the generation is told by what the library exports.
const FIRST_IN_3_0: &str = "IRCompilerSetFunctionConstantResourceSpace";

/// Why the converter at `path` cannot be used, if it is older than 3.0 (`has`: whether the library
/// exports a symbol). Converters before 3.0 take every 1D and 2D texture as an array type (their
/// manual, "Texture arrays"), and 3.0 made plain types the default. The host binds a 2D texture
/// as a plain 2D view, which is what 3.0 and later expect: through an older converter, a compute
/// shader's writes to such a texture are dropped and the memory stays zero, with no error from
/// Metal (`a_texture_compute_writes_is_copied_back_into_title_memory` fails on 1.1 and 2.1, and
/// passes on them with the views made as 2D arrays, which in turn fails on 3.0). That is the
/// missing loading art of #295, whose converter (Unreal Engine 5.6's, `D3DRendererMetal-30.2`) is
/// older than Apple's 2.1 (`31.2`).
fn too_old(path: &str, has: impl Fn(&str) -> bool) -> Option<String> {
    (!has(FIRST_IN_3_0)).then(|| {
        format!(
            "{path} is a Metal Shader Converter older than 3.0 (it does not export {FIRST_IN_3_0}). \
             Converters before 3.0 need every 1D and 2D texture bound as an array, and this host \
             binds plain ones, so their shaders would read and write nothing (#295). Install \
             Apple's 3.0 or newer from https://developer.apple.com/metal/shader-converter/"
        )
    })
}

impl Msc {
    /// Opens `BAREMETAL_MSC_DYLIB` if set, else the installed default.
    /// Logs, once per run, which converter it loaded (#295: a non-Apple copy drew no loading art),
    /// or why none was.
    pub fn try_open_default() -> Result<Msc, String> {
        let (path, from_var) = dylib_path(std::env::var("BAREMETAL_MSC_DYLIB").ok());
        let opened = Msc::open(&path);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| match &opened {
            Ok(msc) => {
                let (note, warn) = load_note(&path, from_var, &msc.id);
                tracing::info!("{note}");
                if let Some(w) = warn {
                    tracing::warn!("{w}");
                }
            }
            Err(e) => tracing::error!("metal: no shader converter: {e}"),
        });
        opened
    }

    /// Opens `BAREMETAL_MSC_DYLIB` if set, else the installed default, panicking on failure.
    pub fn open_default() -> Msc {
        Self::try_open_default().unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn open(path: &str) -> Result<Msc, String> {
        let target = baremetal_core::switches::MSC_TARGET.var().ok();
        let variants = baremetal_core::switches::MSC_APPLE10_VARIANTS.var().ok();
        Self::open_with_targets(path, target.as_deref(), variants.as_deref())
    }

    #[cfg(test)]
    pub(crate) fn open_variant_test(selection: Option<&str>) -> Result<Msc, String> {
        let (path, _) = dylib_path(std::env::var("BAREMETAL_MSC_DYLIB").ok());
        Self::open_with_targets(&path, None, selection)
    }

    fn open_with_targets(path: &str, target: Option<&str>, variants: Option<&str>) -> Result<Msc, String> {
        let c = CString::new(path).unwrap();
        // SAFETY: dlopen of a user-named library.
        let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW) };
        if h.is_null() {
            // SAFETY: dlerror returns a C string or null.
            let e = unsafe { libc::dlerror() };
            let e = if e.is_null() {
                "?".into()
            } else {
                // SAFETY: non-null NUL-terminated string from dlerror.
                unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
            };
            return Err(format!("dlopen {path}: {e}"));
        }
        let has = |name: &str| {
            let n = CString::new(name).unwrap();
            // SAFETY: h is a live dlopen handle.
            !unsafe { libc::dlsym(h, n.as_ptr()) }.is_null()
        };
        if let Some(e) = too_old(path, has) {
            // SAFETY: h came from dlopen above and nothing from it is kept.
            unsafe { libc::dlclose(h) };
            return Err(e);
        }
        let id = std::fs::metadata(path)
            .map(|m| format!("{path} {} {:?}", m.len(), m.modified().ok()))
            .unwrap_or_else(|_| path.to_owned());
        let can_set_family = has("IRCompilerSetMinimumGPUFamily");
        let device = std::cell::OnceCell::new();
        let this_mac = || device.get_or_init(Target::of_this_mac).clone();
        let target = target_mode(target, || {
            if !can_set_family || !has("IRCompilerSetMinimumDeploymentTarget") {
                return Err("the shader converter lacks IRCompilerSetMinimumGPUFamily or IRCompilerSetMinimumDeploymentTarget");
            }
            this_mac().ok_or("no Apple or Metal 3 GPU family, or no macOS version")
        });
        let target = if target == TargetMode::Off {
            apple10_variant_mode(variants, || can_set_family.then(this_mac).flatten())
        } else {
            target
        };
        Ok(Msc { h, id, target })
    }

    /// The target a conversion uses for this exact DXIL.
    fn applied_target(&self, dxil: &[u8]) -> Option<&Target> {
        match &self.target {
            TargetMode::On(t) => Some(t),
            TargetMode::Variants { dxil: selected, target } =>
                selected.contains(&blake3::hash(dxil)).then_some(target),
            TargetMode::Off | TargetMode::Check(_) => None,
        }
    }

    /// What tells [`Self::applied_target`] apart in other keys made from the DXIL (Metal's
    /// compiler-crash memo): none when conversions use the converter's defaults.
    pub(crate) fn target_key(&self, dxil: &[u8]) -> Option<&str> {
        self.applied_target(dxil).map(|t| t.key.as_str())
    }

    /// Keep the stage positions when only part of a render pipeline has a target.
    pub(crate) fn pipeline_target_key(&self, stages: &[&[u8]]) -> Option<std::borrow::Cow<'_, str>> {
        match &self.target {
            TargetMode::On(target) => Some(target.key.as_str().into()),
            TargetMode::Variants { target, .. } => {
                let mask: String = stages.iter().map(|dxil| {
                    if self.applied_target(dxil).is_some() { '1' } else { '0' }
                }).collect();
                mask.contains('1').then(|| format!("variants/{mask}/{}", target.key).into())
            }
            TargetMode::Off | TargetMode::Check(_) => None,
        }
    }

    /// Whether `dxil` is converted with [`UNALIGNED_TYPED`] on: it has typed buffers, the
    /// converter has the switch, and `BAREMETAL_MSC_UNALIGNED_TYPED` is not `0` (the A/B: the
    /// shader then ignores the element offset, as before 27 November).
    fn unaligned_typed(&self, dxil: &[u8]) -> bool {
        self.converts_unaligned_typed() && baremetal_backend::dxil::dxil_uses_typed_buffers(dxil)
    }

    /// Whether typed-buffer modules are converted with [`UNALIGNED_TYPED`] on: the converter
    /// has the switch and `BAREMETAL_MSC_UNALIGNED_TYPED` is not `0`.
    pub(crate) fn converts_unaligned_typed(&self) -> bool {
        static WANTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wanted = *WANTED.get_or_init(|| std::env::var_os("BAREMETAL_MSC_UNALIGNED_TYPED").is_none_or(|v| v != "0"));
        // SAFETY: `h` is a live dlopen handle.
        wanted && !unsafe { libc::dlsym(self.h, UNALIGNED_TYPED.as_ptr()) }.is_null()
    }

    /// The cache key of [`Self::convert_with`]'s library (`layout`: the root layout's `Debug`
    /// text). The only way that key is made, so it always holds the switch [`Self::compiled`]
    /// converts `dxil` with ([`Self::unaligned_typed`]) and no call site can pass another.
    fn library_cache_key(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: &str,
        dual_source: bool,
        bounds_checked: bool,
    ) -> String {
        library_key(
            dxil,
            entry,
            layout,
            dual_source,
            self.unaligned_typed(dxil),
            self.applied_target(dxil),
            &self.id,
            bounds_checked,
        )
    }

    /// The cache key of [`Self::convert_mesh_with`]'s library and reflection, made as
    /// [`Self::library_cache_key`] is: the only way it is made, with the switch the conversion
    /// itself uses (#476 was a mesh key without it).
    fn mesh_cache_key(&self, dxil: &[u8], layout: &str, bounds_checked: bool) -> String {
        mesh_key(
            dxil,
            layout,
            self.unaligned_typed(dxil),
            self.applied_target(dxil),
            &self.id,
            bounds_checked,
        )
    }

    /// DXIL (a DXBC-wrapped container) -> (shader stage, metallib bytes). Stage 8 is compute (`IRShaderStage`).
    pub fn convert(&self, dxil: &[u8], entry: Option<&str>) -> Result<(i32, Vec<u8>), ConvError> {
        self.convert_with(dxil, entry, None, false)
    }

    /// Where the converter lays out `l` in the top-level argument buffer: (resource type, space,
    /// register, byte offset, size) per resource, as `IRRootSignatureGetResourceLocations` gives.
    pub fn locations(&self, l: &RootLayout) -> Result<Vec<(u32, u32, u32, u32, u64)>, ConvError> {
        let h = self.h;
        // SAFETY: the converter's documented C API; the signature is destroyed below.
        unsafe {
            let signature = make_signature(h, l).map_err(|code| ConvError {
                code,
                msg: "the root signature was refused".into(),
            })?;
            let n = sym::<Count>(h, "IRRootSignatureGetResourceCount")(signature);
            let mut v: Vec<Location> = (0..n)
                .map(|_| Location {
                    kind: 0,
                    space: 0,
                    slot: 0,
                    offset: 0,
                    size: 0,
                    name: std::ptr::null(),
                })
                .collect();
            sym::<Locations>(h, "IRRootSignatureGetResourceLocations")(signature, v.as_mut_ptr());
            sym::<Destroy>(h, "IRRootSignatureDestroy")(signature);
            Ok(v.iter()
                .map(|l| (l.kind, l.space, l.slot, l.offset, l.size))
                .collect())
        }
    }

    /// [`Self::convert`] with the top-level argument buffer laid out as `layout` says (for DXIL
    /// that carries no root signature), and out-of-range raw buffer accesses made safe if it asks.
    /// `dual_source`: the pixel shader's second output is target 0's second blend source, which
    /// the converter only emits as `[[color(0) index(1)]]` when told.
    /// In check mode, the library is also converted with the target and compared ([`check_target`]).
    pub fn convert_with(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
    ) -> Result<(i32, Vec<u8>), ConvError> {
        let made = self.convert_cached(dxil, entry, layout, dual_source);
        if let (TargetMode::Check(t), Ok((_, off))) = (&self.target, &made) {
            let with = |t: &Target| self.convert_uncached(dxil, entry, layout, dual_source, None, Some(t)).map(|(_, l)| l);
            check_target(&CHECKED, off, with(t), with(&t.family_only()));
        }
        made
    }

    fn convert_cached(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
    ) -> Result<(i32, Vec<u8>), ConvError> {
        let Some(dir) = crate::disk::dir() else {
            return self.convert_uncached(dxil, entry, layout, dual_source, None, self.applied_target(dxil));
        };
        let started = std::time::Instant::now();
        let layout_text = format!("{layout:?}");
        let bounds_checked = layout.is_some_and(|l| l.bounds_checked);
        let key = self.library_cache_key(dxil, entry, &layout_text, dual_source, bounds_checked);
        if let Some((stage, lib)) = crate::disk::read(dir, &key).and_then(|b| {
            let (stage, lib) = b.split_at_checked(4)?;
            Some((i32::from_le_bytes(stage.try_into().ok()?), lib.to_vec()))
        }) {
            note(started, dxil.len(), true);
            return Ok((stage, lib));
        }
        let (stage, lib) = self.convert_uncached(dxil, entry, layout, dual_source, None, self.applied_target(dxil))?;
        crate::disk::write(dir, &key, &[&stage.to_le_bytes()[..], &lib].concat());
        note(started, dxil.len(), false);
        Ok((stage, lib))
    }

    /// Converts a mesh (stage 5) or amplification (6) shader, preserving its reflection.
    /// A separate cache record includes reflection, so an old library-only hit cannot lose it.
    /// In check mode, the library is also converted with the target and compared ([`check_target`]).
    pub fn convert_mesh_with(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        amplification: bool,
    ) -> Result<(Vec<u8>, MeshStage), ConvError> {
        let made = self.convert_mesh_cached(dxil, layout, amplification);
        if let (TargetMode::Check(t), Ok((off, _))) = (&self.target, &made) {
            let with = |t: &Target| self.convert_uncached(dxil, None, layout, false, None, Some(t)).map(|(_, l)| l);
            check_target(&CHECKED, off, with(t), with(&t.family_only()));
        }
        made
    }

    fn convert_mesh_cached(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        amplification: bool,
    ) -> Result<(Vec<u8>, MeshStage), ConvError> {
        let wanted = if amplification {
            STAGE_AMPLIFICATION
        } else {
            STAGE_MESH
        };
        let layout_text = format!("{layout:?}");
        let bounds_checked = layout.is_some_and(|l| l.bounds_checked);
        let key = self.mesh_cache_key(dxil, &layout_text, bounds_checked);
        if let Some(b) = crate::disk::dir().and_then(|dir| crate::disk::read(dir, &key))
            && let Some((stage, lib)) = decode_mesh_cache(&b, wanted)
        {
            return Ok((lib, stage));
        }
        let mut reflection = None;
        let (stage, lib) = self.convert_uncached(dxil, None, layout, false, Some(&mut reflection), self.applied_target(dxil))?;
        if stage != wanted {
            return Err(ConvError {
                code: u32::MAX,
                msg: format!("expected stage {wanted}, got {stage}"),
            });
        }
        let reflected = reflection.ok_or_else(|| ConvError {
            code: u32::MAX,
            msg: "missing mesh reflection".into(),
        })?;
        if let Some(dir) = crate::disk::dir() {
            let i = &reflected.info;
            let words = [
                stage as u32,
                i.max_vertices,
                i.max_primitives,
                i.topology,
                i.payload_bytes,
                i.threads[0],
                i.threads[1],
                i.threads[2],
                reflected.entry.len() as u32,
            ];
            let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            bytes.extend(reflected.entry.as_bytes());
            bytes.extend(&lib);
            crate::disk::write(dir, &key, &bytes);
        }
        Ok((lib, reflected))
    }

    fn reflect_mesh(&self, object: *const c_void, stage: i32) -> Result<MeshStage, ConvError> {
        type CopyMesh = unsafe extern "C" fn(*const c_void, u32, *mut MeshInfo) -> bool;
        type CopyAs = unsafe extern "C" fn(*const c_void, u32, *mut AmplificationInfo) -> bool;
        let fail = || ConvError {
            code: u32::MAX,
            msg: "missing or invalid mesh/amplification reflection".into(),
        };
        // SAFETY: the converter's versioned C ABI, with live objects and storage for version 1.
        unsafe {
            let r = sym::<Create>(self.h, "IRShaderReflectionCreate")();
            if r.is_null() {
                return Err(fail());
            }
            if !sym::<GetLib>(self.h, "IRObjectGetReflection")(object, stage, r) {
                sym::<Destroy>(self.h, "IRShaderReflectionDestroy")(r);
                return Err(fail());
            }
            let entry = sym::<unsafe extern "C" fn(*const c_void) -> *const c_char>(
                self.h,
                "IRShaderReflectionGetEntryPointFunctionName",
            )(r);
            let entry = if entry.is_null() {
                String::new()
            } else {
                CStr::from_ptr(entry).to_string_lossy().into_owned()
            };
            let mut info = MeshInfo::default();
            let ok = match stage {
                STAGE_MESH => {
                    let mut raw = MeshInfo::default();
                    let ok = sym::<CopyMesh>(self.h, "IRShaderReflectionCopyMeshInfo")(
                        r,
                        REFLECTION_VERSION_1_0,
                        &mut raw,
                    );
                    info = raw;
                    sym::<unsafe extern "C" fn(*mut MeshInfo) -> bool>(
                        self.h,
                        "IRShaderReflectionReleaseMeshInfo",
                    )(&mut raw);
                    ok
                }
                STAGE_AMPLIFICATION => {
                    let mut a = AmplificationInfo::default();
                    let ok = sym::<CopyAs>(self.h, "IRShaderReflectionCopyAmplificationInfo")(
                        r,
                        REFLECTION_VERSION_1_0,
                        &mut a,
                    );
                    info.version = a.version;
                    info.threads = a.threads;
                    info.payload_bytes = a.payload_bytes;
                    sym::<unsafe extern "C" fn(*mut AmplificationInfo) -> bool>(
                        self.h,
                        "IRShaderReflectionReleaseAmplificationInfo",
                    )(&mut a);
                    ok
                }
                _ => false,
            };
            sym::<Destroy>(self.h, "IRShaderReflectionDestroy")(r);
            if !ok
                || info.version != REFLECTION_VERSION_1_0
                || entry.is_empty()
                || info.threads.contains(&0)
            {
                return Err(fail());
            }
            Ok(MeshStage { entry, info })
        }
    }

    fn convert_uncached(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
        mut reflection: Option<&mut Option<MeshStage>>,
        target: Option<&Target>,
    ) -> Result<(i32, Vec<u8>), ConvError> {
        let h = self.h;
        self.compiled(dxil, entry, layout, dual_source, target, |out| {
            // SAFETY: the converter's documented C API; the binary is destroyed below.
            unsafe {
                let stage = sym::<Stage>(h, "IRObjectGetMetalIRShaderStage")(out);
                let lib = sym::<Create>(h, "IRMetalLibBinaryCreate")();
                let r = if sym::<GetLib>(h, "IRObjectGetMetalLibBinary")(out, stage, lib) {
                    let n = sym::<LibSize>(h, "IRMetalLibGetBytecodeSize")(lib);
                    let mut v = vec![0u8; n];
                    sym::<LibBytes>(h, "IRMetalLibGetBytecode")(lib, v.as_mut_ptr());
                    match reflection.as_mut() {
                        Some(reflected) => self.reflect_mesh(out, stage).map(|info| {
                            **reflected = Some(info);
                            (stage, v)
                        }),
                        None => Ok((stage, v)),
                    }
                } else {
                    Err(ConvError {
                        code: u32::MAX,
                        msg: "no metallib for stage".into(),
                    })
                };
                sym::<Destroy>(h, "IRMetalLibBinaryDestroy")(lib);
                r
            }
        })
    }

    /// Compiles `dxil` and hands the converter's output object to `f`.
    fn compiled<T>(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
        target: Option<&Target>,
        f: impl FnOnce(*mut c_void) -> Result<T, ConvError>,
    ) -> Result<T, ConvError> {
        let h = self.h;
        // SAFETY: the symbols are the converter's documented C API; every object is destroyed below.
        unsafe {
            let comp = sym::<Create>(h, "IRCompilerCreate")();
            if self.unaligned_typed(dxil) {
                let set = libc::dlsym(h, UNALIGNED_TYPED.as_ptr());
                let set: SetBool = std::mem::transmute_copy(&set);
                set(comp, true);
            }
            // Only set when asked (#745): otherwise the converter keeps its own defaults.
            if let Some(t) = target {
                if matches!(self.target, TargetMode::Variants { .. }) {
                    tracing::info!("metal: converting a selected DXIL variant for Apple-10");
                }
                sym::<SetFamily>(h, "IRCompilerSetMinimumGPUFamily")(comp, t.family);
                if let Some(macos) = &t.macos {
                    sym::<SetDeployment>(h, "IRCompilerSetMinimumDeploymentTarget")(comp, OS_MACOS, macos.as_ptr());
                }
            }
            // Older converters have no dual-source switch; those keep refusing such pipelines.
            // Every other conversion leaves the option alone, as before.
            if dual_source {
                let set = libc::dlsym(h, c"IRCompilerSetDualSourceBlendingConfiguration".as_ptr());
                if !set.is_null() {
                    let set: SetDualSource = std::mem::transmute_copy(&set);
                    set(comp, DUAL_SOURCE_ON);
                }
            }
            let mut signature = std::ptr::null_mut();
            if let Some(l) = layout {
                signature = match make_signature(h, l) {
                    Ok(s) => s,
                    Err(code) => {
                        sym::<Destroy>(h, "IRCompilerDestroy")(comp);
                        return Err(ConvError {
                            code,
                            msg: "the root signature was refused".into(),
                        });
                    }
                };
                sym::<SetSignature>(h, "IRCompilerSetGlobalRootSignature")(comp, signature);
            }
            let bounds_checked = layout.is_some_and(|l| l.bounds_checked);
            let (flags, custom) = compat_flags(bounds_checked);
            if custom {
                log_compat_override_once(flags);
            }
            sym::<SetFlags>(h, "IRCompilerSetCompatibilityFlags")(comp, flags);
            if let Some(e) = entry {
                let e = CString::new(e).unwrap();
                sym::<SetEntry>(h, "IRCompilerSetEntryPointName")(comp, e.as_ptr());
            }
            // IRBytecodeOwnershipNone = 0: the converter borrows `dxil` for the call.
            let input = sym::<FromDxil>(h, "IRObjectCreateFromDXIL")(dxil.as_ptr(), dxil.len(), 0);
            let mut err: *mut c_void = std::ptr::null_mut();
            let out = sym::<Compile>(h, "IRCompilerAllocCompileAndLink")(
                comp,
                std::ptr::null(),
                input,
                &mut err,
            );
            let res = if out.is_null() {
                let (code, msg) = if err.is_null() {
                    (0, String::new())
                } else {
                    // The payload is the message text (the library formats "<Name> : <detail>").
                    let p = sym::<Payload>(h, "IRErrorGetPayload")(err);
                    let msg = if p.is_null() {
                        String::new()
                    } else {
                        CStr::from_ptr(p).to_string_lossy().into_owned()
                    };
                    (sym::<ErrCode>(h, "IRErrorGetCode")(err), msg)
                };
                Err(ConvError { code, msg })
            } else {
                let r = f(out);
                sym::<Destroy>(h, "IRObjectDestroy")(out);
                r
            };
            if !err.is_null() {
                sym::<Destroy>(h, "IRErrorDestroy")(err);
            }
            sym::<Destroy>(h, "IRObjectDestroy")(input);
            sym::<Destroy>(h, "IRCompilerDestroy")(comp);
            if !signature.is_null() {
                sym::<Destroy>(h, "IRRootSignatureDestroy")(signature);
            }
            res
        }
    }
}

/// The parts of a library's cache key that say how [`Msc::compiled`] set the converter up, which
/// come before the DXIL, entry, root layout and converter. `compat_tag` is only set when
/// `BAREMETAL_METAL_FAST_IR` / `BAREMETAL_METAL_MSC_FLAGS` customized the mask.
fn setup_parts<'a>(
    dual_source: bool,
    unaligned_typed: bool,
    target: Option<&'a Target>,
    compat_tag: Option<&'a [u8]>,
) -> Vec<&'a [u8]> {
    // Conversions made before the min-LOD clamp flag and the LOD bias flag
    // ([`TEXTURE_MIN_LOD_CLAMP`], [`SAMPLER_LOD_BIAS`]) ignore both: every key changed so none is
    // read back.
    let mut parts: Vec<&[u8]> = vec![b"min-lod-clamp lod-bias"];
    // A dual-source conversion is a different shader laid out for the same DXIL, so it gets an
    // entry of its own.
    if dual_source {
        parts.push(b"dual-source");
    }
    // Only modules with typed buffers convert differently with the switch, so only theirs get a
    // key of their own; the others keep theirs and stay warm.
    if unaligned_typed {
        parts.push(b"unaligned typed buffers");
    }
    // A library made for a GPU family and macOS has a key of its own (#745); without one, every
    // key stays as it was, warm.
    if let Some(t) = target {
        parts.push(t.key.as_bytes());
    }
    if let Some(tag) = compat_tag {
        parts.push(tag);
    }
    parts
}

/// Tag included in the IR disk cache key when FAST_IR / MSC_FLAGS customized the mask.
fn compat_cache_tag(
    bounds_checked: bool,
    fast_ir: FastIrMode,
    msc_flags: Option<u32>,
) -> Option<String> {
    let (flags, custom) = resolve_compat_flags(bounds_checked, fast_ir, msc_flags);
    custom.then(|| match fast_ir {
        // Isolate safe Apple9 keys from full fast-ir even if a future mask collided numerically.
        FastIrMode::Safe if msc_flags.is_none() => format!("msc-flags-safe {flags:#x}"),
        _ => format!("msc-flags {flags:#x}"),
    })
}

/// The cache key of [`Msc::convert_with`]'s library: `unaligned_typed` is
/// [`Msc::unaligned_typed`] of `dxil`, `target` [`Msc::applied_target`], `layout` the root
/// layout's `Debug` text and `id` the converter's.
fn library_key(
    dxil: &[u8],
    entry: Option<&str>,
    layout: &str,
    dual_source: bool,
    unaligned_typed: bool,
    target: Option<&Target>,
    id: &str,
    bounds_checked: bool,
) -> String {
    let tag = compat_cache_tag(bounds_checked, metal_fast_ir(), metal_msc_flags());
    let mut parts = setup_parts(dual_source, unaligned_typed, target, tag.as_deref().map(str::as_bytes));
    parts.extend([
        dxil,
        entry.unwrap_or("").as_bytes(),
        layout.as_bytes(),
        id.as_bytes(),
    ]);
    crate::disk::key(&parts)
}

/// The cache key of [`Msc::convert_mesh_with`]'s library and reflection, a record of its own,
/// with the same converter setup parts as [`library_key`]. `v1` records had none of them, so a
/// mesh program with typed buffers kept a conversion made without the unaligned typed-buffer
/// switch, whatever `BAREMETAL_MSC_UNALIGNED_TYPED` said (#476); `v2` reads none of them back.
fn mesh_key(
    dxil: &[u8],
    layout: &str,
    unaligned_typed: bool,
    target: Option<&Target>,
    id: &str,
    bounds_checked: bool,
) -> String {
    let tag = compat_cache_tag(bounds_checked, metal_fast_ir(), metal_msc_flags());
    let mut parts: Vec<&[u8]> = vec![b"mesh-reflection-v2"];
    parts.extend(setup_parts(
        false,
        unaligned_typed,
        target,
        tag.as_deref().map(str::as_bytes),
    ));
    parts.extend([dxil, layout.as_bytes(), id.as_bytes()]);
    crate::disk::key(&parts)
}

fn decode_mesh_cache(bytes: &[u8], wanted: i32) -> Option<(MeshStage, Vec<u8>)> {
    let words: Vec<u32> = bytes
        .get(..36)?
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    if words[0] != wanted as u32 || words[5..8].contains(&0) {
        return None;
    }
    let end = 36usize.checked_add(words[8] as usize)?;
    let entry = std::str::from_utf8(bytes.get(36..end)?).ok()?.to_owned();
    let lib = bytes.get(end..)?;
    if entry.is_empty() || lib.is_empty() {
        return None;
    }
    Some((
        MeshStage {
            entry,
            info: MeshInfo {
                version: REFLECTION_VERSION_1_0,
                max_vertices: words[1],
                max_primitives: words[2],
                topology: words[3],
                payload_bytes: words[4],
                threads: [words[5], words[6], words[7]],
            },
        },
        lib.to_vec(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn mesh_reflection_matches_the_c_abi() {
        // Verified against Apple's 4.0 beta 3 header with C static assertions on both ABIs.
        assert_eq!(size_of::<MeshInfo>(), 32);
        assert_eq!(align_of::<MeshInfo>(), 4);
        assert_eq!(offset_of!(MeshInfo, version), 0);
        assert_eq!(offset_of!(MeshInfo, max_vertices), 4);
        assert_eq!(offset_of!(MeshInfo, max_primitives), 8);
        assert_eq!(offset_of!(MeshInfo, topology), 12);
        assert_eq!(offset_of!(MeshInfo, payload_bytes), 16);
        assert_eq!(offset_of!(MeshInfo, threads), 20);
        assert_eq!(size_of::<AmplificationInfo>(), 20);
        assert_eq!(align_of::<AmplificationInfo>(), 4);
        assert_eq!(offset_of!(AmplificationInfo, version), 0);
        assert_eq!(offset_of!(AmplificationInfo, threads), 4);
        assert_eq!(offset_of!(AmplificationInfo, payload_bytes), 16);
    }

    /// The vertex, pixel and compute key is the one it was before [`library_key`] was split out,
    /// so their libraries on disk stay warm.
    #[test]
    fn the_library_key_is_unchanged() {
        let (dxil, layout, id) = (&b"dxil"[..], "Some(layout)", "/x/converter 1 t");
        let old = |dual: bool, unaligned: bool| {
            let mut parts: Vec<&[u8]> = vec![b"min-lod-clamp lod-bias"];
            if dual {
                parts.push(b"dual-source");
            }
            if unaligned {
                parts.push(b"unaligned typed buffers");
            }
            parts.extend([dxil, b"main", layout.as_bytes(), id.as_bytes()]);
            crate::disk::key(&parts)
        };
        for (dual, unaligned) in [(false, false), (true, false), (false, true), (true, true)] {
            let key = library_key(dxil, Some("main"), layout, dual, unaligned, None, id, false);
            assert_eq!(key, old(dual, unaligned));
        }
    }

    #[test]
    fn msc_compat_flags_fast_ir_and_override() {
        let default = resolve_compat_flags(true, FastIrMode::Off, None);
        assert_eq!(
            default,
            (BOUNDS_CHECK | TEXTURE_MIN_LOD_CLAMP | SAMPLER_LOD_BIAS, false),
            "default mask matches today's IRCompilerSetCompatibilityFlags"
        );
        assert_eq!(
            resolve_compat_flags(false, FastIrMode::Off, None),
            (TEXTURE_MIN_LOD_CLAMP | SAMPLER_LOD_BIAS, false)
        );

        let (fast, custom) = resolve_compat_flags(true, FastIrMode::Full, None);
        assert!(custom);
        assert_eq!(fast & BOUNDS_CHECK, 0, "FAST_IR=1 strips BOUNDS_CHECK");
        assert_eq!(
            fast & SAMPLE_NAN_TO_ZERO,
            0,
            "FAST_IR=1 strips SAMPLE_NAN_TO_ZERO when present"
        );
        assert_eq!(fast, TEXTURE_MIN_LOD_CLAMP | SAMPLER_LOD_BIAS);

        let (exact, custom) = resolve_compat_flags(true, FastIrMode::Full, Some(0x4));
        assert!(custom);
        assert_eq!(exact, 0x4, "MSC_FLAGS sets the exact mask over FAST_IR");

        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let default_key = library_key(dxil, None, layout, false, false, None, id, true);
        let tag = compat_cache_tag(true, FastIrMode::Full, None).expect("FAST_IR is custom");
        let mut parts = setup_parts(false, false, None, Some(tag.as_bytes()));
        parts.extend([dxil, b"", layout.as_bytes(), id.as_bytes()]);
        let fast_key = crate::disk::key(&parts);
        assert_ne!(default_key, fast_key, "FAST_IR must not share the default IR disk cache key");

        let tag = compat_cache_tag(true, FastIrMode::Off, Some(0x4)).expect("MSC_FLAGS is custom");
        let mut parts = setup_parts(false, false, None, Some(tag.as_bytes()));
        parts.extend([dxil, b"", layout.as_bytes(), id.as_bytes()]);
        assert_ne!(default_key, crate::disk::key(&parts));
        assert_eq!(
            compat_cache_tag(true, FastIrMode::Off, None),
            None,
            "default leaves the cache key alone"
        );
    }

    /// `BAREMETAL_METAL_FAST_IR=safe` / `2`: keep BOUNDS_CHECK, strip only Apple9-safe redundant
    /// flags, and isolate the IR disk cache key from both default and full fast-ir.
    #[test]
    fn msc_compat_flags_safe_apple9_fast_ir() {
        let (safe, custom) = resolve_compat_flags(true, FastIrMode::Safe, None);
        assert!(custom);
        assert_eq!(
            safe & BOUNDS_CHECK,
            BOUNDS_CHECK,
            "safe fast-ir must keep BOUNDS_CHECK for solid geometry"
        );
        assert_eq!(
            safe & SAMPLER_LOD_BIAS,
            0,
            "safe fast-ir strips SAMPLER_LOD_BIAS (Apple9-native)"
        );
        assert_eq!(
            safe & SAMPLE_NAN_TO_ZERO,
            0,
            "safe fast-ir strips SAMPLE_NAN_TO_ZERO when present"
        );
        assert_eq!(safe, BOUNDS_CHECK | TEXTURE_MIN_LOD_CLAMP);

        let (full, _) = resolve_compat_flags(true, FastIrMode::Full, None);
        assert_ne!(safe, full, "safe and full fast-ir must differ");

        let (exact, _) = resolve_compat_flags(true, FastIrMode::Safe, Some(0x21));
        assert_eq!(exact, 0x21, "MSC_FLAGS still wins over safe fast-ir");

        let tag_safe = compat_cache_tag(true, FastIrMode::Safe, None).expect("safe is custom");
        let tag_full = compat_cache_tag(true, FastIrMode::Full, None).expect("full is custom");
        assert!(
            tag_safe.starts_with("msc-flags-safe "),
            "safe mode gets an isolated cache tag: {tag_safe}"
        );
        assert_ne!(tag_safe, tag_full, "safe and full must not share a cache tag");

        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let mut parts_default = setup_parts(false, false, None, None);
        parts_default.extend([dxil, b"", layout.as_bytes(), id.as_bytes()]);
        let default_key = crate::disk::key(&parts_default);

        let mut parts_safe = setup_parts(false, false, None, Some(tag_safe.as_bytes()));
        parts_safe.extend([dxil, b"", layout.as_bytes(), id.as_bytes()]);
        let safe_key = crate::disk::key(&parts_safe);

        let mut parts_full = setup_parts(false, false, None, Some(tag_full.as_bytes()));
        parts_full.extend([dxil, b"", layout.as_bytes(), id.as_bytes()]);
        let full_key = crate::disk::key(&parts_full);

        assert_ne!(safe_key, default_key);
        assert_ne!(safe_key, full_key);
        assert_ne!(full_key, default_key);
    }

    /// A library made for a GPU family and macOS (`BAREMETAL_MSC_TARGET=1`) is cached apart
    /// from one made without, and from one made for another family or macOS (#745; #476 was a key
    /// that left out how the converter was set up).
    #[test]
    fn a_converter_target_gets_keys_of_its_own() {
        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let targets = [None, Some(Target::new(1009, 26)), Some(Target::new(1010, 26)), Some(Target::new(1009, 27))];
        let library: Vec<_> = targets
            .iter()
            .map(|t| library_key(dxil, None, layout, false, true, t.as_ref(), id, false))
            .collect();
        let mesh: Vec<_> = targets
            .iter()
            .map(|t| mesh_key(dxil, layout, true, t.as_ref(), id, false))
            .collect();
        for keys in [&library, &mesh] {
            for (i, a) in keys.iter().enumerate() {
                assert!(keys[i + 1..].iter().all(|b| a != b), "{keys:?}");
            }
        }
    }

    #[test]
    fn apple10_separates_only_the_selected_variant_cache_keys() {
        let dxil = b"selected DXIL";
        let other = b"unselected DXIL";
        let hash = blake3::hash(dxil).to_hex();
        let selected = apple10_variant_mode(Some(hash.as_str()), || Some(Target::new(APPLE10, 26)));
        assert_eq!(apple10_variant_mode(Some(hash.as_str()), || Some(Target::new(1009, 26))), TargetMode::Off);
        assert_eq!(apple10_variant_mode(Some("malformed"), || panic!("invalid selection needs no device lookup")), TargetMode::Off);
        let Some(apple) = converter_for_test() else { return };
        let normal = Msc { h: apple.h, id: apple.id.clone(), target: TargetMode::Off };
        let selected = Msc { h: apple.h, id: apple.id.clone(), target: selected };
        assert_eq!(selected.target_key(dxil), Some("min-gpu-family 1010"));
        assert_eq!(selected.target_key(other), None);
        assert_ne!(normal.mesh_cache_key(dxil, "None", false), selected.mesh_cache_key(dxil, "None", false));
        assert_eq!(normal.mesh_cache_key(other, "None", false), selected.mesh_cache_key(other, "None", false));
        let key = |msc: &Msc, dxil| msc.library_cache_key(dxil, None, "None", false, false);
        assert_ne!(key(&normal, dxil), key(&selected, dxil));
        assert_eq!(key(&normal, other), key(&selected, other));
        let stages: &[&[u8]] = &[dxil, other];
        assert_eq!(normal.pipeline_target_key(stages), None);
        assert_eq!(selected.pipeline_target_key(stages).as_deref(), Some("variants/10/min-gpu-family 1010"));
        assert_eq!(selected.pipeline_target_key(&[other, dxil]).as_deref(), Some("variants/01/min-gpu-family 1010"));
        assert_eq!(selected.pipeline_target_key(&[other, other]), None);
    }

    /// The keys an `Msc` looks up hold the target its conversions use: its own when on, none when
    /// off or checking (check mode keeps the plain libraries and converts with the target aside).
    #[test]
    fn the_cache_keys_hold_the_target_the_conversion_uses() {
        let (dxil, layout) = (&b"not a container"[..], "None");
        let apple = Msc::open_default();
        let t = Target::new(1009, 26);
        for (mode, used) in [(TargetMode::Off, None), (TargetMode::On(t.clone()), Some(&t)), (TargetMode::Check(t.clone()), None)] {
            let msc = Msc { h: apple.h, id: apple.id.clone(), target: mode };
            let typed = msc.unaligned_typed(dxil);
            assert_eq!(
                msc.mesh_cache_key(dxil, layout, false),
                mesh_key(dxil, layout, typed, used, &msc.id, false)
            );
            for dual in [false, true] {
                let key = library_key(dxil, Some("main"), layout, dual, typed, used, &msc.id, false);
                assert_eq!(msc.library_cache_key(dxil, Some("main"), layout, dual, false), key);
            }
        }
    }

    #[test]
    fn the_target_is_the_newest_family_and_the_running_macos() {
        assert_eq!(newest_family(|f| f <= 1009), Some(1009));
        assert_eq!(newest_family(|f| f <= 1010), Some(1010));
        assert_eq!(newest_family(|f| f == 1006 || f == 5001), Some(1006));
        assert_eq!(newest_family(|f| f == 5001), Some(5001));
        assert_eq!(newest_family(|_| false), None);
        assert_eq!(major_version("26.7.3\0"), Some(26));
        assert_eq!(major_version("15.1"), Some(15));
        assert_eq!(major_version(""), None);
        assert_eq!(major_version("0.1"), None);
        let t = Target::new(1009, 26);
        assert_eq!((t.macos.as_deref().map(CStr::to_str), t.key.as_str()), (Some(Ok("26.0.0")), "min-gpu-family 1009 macos 26.0.0"));
        let f = t.family_only();
        assert_eq!((f.family, f.macos, f.key.as_str()), (1009, None, "min-gpu-family 1009"));
    }

    /// Check mode counts each outcome: identical, changed (and here not a library Metal loads),
    /// refused with the target; and identical with the family alone.
    #[test]
    fn check_mode_counts_each_outcome() {
        use std::sync::atomic::Ordering::Relaxed;
        // Counts of this test's own: the global ones are shared with any conversion in check mode.
        let counts: CheckCounts = Default::default();
        let refused = || Err(ConvError { code: 13, msg: "UnableToLinkModule".into() });
        check_target(&counts, b"off", Ok(b"off".to_vec()), Ok(b"off".to_vec()));
        check_target(&counts, b"off", Ok(b"not a metallib".to_vec()), Ok(b"other".to_vec()));
        check_target(&counts, b"off", refused(), refused());
        // total, identical, changed, refused, not loaded, bytes off, bytes on, family identical.
        assert_eq!(counts.each_ref().map(|a| a.load(Relaxed)), [3, 1, 1, 1, 1, 3, 14, 1]);
    }

    #[test]
    fn the_switch_value_picks_the_mode() {
        let t = || Ok(Target::new(1009, 26));
        for off in [None, Some(""), Some("0"), Some("yes")] {
            assert_eq!(target_mode(off, t), TargetMode::Off, "{off:?}");
        }
        assert_eq!(target_mode(Some("1"), t), TargetMode::On(Target::new(1009, 26)));
        assert_eq!(target_mode(Some("check"), t), TargetMode::Check(Target::new(1009, 26)));
        // No family or OS to target, or no setters in the converter: off, whatever was asked.
        assert_eq!(target_mode(Some("1"), || Err("no family")), TargetMode::Off);
        assert_eq!(target_mode(Some("check"), || Err("no setters")), TargetMode::Off);
    }

    /// Whether a library names the macOS `t` targets (the converter's own default otherwise).
    fn made_for(lib: &[u8], t: &Target) -> bool {
        let macos = format!("macosx{}", t.macos.as_deref().unwrap().to_str().unwrap());
        lib.windows(macos.len()).any(|w| w == macos.as_bytes())
    }

    /// With this Mac's target on, `convert_with` and `convert_mesh_with` (the paths the host uses,
    /// with the disk cache or without) make libraries for that macOS, and Metal loads them (needs
    /// the installed converter and a GPU, as the converter tests do).
    #[test]
    fn a_library_made_for_this_mac_converts_and_loads() {
        let Some(apple) = converter_for_test() else { return };
        let Some(t) = Target::of_this_mac() else { return skip_or_fail("no Apple or Metal 3 GPU family") };
        let dev = objc2_metal::MTLCreateSystemDefaultDevice().unwrap();
        let affine = include_bytes!("../tests/affine.dxil");
        let mesh = include_bytes!("../tests/fixtures/tri_ms.dxil");
        let off = Msc { h: apple.h, id: apple.id.clone(), target: TargetMode::Off };
        let on = Msc { h: apple.h, id: apple.id.clone(), target: TargetMode::On(t.clone()) };
        let (stage_off, lib_off) = off.convert_with(affine, None, None, false).unwrap();
        let (stage_on, lib_on) = on.convert_with(affine, None, None, false).unwrap();
        assert_eq!(stage_on, stage_off);
        assert!(made_for(&lib_on, &t), "{t:?}");
        crate::metal::load_library(&dev, &lib_on).unwrap();
        let (mesh_on, _) = on.convert_mesh_with(mesh, None, false).unwrap();
        assert!(made_for(&mesh_on, &t), "{t:?}");
        crate::metal::load_library(&dev, &mesh_on).unwrap();
        eprintln!("{t:?}: {} -> {} bytes, identical: {}", lib_off.len(), lib_on.len(), lib_off == lib_on);
    }

    /// A mesh or amplification library converted with the unaligned typed-buffer switch on is
    /// cached apart from one converted with it off (`BAREMETAL_MSC_UNALIGNED_TYPED=0`, or before
    /// the switch), as vertex and pixel libraries are; and no record made before the switch and
    /// the min-LOD clamp and LOD bias flags (`mesh-reflection-v1`) is read back (#476).
    #[test]
    fn the_mesh_key_follows_the_converter_setup() {
        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let v1 = crate::disk::key(&[
            b"mesh-reflection-v1",
            dxil,
            layout.as_bytes(),
            id.as_bytes(),
        ]);
        let off = mesh_key(dxil, layout, false, None, id, false);
        let on = mesh_key(dxil, layout, true, None, id, false);
        assert_ne!(off, on);
        assert_ne!(off, v1);
        assert_ne!(on, v1);
        // Not one of the library keys either: the mesh record holds the reflection too.
        assert_ne!(on, library_key(dxil, None, layout, false, true, None, id, false));
    }

    /// The keys `convert_with` and `convert_mesh_with` look up hold the switch the conversion is
    /// made with: on with Apple's converter, off with a library that lacks the switch (#476 was
    /// the mesh key without it). Needs the installed converter, as the converter tests do. With
    /// `BAREMETAL_MSC_UNALIGNED_TYPED=0` the switch is off for both and this checks less.
    #[test]
    fn the_cache_keys_hold_the_switch_the_conversion_uses() {
        // Bytes that are not a DXBC container count as having typed buffers
        // (`dxil_uses_typed_buffers`), so the converter and the variable alone decide.
        let (dxil, layout) = (&b"not a container"[..], "None");
        let wanted = std::env::var_os("BAREMETAL_MSC_UNALIGNED_TYPED").is_none_or(|v| v != "0");
        let apple = Msc::open_default();
        // SAFETY: dlopen of a system library, which exports no converter symbol.
        let h = unsafe { libc::dlopen(c"/usr/lib/libSystem.B.dylib".as_ptr(), libc::RTLD_NOW) };
        assert!(!h.is_null());
        let without = Msc {
            h,
            id: apple.id.clone(),
            target: TargetMode::Off,
        };
        for (msc, on) in [(&apple, wanted), (&without, false)] {
            assert_eq!(msc.unaligned_typed(dxil), on);
            assert_eq!(
                msc.mesh_cache_key(dxil, layout, false),
                mesh_key(dxil, layout, on, msc.applied_target(dxil), &msc.id, false)
            );
            for dual in [false, true] {
                assert_eq!(
                    msc.library_cache_key(dxil, Some("main"), layout, dual, false),
                    library_key(dxil, Some("main"), layout, dual, on, msc.applied_target(dxil), &msc.id, false)
                );
            }
        }
    }

    #[test]
    fn the_converter_path_is_the_override_if_set_else_the_default() {
        assert_eq!(dylib_path(None), (DEFAULT_DYLIB.into(), false));
        assert_eq!(dylib_path(Some(String::new())), (DEFAULT_DYLIB.into(), false));
        assert_eq!(dylib_path(Some("/x/libmetalirconverter.dylib".into())), ("/x/libmetalirconverter.dylib".into(), true));
    }

    #[test]
    fn the_load_note_names_its_source_and_warns_only_off_the_default_path() {
        let (note, warn) = load_note(DEFAULT_DYLIB, false, "id");
        assert!(note.contains("id (from the installed default)"), "{note}");
        assert!(warn.is_none());
        // The variable naming the default path itself is not warned about.
        let (note, warn) = load_note(DEFAULT_DYLIB, true, "id");
        assert!(note.contains("from BAREMETAL_MSC_DYLIB"), "{note}");
        assert!(warn.is_none());
        let (_, warn) = load_note("/ue/libmetalirconverter.dylib", true, "id");
        assert!(warn.unwrap().contains(DEFAULT_DYLIB));
    }

    /// The exports of Apple's releases decide: 2.1 (and 1.x) lack the 3.0 export and are refused
    /// with a reason that names the path and the fix; 3.0 and later are taken.
    #[test]
    fn a_converter_older_than_3_is_refused_by_its_exports() {
        let before_3 = |name: &str| name == "IRCompilerAllocCompileAndLink";
        let from_3 = |name: &str| matches!(name, "IRCompilerAllocCompileAndLink" | FIRST_IN_3_0);
        let e = too_old("/ue/libmetalirconverter.dylib", before_3).expect("2.1 is refused");
        assert!(e.contains("/ue/libmetalirconverter.dylib"), "{e}");
        assert!(e.contains("older than 3.0") && e.contains("3.0 or newer"), "{e}");
        assert_eq!(too_old(DEFAULT_DYLIB, from_3), None);
    }
}
