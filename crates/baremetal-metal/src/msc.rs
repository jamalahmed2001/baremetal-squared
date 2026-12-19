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
type SetStageInMode = unsafe extern "C" fn(*mut c_void, u32);
type SetBool = unsafe extern "C" fn(*mut c_void, bool);
/// `IRCompilerSetMinimumGPUFamily(IRCompiler*, IRGPUFamily)`.
type SetFamily = unsafe extern "C" fn(*mut c_void, u32);
/// `IRCompilerSetMinimumDeploymentTarget(IRCompiler*, IROperatingSystem, const char*)`.
type SetDeployment = unsafe extern "C" fn(*mut c_void, u32, *const c_char);
/// `IROperatingSystem_macOS`.
const OS_MACOS: u32 = 0;

/// `IRDualSourceBlendingConfigurationForceEnabled`: one target's two sources are shader outputs
/// 0 and 1, both `[[color(0)]]` (`index(0)` and `index(1)`).
const DUAL_SOURCE_ON: u32 = 1;
/// `IRCompilerSupportUnAlignedTypedBuffers(IRCompiler*, bool)`, a C++ symbol (no C name in the
/// header) of the converters that have it, D3DMetal 4.0b3's among them. Off by default: a typed
/// buffer load or store indexes the texture buffer from its start and ignores the element offset
/// in the entry's metadata (bits 32-39, `textureViewOffsetInElements`), so a view that starts
/// inside a 16-byte unit reads and writes the elements before its own. On, the shader adds it.
const UNALIGNED_TYPED: &std::ffi::CStr = c"_Z38IRCompilerSupportUnAlignedTypedBuffersP10IRCompilerb";
/// `IRCompilerEnableFP64Emulation(IRCompiler*, bool)` (mangled); optional on older converters.
const FP64_EMULATION: &std::ffi::CStr = c"_Z29IRCompilerEnableFP64EmulationP10IRCompilerb";
/// `IRCompilerPatchFloatToUnorm(IRCompiler*, bool)` (mangled); optional.
const FLOAT_TO_UNORM: &std::ffi::CStr = c"_Z27IRCompilerPatchFloatToUnormP10IRCompilerb";
/// `IRCompilerEnableGOSPayloadReadWA(IRCompiler*, bool)` (mangled); optional.
const PAYLOAD_READ_WA: &std::ffi::CStr = c"_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb";

/// `IRShaderStageVertex`.
pub const STAGE_VERTEX: i32 = 1;
/// `IRShaderStageMesh`.
pub const STAGE_MESH: i32 = 5;
const STAGE_AMPLIFICATION: i32 = 6;
const REFLECTION_VERSION_1_0: u32 = 1;
/// `IRStageInCodeGenerationModeUseSeparateStageInFunction`.
const STAGE_IN_SEPARATE_FUNCTION: u32 = 1;
/// `IRInputLayoutDescriptorVersion_1`.
const INPUT_LAYOUT_VERSION_1: u32 = 1;
/// Maximum input elements in `IRInputLayoutDescriptor1`.
pub(crate) const MAX_STAGE_IN_ELEMENTS: usize = 31;

/// One vertex input element described for `IRMetalLibSynthesizeStageInFunction`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StageInElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub ir_format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub per_instance: bool,
}

/// `IRInputElementDescriptor1` in `metal_irconverter.h` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IrInputElementDescriptor1 {
    semantic_index: u32,
    format: u32,
    input_slot: u32,
    aligned_byte_offset: u32,
    instance_data_step_rate: u32,
    input_slot_class: u32,
}

/// `IRInputLayoutDescriptor1` in `metal_irconverter.h` (1000 bytes, 8-byte aligned).
#[repr(C)]
struct IrInputLayoutDescriptor1 {
    semantic_names: [*const c_char; MAX_STAGE_IN_ELEMENTS],
    input_element_descs: [IrInputElementDescriptor1; MAX_STAGE_IN_ELEMENTS],
    num_elements: u32,
}

/// `IRVersionedInputLayoutDescriptor` in `metal_irconverter.h` (1008 bytes, 8-byte aligned).
#[repr(C)]
struct IrVersionedInputLayoutDescriptor {
    version: u32,
    _pad: u32,
    desc_1_0: IrInputLayoutDescriptor1,
}

type SynthesizeStageIn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const IrVersionedInputLayoutDescriptor,
    *mut c_void,
) -> bool;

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
    (1006..=1010).rev().chain([5001]).find(|&f| supports(f))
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
        let settable = has("IRCompilerSetMinimumGPUFamily") && has("IRCompilerSetMinimumDeploymentTarget");
        let switch = baremetal_core::switches::MSC_TARGET.var().ok();
        let target = target_mode(switch.as_deref(), || match settable {
            false => Err("the shader converter lacks IRCompilerSetMinimumGPUFamily or IRCompilerSetMinimumDeploymentTarget"),
            true => Target::of_this_mac().ok_or("no Apple or Metal 3 GPU family, or no macOS version"),
        });
        Ok(Msc { h, id, target })
    }

    /// The target every conversion is made with: [`TargetMode::On`]'s, none otherwise.
    fn applied_target(&self) -> Option<&Target> {
        match &self.target {
            TargetMode::On(t) => Some(t),
            TargetMode::Off | TargetMode::Check(_) => None,
        }
    }

    /// What tells [`Self::applied_target`] apart in other keys made from the DXIL (Metal's
    /// compiler-crash memo): none when conversions use the converter's defaults.
    pub(crate) fn target_key(&self) -> Option<&str> {
        self.applied_target().map(|t| t.key.as_str())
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
        shader_hash: Option<u64>,
        dual_source: bool,
    ) -> String {
        let (fast_ir, force_bounds) = bounds_decision(fast_ir_mode(), bounds_allowlist(), dxil, shader_hash);
        library_key(
            dxil,
            entry,
            layout,
            dual_source,
            self.unaligned_typed(dxil),
            self.applied_target(),
            &self.id,
            fast_ir,
            force_bounds,
            msc_stage_flags_enabled(),
        )
    }

    /// The cache key of [`Self::convert_mesh_with`]'s library and reflection, made as
    /// [`Self::library_cache_key`] is: the only way it is made, with the switch the conversion
    /// itself uses (#476 was a mesh key without it).
    fn mesh_cache_key(&self, dxil: &[u8], layout: &str, shader_hash: Option<u64>) -> String {
        let (fast_ir, force_bounds) = bounds_decision(fast_ir_mode(), bounds_allowlist(), dxil, shader_hash);
        mesh_key(
            dxil,
            layout,
            self.unaligned_typed(dxil),
            self.applied_target(),
            &self.id,
            fast_ir,
            force_bounds,
            msc_stage_flags_enabled(),
        )
    }

    fn vertex_geom_emu_cache_key(&self, dxil: &[u8], layout: &str, shader_hash: Option<u64>) -> String {
        let (fast_ir, force_bounds) = bounds_decision(fast_ir_mode(), bounds_allowlist(), dxil, shader_hash);
        vertex_geom_emu_key(
            dxil,
            layout,
            self.unaligned_typed(dxil),
            self.applied_target(),
            &self.id,
            fast_ir,
            force_bounds,
            msc_stage_flags_enabled(),
        )
    }

    fn vertex_geom_emu_stage_in_cache_key(
        &self,
        dxil: &[u8],
        layout: &str,
        stage_in_key: &[u8],
        shader_hash: Option<u64>,
    ) -> String {
        let (fast_ir, force_bounds) = bounds_decision(fast_ir_mode(), bounds_allowlist(), dxil, shader_hash);
        vertex_geom_emu_stage_in_key(
            dxil,
            layout,
            stage_in_key,
            self.unaligned_typed(dxil),
            self.applied_target(),
            &self.id,
            fast_ir,
            force_bounds,
            msc_stage_flags_enabled(),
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
            return self.convert_uncached(dxil, entry, layout, dual_source, None, self.applied_target());
        };
        let started = std::time::Instant::now();
        let layout_text = format_layout_for_cache(layout);
        let key = self.library_cache_key(dxil, entry, &layout_text, layout.and_then(|l| l.shader_hash), dual_source);
        if let Some((stage, lib)) = crate::disk::read(dir, &key).and_then(|b| {
            let (stage, lib) = b.split_at_checked(4)?;
            Some((i32::from_le_bytes(stage.try_into().ok()?), lib.to_vec()))
        }) {
            note(started, dxil.len(), true);
            return Ok((stage, lib));
        }
        let (stage, lib) = self.convert_uncached(dxil, entry, layout, dual_source, None, self.applied_target())?;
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
        let layout_text = format_layout_for_cache(layout);
        let key = self.mesh_cache_key(dxil, &layout_text, layout.and_then(|l| l.shader_hash));
        if let Some(b) = crate::disk::dir().and_then(|dir| crate::disk::read(dir, &key))
            && let Some((stage, lib)) = decode_mesh_cache(&b, wanted)
        {
            return Ok((lib, stage));
        }
        let mut reflection = None;
        let (stage, lib) = self.convert_uncached(dxil, None, layout, false, Some(&mut reflection), self.applied_target())?;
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

    /// Converts a DXIL vertex shader with geometry/tessellation emulation enabled
    /// (`IRCompilerEnableGeometryAndTessellationEmulation(comp, true)`), returning the
    /// metallib containing `<entry>.dxil_irconverter_object_shader` and its JSON reflection.
    /// Cached separately so normal vertex conversions stay untouched.
    pub fn convert_vertex_for_geometry_emulation(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
    ) -> Result<(Vec<u8>, String), ConvError> {
        let layout_text = format_layout_for_cache(layout);
        let key = self.vertex_geom_emu_cache_key(dxil, &layout_text, layout.and_then(|l| l.shader_hash));
        if let Some(b) = crate::disk::dir().and_then(|dir| crate::disk::read(dir, &key))
            && let Some(decoded) = decode_vertex_geom_emu_cache(&b)
        {
            return Ok(decoded);
        }
        let (lib, json) = self.convert_vertex_geom_emu_uncached(dxil, layout, self.applied_target())?;
        if let Some(dir) = crate::disk::dir() {
            let mut bytes = Vec::with_capacity(4 + json.len() + lib.len());
            bytes.extend_from_slice(&(json.len() as u32).to_le_bytes());
            bytes.extend_from_slice(json.as_bytes());
            bytes.extend_from_slice(&lib);
            crate::disk::write(dir, &key, &bytes);
        }
        Ok((lib, json))
    }

    /// Converts a DXIL vertex shader with geometry/tessellation emulation enabled, optionally
    /// synthesizing a separate linked stage-in function (`IRMetalLibSynthesizeStageInFunction`)
    /// when `stage_in` is non-empty.
    pub(crate) fn convert_vertex_for_geometry_emulation_with_stage_in(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        stage_in: &[StageInElement],
    ) -> Result<(Vec<u8>, Option<Vec<u8>>, String), ConvError> {
        if stage_in.is_empty() {
            let (obj_lib, json) = self.convert_vertex_for_geometry_emulation(dxil, layout)?;
            return Ok((obj_lib, None, json));
        }
        if stage_in.len() > MAX_STAGE_IN_ELEMENTS {
            return Err(ConvError {
                code: u32::MAX,
                msg: format!("too many stage-in elements ({})", stage_in.len()),
            });
        }
        let layout_text = format_layout_for_cache(layout);
        let stage_in_key = encode_stage_in_key(stage_in);
        let key = self.vertex_geom_emu_stage_in_cache_key(
            dxil,
            &layout_text,
            &stage_in_key,
            layout.and_then(|l| l.shader_hash),
        );
        if let Some(b) = crate::disk::dir().and_then(|dir| crate::disk::read(dir, &key))
            && let Some((obj_lib, stage_in_lib, json)) = decode_vertex_geom_emu_stage_in_cache(&b)
        {
            return Ok((obj_lib, Some(stage_in_lib), json));
        }
        let (obj_lib, stage_in_lib, json) =
            self.convert_vertex_geom_emu_stage_in_uncached(dxil, layout, stage_in, self.applied_target())?;
        if let Some(dir) = crate::disk::dir() {
            let bytes = encode_vertex_geom_emu_stage_in_cache(&obj_lib, &stage_in_lib, &json);
            crate::disk::write(dir, &key, &bytes);
        }
        Ok((obj_lib, Some(stage_in_lib), json))
    }

    fn convert_vertex_geom_emu_uncached(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        target: Option<&Target>,
    ) -> Result<(Vec<u8>, String), ConvError> {
        let h = self.h;
        self.compiled(dxil, None, layout, false, true, false, target, |_comp, out| {
            // SAFETY: the converter's documented C API; every object is destroyed below.
            unsafe {
                let stage = sym::<Stage>(h, "IRObjectGetMetalIRShaderStage")(out);
                if stage != STAGE_VERTEX {
                    return Err(ConvError {
                        code: u32::MAX,
                        msg: format!("expected vertex stage ({STAGE_VERTEX}), got {stage}"),
                    });
                }
                let json = self.reflect_json(out, stage)?;
                let lib = sym::<Create>(h, "IRMetalLibBinaryCreate")();
                let r = if sym::<GetLib>(h, "IRObjectGetMetalLibBinary")(out, stage, lib) {
                    let n = sym::<LibSize>(h, "IRMetalLibGetBytecodeSize")(lib);
                    let mut v = vec![0u8; n];
                    sym::<LibBytes>(h, "IRMetalLibGetBytecode")(lib, v.as_mut_ptr());
                    Ok((v, json))
                } else {
                    Err(ConvError {
                        code: u32::MAX,
                        msg: "no metallib for vertex geometry-emulation stage".into(),
                    })
                };
                sym::<Destroy>(h, "IRMetalLibBinaryDestroy")(lib);
                r
            }
        })
    }

    fn convert_vertex_geom_emu_stage_in_uncached(
        &self,
        dxil: &[u8],
        layout: Option<&RootLayout>,
        stage_in: &[StageInElement],
        target: Option<&Target>,
    ) -> Result<(Vec<u8>, Vec<u8>, String), ConvError> {
        let h = self.h;
        // SAFETY: `h` is a live dlopen handle.
        let synth_ptr = unsafe { libc::dlsym(h, c"IRMetalLibSynthesizeStageInFunction".as_ptr()) };
        if synth_ptr.is_null() {
            return Err(ConvError {
                code: u32::MAX,
                msg: "converter lacks IRMetalLibSynthesizeStageInFunction".into(),
            });
        }
        // SAFETY: `synth_ptr` is the non-null C symbol `IRMetalLibSynthesizeStageInFunction`.
        let synthesize: SynthesizeStageIn = unsafe { std::mem::transmute_copy(&synth_ptr) };

        let mut c_names = Vec::with_capacity(stage_in.len());
        for el in stage_in {
            c_names.push(CString::new(el.semantic_name.as_str()).map_err(|_| ConvError {
                code: u32::MAX,
                msg: "stage-in semantic name contains NUL byte".into(),
            })?);
        }
        let mut desc = IrInputLayoutDescriptor1 {
            semantic_names: [std::ptr::null(); MAX_STAGE_IN_ELEMENTS],
            input_element_descs: [IrInputElementDescriptor1::default(); MAX_STAGE_IN_ELEMENTS],
            num_elements: stage_in.len() as u32,
        };
        for (i, (el, cname)) in stage_in.iter().zip(&c_names).enumerate() {
            desc.semantic_names[i] = cname.as_ptr();
            desc.input_element_descs[i] = IrInputElementDescriptor1 {
                semantic_index: el.semantic_index,
                format: el.ir_format,
                input_slot: el.input_slot,
                aligned_byte_offset: el.aligned_byte_offset,
                instance_data_step_rate: u32::from(el.per_instance),
                input_slot_class: u32::from(el.per_instance),
            };
        }
        let versioned = IrVersionedInputLayoutDescriptor {
            version: INPUT_LAYOUT_VERSION_1,
            _pad: 0,
            desc_1_0: desc,
        };

        self.compiled(dxil, None, layout, false, true, true, target, |comp, out| {
            // SAFETY: the converter's documented C API; every object is destroyed before return
            // and `c_names` / `versioned` outlive `synthesize`.
            unsafe {
                let stage = sym::<Stage>(h, "IRObjectGetMetalIRShaderStage")(out);
                if stage != STAGE_VERTEX {
                    return Err(ConvError {
                        code: u32::MAX,
                        msg: format!("expected vertex stage ({STAGE_VERTEX}), got {stage}"),
                    });
                }
                let refl = sym::<Create>(h, "IRShaderReflectionCreate")();
                if refl.is_null() {
                    return Err(ConvError {
                        code: u32::MAX,
                        msg: "failed to allocate shader reflection".into(),
                    });
                }
                if !sym::<GetLib>(h, "IRObjectGetReflection")(out, stage, refl) {
                    sym::<Destroy>(h, "IRShaderReflectionDestroy")(refl);
                    return Err(ConvError {
                        code: u32::MAX,
                        msg: "missing vertex shader reflection".into(),
                    });
                }
                let json = self.reflect_json_from(refl);
                let stage_in_res = if json.is_ok() {
                    let sbin = sym::<Create>(h, "IRMetalLibBinaryCreate")();
                    let sr = if synthesize(comp, refl, &versioned, sbin) {
                        let n = sym::<LibSize>(h, "IRMetalLibGetBytecodeSize")(sbin);
                        let mut v = vec![0u8; n];
                        sym::<LibBytes>(h, "IRMetalLibGetBytecode")(sbin, v.as_mut_ptr());
                        if v.is_empty() {
                            Err(ConvError {
                                code: u32::MAX,
                                msg: "synthesized stage-in metallib is empty".into(),
                            })
                        } else {
                            Ok(v)
                        }
                    } else {
                        Err(ConvError {
                            code: u32::MAX,
                            msg: "IRMetalLibSynthesizeStageInFunction failed".into(),
                        })
                    };
                    sym::<Destroy>(h, "IRMetalLibBinaryDestroy")(sbin);
                    sr
                } else {
                    Err(ConvError {
                        code: u32::MAX,
                        msg: "missing or invalid shader JSON reflection".into(),
                    })
                };
                sym::<Destroy>(h, "IRShaderReflectionDestroy")(refl);
                let json = json?;
                let stage_in_lib = stage_in_res?;

                let lib = sym::<Create>(h, "IRMetalLibBinaryCreate")();
                let r = if sym::<GetLib>(h, "IRObjectGetMetalLibBinary")(out, stage, lib) {
                    let n = sym::<LibSize>(h, "IRMetalLibGetBytecodeSize")(lib);
                    let mut v = vec![0u8; n];
                    sym::<LibBytes>(h, "IRMetalLibGetBytecode")(lib, v.as_mut_ptr());
                    Ok((v, stage_in_lib, json))
                } else {
                    Err(ConvError {
                        code: u32::MAX,
                        msg: "no metallib for vertex geometry-emulation stage".into(),
                    })
                };
                sym::<Destroy>(h, "IRMetalLibBinaryDestroy")(lib);
                r
            }
        })
    }

    fn reflect_json(&self, object: *const c_void, stage: i32) -> Result<String, ConvError> {
        let fail = || ConvError {
            code: u32::MAX,
            msg: "missing or invalid shader JSON reflection".into(),
        };
        // SAFETY: the converter's documented C API; reflection is freed before return.
        unsafe {
            let r = sym::<Create>(self.h, "IRShaderReflectionCreate")();
            if r.is_null() {
                return Err(fail());
            }
            if !sym::<GetLib>(self.h, "IRObjectGetReflection")(object, stage, r) {
                sym::<Destroy>(self.h, "IRShaderReflectionDestroy")(r);
                return Err(fail());
            }
            let out = self.reflect_json_from(r);
            sym::<Destroy>(self.h, "IRShaderReflectionDestroy")(r);
            out
        }
    }

    /// # Safety
    /// `refl` must be a live, populated `IRShaderReflection*`.
    unsafe fn reflect_json_from(&self, refl: *const c_void) -> Result<String, ConvError> {
        type CopyJson = unsafe extern "C" fn(*const c_void) -> *const c_char;
        type ReleaseStr = unsafe extern "C" fn(*const c_char);
        let fail = || ConvError {
            code: u32::MAX,
            msg: "missing or invalid shader JSON reflection".into(),
        };
        // SAFETY: caller guarantees `refl` is live; returned C string is released before return.
        unsafe {
            let copy_ptr = libc::dlsym(self.h, c"IRShaderReflectionCopyJSONString".as_ptr());
            let rel_ptr = libc::dlsym(self.h, c"IRShaderReflectionReleaseString".as_ptr());
            if copy_ptr.is_null() || rel_ptr.is_null() {
                return Err(fail());
            }
            let copy_json: CopyJson = std::mem::transmute_copy(&copy_ptr);
            let release_str: ReleaseStr = std::mem::transmute_copy(&rel_ptr);
            let s = copy_json(refl);
            if s.is_null() {
                Err(fail())
            } else {
                let text = CStr::from_ptr(s).to_string_lossy().into_owned();
                release_str(s);
                Ok(text)
            }
        }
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
        self.compiled(dxil, entry, layout, dual_source, false, false, target, |_comp, out| {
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

    /// Compiles `dxil` and hands the converter's compiler and output object to `f`.
    #[allow(clippy::too_many_arguments)]
    fn compiled<T>(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
        geometry_emulation: bool,
        separate_stage_in: bool,
        target: Option<&Target>,
        f: impl FnOnce(*mut c_void, *mut c_void) -> Result<T, ConvError>,
    ) -> Result<T, ConvError> {
        let h = self.h;
        // SAFETY: the symbols are the converter's documented C API; every object is destroyed below.
        unsafe {
            let comp = sym::<Create>(h, "IRCompilerCreate")();
            if geometry_emulation {
                let set = libc::dlsym(h, c"IRCompilerEnableGeometryAndTessellationEmulation".as_ptr());
                if set.is_null() {
                    sym::<Destroy>(h, "IRCompilerDestroy")(comp);
                    return Err(ConvError {
                        code: u32::MAX,
                        msg: "converter lacks IRCompilerEnableGeometryAndTessellationEmulation".into(),
                    });
                }
                let set: SetBool = std::mem::transmute_copy(&set);
                set(comp, true);
            }
            if separate_stage_in {
                let set = libc::dlsym(h, c"IRCompilerSetStageInGenerationMode".as_ptr());
                if set.is_null() {
                    sym::<Destroy>(h, "IRCompilerDestroy")(comp);
                    return Err(ConvError {
                        code: u32::MAX,
                        msg: "converter lacks IRCompilerSetStageInGenerationMode".into(),
                    });
                }
                let set: SetStageInMode = std::mem::transmute_copy(&set);
                set(comp, STAGE_IN_SEPARATE_FUNCTION);
            }
            if self.unaligned_typed(dxil) {
                let set = libc::dlsym(h, UNALIGNED_TYPED.as_ptr());
                let set: SetBool = std::mem::transmute_copy(&set);
                set(comp, true);
            }
            // Only set when asked (#745): otherwise the converter keeps its own defaults.
            if let Some(t) = target {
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
            // Opt-in: strip MSC bounds checks (`BAREMETAL_FAST_IR=1` or `nobounds_compute`,
            // `srt54558 #279`) except for console-hash allowlisted shaders (`BAREMETAL_BOUNDS_SHADERS`);
            // both overrides get isolated cache keys (`fast-ir` / `bounds-forced`).
            let (strip_bounds, force_bounds) = bounds_decision(
                fast_ir_mode(),
                bounds_allowlist(),
                dxil,
                layout.and_then(|l| l.shader_hash),
            );
            let bounds = if force_bounds || (!strip_bounds && layout.is_some_and(|l| l.bounds_checked)) {
                BOUNDS_CHECK
            } else {
                0
            };
            if strip_bounds {
                static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                let _ = LOGGED.get_or_init(|| {
                    tracing::info!(
                        mode = ?fast_ir_mode(),
                        "BAREMETAL_FAST_IR: Metal Shader Converter bounds checks stripped"
                    );
                });
            }
            // Opt-in: stage-aware MSC flags (`BAREMETAL_MSC_STAGE_FLAGS=1`); own cache key (`stage-flags`).
            let mut compat_flags = bounds | TEXTURE_MIN_LOD_CLAMP | SAMPLER_LOD_BIAS;
            if msc_stage_flags_enabled() {
                static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                let _ = LOGGED.get_or_init(|| {
                    tracing::info!("BAREMETAL_MSC_STAGE_FLAGS=1: stage-aware MSC flags active");
                });
                let kind = dxil_program_kind(dxil);
                // Screen-derivative LOD bias only applies to pixel shaders.
                if matches!(kind, Some(5) | Some(1)) {
                    compat_flags &= !SAMPLER_LOD_BIAS;
                }
                let set = libc::dlsym(h, FP64_EMULATION.as_ptr());
                if !set.is_null() {
                    let set: SetBool = std::mem::transmute_copy(&set);
                    set(comp, dxil_has_fp64(dxil));
                }
                // Disable float-to-unorm / payload workarounds on compute and vertex stages.
                if matches!(kind, Some(5) | Some(1)) {
                    let set = libc::dlsym(h, FLOAT_TO_UNORM.as_ptr());
                    if !set.is_null() {
                        let set: SetBool = std::mem::transmute_copy(&set);
                        set(comp, false);
                    }
                    let set = libc::dlsym(h, PAYLOAD_READ_WA.as_ptr());
                    if !set.is_null() {
                        let set: SetBool = std::mem::transmute_copy(&set);
                        set(comp, false);
                    }
                }
            }
            sym::<SetFlags>(h, "IRCompilerSetCompatibilityFlags")(comp, compat_flags);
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
                let r = f(comp, out);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastIrMode {
    Off,
    /// `BAREMETAL_FAST_IR=1`: strip MSC bounds checks on all stages.
    All,
    /// `BAREMETAL_FAST_IR=nobounds_compute` (`srt54558 #279`): strip MSC bounds checks on compute
    /// shaders only, keeping graphics bounds and any BLAKE3-allowlisted `BAREMETAL_BOUNDS_SHADERS`.
    ComputeOnly,
}

fn fast_ir_mode() -> FastIrMode {
    static MODE: std::sync::OnceLock<FastIrMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("BAREMETAL_FAST_IR").as_deref() {
        Ok("1") => FastIrMode::All,
        Ok("nobounds_compute") => FastIrMode::ComputeOnly,
        _ => FastIrMode::Off,
    })
}

/// Console-container BLAKE3 u64 hashes (first 8 bytes, big-endian) of the 88 shaders that read
/// at an unchecked `-1` sentinel through a sized view and therefore require `BOUNDS_CHECK` even
/// when `BAREMETAL_FAST_IR=nobounds_compute` strips bounds checks elsewhere (28 CS, 9 PS, 3 VS, 48 MS).
const BUILT_IN_BOUNDS_SHADERS: [u64; 88] = [
    // Cs (28)
    0x13fe788a3c12362f, 0x1990de5f0da40d2e, 0x20b29129b7ef19a1, 0x280ca1bc1c661b09,
    0x2dc364df5d3278b8, 0x3b4f6eb5edb79848, 0x4ffbe3ba14ce55f2, 0x50d8d611c254e5ed,
    0x655606bde02cfb00, 0x6a6ba6d64dfab671, 0x6d0d87c947389c8d, 0x6f2179fb967ad15a,
    0x6f6258015564a908, 0x743d27046a4314fb, 0x940c2635dc1312f4, 0x98fef92f7a6d825e,
    0x9f1e01df5796c330, 0xa90b4f953443a7f4, 0xbff3758517ad9142, 0xc940b98b5601d7a8,
    0xcf76630573822d04, 0xd0e2a82c01b3fdf1, 0xd19c3febe49c9d35, 0xdcfecfae48dceed5,
    0xe99d19aac5b0bcb4, 0xec19b58c520add6c, 0xfbfcd5cf080a1ed0, 0xffa3a7645374474b,
    // Ps (9)
    0x0aabf9978d6c1976, 0x0e44bcc54eaebe5f, 0x316642a29f9cd8b4, 0x5257b845b0f23ebc,
    0x70f21bca39f8ad66, 0x71996c117964b3e3, 0x7e61ded8e3ae2371, 0xcf56badd6a32cc9d,
    0xcfa481f13ee33032,
    // Vs (3)
    0x6eb03b4868a95283, 0x8d977ecd40314c81, 0xa75e6cb0943032f7,
    // Ms (48)
    0x04a476614783166d, 0x12640f2cf4aad897, 0x12c1f0c692c4bd3a, 0x1375725680791e8c,
    0x1d465fb3467c048e, 0x24275b19e4ccd834, 0x244ba68d7972654b, 0x28e7e23c7ff5875d,
    0x2b5ef0b19ff1d4dc, 0x352017470627ba09, 0x3c2a9ba9910ad06f, 0x42b02542f8f07c03,
    0x47f8c10c016f4db1, 0x49c2ee5f1a758bf0, 0x4a2ebf94d9636f16, 0x51143b3b48a006c2,
    0x567da428cfc03514, 0x632920c79f26d5cc, 0x674e860f9713b8ce, 0x6948226bc3d3c0da,
    0x6a84008fd80c7e59, 0x723c0f73f234e194, 0x845e43ad8fd96abe, 0x851babd34fb468b8,
    0x86b7d1912899c047, 0x95a280f62e6feedf, 0x98c35e6a66277c07, 0x9add314e03c677f0,
    0xa62abba7a1c35478, 0xa7e6f56e963ae8d6, 0xab008fdce9f216c6, 0xac8417c1462fea2a,
    0xb296476093fcf4ae, 0xb76a0e6a2437533b, 0xc7ede3ef60c9fa72, 0xc8155d9a6952386e,
    0xc9b8ab4259d96bed, 0xc9c56f3b1649f46a, 0xce9a4098a3a8c4ee, 0xd269315ed9cbd560,
    0xdc244c81ba909a31, 0xdc2477e242987cdf, 0xddc0b79da38f31e0, 0xf18956ca7892fb77,
    0xf638b039aaebacdf, 0xf64592f3c743a85a, 0xf902351d178799de, 0xfb37acf10a35dedd,
];

#[derive(Debug, PartialEq, Eq)]
enum BoundsList {
    None,
    All,
    Hashes(std::collections::HashSet<u64>),
}

impl BoundsList {
    fn parse(raw: Option<&str>) -> Self {
        let value = raw.map(str::trim).unwrap_or_default();
        match value.to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "none" => return Self::None,
            "1" | "on" | "default" => {
                return Self::Hashes(BUILT_IN_BOUNDS_SHADERS.into_iter().collect());
            }
            "all" => return Self::All,
            _ => {}
        }
        let mut set = std::collections::HashSet::new();
        for tok in value.split([',', ';', ' ']).map(str::trim).filter(|w| !w.is_empty()) {
            if tok.eq_ignore_ascii_case("default") {
                set.extend(BUILT_IN_BOUNDS_SHADERS);
                continue;
            }
            let hex = tok
                .strip_prefix("0x")
                .or_else(|| tok.strip_prefix("0X"))
                .unwrap_or(tok);
            if hex.len() == 16
                && let Ok(h) = u64::from_str_radix(hex, 16)
            {
                set.insert(h);
            } else {
                tracing::warn!(token = tok, "BAREMETAL_BOUNDS_SHADERS: ignoring invalid 16-hex shader hash");
            }
        }
        if set.is_empty() { Self::None } else { Self::Hashes(set) }
    }

    fn contains(&self, hash: u64) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Hashes(set) => set.contains(&hash),
        }
    }
}

fn bounds_allowlist() -> &'static BoundsList {
    static LIST: std::sync::OnceLock<BoundsList> = std::sync::OnceLock::new();
    LIST.get_or_init(|| BoundsList::parse(std::env::var("BAREMETAL_BOUNDS_SHADERS").ok().as_deref()))
}

/// Returns `(strip_bounds, force_bounds)` for a conversion.
/// An allowlisted console hash always forces `BOUNDS_CHECK` ON (never stripped), so bounds-checked
/// and nobounds-compute conversions keep distinct flags and cache keys.
fn bounds_decision(
    mode: FastIrMode,
    list: &BoundsList,
    dxil: &[u8],
    shader_hash: Option<u64>,
) -> (bool, bool) {
    let force_bounds = shader_hash.is_some_and(|h| list.contains(h));
    let strip_bounds = !force_bounds
        && match mode {
            FastIrMode::Off => false,
            FastIrMode::All => true,
            FastIrMode::ComputeOnly => dxil_program_kind(dxil) == Some(5),
        };
    (strip_bounds, force_bounds)
}

/// Whether `dxil` with `layout` is converted with `IRCompatibilityFlagBoundsCheck` enabled.
pub(crate) fn effective_bounds_checked(dxil: &[u8], layout: Option<&RootLayout>) -> bool {
    let (strip_bounds, force_bounds) = bounds_decision(
        fast_ir_mode(),
        bounds_allowlist(),
        dxil,
        layout.and_then(|l| l.shader_hash),
    );
    force_bounds || (!strip_bounds && layout.is_some_and(|l| l.bounds_checked))
}

/// Format `layout` for MSC disk-cache keys without `shader_hash`, keeping default disk caches
/// warm; any per-shader bounds override is isolated explicitly via `setup_parts`.
fn format_layout_for_cache(layout: Option<&RootLayout>) -> String {
    match layout {
        None => "None".to_owned(),
        Some(l) => format!(
            "Some(RootLayout {{ params: {:?}, bounds_checked: {:?}, static_samplers: {:?}, uses_hw_rt: {:?}, tlas_root_offset: {:?} }})",
            l.params, l.bounds_checked, l.static_samplers, l.uses_hw_rt, l.tlas_root_offset,
        ),
    }
}

/// `BAREMETAL_FAST_IR=1`: skip MSC software bounds checks (opt-in probe). Default off.
#[cfg(test)]
fn fast_ir_enabled() -> bool {
    fast_ir_mode() == FastIrMode::All
}

/// `BAREMETAL_MSC_STAGE_FLAGS=1`: stage-aware MSC flags (opt-in). Default off.
fn msc_stage_flags_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BAREMETAL_MSC_STAGE_FLAGS").as_deref() == Ok("1"))
}

/// Part `name` of a DXBC container, or `None` if unreadable or absent.
fn dxbc_part<'a>(dxil: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    if dxil.len() < 36 || dxil.get(..4)? != b"DXBC" {
        return None;
    }
    let parts = u32::from_le_bytes(dxil.get(28..32)?.try_into().ok()?) as usize;
    if parts > 64 || 32usize.checked_add(parts.checked_mul(4)?)? > dxil.len() {
        return None;
    }
    for i in 0..parts {
        let Some(off_bytes) = dxil.get(32 + i * 4..32 + i * 4 + 4) else {
            continue;
        };
        let off = u32::from_le_bytes(off_bytes.try_into().ok()?) as usize;
        let Some(end_hdr) = off.checked_add(8) else {
            continue;
        };
        if end_hdr > dxil.len() {
            continue;
        }
        let Some(n_bytes) = dxil.get(off + 4..off + 8) else {
            continue;
        };
        let n = u32::from_le_bytes(n_bytes.try_into().ok()?) as usize;
        let Some(end) = end_hdr.checked_add(n) else {
            continue;
        };
        if end > dxil.len() {
            continue;
        }
        if dxil.get(off..off + 4) == Some(name.as_slice()) {
            return dxil.get(off + 8..end);
        }
    }
    None
}

/// DXIL program kind from the `"DXIL"` part's version word (`version >> 16`): 0=ps, 1=vs, 5=cs, 13=ms, 14=as.
fn dxil_program_kind(dxil: &[u8]) -> Option<u16> {
    let p = dxbc_part(dxil, b"DXIL")?;
    let version = u32::from_le_bytes(p.get(..4)?.try_into().ok()?);
    Some((version >> 16) as u16)
}

/// Whether DXIL `"SFI0"` feature bit 0 names doubles. Fail-closed `true` if unreadable.
fn dxil_has_fp64(dxil: &[u8]) -> bool {
    let Some(p) = dxbc_part(dxil, b"SFI0") else {
        return true;
    };
    let Some(feat) = p.get(..8) else {
        return true;
    };
    let features = u64::from_le_bytes(feat.try_into().unwrap());
    (features & 1) != 0
}

/// The parts of a library's cache key that say how [`Msc::compiled`] set the converter up, which
/// come before the DXIL, entry, root layout and converter.
fn setup_parts(
    dual_source: bool,
    unaligned_typed: bool,
    target: Option<&Target>,
    fast_ir: bool,
    force_bounds: bool,
    stage_flags: bool,
) -> Vec<&[u8]> {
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
    // `BAREMETAL_FAST_IR=1` / `nobounds_compute` conversions stay off the default disk-cache keys.
    if fast_ir {
        parts.push(b"fast-ir");
    }
    // `BAREMETAL_BOUNDS_SHADERS` forced-bounds conversions stay off both default and `fast-ir` keys.
    if force_bounds {
        parts.push(b"bounds-forced");
    }
    // `BAREMETAL_MSC_STAGE_FLAGS=1` conversions stay off the default disk-cache keys.
    if stage_flags {
        parts.push(b"stage-flags");
    }
    parts
}

/// The cache key of [`Msc::convert_with`]'s library: `unaligned_typed` is
/// [`Msc::unaligned_typed`] of `dxil`, `target` [`Msc::applied_target`], `layout` the root
/// layout's `Debug` text and `id` the converter's.
#[allow(clippy::too_many_arguments)]
fn library_key(
    dxil: &[u8],
    entry: Option<&str>,
    layout: &str,
    dual_source: bool,
    unaligned_typed: bool,
    target: Option<&Target>,
    id: &str,
    fast_ir: bool,
    force_bounds: bool,
    stage_flags: bool,
) -> String {
    let mut parts = setup_parts(dual_source, unaligned_typed, target, fast_ir, force_bounds, stage_flags);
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
#[allow(clippy::too_many_arguments)]
fn mesh_key(
    dxil: &[u8],
    layout: &str,
    unaligned_typed: bool,
    target: Option<&Target>,
    id: &str,
    fast_ir: bool,
    force_bounds: bool,
    stage_flags: bool,
) -> String {
    let mut parts: Vec<&[u8]> = vec![b"mesh-reflection-v2"];
    parts.extend(setup_parts(false, unaligned_typed, target, fast_ir, force_bounds, stage_flags));
    parts.extend([dxil, layout.as_bytes(), id.as_bytes()]);
    crate::disk::key(&parts)
}

#[allow(clippy::too_many_arguments)]
fn vertex_geom_emu_key(
    dxil: &[u8],
    layout: &str,
    unaligned_typed: bool,
    target: Option<&Target>,
    id: &str,
    fast_ir: bool,
    force_bounds: bool,
    stage_flags: bool,
) -> String {
    let mut parts: Vec<&[u8]> = vec![b"vertex-geom-emu-v1"];
    parts.extend(setup_parts(false, unaligned_typed, target, fast_ir, force_bounds, stage_flags));
    parts.extend([dxil, layout.as_bytes(), id.as_bytes()]);
    crate::disk::key(&parts)
}

fn encode_stage_in_key(stage_in: &[StageInElement]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + stage_in.len() * 32);
    out.extend_from_slice(&(stage_in.len() as u32).to_le_bytes());
    for el in stage_in {
        out.extend_from_slice(&(el.semantic_name.len() as u32).to_le_bytes());
        out.extend_from_slice(el.semantic_name.as_bytes());
        out.extend_from_slice(&el.semantic_index.to_le_bytes());
        out.extend_from_slice(&el.ir_format.to_le_bytes());
        out.extend_from_slice(&el.input_slot.to_le_bytes());
        out.extend_from_slice(&el.aligned_byte_offset.to_le_bytes());
        out.push(u8::from(el.per_instance));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn vertex_geom_emu_stage_in_key(
    dxil: &[u8],
    layout: &str,
    stage_in_key: &[u8],
    unaligned_typed: bool,
    target: Option<&Target>,
    id: &str,
    fast_ir: bool,
    force_bounds: bool,
    stage_flags: bool,
) -> String {
    let mut parts: Vec<&[u8]> = vec![b"vertex-geom-emu-stagein-v1"];
    parts.extend(setup_parts(false, unaligned_typed, target, fast_ir, force_bounds, stage_flags));
    parts.extend([dxil, layout.as_bytes(), stage_in_key, id.as_bytes()]);
    crate::disk::key(&parts)
}

fn decode_vertex_geom_emu_cache(bytes: &[u8]) -> Option<(Vec<u8>, String)> {
    let len = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
    let end = 4usize.checked_add(len)?;
    let json = std::str::from_utf8(bytes.get(4..end)?).ok()?.to_owned();
    let lib = bytes.get(end..)?;
    if json.is_empty() || lib.is_empty() {
        return None;
    }
    Some((lib.to_vec(), json))
}

fn encode_vertex_geom_emu_stage_in_cache(obj_lib: &[u8], stage_in_lib: &[u8], json: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + json.len() + stage_in_lib.len() + obj_lib.len());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&(stage_in_lib.len() as u32).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(stage_in_lib);
    out.extend_from_slice(obj_lib);
    out
}

fn decode_vertex_geom_emu_stage_in_cache(bytes: &[u8]) -> Option<(Vec<u8>, Vec<u8>, String)> {
    let json_len = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
    let stage_in_len = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let json_end = 8usize.checked_add(json_len)?;
    let stage_in_end = json_end.checked_add(stage_in_len)?;
    let json = std::str::from_utf8(bytes.get(8..json_end)?).ok()?.to_owned();
    let stage_in_lib = bytes.get(json_end..stage_in_end)?;
    let obj_lib = bytes.get(stage_in_end..)?;
    if json.is_empty() || stage_in_lib.is_empty() || obj_lib.is_empty() {
        return None;
    }
    Some((obj_lib.to_vec(), stage_in_lib.to_vec(), json))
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
            let key = library_key(dxil, Some("main"), layout, dual, unaligned, None, id, false, false, false);
            assert_eq!(key, old(dual, unaligned));
        }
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
            .map(|t| library_key(dxil, None, layout, false, true, t.as_ref(), id, false, false, false))
            .collect();
        let mesh: Vec<_> = targets
            .iter()
            .map(|t| mesh_key(dxil, layout, true, t.as_ref(), id, false, false, false))
            .collect();
        for keys in [&library, &mesh] {
            for (i, a) in keys.iter().enumerate() {
                assert!(keys[i + 1..].iter().all(|b| a != b), "{keys:?}");
            }
        }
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
            let fast = fast_ir_enabled();
            let stage = msc_stage_flags_enabled();
            assert_eq!(
                msc.mesh_cache_key(dxil, layout, None),
                mesh_key(dxil, layout, typed, used, &msc.id, fast, false, stage)
            );
            for dual in [false, true] {
                let key = library_key(dxil, Some("main"), layout, dual, typed, used, &msc.id, fast, false, stage);
                assert_eq!(msc.library_cache_key(dxil, Some("main"), layout, None, dual), key);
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
        let off = mesh_key(dxil, layout, false, None, id, false, false, false);
        let on = mesh_key(dxil, layout, true, None, id, false, false, false);
        assert_ne!(off, on);
        assert_ne!(off, v1);
        assert_ne!(on, v1);
        // Not one of the library keys either: the mesh record holds the reflection too.
        assert_ne!(on, library_key(dxil, None, layout, false, true, None, id, false, false, false));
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
        let fast = fast_ir_enabled();
        let stage = msc_stage_flags_enabled();
        for (msc, on) in [(&apple, wanted), (&without, false)] {
            assert_eq!(msc.unaligned_typed(dxil), on);
            assert_eq!(
                msc.mesh_cache_key(dxil, layout, None),
                mesh_key(dxil, layout, on, msc.applied_target(), &msc.id, fast, false, stage)
            );
            for dual in [false, true] {
                assert_eq!(
                    msc.library_cache_key(dxil, Some("main"), layout, None, dual),
                    library_key(
                        dxil,
                        Some("main"),
                        layout,
                        dual,
                        on,
                        msc.applied_target(),
                        &msc.id,
                        fast,
                        false,
                        stage
                    )
                );
            }
        }
    }

    /// `BAREMETAL_FAST_IR=1` gets its own library/mesh cache keys; `false` matches the legacy key.
    #[test]
    fn fast_ir_gets_keys_of_its_own() {
        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let legacy_lib = {
            let mut parts: Vec<&[u8]> = vec![b"min-lod-clamp lod-bias"];
            parts.extend([dxil, b"main", layout.as_bytes(), id.as_bytes()]);
            crate::disk::key(&parts)
        };
        let legacy_mesh = {
            let mut parts: Vec<&[u8]> = vec![b"mesh-reflection-v2", b"min-lod-clamp lod-bias"];
            parts.extend([dxil, layout.as_bytes(), id.as_bytes()]);
            crate::disk::key(&parts)
        };
        let off_lib = library_key(dxil, Some("main"), layout, false, false, None, id, false, false, false);
        let on_lib = library_key(dxil, Some("main"), layout, false, false, None, id, true, false, false);
        let off_mesh = mesh_key(dxil, layout, false, None, id, false, false, false);
        let on_mesh = mesh_key(dxil, layout, false, None, id, true, false, false);
        assert_eq!(off_lib, legacy_lib);
        assert_eq!(off_mesh, legacy_mesh);
        assert_ne!(off_lib, on_lib);
        assert_ne!(off_mesh, on_mesh);
    }

    #[test]
    fn vertex_geom_emu_key_is_isolated_from_library_and_mesh_keys() {
        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let vge = vertex_geom_emu_key(dxil, layout, false, None, id, false, false, false);
        let lib = library_key(dxil, None, layout, false, false, None, id, false, false, false);
        let mesh = mesh_key(dxil, layout, false, None, id, false, false, false);
        assert_ne!(vge, lib);
        assert_ne!(vge, mesh);
        assert_ne!(vge, vertex_geom_emu_key(dxil, layout, true, None, id, false, false, false));
        // Cache roundtrip decode check.
        let json = r#"{"EntryPoint":"main"}"#;
        let payload = b"MTLB_DUMMY";
        let mut rec = Vec::new();
        rec.extend_from_slice(&(json.len() as u32).to_le_bytes());
        rec.extend_from_slice(json.as_bytes());
        rec.extend_from_slice(payload);
        assert_eq!(decode_vertex_geom_emu_cache(&rec), Some((payload.to_vec(), json.to_string())));
        assert_eq!(decode_vertex_geom_emu_cache(&rec[..3]), None);
    }

    #[test]
    fn ir_input_layout_descriptor_matches_msc_c_abi() {
        assert_eq!(size_of::<IrInputElementDescriptor1>(), 24);
        assert_eq!(align_of::<IrInputElementDescriptor1>(), 4);
        assert_eq!(offset_of!(IrInputElementDescriptor1, semantic_index), 0);
        assert_eq!(offset_of!(IrInputElementDescriptor1, format), 4);
        assert_eq!(offset_of!(IrInputElementDescriptor1, input_slot), 8);
        assert_eq!(offset_of!(IrInputElementDescriptor1, aligned_byte_offset), 12);
        assert_eq!(offset_of!(IrInputElementDescriptor1, instance_data_step_rate), 16);
        assert_eq!(offset_of!(IrInputElementDescriptor1, input_slot_class), 20);

        assert_eq!(size_of::<IrInputLayoutDescriptor1>(), 1000);
        assert_eq!(align_of::<IrInputLayoutDescriptor1>(), 8);
        assert_eq!(offset_of!(IrInputLayoutDescriptor1, semantic_names), 0);
        assert_eq!(offset_of!(IrInputLayoutDescriptor1, input_element_descs), 248);
        assert_eq!(offset_of!(IrInputLayoutDescriptor1, num_elements), 992);

        assert_eq!(size_of::<IrVersionedInputLayoutDescriptor>(), 1008);
        assert_eq!(align_of::<IrVersionedInputLayoutDescriptor>(), 8);
        assert_eq!(offset_of!(IrVersionedInputLayoutDescriptor, version), 0);
        assert_eq!(offset_of!(IrVersionedInputLayoutDescriptor, desc_1_0), 8);
    }

    #[test]
    fn vertex_geom_emu_stage_in_key_and_cache_codec_roundtrip() {
        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let e0 = vec![StageInElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            ir_format: 16,
            input_slot: 0,
            aligned_byte_offset: 0,
            per_instance: false,
        }];
        let e1 = vec![StageInElement {
            semantic_name: "POSITION".into(),
            semantic_index: 0,
            ir_format: 16,
            input_slot: 0,
            aligned_byte_offset: 4,
            per_instance: false,
        }];
        let k0 = encode_stage_in_key(&e0);
        let k1 = encode_stage_in_key(&e1);
        assert_ne!(k0, k1);
        let s0 = vertex_geom_emu_stage_in_key(dxil, layout, &k0, false, None, id, false, false, false);
        let s1 = vertex_geom_emu_stage_in_key(dxil, layout, &k1, false, None, id, false, false, false);
        let plain = vertex_geom_emu_key(dxil, layout, false, None, id, false, false, false);
        assert_ne!(s0, s1);
        assert_ne!(s0, plain);

        let obj = b"MTLB_OBJ";
        let stage_in = b"MTLB_STAGE_IN";
        let json = r#"{"EntryPoint":"main"}"#;
        let rec = encode_vertex_geom_emu_stage_in_cache(obj, stage_in, json);
        assert_eq!(
            decode_vertex_geom_emu_stage_in_cache(&rec),
            Some((obj.to_vec(), stage_in.to_vec(), json.to_string()))
        );
        assert_eq!(decode_vertex_geom_emu_stage_in_cache(&rec[..7]), None);
        assert_eq!(
            decode_vertex_geom_emu_stage_in_cache(&encode_vertex_geom_emu_stage_in_cache(b"", stage_in, json)),
            None
        );
        assert_eq!(
            decode_vertex_geom_emu_stage_in_cache(&encode_vertex_geom_emu_stage_in_cache(obj, b"", json)),
            None
        );
    }

    /// Minimal DXBC with named parts (bounds-checked parser fixture).
    fn dxbc_with(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let n = parts.len();
        let mut out = vec![0u8; 32 + n * 4];
        out[..4].copy_from_slice(b"DXBC");
        out[28..32].copy_from_slice(&(n as u32).to_le_bytes());
        let mut body = Vec::new();
        for (i, (name, data)) in parts.iter().enumerate() {
            let off = (32 + n * 4 + body.len()) as u32;
            out[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&off.to_le_bytes());
            body.extend_from_slice(*name);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        out.extend(body);
        out
    }

    #[test]
    fn msc_stage_flags_parses_dxil_and_isolates_cache_keys() {
        let cs_hdr = (5u32 << 16).to_le_bytes();
        let vs_hdr = (1u32 << 16).to_le_bytes();
        let ps_hdr = 0u32.to_le_bytes();
        let no_fp64 = 0u64.to_le_bytes();
        let yes_fp64 = 1u64.to_le_bytes();
        let cs = dxbc_with(&[(b"DXIL", &cs_hdr), (b"SFI0", &no_fp64)]);
        let vs = dxbc_with(&[(b"DXIL", &vs_hdr), (b"SFI0", &yes_fp64)]);
        let ps = dxbc_with(&[(b"DXIL", &ps_hdr)]);
        assert_eq!(dxil_program_kind(&cs), Some(5));
        assert_eq!(dxil_program_kind(&vs), Some(1));
        assert_eq!(dxil_program_kind(&ps), Some(0));
        assert_eq!(dxil_program_kind(b"not a container"), None);
        assert!(!dxil_has_fp64(&cs));
        assert!(dxil_has_fp64(&vs));
        // Fail-closed: missing or truncated SFI0 keeps FP64 emulation on.
        assert!(dxil_has_fp64(&ps));
        assert!(dxil_has_fp64(b"DXBC"));
        let truncated = dxbc_with(&[(b"SFI0", &[1, 2, 3])]);
        assert!(dxil_has_fp64(&truncated));

        let (dxil, layout, id) = (&b"dxil"[..], "None", "/x/converter 1 t");
        let off_lib = library_key(dxil, Some("main"), layout, false, false, None, id, false, false, false);
        let on_lib = library_key(dxil, Some("main"), layout, false, false, None, id, false, false, true);
        let off_mesh = mesh_key(dxil, layout, false, None, id, false, false, false);
        let on_mesh = mesh_key(dxil, layout, false, None, id, false, false, true);
        assert_ne!(off_lib, on_lib);
        assert_ne!(off_mesh, on_mesh);
        // Off keeps the legacy key bit-for-bit.
        let legacy = {
            let mut parts: Vec<&[u8]> = vec![b"min-lod-clamp lod-bias"];
            parts.extend([dxil, b"main", layout.as_bytes(), id.as_bytes()]);
            crate::disk::key(&parts)
        };
        assert_eq!(off_lib, legacy);
    }

    #[test]
    fn nobounds_compute_allowlist_preserves_builtin_bounds_and_isolates_cache_keys() {
        // Built-in list holds 88 distinct console container hashes.
        let unique: std::collections::HashSet<u64> = BUILT_IN_BOUNDS_SHADERS.into_iter().collect();
        assert_eq!(unique.len(), 88);
        for on in ["default", "1", "on", "ON", " Default "] {
            let parsed = BoundsList::parse(Some(on));
            assert!(parsed.contains(0x13fe788a3c12362f), "{on}");
            assert!(parsed.contains(0x655606bde02cfb00), "{on}");
            assert!(!parsed.contains(0xdeadbeef01234567), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("none")] {
            assert_eq!(BoundsList::parse(off), BoundsList::None, "{off:?}");
        }
        assert_eq!(BoundsList::parse(Some("all")), BoundsList::All);
        let custom = BoundsList::parse(Some("13fe788a3c12362f, 0xDEADBEEF01234567"));
        assert!(custom.contains(0x13fe788a3c12362f));
        assert!(custom.contains(0xdeadbeef01234567));
        assert!(!custom.contains(0x655606bde02cfb00));

        let cs_hdr = (5u32 << 16).to_le_bytes();
        let ps_hdr = 0u32.to_le_bytes();
        let cs = dxbc_with(&[(b"DXIL", &cs_hdr)]);
        let ps = dxbc_with(&[(b"DXIL", &ps_hdr)]);
        let default_list = BoundsList::parse(Some("default"));

        // (a) A CS hash in BUILT_IN keeps bounds checks (not stripped, forced ON) under ComputeOnly + default.
        let (strip_listed, force_listed) = bounds_decision(
            FastIrMode::ComputeOnly,
            &default_list,
            &cs,
            Some(0x13fe788a3c12362f),
        );
        assert!(!strip_listed);
        assert!(force_listed);

        // (b) An unlisted CS strips bounds checks under ComputeOnly + default.
        let (strip_unlisted, force_unlisted) = bounds_decision(
            FastIrMode::ComputeOnly,
            &default_list,
            &cs,
            Some(0xdeadbeef01234567),
        );
        assert!(strip_unlisted);
        assert!(!force_unlisted);

        // Graphics shaders are never stripped by ComputeOnly, while listed PS still forces bounds ON.
        let (strip_ps_unlisted, force_ps_unlisted) = bounds_decision(
            FastIrMode::ComputeOnly,
            &default_list,
            &ps,
            Some(0xdeadbeef01234567),
        );
        assert!(!strip_ps_unlisted && !force_ps_unlisted);
        let (strip_ps_listed, force_ps_listed) = bounds_decision(
            FastIrMode::ComputeOnly,
            &default_list,
            &ps,
            Some(0x0aabf9978d6c1976),
        );
        assert!(!strip_ps_listed && force_ps_listed);

        // (c) Cache keys for bounds-forced, nobounds-compute, and default never collide,
        // and format_layout_for_cache strips shader_hash so default keys stay warm.
        let id = "/x/converter 1 t";
        let layout_a = RootLayout {
            bounds_checked: false,
            shader_hash: Some(0x13fe788a3c12362f),
            ..Default::default()
        };
        let layout_b = RootLayout {
            bounds_checked: false,
            shader_hash: Some(0xdeadbeef01234567),
            ..Default::default()
        };
        let text_a = format_layout_for_cache(Some(&layout_a));
        let text_b = format_layout_for_cache(Some(&layout_b));
        assert_eq!(text_a, text_b);

        let key_listed = library_key(&cs, None, &text_a, false, false, None, id, strip_listed, force_listed, false);
        let key_unlisted = library_key(&cs, None, &text_b, false, false, None, id, strip_unlisted, force_unlisted, false);
        let key_default = library_key(&cs, None, &text_a, false, false, None, id, false, false, false);
        assert_ne!(key_listed, key_unlisted);
        assert_ne!(key_listed, key_default);
        assert_ne!(key_unlisted, key_default);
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
