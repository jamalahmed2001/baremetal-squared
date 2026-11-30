//! Metal Shader Converter (`libmetalirconverter`) loaded at run time: DXIL container -> metallib.
//!
//! The library is Apple's and not redistributable here, so it is dlopen'ed from a path the user
//! supplies (`VICTORY_MSC_DYLIB`). The C API is declared by hand from `metal_irconverter.h`.

use std::ffi::{CStr, CString, c_char, c_void};
use victory_backend::backend::{RootLayout, RootParam};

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

/// `IRDualSourceBlendingConfigurationForceEnabled`: one target's two sources are shader outputs
/// 0 and 1, both `[[color(0)]]` (`index(0)` and `index(1)`).
const DUAL_SOURCE_ON: u32 = 1;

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

/// Distinctive message when the converter SIGSEGVs (SimplifyCFG on some paired DXIL).
pub const MSC_CRASH_MSG: &str = "Metal Shader Converter crashed converting this DXIL";

impl std::fmt::Display for ConvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IRError code {}: {}", self.code, self.msg)
    }
}

impl ConvError {
    pub fn is_crash(&self) -> bool {
        self.msg.contains(MSC_CRASH_MSG) || self.msg.contains("crashed converting")
    }

    fn crash() -> Self {
        Self {
            code: u32::MAX,
            msg: MSC_CRASH_MSG.into(),
        }
    }

    fn from_stored(code: u32, msg: String) -> Self {
        Self { code, msg }
    }
}

fn refusal_map() -> std::sync::MutexGuard<'static, Option<std::collections::HashMap<String, (u32, String)>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static REFUSED: OnceLock<Mutex<Option<HashMap<String, (u32, String)>>>> = OnceLock::new();
    REFUSED
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Soft IRError for this DXIL, from this process or disk. Logs once per hash.
fn refuse_remembered(dxil: &[u8]) -> Option<ConvError> {
    let k = crate::disk::key(&[dxil]);
    let mut guard = refusal_map();
    let map = guard.get_or_insert_with(std::collections::HashMap::new);
    if let Some((code, msg)) = map.get(&k) {
        return Some(ConvError::from_stored(*code, msg.clone()));
    }
    let (code, msg) = crate::disk::msc_refused(dxil)?;
    map.insert(k.clone(), (code, msg.clone()));
    let err = ConvError::from_stored(code, msg);
    eprintln!(
        "metal: MSC refused dxil {}: {err}",
        crate::disk::dxil_hash_short(dxil)
    );
    Some(err)
}

fn remember_soft_refusal(dxil: &[u8], err: &ConvError) {
    if err.is_crash() {
        return;
    }
    let k = crate::disk::key(&[dxil]);
    let mut guard = refusal_map();
    let map = guard.get_or_insert_with(std::collections::HashMap::new);
    let first = !map.contains_key(&k);
    map.insert(k, (err.code, err.msg.clone()));
    drop(guard);
    crate::disk::remember_msc_refusal(dxil, err.code, &err.msg);
    if first {
        eprintln!(
            "metal: MSC refused dxil {}: {err}",
            crate::disk::dxil_hash_short(dxil)
        );
    }
}

/// Argv marker: `victory` / `victory-metal` convert one DXIL in-process and exit (parent isolates).
pub const WORKER_ARG: &str = "--victory-msc-worker";

/// If argv is `--victory-msc-worker <dxil> <out> [--layout <path>] [--entry <name>] [--dual-source]`,
/// convert and exit. Returns true when this process was the worker (caller should return from main).
pub fn run_worker_if_requested() -> bool {
    let mut args = std::env::args();
    let _ = args.next();
    if args.next().as_deref() != Some(WORKER_ARG) {
        return false;
    }
    // Soft failures write `{out}.err` for the parent; no stderr spam (parent reports once).
    let code = match worker_from_args(args.collect()) {
        Ok(()) => 0,
        Err(_) => 1,
    };
    std::process::exit(code);
}

fn worker_from_args(args: Vec<String>) -> Result<(), String> {
    let mut dxil_path = None;
    let mut out_path = None;
    let mut layout_path = None;
    let mut entry = None;
    let mut dual_source = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--layout" => {
                i += 1;
                layout_path = Some(args.get(i).ok_or("--layout needs a path")?.clone());
            }
            "--entry" => {
                i += 1;
                entry = Some(args.get(i).ok_or("--entry needs a name")?.clone());
            }
            "--dual-source" => dual_source = true,
            a if dxil_path.is_none() => dxil_path = Some(a.to_owned()),
            a if out_path.is_none() => out_path = Some(a.to_owned()),
            a => return Err(format!("unexpected argument {a}")),
        }
        i += 1;
    }
    let dxil_path = dxil_path.ok_or("dxil path")?;
    let out_path = out_path.ok_or("out path")?;
    let dxil = std::fs::read(&dxil_path).map_err(|e| format!("read {dxil_path}: {e}"))?;
    let layout = match layout_path {
        Some(p) => Some(decode_layout(
            &std::fs::read(&p).map_err(|e| format!("read layout {p}: {e}"))?,
        )?),
        None => None,
    };
    // Child converts in-process; parent set VICTORY_MSC_WORKER_CHILD so convert_with does not re-spawn.
    let msc = Msc::try_open_default()?;
    let (stage, lib) =
        match msc.convert_uncached(&dxil, entry.as_deref(), layout.as_ref(), dual_source, None) {
            Ok(v) => v,
            Err(e) => {
                // Parent reads this; keep stderr quiet so a re-attempt does not flood the log.
                let err_path = format!("{out_path}.err");
                let _ = std::fs::write(&err_path, format!("{}\n{}", e.code, e.msg));
                return Err(e.to_string());
            }
        };
    let bytes = [&stage.to_le_bytes()[..], &lib[..]].concat();
    std::fs::write(&out_path, bytes).map_err(|e| format!("write {out_path}: {e}"))?;
    Ok(())
}

/// Whether converting `dxil` crashes MSC (remembered, or probed in a subprocess). Soft convert
/// errors are not crashes. No converter / no worker → false (cannot probe without risking a kill).
pub fn dxil_crashes_converter(dxil: &[u8]) -> bool {
    if crate::disk::msc_crashed(dxil) {
        return true;
    }
    if !isolate_enabled() {
        return false;
    }
    let Ok(msc) = Msc::try_open_default() else {
        return false;
    };
    match msc.convert_with(dxil, None, None, false) {
        Err(e) if e.is_crash() => true,
        _ => false,
    }
}

fn isolate_enabled() -> bool {
    if std::env::var_os("VICTORY_MSC_WORKER_CHILD").is_some() {
        return false;
    }
    if std::env::var_os("VICTORY_MSC_NO_ISOLATE").is_some_and(|v| v == "1") {
        return false;
    }
    worker_exe().is_some()
}

fn worker_exe() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("VICTORY_MSC_WORKER") {
        let p = std::path::PathBuf::from(p);
        return p.is_file().then_some(p);
    }
    let exe = std::env::current_exe().ok()?;
    let name = exe.file_name()?.to_string_lossy();
    // Game / metal binary handle WORKER_ARG in main.
    if name == "victory" || name == "victory-metal" || name.starts_with("victory-metal-") {
        return Some(exe);
    }
    if let Some(dir) = exe.parent() {
        for rel in ["victory-metal", "../victory-metal"] {
            let p = dir.join(rel);
            if p.is_file() {
                return p.canonicalize().ok().or(Some(p));
            }
        }
    }
    None
}

fn encode_layout(l: &RootLayout) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend((l.params.len() as u32).to_le_bytes());
    for p in &l.params {
        let (kind, register, space, extra) = match *p {
            RootParam::Constants {
                register,
                space,
                dwords,
            } => (1u32, register, space, dwords),
            RootParam::Cbv { register, space } => (2, register, space, 0),
            RootParam::Srv { register, space } => (3, register, space, 0),
            RootParam::Uav { register, space } => (4, register, space, 0),
        };
        for w in [kind, register, space, extra] {
            v.extend(w.to_le_bytes());
        }
    }
    v.push(u8::from(l.bounds_checked));
    v.extend((l.static_samplers.len() as u32).to_le_bytes());
    for s in &l.static_samplers {
        for w in s {
            v.extend(w.to_le_bytes());
        }
    }
    v
}

fn decode_layout(bytes: &[u8]) -> Result<RootLayout, String> {
    let mut i = 0;
    let take = |i: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = i.checked_add(n).ok_or("layout truncated")?;
        let s = bytes.get(*i..end).ok_or("layout truncated")?;
        *i = end;
        Ok(s)
    };
    let u32_at = |i: &mut usize| -> Result<u32, String> {
        Ok(u32::from_le_bytes(take(i, 4)?.try_into().unwrap()))
    };
    let n = u32_at(&mut i)? as usize;
    let mut params = Vec::with_capacity(n);
    for _ in 0..n {
        let kind = u32_at(&mut i)?;
        let register = u32_at(&mut i)?;
        let space = u32_at(&mut i)?;
        let extra = u32_at(&mut i)?;
        params.push(match kind {
            1 => RootParam::Constants {
                register,
                space,
                dwords: extra,
            },
            2 => RootParam::Cbv { register, space },
            3 => RootParam::Srv { register, space },
            4 => RootParam::Uav { register, space },
            k => return Err(format!("bad root param kind {k}")),
        });
    }
    let bounds_checked = *take(&mut i, 1)?.first().unwrap() != 0;
    let ns = u32_at(&mut i)? as usize;
    let mut static_samplers = Vec::with_capacity(ns);
    for _ in 0..ns {
        let mut s = [0u32; 10];
        for w in &mut s {
            *w = u32_at(&mut i)?;
        }
        static_samplers.push(s);
    }
    if i != bytes.len() {
        return Err("layout has trailing bytes".into());
    }
    Ok(RootLayout {
        params,
        bounds_checked,
        static_samplers,
    })
}

fn sym<T: Copy>(h: *mut c_void, name: &str) -> T {
    let n = CString::new(name).unwrap();
    // SAFETY: h is a live dlopen handle and T is the function-pointer type of the named C symbol.
    let p = unsafe { libc::dlsym(h, n.as_ptr()) };
    assert!(!p.is_null(), "missing symbol {name}");
    // SAFETY: T is a pointer-sized fn pointer type.
    unsafe { std::mem::transmute_copy(&p) }
}

/// Where Apple's installer puts the converter (universal binary); `VICTORY_MSC_DYLIB` overrides.
pub const DEFAULT_DYLIB: &str = "/usr/local/lib/libmetalirconverter.dylib";

/// The converter to load, and whether `VICTORY_MSC_DYLIB` named it (an empty value counts as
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
    let source = if from_var { "VICTORY_MSC_DYLIB" } else { "the installed default" };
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
    /// Opens `VICTORY_MSC_DYLIB` if set, else the installed default.
    /// Logs, once per run, which converter it loaded (#295: a non-Apple copy drew no loading art),
    /// or why none was.
    pub fn try_open_default() -> Result<Msc, String> {
        let (path, from_var) = dylib_path(std::env::var("VICTORY_MSC_DYLIB").ok());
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

    /// Opens `VICTORY_MSC_DYLIB` if set, else the installed default, panicking on failure.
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
        Ok(Msc { h, id })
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
    ///
    /// Uncached converts run in a subprocess when a worker binary is available, so an MSC SIGSEGV
    /// becomes [`ConvError::is_crash`] instead of killing the process. Remembered crashes and soft
    /// IRErrors refuse at once ([`crate::disk::msc_crashed`], [`crate::disk::msc_refused`]).
    pub fn convert_with(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
    ) -> Result<(i32, Vec<u8>), ConvError> {
        if crate::disk::msc_crashed(dxil) {
            return Err(ConvError::crash());
        }
        let Some(dir) = crate::disk::dir() else {
            if let Some(e) = refuse_remembered(dxil) {
                return Err(e);
            }
            return match self.convert_safe(dxil, entry, layout, dual_source) {
                Ok(v) => Ok(v),
                Err(e) => {
                    remember_soft_refusal(dxil, &e);
                    Err(e)
                }
            };
        };
        let started = std::time::Instant::now();
        let layout_text = format!("{layout:?}");
        // A dual-source conversion is a different shader laid out for the same DXIL, so it gets
        // an entry of its own. Conversions made before the min-LOD clamp flag
        // and the LOD bias flag ([`TEXTURE_MIN_LOD_CLAMP`], [`SAMPLER_LOD_BIAS`]) ignore both:
        // every key changed so none is read back.
        let mut parts: Vec<&[u8]> = vec![b"min-lod-clamp lod-bias"];
        if dual_source {
            parts.push(b"dual-source");
        }
        parts.extend([
            dxil,
            entry.unwrap_or("").as_bytes(),
            layout_text.as_bytes(),
            self.id.as_bytes(),
        ]);
        let key = crate::disk::key(&parts);
        if let Some((stage, lib)) = crate::disk::read(dir, &key).and_then(|b| {
            let (stage, lib) = b.split_at_checked(4)?;
            Some((i32::from_le_bytes(stage.try_into().ok()?), lib.to_vec()))
        }) {
            note(started, dxil.len(), true);
            return Ok((stage, lib));
        }
        if let Some(e) = refuse_remembered(dxil) {
            return Err(e);
        }
        let (stage, lib) = match self.convert_safe(dxil, entry, layout, dual_source) {
            Ok(v) => v,
            Err(e) => {
                remember_soft_refusal(dxil, &e);
                return Err(e);
            }
        };
        crate::disk::write(dir, &key, &[&stage.to_le_bytes()[..], &lib].concat());
        note(started, dxil.len(), false);
        Ok((stage, lib))
    }

    fn convert_safe(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
    ) -> Result<(i32, Vec<u8>), ConvError> {
        if isolate_enabled() {
            self.convert_isolated(dxil, entry, layout, dual_source)
        } else {
            self.convert_uncached(dxil, entry, layout, dual_source, None)
        }
    }

    /// Convert in a fresh process so an MSC SIGSEGV is a signal status, not ours.
    fn convert_isolated(
        &self,
        dxil: &[u8],
        entry: Option<&str>,
        layout: Option<&RootLayout>,
        dual_source: bool,
    ) -> Result<(i32, Vec<u8>), ConvError> {
        use std::os::unix::process::ExitStatusExt;
        let exe = worker_exe().ok_or_else(|| ConvError {
            code: u32::MAX,
            msg: "no MSC worker binary".into(),
        })?;
        let tag = format!(
            "victory-msc-{}-{}",
            std::process::id(),
            &crate::disk::key(&[dxil])[..16]
        );
        let dir = std::env::temp_dir().join(&tag);
        std::fs::create_dir_all(&dir).map_err(|e| ConvError {
            code: u32::MAX,
            msg: format!("temp dir: {e}"),
        })?;
        let dxil_path = dir.join("in.dxil");
        let out_path = dir.join("out.bin");
        let write = |path: &std::path::Path, bytes: &[u8]| {
            std::fs::write(path, bytes).map_err(|e| ConvError {
                code: u32::MAX,
                msg: format!("write {}: {e}", path.display()),
            })
        };
        write(&dxil_path, dxil)?;
        let mut cmd = std::process::Command::new(&exe);
        cmd.env("VICTORY_MSC_WORKER_CHILD", "1")
            .arg(WORKER_ARG)
            .arg(&dxil_path)
            .arg(&out_path);
        if let Ok(dylib) = std::env::var("VICTORY_MSC_DYLIB") {
            cmd.env("VICTORY_MSC_DYLIB", dylib);
        }
        if let Some(l) = layout {
            let layout_path = dir.join("layout.bin");
            write(&layout_path, &encode_layout(l))?;
            cmd.arg("--layout").arg(&layout_path);
        }
        if let Some(e) = entry {
            cmd.arg("--entry").arg(e);
        }
        if dual_source {
            cmd.arg("--dual-source");
        }
        let status = cmd.status().map_err(|e| ConvError {
            code: u32::MAX,
            msg: format!("spawn MSC worker: {e}"),
        })?;
        let cleanup = || {
            let _ = std::fs::remove_dir_all(&dir);
        };
        if let Some(sig) = status.signal() {
            crate::disk::remember_msc_crash(dxil);
            eprintln!("metal: {MSC_CRASH_MSG} (signal {sig})");
            cleanup();
            return Err(ConvError::crash());
        }
        if !status.success() {
            // Worker writes `{out}.err` next to `out.bin`.
            let soft = std::fs::read_to_string(dir.join("out.bin.err"))
                .ok()
                .and_then(|t| {
                    let (code, msg) = t.split_once('\n')?;
                    Some(ConvError {
                        code: code.parse().ok()?,
                        msg: msg.to_owned(),
                    })
                });
            let err = soft.unwrap_or_else(|| ConvError {
                code: u32::MAX,
                msg: format!("MSC worker exited {}", status.code().unwrap_or(-1)),
            });
            cleanup();
            return Err(err);
        }
        let bytes = std::fs::read(&out_path).map_err(|e| {
            cleanup();
            ConvError {
                code: u32::MAX,
                msg: format!("read worker out: {e}"),
            }
        })?;
        cleanup();
        let (stage, lib) = bytes.split_at_checked(4).ok_or_else(|| ConvError {
            code: u32::MAX,
            msg: "worker out too short".into(),
        })?;
        Ok((
            i32::from_le_bytes(stage.try_into().unwrap()),
            lib.to_vec(),
        ))
    }

    /// Converts a mesh (stage 5) or amplification (6) shader, preserving its reflection.
    /// A separate cache record includes reflection, so an old library-only hit cannot lose it.
    pub fn convert_mesh_with(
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
        let key = crate::disk::key(&[
            b"mesh-reflection-v1",
            dxil,
            format!("{layout:?}").as_bytes(),
            self.id.as_bytes(),
        ]);
        if let Some(b) = crate::disk::dir().and_then(|dir| crate::disk::read(dir, &key))
            && let Some((stage, lib)) = decode_mesh_cache(&b, wanted)
        {
            return Ok((lib, stage));
        }
        if let Some(e) = refuse_remembered(dxil) {
            return Err(e);
        }
        let mut reflection = None;
        let (stage, lib) = match self.convert_uncached(dxil, None, layout, false, Some(&mut reflection))
        {
            Ok(v) => v,
            Err(e) => {
                remember_soft_refusal(dxil, &e);
                return Err(e);
            }
        };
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
    ) -> Result<(i32, Vec<u8>), ConvError> {
        let h = self.h;
        self.compiled(dxil, entry, layout, dual_source, |out| {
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
        f: impl FnOnce(*mut c_void) -> Result<T, ConvError>,
    ) -> Result<T, ConvError> {
        let h = self.h;
        // SAFETY: the symbols are the converter's documented C API; every object is destroyed below.
        unsafe {
            let comp = sym::<Create>(h, "IRCompilerCreate")();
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
            let bounds = if layout.is_some_and(|l| l.bounds_checked) { BOUNDS_CHECK } else { 0 };
            sym::<SetFlags>(h, "IRCompilerSetCompatibilityFlags")(comp, bounds | TEXTURE_MIN_LOD_CLAMP | SAMPLER_LOD_BIAS);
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
        assert!(note.contains("from VICTORY_MSC_DYLIB"), "{note}");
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

    #[test]
    fn root_layout_round_trips_for_the_msc_worker() {
        let l = RootLayout {
            params: vec![
                RootParam::Constants {
                    register: 0,
                    space: 0,
                    dwords: 4,
                },
                RootParam::Srv { register: 1, space: 0 },
                RootParam::Uav { register: 2, space: 1 },
            ],
            bounds_checked: true,
            static_samplers: vec![[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]],
        };
        assert_eq!(decode_layout(&encode_layout(&l)).unwrap(), l);
    }

    #[test]
    fn a_crash_error_is_recognised() {
        assert!(ConvError::crash().is_crash());
        assert!(!ConvError {
            code: 1,
            msg: "UnsupportedWaveSize".into()
        }
        .is_crash());
    }
}
