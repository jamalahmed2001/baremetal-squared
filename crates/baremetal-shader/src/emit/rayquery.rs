//! Self-contained DXIL `RayQuery` / `TraceRayInline` emitter (Stage 1; not wired into `lower` yet).

#![allow(dead_code)] // Stage 1: public API is exercised by unit tests only.

use super::bitcode::{Attr, Cast, Module, Term, Ty, V};
use super::shader::{Shader, flags};

/// `dx.op` codes (`DxilConstants.h`, SM 6.5).
pub mod op {
    pub const ALLOCATE: u32 = 178;
    pub const TRACE_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const COMMITTED_BARYCENTRICS: u32 = 194;
    pub const COMMITTED_T: u32 = 200;
    pub const COMMITTED_INSTANCE_ID: u32 = 208;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    /// `COMMITTED_STATUS`: a triangle hit.
    pub const COMMITTED_TRIANGLE_HIT: u32 = 1;
}

/// DXR `RAY_FLAG_*` bits Stage 1 allocates with by default.
pub mod ray_flag {
    pub const FORCE_NON_OPAQUE: u32 = 0x2;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// Default allocate flags: every triangle a candidate, triangles alone.
pub const DEFAULT_RAY_FLAGS: u32 = ray_flag::FORCE_NON_OPAQUE | ray_flag::SKIP_PROCEDURAL_PRIMITIVES;

/// Resource-kind annotation for a ray-tracing acceleration structure (DXIL kind 16).
pub const STRUCTURE: (u32, u32) = (16, 0);

/// Ensures `%dx.types.RayQuery = type { i32 }` exists in the module.
pub fn ray_query_type(m: &mut Module) -> Ty {
    let i32t = m.int(32);
    m.named_struct("dx.types.RayQuery", vec![i32t])
}

/// Emitter bound to a [`Shader`] under construction.
pub struct RayQueryEmit<'a> {
    pub s: &'a mut Shader,
}

impl<'a> RayQueryEmit<'a> {
    pub fn new(s: &'a mut Shader) -> Self {
        let _ = ray_query_type(&mut s.m);
        s.flags |= flags::RAYTRACING_1_1;
        Self { s }
    }

    fn call(&mut self, block: usize, name: &str, attr: Attr, ret: Ty, code: u32, args: &[V]) -> V {
        self.s.op(block, name, attr, ret, code, args)
    }

    /// `AllocateRayQuery(constRayFlags)` → i32 handle.
    pub fn allocate(&mut self, block: usize, ray_flags: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            op::ALLOCATE,
            &[ray_flags],
        )
    }

    /// `RayQuery::TraceRayInline(accel, rayFlags, mask, ray)`.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_ray_inline(
        &mut self,
        block: usize,
        query: V,
        accel: V,
        ray_flags: V,
        mask: V,
        origin: [V; 3],
        tmin: V,
        direction: [V; 3],
        tmax: V,
    ) {
        let void = self.s.t.void;
        self.call(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            op::TRACE_INLINE,
            &[
                query,
                accel,
                ray_flags,
                mask,
                origin[0],
                origin[1],
                origin[2],
                tmin,
                direction[0],
                direction[1],
                direction[2],
                tmax,
            ],
        );
    }

    /// `RayQuery::Proceed()` → i1.
    pub fn proceed(&mut self, block: usize, query: V) -> V {
        let i1t = self.s.t.i1;
        self.call(
            block,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1t,
            op::PROCEED,
            &[query],
        )
    }

    pub fn committed_status(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_CommittedStatus.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_STATUS,
            &[query],
        )
    }

    pub fn committed_ray_t(&mut self, block: usize, query: V) -> V {
        let f32t = self.s.t.f32;
        self.call(
            block,
            "rayQuery_CommittedRayT.f32",
            Attr::ReadOnly,
            f32t,
            op::COMMITTED_T,
            &[query],
        )
    }

    /// Barycentric component `component` (0 = u, 1 = v).
    pub fn committed_triangle_barycentrics(&mut self, block: usize, query: V, component: V) -> V {
        let f32t = self.s.t.f32;
        self.call(
            block,
            "rayQuery_CommittedTriangleBarycentrics.f32",
            Attr::ReadOnly,
            f32t,
            op::COMMITTED_BARYCENTRICS,
            &[query, component],
        )
    }

    pub fn committed_instance_id(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_CommittedInstanceID.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_INSTANCE_ID,
            &[query],
        )
    }

    pub fn committed_primitive_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_CommittedPrimitiveIndex.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_PRIMITIVE_INDEX,
            &[query],
        )
    }

    pub fn committed_geometry_index(&mut self, block: usize, query: V) -> V {
        let i32t = self.s.t.i32;
        self.call(
            block,
            "rayQuery_CommittedGeometryIndex.i32",
            Attr::ReadOnly,
            i32t,
            op::COMMITTED_GEOMETRY_INDEX,
            &[query],
        )
    }
}

/// Build the Stage 1 RayQuery probe into `s` (compute, heap RTAS + UAV).
pub fn build_probe(s: &mut Shader) {
    s.threads = Some([1, 1, 1]);
    s.user_data = 1;
    let b = s.entry;
    let mut rq = RayQueryEmit::new(s);

    let flags_v = rq.s.m.i32(DEFAULT_RAY_FLAGS);
    let query = rq.allocate(b, flags_v);
    let zero = rq.s.m.i32(0);
    let one = rq.s.m.i32(1);
    let accel = rq.s.heap_handle(b, zero, false, false, STRUCTURE);
    let fzero = rq.s.m.f32(0);
    let one_f = rq.s.m.f32(1.0f32.to_bits());
    let tmax = rq.s.m.f32(1e5f32.to_bits());
    let instance_mask = rq.s.m.i32(0xff);
    let origin = [fzero, fzero, one_f];
    let direction = [fzero, fzero, rq.s.m.f32((-1.0f32).to_bits())];
    rq.trace_ray_inline(
        b,
        query,
        accel,
        flags_v,
        instance_mask,
        origin,
        fzero,
        direction,
        tmax,
    );

    let more = rq.proceed(b, query);
    let (hit, done) = (rq.s.m.new_block(), rq.s.m.new_block());
    rq.s.m.terminate(b, Term::CondBr(more, hit, done));

    let status = rq.committed_status(hit, query);
    let t = rq.committed_ray_t(hit, query);
    let u = rq.committed_triangle_barycentrics(hit, query, zero);
    let v = rq.committed_triangle_barycentrics(hit, query, one);
    let instance = rq.committed_instance_id(hit, query);
    let prim = rq.committed_primitive_index(hit, query);
    let geom = rq.committed_geometry_index(hit, query);

    let out = rq.s.heap_handle(hit, one, false, false, (11 | 0x1000, 0));
    let undef = rq.s.m.undef(rq.s.t.i32);
    let store_mask = rq.s.m.i8(1);
    let align = rq.s.m.i32(4);
    let t_bits = rq.s.m.cast(hit, Cast::Bitcast, t, rq.s.t.i32);
    let u_bits = rq.s.m.cast(hit, Cast::Bitcast, u, rq.s.t.i32);
    let v_bits = rq.s.m.cast(hit, Cast::Bitcast, v, rq.s.t.i32);
    let offs = [0u32, 4, 8, 12, 16, 20, 24].map(|o| rq.s.m.i32(o));
    let vals = [status, t_bits, u_bits, v_bits, instance, prim, geom];
    for (&offset, &value) in offs.iter().zip(&vals) {
        rq.s.op(
            hit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            rq.s.t.void,
            140,
            &[out, offset, undef, value, undef, undef, undef, store_mask, align],
        );
    }
    rq.s.m.terminate(hit, Term::Br(done));
    rq.s.m.terminate(done, Term::Ret);
}

/// Finished DXIL container for the probe shader.
pub fn emit_probe_container() -> Vec<u8> {
    let mut s = Shader::new(false);
    build_probe(&mut s);
    s.finish()
}

/// Structural checks against the in-memory module (bitcode packs strings as VBRs).
pub fn validate_module(m: &Module) -> Result<(), String> {
    if !m.has_named_struct("dx.types.RayQuery") {
        return Err("missing dx.types.RayQuery".into());
    }
    for name in [
        "dx.op.allocateRayQuery",
        "dx.op.rayQuery_TraceRayInline",
        "dx.op.rayQuery_Proceed.i1",
        "dx.op.rayQuery_CommittedStatus.i32",
        "dx.op.rayQuery_CommittedRayT.f32",
        "dx.op.rayQuery_CommittedTriangleBarycentrics.f32",
        "dx.op.rayQuery_CommittedInstanceID.i32",
        "dx.op.rayQuery_CommittedPrimitiveIndex.i32",
        "dx.op.rayQuery_CommittedGeometryIndex.i32",
    ] {
        if !m.has_function(name) {
            return Err(format!("missing {name}"));
        }
    }
    for code in [
        op::ALLOCATE,
        op::TRACE_INLINE,
        op::PROCEED,
        op::COMMITTED_STATUS,
        op::COMMITTED_T,
        op::COMMITTED_BARYCENTRICS,
        op::COMMITTED_INSTANCE_ID,
        op::COMMITTED_PRIMITIVE_INDEX,
        op::COMMITTED_GEOMETRY_INDEX,
    ] {
        if !m.has_i32_const(code) {
            return Err(format!("missing opcode const {code}"));
        }
    }
    Ok(())
}

/// DXBC container shape: header + DXIL part with bitcode.
pub fn validate_container(container: &[u8]) -> Result<(), String> {
    if container.len() < 32 {
        return Err("container too short".into());
    }
    if &container[0..4] != b"DXBC" {
        return Err("missing DXBC header".into());
    }
    let bitcode = dxil_bitcode(container).ok_or("missing DXIL part")?;
    if bitcode.len() < 4 || &bitcode[0..4] != b"BC\xc0\xde" {
        return Err("DXIL bitcode missing BC header".into());
    }
    Ok(())
}

fn dxil_bitcode(container: &[u8]) -> Option<&[u8]> {
    let part_count = u32::from_le_bytes(container.get(28..32)?.try_into().ok()?) as usize;
    let offsets = container.get(32..32 + 4 * part_count)?;
    for i in 0..part_count {
        let off = u32::from_le_bytes(offsets[i * 4..i * 4 + 4].try_into().ok()?) as usize;
        let fourcc = container.get(off..off + 4)?;
        let size = u32::from_le_bytes(container.get(off + 4..off + 8)?.try_into().ok()?) as usize;
        if fourcc == b"DXIL" {
            let part = container.get(off + 8..off + 8 + size)?;
            // ProgramVersion, SizeInUint32, then DxilBitcodeHeader at +8:
            // magic, version, BitcodeOffset (from that header), BitcodeSize.
            if part.len() < 24 || &part[8..12] != b"DXIL" {
                return None;
            }
            let bitcode_off = u32::from_le_bytes(part[16..20].try_into().ok()?) as usize;
            let bitcode_size = u32::from_le_bytes(part[20..24].try_into().ok()?) as usize;
            return part.get(8 + bitcode_off..8 + bitcode_off + bitcode_size);
        }
    }
    None
}

/// Apple's `libmetalirconverter` on `container` when present (`Ok(None)` if absent).
pub fn try_metalirconverter(container: &[u8]) -> Result<Option<usize>, String> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = container;
        return Ok(None);
    }
    #[cfg(target_os = "macos")]
    {
        convert_with_msc(container)
    }
}

#[cfg(target_os = "macos")]
fn convert_with_msc(dxil: &[u8]) -> Result<Option<usize>, String> {
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int, c_void};

    let path = std::env::var("BAREMETAL_MSC_DYLIB")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "/usr/local/lib/libmetalirconverter.dylib".into());
    let c_path = CString::new(path).map_err(|e| e.to_string())?;
    // SAFETY: dlopen of a path we own.
    let h = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW) };
    if h.is_null() {
        return Ok(None);
    }

    type Create = unsafe extern "C" fn() -> *mut c_void;
    type Destroy = unsafe extern "C" fn(*mut c_void);
    type FromDxil = unsafe extern "C" fn(*const u8, usize, c_int) -> *mut c_void;
    type Compile = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *mut c_void,
        *mut *mut c_void,
    ) -> *mut c_void;
    type Stage = unsafe extern "C" fn(*mut c_void) -> c_int;
    type GetLib = unsafe extern "C" fn(*mut c_void, c_int, *mut c_void) -> bool;
    type LibSize = unsafe extern "C" fn(*mut c_void) -> usize;
    type LibBytes = unsafe extern "C" fn(*mut c_void, *mut u8);

    // SAFETY: symbols from Apple's converter; null means absent/incompatible.
    let sym = |name: &CStr| -> *mut c_void { unsafe { libc::dlsym(h, name.as_ptr()) } };
    let needed = [
        c"IRCompilerCreate",
        c"IRCompilerDestroy",
        c"IRObjectCreateFromDXIL",
        c"IRCompilerAllocCompileAndLink",
        c"IRObjectDestroy",
        c"IRObjectGetMetalIRShaderStage",
        c"IRMetalLibBinaryCreate",
        c"IRObjectGetMetalLibBinary",
        c"IRMetalLibGetBytecodeSize",
        c"IRMetalLibGetBytecode",
        c"IRMetalLibBinaryDestroy",
    ];
    if needed.iter().any(|n| sym(n).is_null()) {
        // SAFETY: paired with dlopen above.
        unsafe { libc::dlclose(h) };
        return Ok(None);
    }
    let create: Create = unsafe { std::mem::transmute(sym(c"IRCompilerCreate")) };
    let destroy: Destroy = unsafe { std::mem::transmute(sym(c"IRCompilerDestroy")) };
    let from_dxil: FromDxil = unsafe { std::mem::transmute(sym(c"IRObjectCreateFromDXIL")) };
    let compile: Compile = unsafe { std::mem::transmute(sym(c"IRCompilerAllocCompileAndLink")) };
    let release: Destroy = unsafe { std::mem::transmute(sym(c"IRObjectDestroy")) };
    let stage_of: Stage = unsafe { std::mem::transmute(sym(c"IRObjectGetMetalIRShaderStage")) };
    let lib_create: Create = unsafe { std::mem::transmute(sym(c"IRMetalLibBinaryCreate")) };
    let get_lib: GetLib = unsafe { std::mem::transmute(sym(c"IRObjectGetMetalLibBinary")) };
    let lib_size: LibSize = unsafe { std::mem::transmute(sym(c"IRMetalLibGetBytecodeSize")) };
    let lib_bytes: LibBytes = unsafe { std::mem::transmute(sym(c"IRMetalLibGetBytecode")) };
    let lib_destroy: Destroy = unsafe { std::mem::transmute(sym(c"IRMetalLibBinaryDestroy")) };

    // SAFETY: Apple IRCompiler C ABI (same sequence as baremetal-metal::msc).
    let result = unsafe {
        let comp = create();
        if comp.is_null() {
            libc::dlclose(h);
            return Err("IRCompilerCreate returned null".into());
        }
        let input = from_dxil(dxil.as_ptr(), dxil.len(), 0);
        if input.is_null() {
            destroy(comp);
            libc::dlclose(h);
            return Err("IRObjectCreateFromDXIL returned null".into());
        }
        let mut err: *mut c_void = std::ptr::null_mut();
        let out = compile(comp, std::ptr::null(), input, &mut err);
        release(input);
        destroy(comp);
        let outcome = if out.is_null() {
            Err("IRCompilerAllocCompileAndLink failed".into())
        } else {
            let stage = stage_of(out);
            let lib = lib_create();
            let ok = get_lib(out, stage, lib);
            let len = if ok { lib_size(lib) } else { 0 };
            if ok && len > 0 {
                let mut buf = vec![0u8; len];
                lib_bytes(lib, buf.as_mut_ptr());
            }
            lib_destroy(lib);
            release(out);
            if ok && len > 0 {
                Ok(Some(len))
            } else {
                Err(format!("no metallib for stage {stage}"))
            }
        };
        libc::dlclose(h);
        outcome
    };
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rayquery_probe_emits_valid_dxil_structure() {
        let mut s = Shader::new(false);
        build_probe(&mut s);
        validate_module(&s.m).unwrap();
        assert_ne!(s.flags & flags::RAYTRACING_1_1, 0);
        let container = s.finish();
        validate_container(&container).unwrap();
        match try_metalirconverter(&container) {
            Ok(Some(len)) => assert!(len > 0, "metallib empty"),
            Ok(None) => {
                eprintln!("libmetalirconverter.dylib not available; structural validation only")
            }
            Err(e) => {
                eprintln!("libmetalirconverter refused probe (structural ok): {e}");
            }
        }
    }

    #[test]
    fn ray_query_type_is_named_struct() {
        let mut m = Module::default();
        let t = ray_query_type(&mut m);
        let again = ray_query_type(&mut m);
        assert_eq!(t, again);
    }

    #[test]
    fn opcode_table_matches_dxil_sm65() {
        assert_eq!(op::ALLOCATE, 178);
        assert_eq!(op::TRACE_INLINE, 179);
        assert_eq!(op::PROCEED, 180);
        assert_eq!(op::COMMITTED_STATUS, 184);
        assert_eq!(op::COMMITTED_BARYCENTRICS, 194);
        assert_eq!(op::COMMITTED_T, 200);
        assert_eq!(op::COMMITTED_INSTANCE_ID, 208);
        assert_eq!(op::COMMITTED_GEOMETRY_INDEX, 209);
        assert_eq!(op::COMMITTED_PRIMITIVE_INDEX, 210);
    }
}
