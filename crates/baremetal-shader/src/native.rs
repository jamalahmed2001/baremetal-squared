//! Native GFX10 programs that the console compiler stores in a `DXIL` part.
//!
//! An `XDAT` index after the program header lists blobs stored around the
//! bitcode; one or more of them hold native programs, zlib-packed (a vertex
//! shader can carry two: compiled for use with and without a geometry
//! shader). Layout as observed in shipped titles (index offsets are relative
//! to the part data):
//!
//! ```text
//! +0x18 "XDAT"  u32 entry count, u32 (0x24 seen), then per entry:
//!               u32 kind, u32 offset, u32 size
//! kind 0x0d     "XBCH" u32 version (3), u64 packed size, u64 unpacked size,
//!               zlib stream
//! unpacked      "FSSM" u32 version (0x101), u64 payload size, payload
//! payload +0x00 u64 graphics slot count (6)
//!         +0x08 u64 record offsets: LS HS ES GS VS PS (0x08..0x30),
//!               mesh 0x48, compute 0x60; unused ones are 0xDEADBEEF_DEADBEEF
//! record  +0x00 u64 code offset, +0x08 u64 code size (payload-relative),
//!         +0x14 u32 flags: bit 5 wave32 (else wave64)
//!         +0x28 u64 root layout table, +0x30 u64 used-resource table
//!               (payload-relative), +0x38 u32 and +0x3c u32 their counts
//!         +0x50 u32 bits 0-9 VGPRs used, bits 20-27 SGPRs used
//! layout  20 B: u32 root type, u32 table offset (dwords), u32 user SGPRs,
//!               u32 base register, u8 first user-data dword, u8 root slot,
//!               u16 0
//! used    20 B: u8 resource type, u8 root type, u16 0, u32 table offset
//!               (dwords), u32 lower bound, u32 stride, u8 descriptor
//!               dwords, u8 first user-data dword, u8 root slot, u8 0
//! ```
//!
//! Stage data follows the record; offsets from its end (E = record + 0x54):
//!
//! ```text
//! PS  E+0x24  32 inputs of 8 B: u8 usage, u8 signature row, u8 channel
//!             mask, u8 attribute (v_interp `attr`), u8 default, u8 second
//!             row (of a packed pair), u8 parameter slot, u8 flags (bit 0
//!             flat, 1 linear, 3 fp16, 4 fp16 packed); E+0x124 u32 count
//!     E+0x134 u32 SPI_PS_INPUT_ADDR, E+0x138 u32 DB_SHADER_CONTROL
//!     E+0x148 u32 export patch size (dwords), E+0x14c 8 patches, one per
//!             MRT: u32 code offset (dwords, -1 none), then the export code
//!             for each color format in 10 slots of 10 dwords (ZERO, 32_R,
//!             32_GR, 32_AR, FP16, UNORM16, SNORM16, UINT16, SINT16, 32_ABGR)
//! VS  E+0x24  32 inputs of 5 B: u8 usage, u8 row, u8 channel mask, u8 VGPR
//!             of channel 0 (channel k in VGPR + k), u8 highest channel;
//!             E+0xc4 u32 count
//!     E+0xc8  32 outputs of 6 B: u8 usage, u8 row, u8 parameter (`exp
//!             param<n>`), u8 row again, u8 slot, u8 flags (bit 0 fp16,
//!             bit 1 two fp16 values per dword); E+0x188 u32 count
//! CS  E+0x24  u32 COMPUTE_PGM_RSRC2, E+0x28 u32 x3 thread-group size
//! MS  E+0xc8  outputs as VS, E+0x188 count; the param byte's bit 7 marks a
//!             per-primitive output (`PSG1` row); the 3 bytes more are the
//!             second row of a packed pair, a slot, flags (bit 0 fp16, bit 1
//!             two fp16 elements packed)
//!     E+0x18c u32 SPI_VS_OUT_CONFIG, SPI_SHADER_POS_FORMAT,
//!             PA_CL_VS_OUT_CNTL, VGT_STRMOUT_CONFIG, SPI_SHADER_PGM_RSRC2_GS,
//!             VGT_GS_OUT_PRIM_TYPE, VGT_GS_INSTANCE_CNT, SPI_SHADER_IDX_FORMAT
//!     E+0x448 u16 thread-group size in lanes, u16 maximum vertices,
//!             u16 maximum primitives, u8 user SGPRs, u8 output topology
//!             (2 triangles); code follows at E+0x45c
//! record +0x4c u32 LDS bytes (`lds_byte_size`; mesh programs read it here)
//! ```
//!
//! Rows are registers of the container's signature parts (`ISG1`, `OSG1`).
//! Merged stages keep their stage data in another layout (not read).
//!
//! Other kinds seen: 0x07 program header + bitcode (or a stub when stripped),
//! 0x0a `xbop` (compiler options), 0x0e a table not decoded yet, 0x10 and
//! 0x12 16-byte blobs (0x10 is the shader hash).
//! Unknown versions are rejected so a format change shows up as an error.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::{u16_at, u32_at, u64_at};

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0d;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
/// Where each stage's record offset sits in the FSSM payload.
const SLOTS: [(HwStage, usize); 8] = [
    (HwStage::Ls, 0x08),
    (HwStage::Hs, 0x10),
    (HwStage::Es, 0x18),
    (HwStage::Gs, 0x20),
    (HwStage::Vs, 0x28),
    (HwStage::Ps, 0x30),
    (HwStage::Ms, 0x48),
    (HwStage::Cs, 0x60),
];
const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: u64 = 0x54;
const RECORD_FLAGS: usize = 0x14;
const FLAG_WAVE32: u32 = 1 << 5;
const RECORD_REGS: usize = 0x50;
const RECORD_LAYOUT: usize = 0x28;
const RECORD_USED: usize = 0x30;
const RECORD_COUNTS: usize = 0x38;
const ENTRY_SIZE: u64 = 20;
const MAX_SEMANTICS: u32 = 32;
const PS_INPUTS: usize = 0x24;
const PS_INPUT_COUNT: usize = 0x124;
const PS_INPUT_ADDR: usize = 0x134;
const PS_DB_SHADER_CONTROL: usize = 0x138;
const PS_PATCH_SIZE: usize = 0x148;
const PS_PATCHES: usize = 0x14c;
const PATCH_SLOT_DWORDS: usize = 10;
/// The variant that exports every channel as a raw 32-bit value.
const PATCH_FULL: usize = 9;
const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
const MRTS: usize = 8;
const VS_INPUTS: usize = 0x24;
const VS_INPUT_COUNT: usize = 0xc4;
const VS_OUTPUTS: usize = 0xc8;
const VS_OUTPUT_COUNT: usize = 0x188;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
const RECORD_LDS: usize = 0x4c;
const MS_CLIP_CNTL: usize = 0x194;
const MS_INFO: usize = 0x448;
const FSPX_VERSION: u32 = 1;
const FSPX_HEADER: usize = 0x10;
const FSPX_PACKET: u32 = 0;
const FSPX_CODE: u32 = 6;
const FSPX_METADATA: u32 = 7;
const PACKET_THREADS: usize = 0x0c;
const PACKET_FLAGS: usize = 0x12;
const PACKET_WAVE32: u16 = 1 << 4;
const PACKET_RSRC1: usize = 0x14;
const PACKET_RSRC2: usize = 0x18;
const FSPX_RECORDS: usize = 0x18;
/// An FSPX entry of ours (no console kind): the root signature blob the title created the
/// pipeline with (device method 0x218), which sizes the program's root constants.
pub const FSPX_ROOT_SIGNATURE: u32 = u32::from_le_bytes(*b"RTS0");
const FSPX_RECORD: usize = 32;
/// Unpacked blobs are a few KiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: u64 = 16 << 20;

/// Hardware shader stage a native program runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    Ls,
    Hs,
    Es,
    Gs,
    Vs,
    Ps,
    /// Mesh shader.
    Ms,
    Cs,
}

impl HwStage {
    /// The SGPR holding user-data dword `index`: merged stages (and mesh
    /// shaders, which run as one) have 8 system SGPRs first.
    pub fn user_sgpr(self, index: u8) -> u8 {
        match self {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => index + 8,
            HwStage::Vs | HwStage::Ps | HwStage::Cs => index,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    pub stage: HwStage,
    /// Runs as 64 lanes per wave (else 32); sizes lane masks.
    pub wave64: bool,
    /// VGPRs the program uses (v0 up to this), the bound of indexed access.
    pub vgprs: u16,
    /// Where the root signature's parameters arrive (user SGPRs).
    pub layout: Vec<RootParam>,
    /// The descriptors the program reads, by root parameter.
    pub used: Vec<UsedResource>,
    pub io: StageIo,
    /// GFX10 machine code, as stored.
    pub code: Vec<u8>,
}

impl NativeProgram {
    /// Root parameters spilled past the hardware user SGPRs into a table starting at
    /// user-data index 16. This is the arrangement used by this title's BVH builder
    /// (the 7900XTX fork's `spill::is_spilled` detector), not a general RT-stage tag.
    pub fn is_spilled(&self) -> bool {
        let StageIo::Cs(cs) = &self.io else { return false };
        if self.stage != HwStage::Cs || cs.user_sgprs() < 2 {
            return false;
        }
        self.layout.iter()
            .filter(|e| e.sgprs > 0 && e.user_data >= cs.user_sgprs())
            .map(|e| e.user_data)
            .min() == Some(16)
    }

    /// The code with each render target's export patched for its full
    /// 32-bit format, so exports carry the shader's values unconverted (as
    /// the console does at pipeline creation for that format).
    pub fn patched_code(&self) -> Vec<u8> {
        let mut code = self.code.clone();
        if let StageIo::Ps { patches, .. } = &self.io {
            for p in patches {
                let at = p.offset as usize * 4;
                for (i, word) in p.code.iter().enumerate() {
                    code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        code
    }
}

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Generic,
    ClipDistance,
    Other(u8),
}

impl Usage {
    fn from_raw(raw: u8) -> Self {
        match raw {
            6 => Usage::Generic,
            7 => Usage::ClipDistance,
            n => Usage::Other(n),
        }
    }
}

/// A pixel shader input: what `v_interp` of attribute `attr` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub flat: bool,
    pub fp16: bool,
    /// Two 16-bit values per dword ([`VsOutput::pack2`]); `row2` is the
    /// second element's register.
    pub pack2: bool,
    pub row2: u8,
}

/// A vertex attribute the fetch shader loads: channel k into VGPR `vgpr + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsInput {
    pub usage: Usage,
    pub row: u8,
    pub mask: u8,
    pub vgpr: u8,
}

/// What `exp param<param>` of a vertex shader writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsOutput {
    pub usage: Usage,
    /// Register in the output signature.
    pub row: u8,
    pub param: u8,
    /// 16-bit values, one per dword (low half) unless `pack2`: then two per
    /// dword, channel c of this row in dword c / 2 (odd channels in the
    /// high half), then a second 16-bit row from the next whole dword (the
    /// next 16-bit row of the signature no entry names).
    pub fp16: bool,
    pub pack2: bool,
}

/// The export code of one render target for its full 32-bit format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPatch {
    pub mrt: u8,
    /// Where it goes in the code, in dwords.
    pub offset: u32,
    pub code: Vec<u32>,
}

/// Inputs and outputs, for the stages whose stage data is read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum StageIo {
    #[default]
    None,
    Vs {
        inputs: Vec<VsInput>,
        outputs: Vec<VsOutput>,
    },
    Ps {
        inputs: Vec<PsInput>,
        /// `SPI_PS_INPUT_ADDR`: which system values arrive in VGPRs.
        input_addr: u32,
        /// `DB_SHADER_CONTROL`: depth export, kill.
        db_shader_control: u32,
        patches: Vec<ExportPatch>,
    },
    Cs(ComputeIo),
    Ms(MeshIo),
}

/// A mesh program's outputs and limits. It runs as one hardware NGG stage:
/// lane n of the group (`threads` lanes) exports vertex n (`exp pos`,
/// `exp param`) and primitive n (`exp prim`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshIo {
    /// `exp param<n>` targets; `param` bit 7 set: a per-primitive output,
    /// `row` then a row of the primitive signature (`PSG1`).
    pub outputs: Vec<VsOutput>,
    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances `pos1+` carry.
    pub clip_cntl: u32,
    /// Thread-group size in lanes (the HLSL group rounded up to waves).
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
    pub lds_bytes: u32,
}

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeIo {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, which system SGPRs and VGPRs
    /// follow them, LDS size.
    pub rsrc2: u32,
    /// Thread-group size (`numthreads`).
    pub threads: [u32; 3],
}

impl ComputeIo {
    /// User SGPRs before the system ones.
    pub fn user_sgprs(&self) -> u8 {
        (self.rsrc2 >> 1 & 0x1F) as u8
    }

    /// The SGPR of each enabled thread-group id component, in order after
    /// the user SGPRs, then the thread-group info SGPR if enabled.
    pub fn system_sgprs(&self) -> ([Option<u8>; 3], Option<u8>) {
        let mut next = self.user_sgprs();
        let mut take = |bit: u32| {
            (self.rsrc2 >> bit & 1 != 0).then(|| {
                next += 1;
                next - 1
            })
        };
        let ids = [take(7), take(8), take(9)];
        (ids, take(10))
    }

    /// SGPRs the hardware initializes: the user SGPRs, the enabled system
    /// ones, then the scratch wave offset when scratch is enabled (bit 0).
    /// The ones above hold whatever the previous wave left.
    pub fn initialized_sgprs(&self) -> u8 {
        let (ids, info) = self.system_sgprs();
        let end = ids.into_iter().chain([info]).flatten().map(|s| s + 1).max();
        end.unwrap_or(0).max(self.user_sgprs()) + (self.rsrc2 & 1) as u8
    }

    /// Thread id components in v0, v1, v2 (1 to 3).
    pub fn thread_id_vgprs(&self) -> u8 {
        (self.rsrc2 >> 11 & 3) as u8 + 1
    }

    /// LDS bytes per thread group (512-byte granules).
    pub fn lds_bytes(&self) -> u32 {
        (self.rsrc2 >> 15 & 0x1FF) * 512
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootType {
    Constants,
    /// A 64-bit buffer address.
    Descriptor,
    /// The 32-bit heap address of a descriptor table range.
    Table,
    /// A sampler the root signature fixes.
    ImmediateSampler,
    /// The 32-bit address of the CBV/SRV/UAV heap (SM 6.6 dynamic resources).
    ResourceHeap,
    /// The 32-bit address of the sampler heap.
    SamplerHeap,
    Other(u32),
}

impl RootType {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            3 => RootType::Table,
            4 => RootType::ImmediateSampler,
            5 => RootType::ResourceHeap,
            6 => RootType::SamplerHeap,
            n => RootType::Other(n),
        }
    }
}

/// One root parameter (or table range) and the user SGPRs holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    pub root: RootType,
    /// Of the range within its table.
    pub table_offset_dwords: u32,
    /// User SGPRs from `user_data` on.
    pub sgprs: u32,
    /// Shader register of the first descriptor (`b`/`t`/`u`/`s` number).
    pub base_register: u32,
    /// First user-data dword ([`HwStage::user_sgpr`]).
    pub user_data: u8,
    /// Index of the parameter in the root signature.
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceType {
    Srv,
    Sampler,
    Cbv,
    Uav,
    Other(u8),
}

/// A descriptor range the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedResource {
    pub kind: ResourceType,
    pub root: RootType,
    pub table_offset_dwords: u32,
    /// Shader register of the first descriptor read.
    pub lower_bound: u32,
    pub stride: u32,
    /// Size of the descriptor (4 or 8).
    pub dwords: u8,
    pub user_data: u8,
    pub slot: u8,
}

/// The native programs in a `DXIL` part's data, or in an `ACCC` part's
/// ([`fspx_program`]); empty for the PC layout.
pub fn native_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if part.starts_with(b"FSPX") {
        return Ok(vec![fspx_program(part)?]);
    }
    if part.starts_with(crate::emit::graphics::MAGIC) {
        return Ok(vec![crate::emit::graphics::program(part)?]);
    }
    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) != Some(b"XDAT") {
        return Ok(Vec::new());
    }
    let count = u32_at(part, XDAT_OFFSET + 4)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible XDAT entry count"));
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = XDAT_OFFSET + 12 + 12 * i;
        if u32_at(part, at)? != KIND_NATIVE {
            continue;
        }
        let offset = u32_at(part, at + 4)?.into();
        let size = u32_at(part, at + 8)?.into();
        let blob = bytes(part, offset, size).ok_or(Malformed("XDAT entry out of bounds"))?;
        out.extend(programs(&unpack(blob)?)?);
    }
    Ok(out)
}

/// Adds the descriptor heaps a compute program indexes itself to its layout: a user SGPR below
/// `user_sgprs` no parameter holds that the program loads descriptors through as a 32-bit address
/// (high half 0) is the resource or sampler heap. Guess, as for guessed graphics programs
/// (`emit::graphics`): the metadata declares no heap record, and the root signature blob is not
/// decoded for it (`docs/native-host.md`, "Compute programs that index the heap themselves").
fn infer_heaps(layout: &mut Vec<RootParam>, code: &[u8], wave64: bool, user_sgprs: u8) {
    let Ok(p) = crate::ir::build(code, wave64, 256) else { return };
    // A program the tracer cannot follow is refused later, with its own reason.
    let Ok(inferred) = crate::resource::infer_roots(&p, layout, HwStage::Cs) else { return };
    for (user_data, root) in inferred.heaps {
        let r = u32::from(user_data);
        let held = layout.iter().any(|q| r >= u32::from(q.user_data) && r < u32::from(q.user_data) + q.sgprs);
        if user_data < user_sgprs && !held {
            layout.push(RootParam {
                root,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data,
                slot: if root == RootType::SamplerHeap { 254 } else { 252 },
            });
        }
    }
}

/// The compute program of an `ACCC` part, which a container carries in place
/// of `DXIL` when another compiler made the native code (the AMD
/// FidelityFX upscaler's shaders). Layout as observed (offsets from "FSPX"):
///
/// ```text
/// +0x00 "FSPX" u32 version (1), u32 entry count, u32 size; entries of 16 B
///       from +0x10: u32 kind, u32 offset, u32 size, u32 0
/// kind 0  pipeline registers, 0x1c B: +0x0c u16 x3 thread-group size,
///         +0x12 u16 flags (bit 4 wave32), +0x14 COMPUTE_PGM_RSRC1,
///         +0x18 COMPUTE_PGM_RSRC2
/// kind 1  pipeline metadata (a hash); kind 6 the GFX10 code
/// kind 7  program metadata: u32 0x403, u32 size - 0x14, u32 code dwords,
///         u64 0, u8 0x40, u8 first user-data dword, u8 count of 0x41
///         records, u8 0; then 32-byte records from +0x18, each a u32 tag:
///   0x41  a resource the code reads: u8 resource type (as FSSM's used
///         entries), u8 root type, u16 0, u32 table offset (dwords), u32
///         register, u32 view dimension (1 buffer, 4 2D, 0 root view),
///         u8 descriptor dwords, u8 user-data dword, u8 root slot, u8 0,
///         u32 -1, u32 0
///   0x42  a view declaration: u32 0, u8 1, u8 class (0 SRV, 1 UAV),
///         u8 resource kind (DXIL's), u8 0, u32 register
///   0x43  the shader hash (16 B); the last record
/// ```
///
/// The host adds an entry of its own, [`FSPX_ROOT_SIGNATURE`], which sizes root constants (their
/// records do not say how many dwords they are); without it their size is guessed
/// ([`expand_constants`]).
pub fn fspx_program(part: &[u8]) -> Result<NativeProgram, ShaderError> {
    if u32_at(part, 4)? != FSPX_VERSION {
        return Err(Malformed("unknown FSPX version"));
    }
    let count = u32_at(part, 8)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible FSPX entry count"));
    }
    let find = |kind: u32| -> Result<Option<&[u8]>, ShaderError> {
        for i in 0..count {
            let at = FSPX_HEADER + 16 * i;
            if u32_at(part, at)? == kind {
                let (offset, size) = (u32_at(part, at + 4)?, u32_at(part, at + 8)?);
                return bytes(part, offset.into(), size.into())
                    .map(Some)
                    .ok_or(Malformed("FSPX entry out of bounds"));
            }
        }
        Ok(None)
    };
    let entry = |kind: u32| find(kind)?.ok_or(Malformed("FSPX entry missing"));
    let packet = entry(FSPX_PACKET)?;
    let code = entry(FSPX_CODE)?;
    let meta = entry(FSPX_METADATA)?;
    let roots = find(FSPX_ROOT_SIGNATURE)?;
    if u32_at(meta, 8)? as usize * 4 != code.len() {
        return Err(Malformed("FSPX code size disagrees"));
    }
    let wave64 = u16_at(packet, PACKET_FLAGS)? & PACKET_WAVE32 == 0;
    // VGPRs in granules of 4 (wave64) or 8 (wave32).
    let granules = (u32_at(packet, PACKET_RSRC1)? & 0x3F) + 1;
    let vgprs = (granules * if wave64 { 4 } else { 8 }).min(256) as u16;
    let threads = |i: usize| u16_at(packet, PACKET_THREADS + 2 * i).map(u32::from);
    // With the pipeline's root signature, each constant takes its own `Num32BitValues`.
    let sized = roots.and_then(root_constant_counts);
    let (mut layout, used) = metadata_resources(meta, FSPX_RECORDS, |slot| match &sized {
        // Guess (no readable root signature): 1 dword, widened by `expand_constants` below.
        None => Ok(1),
        Some(counts) => counts
            .get(usize::from(slot))
            .copied()
            .flatten()
            .ok_or("root constants the root signature does not size"),
    })?;
    let rsrc2 = u32_at(packet, PACKET_RSRC2)?;
    if sized.is_none() {
        expand_constants(&mut layout);
        constants_to_the_end(&mut layout, (rsrc2 >> 1 & 0x1F) as u8);
    } else {
        // The constants' SGPRs are read as theirs before anything else: a count that runs into
        // another parameter or past the user SGPRs (into the group ids) disagrees with the
        // program.
        let span = |p: &RootParam| u32::from(p.user_data)..u32::from(p.user_data) + p.sgprs;
        for (i, p) in layout.iter().enumerate() {
            if p.root != RootType::Constants {
                continue;
            }
            let a = span(p);
            let what = if a.end > rsrc2 >> 1 & 0x1F {
                "root constants past the user SGPRs"
            } else if layout.iter().enumerate().any(|(j, q)| {
                let b = span(q);
                i != j && a.start < b.end && b.start < a.end
            }) {
                "root constants overlapping another root parameter"
            } else {
                continue;
            };
            return Err(ShaderError::FspxRoot { root: 0, what });
        }
    }
    infer_heaps(&mut layout, code, wave64, (rsrc2 >> 1 & 0x1F) as u8);
    Ok(NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [threads(0)?, threads(1)?, threads(2)?],
        }),
        code: code.to_vec(),
    })
}

/// The root layout and used resources of the tagged records of an FSPX metadata blob, from byte
/// `first` (compute: 0x18; graphics, whose header is 0x10 bytes: [`crate::emit::graphics`]);
/// `constants`: the user-data dwords of the root constants of a slot, or why they are refused.
pub(crate) fn metadata_resources(
    meta: &[u8],
    first: usize,
    constants: impl Fn(u8) -> Result<u32, &'static str>,
) -> Result<(Vec<RootParam>, Vec<UsedResource>), ShaderError> {
    let mut layout: Vec<RootParam> = Vec::new();
    let mut used = Vec::new();
    for e in meta.get(first..).unwrap_or(&[]).as_chunks::<FSPX_RECORD>().0 {
        match e[0] {
            0x41 => {}
            0x42 => continue,
            0x43 => break,
            _ => return Err(Malformed("unknown FSPX metadata record")),
        }
        let root = RootType::from_raw(e[5].into());
        let u = UsedResource {
            kind: match e[4] {
                0 => ResourceType::Srv,
                1 => ResourceType::Sampler,
                2 => ResourceType::Cbv,
                3 => ResourceType::Uav,
                n => ResourceType::Other(n),
            },
            root,
            table_offset_dwords: le32(e, 8),
            lower_bound: le32(e, 12),
            stride: 0,
            dwords: e[20],
            user_data: e[21],
            slot: e[22],
        };
        let sgprs = match root {
            RootType::Table => 1,
            RootType::Descriptor => 2,
            // Each record names its first user-data dword, so the count only says which SGPRs
            // after it are the constant's: 1 for graphics (observed: the sampler index, b500)
            // and compute without a root signature, widened by `expand_constants`; compute's
            // root signature count otherwise. The N dwords are consecutive user SGPRs from the
            // record's dword (the GDK reference; docs/native-host.md, "Compute root constants").
            RootType::Constants => {
                constants(u.slot).map_err(|what| ShaderError::FspxRoot { root: e[5], what })?
            }
            // The code holds its words; no user data.
            RootType::ImmediateSampler => 0,
            refused => {
                return Err(ShaderError::FspxRoot {
                    root: e[5],
                    what: match refused {
                        RootType::ResourceHeap | RootType::SamplerHeap => {
                            "a descriptor heap (SM 6.6 dynamic resources)"
                        }
                        _ => "an unknown root type",
                    },
                });
            }
        };
        if sgprs > 0 && !layout.iter().any(|p| p.slot == u.slot) {
            layout.push(RootParam {
                root,
                table_offset_dwords: 0,
                sgprs,
                base_register: u.lower_bound,
                user_data: u.user_data,
                slot: u.slot,
            });
        }
        used.push(u);
    }
    Ok((layout, used))
}

/// Guess (graphics, and compute without a readable root signature; docs/native-host.md,
/// "Compute root constants"). shortcut: multi-dword root constants are only expanded when the
/// immediately following root signature slot (`slot + 1`) is also present in metadata; a
/// trailing multi-dword constant block stays 1 SGPR until the register image is decoded.
pub(crate) fn expand_constants(layout: &mut [RootParam]) {
    for i in 0..layout.len() {
        if layout[i].root != RootType::Constants {
            continue;
        }
        let (slot, start) = (layout[i].slot, layout[i].user_data);
        if let Some(next) =
            layout.iter().find(|p| p.slot == slot.wrapping_add(1) && p.user_data > start)
        {
            let span = u32::from(next.user_data - start);
            if span > layout[i].sgprs && span <= 32 {
                layout[i].sgprs = span;
            }
        }
    }
}

/// The serialized root signature of a blob (`RTS0`, bare or the part of a DXBC container), if it
/// has a version this reader knows: 1.0 to 1.2 (1 to 3) share the header (version, parameter
/// count and offset, static sampler count and offset, flags), the parameter headers (type,
/// shader visibility, payload offset) and the root constants' payload. Not the rest: 1.1 adds
/// flags to descriptor ranges and root descriptors, 1.2 a field to static samplers.
fn rts0(blob: &[u8]) -> Option<&[u8]> {
    let rts0 = if blob.starts_with(b"DXBC") {
        crate::Container::parse(blob)
            .ok()?
            .part(crate::FourCC::RTS0)?
            .data
    } else {
        blob
    };
    (1..=3).contains(&u32_at(rts0, 0).ok()?).then_some(rts0)
}

/// `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`: the shaders index the CBV/SRV/UAV
/// heap themselves (SM 6.6 `ResourceDescriptorHeap`).
const ROOT_RESOURCE_HEAP_INDEXED: u32 = 0x400;
/// `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`: the same for the sampler heap
/// (`SamplerDescriptorHeap`).
const ROOT_SAMPLER_HEAP_INDEXED: u32 = 0x800;

/// The `D3D12_ROOT_SIGNATURE_FLAGS` of a root signature blob (bare `RTS0` or a DXBC container):
/// the header's sixth dword (+20), at the same place in every version [`rts0`] reads; `None` for
/// a blob too short, not a root signature, or of another version.
fn root_signature_flags(blob: &[u8]) -> Option<u32> {
    u32_at(rts0(blob)?, 20).ok()
}

/// The user-data dwords a root signature blob's parameters take (bare `RTS0` or a DXBC
/// container): a descriptor table 1 (its 32-bit heap address), root constants their
/// `Num32BitValues`, a root CBV, SRV or UAV 2 (its address). `None` for a blob [`rts0`] does not
/// read, a parameter it cannot read, or a parameter of another type.
fn root_signature_dwords(blob: &[u8]) -> Option<u32> {
    root_parameters(blob)?.iter().try_fold(0u32, |sum, p| sum.checked_add(p.dwords))
}

/// One parameter of a root signature blob, as [`root_parameters`] reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RootParameter {
    /// `D3D12_SHADER_VISIBILITY` (0 is ALL).
    visibility: u32,
    /// The user-data dwords it takes, as [`root_signature_dwords`] counts them.
    dwords: u32,
}

/// The parameters of a root signature blob, in order: the one reader behind
/// [`root_signature_dwords`] and [`graphics_heaps`]. `None` as for [`root_signature_dwords`].
fn root_parameters(blob: &[u8]) -> Option<Vec<RootParameter>> {
    let rts0 = rts0(blob)?;
    let word = |at: usize| u32_at(rts0, at).ok();
    let (count, at) = (word(4)?.min(256) as usize, word(8)? as usize);
    (0..count)
        .map(|i| {
            // Each parameter: type, visibility, offset of its body.
            let param = at.checked_add(12 * i)?;
            let dwords = match word(param)? {
                0 => 1,
                // D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS: register, space, Num32BitValues.
                1 => word((word(param + 8)? as usize).checked_add(8)?)?,
                2..=4 => 2,
                _ => return None,
            };
            Some(RootParameter { visibility: word(param + 4)?, dwords })
        })
        .collect()
}

/// The user-data dwords in which a root signature with `flags` passes its descriptor heaps'
/// 32-bit addresses, each with its heap kind: one per heap the flags let the shaders index
/// ([`ROOT_RESOURCE_HEAP_INDEXED`], [`ROOT_SAMPLER_HEAP_INDEXED`]), from `params_end` (the dword
/// after the root signature's parameters, as [`graphics_heaps`] counts it), the resource heap
/// before the sampler heap. None at all unless they end the program's `user_sgprs` exactly and no
/// root parameter of `layout` holds one of them: otherwise the guess does not fit the program.
///
/// Guess (#11): the console compiler puts them there; the evidence for graphics programs is at
/// [`graphics_heaps`], its one caller.
fn flagged_heaps(
    flags: u32,
    params_end: u32,
    layout: &[RootParam],
    user_sgprs: u8,
) -> Vec<(u8, RootType)> {
    let kinds: Vec<RootType> = [
        (ROOT_RESOURCE_HEAP_INDEXED, RootType::ResourceHeap),
        (ROOT_SAMPLER_HEAP_INDEXED, RootType::SamplerHeap),
    ]
    .into_iter()
    .filter(|&(flag, _)| flags & flag != 0)
    .map(|(_, kind)| kind)
    .collect();
    if params_end.checked_add(kinds.len() as u32) != Some(u32::from(user_sgprs)) {
        return Vec::new();
    }
    let held = |d: u8| {
        let d = u32::from(d);
        layout
            .iter()
            .any(|p| d >= u32::from(p.user_data) && d < u32::from(p.user_data) + p.sgprs)
    };
    // Below `user_sgprs`, so within a u8.
    let heaps: Vec<(u8, RootType)> = (params_end as u8..).zip(kinds).collect();
    if heaps.iter().any(|&(d, _)| held(d)) {
        return Vec::new();
    }
    heaps
}

/// For each root parameter of a root signature blob (`RTS0`, bare or the part of a DXBC
/// container), its `Num32BitValues` if it is root constants of 1 to 64 dwords; `None` if the
/// blob does not read as `RTS0`.
fn root_constant_counts(blob: &[u8]) -> Option<Vec<Option<u32>>> {
    let rts0 = rts0(blob)?;
    let word = |at: usize| u32_at(rts0, at).ok();
    // Metadata slots are bytes: later parameters are never asked for.
    let (count, at) = (word(4)?.min(256) as usize, word(8)? as usize);
    (0..count)
        .map(|i| {
            let param = at.checked_add(12 * i)?;
            // D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS: register, space, Num32BitValues.
            if word(param)? != 1 {
                return Some(None);
            }
            let values = word((word(param + 8)? as usize).checked_add(8)?)?;
            Some((1..=64).contains(&values).then_some(values))
        })
        .collect()
}

/// The user-data dwords of a guessed graphics program (vertex, mesh or pixel) before its root
/// parameters': user data 8 (s8 of a vertex or pixel program, s16 of a mesh program). Guess
/// (#11), observed: every metadata record of the 18,697 guessed graphics containers with records
/// in a corpus dumped with their root signatures sits at 8 plus the dwords of the parameters
/// before its slot.
const GRAPHICS_RESERVED_USER_DATA: u32 = 8;

/// The heaps a guessed graphics program's root signature `blob` lets its shaders index
/// ([`flagged_heaps`]), as user-data dwords: right after the root parameters, which start at
/// [`GRAPHICS_RESERVED_USER_DATA`]. None unless every metadata record of `layout` sits where the
/// root signature lays its parameter out from there (each record's dword is 8 plus the dwords of
/// the parameters before its slot), every parameter is visible to all stages, and the heaps end
/// the program's user SGPRs: `user_sgprs` when the register image gives them (a pixel program's,
/// [`crate::emit::graphics::ps_user_sgprs`]); else, for a vertex or mesh program, they are taken
/// to (at most 32).
///
/// Guess (#11), the graphics side of [`flagged_heaps`]. Observed on that corpus: every pixel
/// program's user SGPR count (9,959) is 8 plus its root signature's parameter dwords plus one per
/// flagged heap, and every heap inferred from its use (`hi == 0`; 20,962: 13,523 in pixel programs,
/// 6,880 in mesh programs, 559 in vertex programs) sits where this places it; no counterexample. A
/// vertex or mesh program's own user SGPR count is not known (the register image words that matched
/// it are copies of the pixel program's, which shares the root signature), so for those the
/// placement rests on the heaps inferred from use alone. Every parameter in that corpus was visible
/// to all stages: how the console lays out one visible to some stages only is not known, so such a
/// root signature places nothing.
pub(crate) fn graphics_heaps(blob: &[u8], layout: &[RootParam], user_sgprs: Option<u8>) -> Vec<(u8, RootType)> {
    let (Some(flags), Some(params)) = (root_signature_flags(blob), root_parameters(blob)) else {
        return Vec::new();
    };
    if params.iter().any(|p| p.visibility != 0) {
        return Vec::new();
    }
    let laid = |p: &RootParam| {
        params.get(..usize::from(p.slot)).is_some_and(|before| {
            u32::from(p.user_data) == GRAPHICS_RESERVED_USER_DATA + before.iter().map(|q| q.dwords).sum::<u32>()
        })
    };
    if !layout.iter().all(laid) {
        return Vec::new();
    }
    let Some(dwords) = root_signature_dwords(blob) else { return Vec::new() };
    let params_end = GRAPHICS_RESERVED_USER_DATA + dwords;
    let heaps = u32::from(flags & ROOT_RESOURCE_HEAP_INDEXED != 0) + u32::from(flags & ROOT_SAMPLER_HEAP_INDEXED != 0);
    let user_sgprs = match user_sgprs {
        Some(n) => n,
        None => match u8::try_from(params_end + heaps) {
            Ok(n) if n <= 32 => n,
            _ => return Vec::new(),
        },
    };
    flagged_heaps(flags, params_end, layout, user_sgprs)
}

/// Root constants that are the last user data of a compute program fill its user SGPRs up to
/// `user_sgprs`: one record stands for a block of any length, and the code reads the words after
/// the first (`s6`, `s7`...) from the SGPRs after it.
/// The console compiler places a root constant block's words in consecutive user SGPRs (the GDK
/// reference). Guess: it puts nothing after the last parameter (observed: no other record claims
/// them).
fn constants_to_the_end(layout: &mut [RootParam], user_sgprs: u8) {
    let Some(last) = layout.iter_mut().max_by_key(|p| p.user_data) else {
        return;
    };
    if last.root == RootType::Constants && user_sgprs > last.user_data {
        last.sgprs = last.sgprs.max(u32::from(user_sgprs - last.user_data));
    }
}

fn unpack(blob: &[u8]) -> Result<Vec<u8>, ShaderError> {
    if blob.get(0..4) != Some(b"XBCH") {
        return Err(Malformed("native blob lacks XBCH magic"));
    }
    if u32_at(blob, 4)? != XBCH_VERSION {
        return Err(Malformed("unknown XBCH version"));
    }
    let packed = u64_at(blob, 8)?;
    let unpacked = u64_at(blob, 16)?;
    if unpacked > MAX_UNPACKED {
        return Err(Malformed("implausible XBCH unpacked size"));
    }
    let stream =
        bytes(blob, XBCH_HEADER as u64, packed).ok_or(Malformed("XBCH stream out of bounds"))?;
    let out = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(stream, unpacked as usize)
        .map_err(|_| Malformed("XBCH stream does not inflate to its stated size"))?;
    if out.len() as u64 != unpacked {
        return Err(Malformed("XBCH stream does not inflate to its stated size"));
    }
    Ok(out)
}

fn programs(fssm: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if fssm.get(0..4) != Some(b"FSSM") {
        return Err(Malformed("native blob lacks FSSM magic"));
    }
    if u32_at(fssm, 4)? != FSSM_VERSION {
        return Err(Malformed("unknown FSSM version"));
    }
    let payload = &fssm[FSSM_HEADER.min(fssm.len())..];
    if u64_at(fssm, 8)? != payload.len() as u64 {
        return Err(Malformed("FSSM payload size disagrees"));
    }
    if u64_at(payload, 0)? != GRAPHICS_SLOT_COUNT {
        return Err(Malformed("unexpected FSSM slot count"));
    }
    let mut out = Vec::new();
    for (stage, at) in SLOTS {
        let start = u64_at(payload, at)?;
        if start == ABSENT {
            continue;
        }
        let record =
            bytes(payload, start, RECORD_SIZE).ok_or(Malformed("FSSM record out of bounds"))?;
        let code = bytes(payload, u64_at(record, 0)?, u64_at(record, 8)?)
            .ok_or(Malformed("native code out of bounds"))?;
        let vgprs = (u32_at(record, RECORD_REGS)? & 0x3FF) as u16;
        if vgprs > 256 {
            return Err(Malformed("implausible VGPR count"));
        }
        let table = |at: usize, count_at: usize| -> Result<&[u8], ShaderError> {
            let len = ENTRY_SIZE * u64::from(u32_at(record, count_at)?);
            if len == 0 {
                return Ok(&[]);
            }
            bytes(payload, u64_at(record, at)?, len)
                .ok_or(Malformed("FSSM root table out of bounds"))
        };
        let layout = table(RECORD_LAYOUT, RECORD_COUNTS)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| RootParam {
                root: RootType::from_raw(le32(e, 0)),
                table_offset_dwords: le32(e, 4),
                sgprs: le32(e, 8),
                base_register: le32(e, 12),
                user_data: e[16],
                slot: e[17],
            })
            .collect();
        let used = table(RECORD_USED, RECORD_COUNTS + 4)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| UsedResource {
                kind: match e[0] {
                    0 => ResourceType::Srv,
                    1 => ResourceType::Sampler,
                    2 => ResourceType::Cbv,
                    3 => ResourceType::Uav,
                    n => ResourceType::Other(n),
                },
                root: RootType::from_raw(e[1].into()),
                table_offset_dwords: le32(e, 4),
                lower_bound: le32(e, 8),
                stride: le32(e, 12),
                dwords: e[16],
                user_data: e[17],
                slot: e[18],
            })
            .collect();
        // The record is in bounds, so its end is too.
        let stage_data = &payload[(start + RECORD_SIZE) as usize..];
        let io = match stage {
            HwStage::Ps => ps_io(stage_data, code.len())?,
            HwStage::Vs => vs_io(stage_data)?,
            HwStage::Cs => StageIo::Cs(ComputeIo {
                rsrc2: u32_at(stage_data, CS_RSRC2)?,
                threads: [
                    u32_at(stage_data, CS_THREADS)?,
                    u32_at(stage_data, CS_THREADS + 4)?,
                    u32_at(stage_data, CS_THREADS + 8)?,
                ],
            }),
            HwStage::Ms => ms_io(stage_data, u32_at(record, RECORD_LDS)?)?,
            _ => StageIo::None,
        };
        out.push(NativeProgram {
            stage,
            wave64: u32_at(record, RECORD_FLAGS)? & FLAG_WAVE32 == 0,
            vgprs,
            layout,
            used,
            io,
            code: code.to_vec(),
        });
    }
    Ok(out)
}

/// The entries of `size` bytes from `at`, with their count at `count_at`.
fn semantics(data: &[u8], at: usize, size: usize, count_at: usize) -> Result<&[u8], ShaderError> {
    let count = u32_at(data, count_at)?;
    if count > MAX_SEMANTICS {
        return Err(Malformed("implausible semantic count"));
    }
    data.get(at..at + size * count as usize)
        .ok_or(Malformed("stage data out of bounds"))
}

fn ps_io(data: &[u8], code_len: usize) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, PS_INPUTS, 8, PS_INPUT_COUNT)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| PsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            attr: e[3],
            flat: e[7] & 1 != 0,
            fp16: e[7] & 8 != 0,
            pack2: e[7] & 0x10 != 0,
            row2: e[5],
        })
        .collect();
    let size = u32_at(data, PS_PATCH_SIZE)? as usize;
    if size > PATCH_SLOT_DWORDS {
        return Err(Malformed("implausible export patch size"));
    }
    let mut patches = Vec::new();
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        let offset = u32_at(data, at)?;
        if offset == u32::MAX {
            continue;
        }
        if (offset as usize + size) * 4 > code_len {
            return Err(Malformed("export patch outside the code"));
        }
        let full = at + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        let code = (0..size)
            .map(|i| u32_at(data, full + 4 * i))
            .collect::<Result<_, _>>()?;
        patches.push(ExportPatch {
            mrt: mrt as u8,
            offset,
            code,
        });
    }
    Ok(StageIo::Ps {
        inputs,
        input_addr: u32_at(data, PS_INPUT_ADDR)?,
        db_shader_control: u32_at(data, PS_DB_SHADER_CONTROL)?,
        patches,
    })
}

fn vs_outputs(data: &[u8]) -> Result<Vec<VsOutput>, ShaderError> {
    Ok(semantics(data, VS_OUTPUTS, 6, VS_OUTPUT_COUNT)?
        .as_chunks::<6>()
        .0
        .iter()
        .map(|e| VsOutput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            param: e[2],
            fp16: e[5] & 1 != 0,
            pack2: e[5] & 2 != 0,
        })
        .collect())
}

fn vs_io(data: &[u8]) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, VS_INPUTS, 5, VS_INPUT_COUNT)?
        .as_chunks::<5>()
        .0
        .iter()
        .map(|e| VsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            vgpr: e[3],
        })
        .collect();
    let outputs = vs_outputs(data)?;
    Ok(StageIo::Vs { inputs, outputs })
}

fn ms_io(data: &[u8], lds_bytes: u32) -> Result<StageIo, ShaderError> {
    let outputs = vs_outputs(data)?;
    let info = data
        .get(MS_INFO..MS_INFO + 8)
        .ok_or(Malformed("stage data out of bounds"))?;
    let half = |at: usize| u32::from(u16::from_le_bytes([info[at], info[at + 1]]));
    Ok(StageIo::Ms(MeshIo {
        outputs,
        clip_cntl: u32_at(data, MS_CLIP_CNTL)?,
        threads: half(0),
        max_vertices: half(2),
        max_primitives: half(4),
        topology: info[7],
        lds_bytes,
    }))
}

/// For entries already sized by `as_chunks`.
fn le32(entry: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(entry[at..at + 4].try_into().unwrap())
}

/// `data[offset..offset + len]` with untrusted 64-bit bounds.
fn bytes(data: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    data.get(start..start.checked_add(usize::try_from(len).ok()?)?)
}

/// Containers of our own programs, as the title's shader compiler would have packed them, for
/// the tests of this crate and of the hosts. No title code or data.
pub mod synthetic {
    use super::*;
    use crate::dxbc::{self, FourCC};
    use crate::emit::{TestSigElement, test_signature};

    pub(crate) const VGPRS: u32 = 28;

    pub(crate) fn slot(stage: HwStage) -> usize {
        SLOTS.iter().find(|s| s.0 == stage).unwrap().1
    }

    /// Stage data: no semantics, and every export patch absent.
    pub(crate) const STAGE_DATA: usize = PS_PATCHES + MRTS * PATCH_BYTES;

    pub(crate) fn empty_stage_data() -> Vec<u8> {
        let mut data = vec![0; STAGE_DATA];
        for mrt in 0..MRTS {
            let at = PS_PATCHES + mrt * PATCH_BYTES;
            data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        data
    }

    /// Where a one-program blob's stage data starts.
    pub(crate) fn stage_data_at(blob: &[u8], stage: HwStage) -> usize {
        FSSM_HEADER
            + u64_at(blob, FSSM_HEADER + slot(stage)).unwrap() as usize
            + RECORD_SIZE as usize
    }

    /// FSSM blob with `programs` as (stage, code) pairs.
    pub(crate) fn fssm(programs: &[(HwStage, &[u8])]) -> Vec<u8> {
        let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
        payload.resize(slot(HwStage::Cs) + 8, 0);
        for (_, at) in SLOTS {
            payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        for &(stage, code) in programs {
            let slot = slot(stage);
            let record = payload.len() as u64;
            payload[slot..slot + 8].copy_from_slice(&record.to_le_bytes());
            let code_at = record + RECORD_SIZE + STAGE_DATA as u64;
            payload.extend_from_slice(&code_at.to_le_bytes());
            payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
            let flags = if stage == HwStage::Ps { FLAG_WAVE32 } else { 0 };
            payload.extend_from_slice(&[0; 4]);
            payload.extend_from_slice(&flags.to_le_bytes());
            payload.resize(record as usize + RECORD_REGS, 0);
            payload.extend_from_slice(&(VGPRS | 31 << 20).to_le_bytes());
            payload.extend_from_slice(&empty_stage_data());
            payload.extend_from_slice(code);
        }
        let mut out = b"FSSM".to_vec();
        out.extend_from_slice(&FSSM_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    pub(crate) fn xbch(unpacked: &[u8]) -> Vec<u8> {
        let stream = miniz_oxide::deflate::compress_to_vec_zlib(unpacked, 6);
        let mut out = b"XBCH".to_vec();
        out.extend_from_slice(&XBCH_VERSION.to_le_bytes());
        out.extend_from_slice(&(stream.len() as u64).to_le_bytes());
        out.extend_from_slice(&(unpacked.len() as u64).to_le_bytes());
        out.extend_from_slice(&stream);
        out
    }

    /// `DXIL` part data: program header, XDAT index, then the blobs.
    pub(crate) fn part(blobs: &[(u32, &[u8])]) -> Vec<u8> {
        let mut out = vec![0u8; XDAT_OFFSET];
        out.extend_from_slice(b"XDAT");
        out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x24u32.to_le_bytes());
        let mut offset = out.len() + 12 * blobs.len();
        for (kind, blob) in blobs {
            for v in [*kind, offset as u32, blob.len() as u32] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            offset += blob.len();
        }
        for (_, blob) in blobs {
            out.extend_from_slice(blob);
        }
        out
    }

    /// A signature element of a synthetic container: `cols` channels from `col` of the
    /// console's parameter row `row`.
    #[derive(Clone, Debug)]
    pub struct Element {
        pub name: &'static str,
        pub index: u32,
        /// DXIL semantic kind: 0 arbitrary, 3 position, 16 target.
        pub kind: u8,
        pub row: u32,
        pub col: u8,
        pub cols: u8,
    }

    fn signature(elements: &[Element], input: bool) -> Vec<u8> {
        let elements: Vec<TestSigElement> = elements
            .iter()
            .map(|e| TestSigElement {
                name: e.name.into(),
                index: e.index,
                kind: e.kind,
                row: Some(e.row),
                col: e.col,
                cols: e.cols,
                comp: 9,
                interp: 0,
                usage: 15,
                half: false,
            })
            .collect();
        test_signature(&elements, input)
    }

    fn words(code: &[u32]) -> Vec<u8> {
        code.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A mesh program's container: `code`, the stage data naming parameter rows `0..params`
    /// (`exp param<n>` is row n), the thread-group size and output maxima, and `outputs` as its
    /// output signature.
    pub fn mesh(code: &[u32], params: u8, threads: u16, max_vertices: u16, max_primitives: u16, outputs: &[Element]) -> Vec<u8> {
        let mut blob = fssm(&[(HwStage::Ms, &words(code))]);
        let at = stage_data_at(&blob, HwStage::Ms);
        for n in 0..params {
            // Usage 6 (a generic parameter), its row, its `exp param` number.
            blob[at + VS_OUTPUTS + 6 * usize::from(n)..][..3].copy_from_slice(&[6, n, n]);
        }
        blob[at + VS_OUTPUT_COUNT..][..4].copy_from_slice(&u32::from(params).to_le_bytes());
        let info = &mut blob[at + MS_INFO..][..8];
        info[0..2].copy_from_slice(&threads.to_le_bytes());
        info[2..4].copy_from_slice(&max_vertices.to_le_bytes());
        info[4..6].copy_from_slice(&max_primitives.to_le_bytes());
        // Triangles.
        info[7] = 2;
        dxbc::build(&[
            (FourCC::DXIL, &part(&[(KIND_NATIVE, &xbch(&blob))])),
            (FourCC::OSG1, &signature(outputs, false)),
        ])
    }

    /// `op dst, src0, vsrc1` of the two-operand vector encoding; `src0` is an operand code.
    fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
        op << 25 | dst << 17 | vsrc1 << 9 | src0
    }

    /// Operand codes: a vector register, and a small unsigned constant.
    const fn v(n: u32) -> u32 {
        256 + n
    }
    const fn k(n: u32) -> u32 {
        128 + n
    }

    const V_CNDMASK: u32 = 0x01;
    const V_LSHRREV: u32 = 0x16;
    const V_LSHLREV: u32 = 0x1a;
    const V_AND: u32 = 0x1b;
    const V_OR: u32 = 0x1c;
    const V_MADMK_F32: u32 = 0x20;
    const V_ADD_U32: u32 = 0x25;
    const S_ENDPGM: u32 = 0xBF81_0000;

    /// The triangles [`grid_mesh_code`] draws: 56.
    pub const GRID_TRIANGLES: u32 = 56;

    /// The corners (vertex numbers) of triangle `n` of [`grid_mesh_code`].
    pub fn grid_triangle(n: u32) -> [u32; 3] {
        let cell = n >> 1;
        let first = (cell >> 2) * 8 + (cell & 3);
        let places = if n & 1 == 0 { [first, first + 1, first + 8] } else { [first + 1, first + 9, first + 8] };
        places.map(|place| (place * 17) & 63)
    }

    /// A mesh program of one 64-lane wave, for programs of many outputs.
    ///
    /// Lane n exports vertex n: it stands at place `49 n mod 64` of an 8 x 8 grid of points over
    /// the target (so the vertices of a triangle have numbers far apart), and channel c of
    /// parameter p is `n (1 + 4 p + c) / 256 + 0.25`. Lanes 0 to 55 export a primitive each
    /// ([`grid_triangle`]): the two triangles of the grid's cells, four cells a row, seven rows,
    /// which overlap nowhere, so the picture does not depend on the order they are drawn in.
    pub fn grid_mesh_code(params: u8) -> Vec<u32> {
        let cvt_f32_u32 = |dst: u32, src: u32| 0x7E00_0C00 | dst << 17 | v(src);
        let mut code = vec![
            0xBEFE_04C1, // s_mov_b64 exec, -1
            0xD765_0001, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0xD766_0001, 0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1: the lane
            vop2(V_LSHLREV, 2, k(4), 1),
            vop2(V_LSHLREV, 3, k(5), 1),
            vop2(V_ADD_U32, 2, v(2), 1),
            vop2(V_ADD_U32, 2, v(2), 3),
            vop2(V_AND, 2, k(63), 2), // v2: the place, 49 n mod 64
            vop2(V_AND, 3, k(7), 2),
            vop2(V_LSHRREV, 4, k(3), 2),
            cvt_f32_u32(3, 3),
            cvt_f32_u32(4, 4),
            0x7E14_02F3, // v_mov_b32 v10, -1.0
            vop2(V_MADMK_F32, 3, v(3), 10), (2.0f32 / 7.0).to_bits(), // v3: x = column * 2/7 - 1
            vop2(V_MADMK_F32, 4, v(4), 10), (2.0f32 / 7.0).to_bits(), // v4: y = row * 2/7 - 1
            0x7E0C_02F2, // v_mov_b32 v6, 1.0
            0x7E0E_0280, // v_mov_b32 v7, 0
            cvt_f32_u32(8, 1),
            0x7E12_02FF, 0.25f32.to_bits(), // v_mov_b32 v9, 0.25
        ];
        for p in 0..u32::from(params) {
            for c in 0..4 {
                let slope = (1 + 4 * p + c) as f32 / 256.0;
                code.extend([vop2(V_MADMK_F32, 20 + c, v(8), 9), slope.to_bits()]);
            }
            // exp param<p> v20, v21, v22, v23
            code.extend([0xF800_020F | p << 4, 0x1716_1514]);
        }
        code.extend([0xF800_08CF, 0x0607_0403]); // exp pos0 v3, v4, v7, v6 done
        // The lanes below 56 export a primitive.
        code.push(0x7C00_0000 | 0xD4 << 17 | 1 << 9 | k(GRID_TRIANGLES)); // v_cmpx_gt_u32 56, v1
        code.extend([
            vop2(V_LSHRREV, 11, k(1), 1), // v11: the cell
            vop2(V_AND, 12, k(3), 11),
            vop2(V_LSHRREV, 13, k(2), 11),
            vop2(V_LSHLREV, 13, k(3), 13),
            vop2(V_ADD_U32, 14, v(13), 12), // v14: the cell's first place
            vop2(V_AND, 15, k(1), 1),
            0x7C00_0000 | 0xC2 << 17 | 15 << 9 | k(1), // v_cmp_eq_u32 vcc, 1, v15: the cell's second triangle
            vop2(V_ADD_U32, 16, k(1), 14),
            vop2(V_ADD_U32, 17, k(9), 14),
            vop2(V_ADD_U32, 18, k(8), 14), // v18: the third corner's place
            vop2(V_CNDMASK, 19, v(14), 16), // v19: the first corner's place
            vop2(V_CNDMASK, 24, v(16), 17), // v24: the second corner's place
        ]);
        // A place's vertex: 17 place mod 64 (17 * 49 = 13 * 64 + 1).
        for place in [19, 24, 18] {
            code.extend([
                vop2(V_LSHLREV, 25, k(4), place),
                vop2(V_ADD_U32, place, v(place), 25),
                vop2(V_AND, place, k(63), place),
            ]);
        }
        code.extend([
            vop2(V_LSHLREV, 24, k(10), 24),
            vop2(V_LSHLREV, 18, k(20), 18),
            vop2(V_OR, 19, v(19), 24),
            vop2(V_OR, 19, v(19), 18),
            0xF800_0941, 19, // exp prim v19 done
            S_ENDPGM,
        ]);
        code
    }

    /// A pixel program that reads every channel of parameters `0..params` and writes, to channel
    /// c of its target, `((p0.c / 2 + p1.c) / 2 + p2.c) / 2 + ...`: every channel of every
    /// parameter changes the colour, each by another weight.
    pub fn weighted_pixel_code(params: u8) -> Vec<u32> {
        let mut code: Vec<u32> = (4..8).map(|r| 0x7E00_0280 | r << 17).collect(); // v_mov_b32 v4..v7, 0
        for p in 0..u32::from(params) {
            for c in 0..4 {
                code.extend([
                    0xC808_0000 | p << 10 | c << 8, // v_interp_p1_f32 v2, v0, attr<p>.<c>
                    0xC809_0001 | p << 10 | c << 8, // v_interp_p2_f32 v2, v1, attr<p>.<c>
                    vop2(V_MADMK_F32, 4 + c, v(4 + c), 2), 0.5f32.to_bits(),
                ]);
            }
        }
        code.extend([0xF800_180F, 0x0706_0504, S_ENDPGM]); // exp mrt0 v4, v5, v6, v7 done vm
        code
    }

    /// The outputs of a mesh program of `rows` parameter rows (and the inputs of its pixel
    /// program, without the position): each row one `float4`, or with `split` a `float3` and a
    /// `float` (as the title packs them), which Metal lays out with padding between them.
    pub fn row_elements(rows: u8, split: bool, position: bool) -> Vec<Element> {
        let rows = u32::from(rows);
        let element = |index, row, col, cols| Element { name: "TEXCOORD", index, kind: 0, row, col, cols };
        let mut elements: Vec<Element> = (0..rows)
            .flat_map(|row| {
                if split {
                    vec![element(2 * row, row, 0, 3), element(2 * row + 1, row, 3, 1)]
                } else {
                    vec![element(row, row, 0, 4)]
                }
            })
            .collect();
        if position {
            elements.push(Element { name: "SV_Position", index: 0, kind: 3, row: rows, col: 0, cols: 4 });
        }
        elements
    }

    /// [`grid_mesh_code`] and [`weighted_pixel_code`] of `rows` parameter rows as a mesh and a
    /// pixel container ([`row_elements`]), the mesh program declaring `max_vertices` vertices
    /// (it stores 64) in groups of 64 threads.
    pub fn grid_pair(rows: u8, split: bool, max_vertices: u16) -> (Vec<u8>, Vec<u8>) {
        (
            mesh(&grid_mesh_code(rows), rows, 64, max_vertices, 64, &row_elements(rows, split, true)),
            pixel(&weighted_pixel_code(rows), rows, &row_elements(rows, split, false)),
        )
    }

    /// A pixel program's container: `code`, the stage data naming input rows `0..params`
    /// (attribute n is row n, all four channels), perspective barycentrics in `v0` and `v1`,
    /// `inputs` as its input signature and one float target.
    pub fn pixel(code: &[u32], params: u8, inputs: &[Element]) -> Vec<u8> {
        pixel_with(code, 0, params, inputs)
    }

    /// [`pixel`] of a program with `sgprs` root constants (root slot 0) in `s0` and up.
    fn pixel_with(code: &[u32], sgprs: u32, params: u8, inputs: &[Element]) -> Vec<u8> {
        let mut blob = fssm(&[(HwStage::Ps, &words(code))]);
        if sgprs > 0 {
            root_constants(&mut blob, HwStage::Ps, sgprs);
        }
        let at = stage_data_at(&blob, HwStage::Ps);
        for n in 0..params {
            // Usage 6, its row, all channels, its attribute number.
            blob[at + PS_INPUTS + 8 * usize::from(n)..][..4].copy_from_slice(&[6, n, 0xF, n]);
        }
        blob[at + PS_INPUT_COUNT..][..4].copy_from_slice(&u32::from(params).to_le_bytes());
        blob[at + PS_INPUT_ADDR..][..4].copy_from_slice(&2u32.to_le_bytes());
        let target = Element { name: "SV_Target", index: 0, kind: 16, row: 0, col: 0, cols: 4 };
        dxbc::build(&[
            (FourCC::DXIL, &part(&[(KIND_NATIVE, &xbch(&blob))])),
            (FourCC::ISG1, &signature(inputs, true)),
            (FourCC::OSG1, &signature(&[target], false)),
        ])
    }

    /// A described vertex program's container: `code`, the stage data naming the attributes
    /// `inputs` (the fetch shader loads channel c of the n-th into `v<8 + 4 n + c>`) and
    /// parameter rows `0..params` (`exp param<n>` is row n), with `inputs` and `outputs` as its
    /// signatures.
    pub fn vertex(code: &[u32], inputs: &[Element], params: u8, outputs: &[Element]) -> Vec<u8> {
        vertex_with(code, 0, inputs, params, outputs)
    }

    /// [`vertex`] of a program with `sgprs` root constants (root slot 0) in `s0` and up.
    fn vertex_with(code: &[u32], sgprs: u32, inputs: &[Element], params: u8, outputs: &[Element]) -> Vec<u8> {
        let mut blob = fssm(&[(HwStage::Vs, &words(code))]);
        if sgprs > 0 {
            root_constants(&mut blob, HwStage::Vs, sgprs);
        }
        let at = stage_data_at(&blob, HwStage::Vs);
        for (n, e) in inputs.iter().enumerate() {
            // Usage 6, its row, all channels, its first register.
            blob[at + VS_INPUTS + 5 * n..][..4].copy_from_slice(&[6, e.row as u8, 0xF, 8 + 4 * n as u8]);
        }
        blob[at + VS_INPUT_COUNT..][..4].copy_from_slice(&(inputs.len() as u32).to_le_bytes());
        for n in 0..params {
            blob[at + VS_OUTPUTS + 6 * usize::from(n)..][..3].copy_from_slice(&[6, n, n]);
        }
        blob[at + VS_OUTPUT_COUNT..][..4].copy_from_slice(&u32::from(params).to_le_bytes());
        dxbc::build(&[
            (FourCC::DXIL, &part(&[(KIND_NATIVE, &xbch(&blob))])),
            (FourCC::ISG1, &signature(inputs, true)),
            (FourCC::OSG1, &signature(outputs, false)),
        ])
    }

    /// Gives the one program of `blob` (an FSSM blob holding a `stage` program) a root layout:
    /// `sgprs` root constants of root slot 0 in `s0` and up.
    fn root_constants(blob: &mut Vec<u8>, stage: HwStage, sgprs: u32) {
        let record = FSSM_HEADER + u64_at(blob, FSSM_HEADER + slot(stage)).unwrap() as usize;
        let table = (blob.len() - FSSM_HEADER) as u64;
        blob[record + RECORD_LAYOUT..][..8].copy_from_slice(&table.to_le_bytes());
        blob[record + RECORD_COUNTS..][..4].copy_from_slice(&1u32.to_le_bytes());
        // Root type 0 (constants), no table offset, the SGPRs, register 0, user data 0, slot 0.
        for w in [0, 0, sgprs, 0, 0] {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        let payload = (blob.len() - FSSM_HEADER) as u64;
        blob[8..16].copy_from_slice(&payload.to_le_bytes());
    }

    /// A described vertex and pixel program that read title memory at an address they compute
    /// from their root constants (the 64-bit address `a` in `s[0:1]` of either stage).
    ///
    /// The vertex program draws one triangle over the whole target ((-1, -1), (-1, 3), (3, -1)
    /// by vertex ID: clockwise, the front of D3D12's default state) and exports as parameter 0's x the float at `a + 4 * vertex ID`. The pixel
    /// program writes that as red, the dword at `a + 16` divided by 255 as green, 0 and 1.
    pub fn memory_pair() -> (Vec<u8>, Vec<u8>) {
        let vertex = [
            0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
            0xD501_0001, 0x01A9_FEF3, 0x4040_0000, // v_cndmask_b32 v1, -1.0, 3.0, vcc
            0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
            0xD501_0002, 0x01A9_FEF3, 0x4040_0000, // v_cndmask_b32 v2, -1.0, 3.0, vcc
            0x7E06_0280, // v_mov_b32 v3, 0
            0x7E08_02F2, // v_mov_b32 v4, 1.0
            0x340A_0082, // v_lshlrev_b32 v5, 2, v0
            0xDC30_8000, 0x0600_0005, // global_load_dword v6, v5, s[0:1]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xF800_020F, 6 | 3 << 8 | 3 << 16 | 4 << 24, // exp param0 v6, v3, v3, v4
            0xF800_08CF, 0x0403_0201, // exp pos0 v1, v2, v3, v4 done
            S_ENDPGM,
        ];
        let pixel = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0x7E06_0290, // v_mov_b32 v3, 16
            0xDC30_8000, 0x0400_0003, // global_load_dword v4, v3, s[0:1]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x7E08_0D04, // v_cvt_f32_u32 v4, v4
            0x1008_08FF, 0x3B80_8081, // v_mul_f32 v4, 1/255, v4
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7E0C_02F2, // v_mov_b32 v6, 1.0
            0xF800_180F, 0x0605_0402, // exp mrt0 v2, v4, v5, v6 done vm
            S_ENDPGM,
        ];
        (
            vertex_with(&vertex, 2, &[], 1, &row_elements(1, false, true)),
            pixel_with(&pixel, 2, 1, &row_elements(1, false, false)),
        )
    }

    /// A vertex program of two stage-in attributes, for rectangle lists: the position is
    /// `POSITION.xy` (z 0.5, w 1), and parameter 0 is `TEXCOORD.xy`, then 1.0 for console vertex
    /// IDs of 3 and up (the rectangles after the first of a draw) and 0.0 below, then 1.0.
    pub fn rect_vertex() -> Vec<u8> {
        let code = [
            0xD4C1_0000, k(2) | v(0) << 9, // v_cmp_lt_u32 s[0:1], 2, v0
            0xD501_0000, k(0) | 242 << 9, // v_cndmask_b32 v0, 0, 1.0, s[0:1]
            0x7E14_02F0, // v_mov_b32 v10, 0.5
            0x7E16_02F2, // v_mov_b32 v11, 1.0
            0xF800_020F, 12 | 13 << 8 | 11 << 24, // exp param0 v12, v13, v0, v11
            0xF800_08CF, 8 | 9 << 8 | 10 << 16 | 11 << 24, // exp pos0 v8, v9, v10, v11 done
            S_ENDPGM,
        ];
        let attribute = |name, row| Element { name, index: 0, kind: 0, row, col: 0, cols: 4 };
        let outputs = row_elements(1, false, true);
        vertex(&code, &[attribute("POSITION", 0), attribute("TEXCOORD", 1)], 1, &outputs)
    }

    /// The pixel program of [`rect_vertex`]: parameter 0's x, y and z as red, green and blue.
    pub fn rect_pixel() -> Vec<u8> {
        let mut code = Vec::new();
        for c in 0..3 {
            code.extend([
                0xC800_0000 | (2 + c) << 18 | c << 8, // v_interp_p1_f32 v<2 + c>, v0, attr0.<c>
                0xC801_0001 | (2 + c) << 18 | c << 8, // v_interp_p2_f32 v<2 + c>, v1, attr0.<c>
            ]);
        }
        code.extend([0x7E0A_02F2, 0xF800_180F, 0x0504_0302, S_ENDPGM]); // v5 = 1.0; exp mrt0 done vm
        pixel(&code, 1, &row_elements(1, false, false))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const VS_CODE: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    const PS_CODE: [u8; 4] = [9, 10, 11, 12];
    use super::synthetic::{fssm, part, slot, stage_data_at, xbch};

    #[test]
    fn finds_graphics_programs() {
        let native = xbch(&fssm(&[(HwStage::Vs, &VS_CODE), (HwStage::Ps, &PS_CODE)]));
        let data = part(&[(0x0a, b"xbop"), (KIND_NATIVE, &native)]);
        let found = native_programs(&data).unwrap();
        assert_eq!(
            found,
            [
                NativeProgram {
                    stage: HwStage::Vs,
                    wave64: true,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Vs {
                        inputs: vec![],
                        outputs: vec![],
                    },
                    code: VS_CODE.to_vec()
                },
                NativeProgram {
                    stage: HwStage::Ps,
                    wave64: false,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Ps {
                        inputs: vec![],
                        input_addr: 0,
                        db_shader_control: 0,
                        patches: vec![],
                    },
                    code: PS_CODE.to_vec()
                },
            ]
        );
    }

    #[test]
    fn reads_root_tables() {
        let mut blob = fssm(&[(HwStage::Ps, &PS_CODE)]);
        let record = FSSM_HEADER + u64_at(&blob, FSSM_HEADER + slot(HwStage::Ps)).unwrap() as usize;
        let tables = (blob.len() - FSSM_HEADER) as u64;
        // A table range in s9 (root slot 1), and an SRV read from it.
        for v in [3u32, 2, 1, 5] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[9, 1, 0, 0, 0, 3, 0, 0]);
        for v in [2u32, 5, 4] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[8, 9, 1, 0]);
        let payload = (blob.len() - FSSM_HEADER) as u64;
        blob[8..16].copy_from_slice(&payload.to_le_bytes());
        blob[record + RECORD_LAYOUT..][..8].copy_from_slice(&tables.to_le_bytes());
        blob[record + RECORD_USED..][..8].copy_from_slice(&(tables + ENTRY_SIZE).to_le_bytes());
        blob[record + RECORD_COUNTS..][..8].copy_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        assert_eq!(
            p.layout,
            [RootParam {
                root: RootType::Table,
                table_offset_dwords: 2,
                sgprs: 1,
                base_register: 5,
                user_data: 9,
                slot: 1
            }]
        );
        assert_eq!(
            p.used,
            [UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 2,
                lower_bound: 5,
                stride: 4,
                dwords: 8,
                user_data: 9,
                slot: 1
            }]
        );

        blob[record + RECORD_COUNTS] = 9;
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn reads_pixel_io_and_applies_the_full_export_patch() {
        let code = [0xBF80_0000u32; 4]; // s_nop
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut blob = fssm(&[(HwStage::Ps, &bytes)]);
        let e = stage_data_at(&blob, HwStage::Ps);
        // TEXCOORD in row 1 (xy), read as attr0, flat.
        blob[e + PS_INPUTS..][..8].copy_from_slice(&[6, 1, 3, 0, 0, 0, 1, 1]);
        blob[e + PS_INPUT_COUNT..][..4].copy_from_slice(&1u32.to_le_bytes());
        blob[e + PS_INPUT_ADDR..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + PS_PATCH_SIZE..][..4].copy_from_slice(&2u32.to_le_bytes());
        // MRT1 at dword 1: the 32_ABGR variant is `exp mrt1 v0-v3 done`.
        let patch = e + PS_PATCHES + PATCH_BYTES;
        blob[patch..][..4].copy_from_slice(&1u32.to_le_bytes());
        let full = patch + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        blob[full..][..8].copy_from_slice(&[0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let StageIo::Ps {
            inputs,
            input_addr,
            patches,
            ..
        } = &p.io
        else {
            panic!("{:?}", p.io)
        };
        let input = PsInput {
            usage: Usage::Generic,
            row: 1,
            mask: 3,
            attr: 0,
            flat: true,
            fp16: false,
            pack2: false,
            row2: 0,
        };
        assert_eq!((&inputs[..], *input_addr), (&[input][..], 2));
        assert_eq!(patches.len(), 1);
        assert_eq!((patches[0].mrt, patches[0].offset), (1, 1));
        let patched = p.patched_code();
        assert_eq!(patched[..4], p.code[..4]);
        assert_eq!(patched[4..12], [0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);
        assert_eq!(patched[12..], p.code[12..]);

        blob[patch..][..4].copy_from_slice(&3u32.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn finds_mesh_and_compute_programs() {
        for stage in [HwStage::Ms, HwStage::Cs] {
            let data = part(&[(KIND_NATIVE, &xbch(&fssm(&[(stage, &VS_CODE)])))]);
            let found = native_programs(&data).unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].stage, stage);
        }
    }

    #[test]
    fn reads_mesh_outputs_and_limits() {
        let mut blob = fssm(&[(HwStage::Ms, &VS_CODE)]);
        let e = stage_data_at(&blob, HwStage::Ms);
        // param0 is row 1 per vertex, param2 row 0 of the primitive signature.
        blob[e + VS_OUTPUTS..][..12].copy_from_slice(&[6, 1, 0, 0, 0, 0, 6, 0, 0x82, 0, 0, 0]);
        blob[e + VS_OUTPUT_COUNT..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + MS_CLIP_CNTL..][..4].copy_from_slice(&0x0040_000Fu32.to_le_bytes());
        // 128 lanes, 128 vertices, 64 primitives, 13 user SGPRs, triangles.
        blob[e + MS_INFO..][..8].copy_from_slice(&[0x80, 0, 0x80, 0, 0x40, 0, 13, 2]);
        let record = e - RECORD_SIZE as usize;
        blob[record + RECORD_LDS..][..4].copy_from_slice(&16u32.to_le_bytes());
        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let out = |row, param| VsOutput {
            usage: Usage::Generic,
            row,
            param,
            fp16: false,
            pack2: false,
        };
        assert_eq!(
            p.io,
            StageIo::Ms(MeshIo {
                outputs: vec![out(1, 0), out(0, 0x82)],
                clip_cntl: 0x0040_000F,
                threads: 128,
                max_vertices: 128,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 16,
            })
        );
    }

    /// Synthetic FSSM register images, linked through exactly the native host's translator.
    #[test]
    fn mesh_stage_registers_and_pixel_pair_link_before_output_measurement() {
        use crate::dxbc::{self, FourCC};
        use crate::emit::{self, TestSigElement as SigElement, test_signature as signature};
        let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let ms_code = words(&[
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0xF800_020F,
            0, // exp param0 v0, v0, v0, v0
            0xF800_021F,
            0, // exp param1 v0, v0, v0, v0
            0xF800_0941,
            0, // exp prim v0, off, off, off done
            0xF800_08CF,
            0, // exp pos0 v0, v0, v0, v0 done
            0xBF81_0000,
        ]);
        let mut ms_blob = fssm(&[(HwStage::Ms, &ms_code)]);
        let ms_at = stage_data_at(&ms_blob, HwStage::Ms);
        ms_blob[ms_at + VS_OUTPUTS..][..12].copy_from_slice(&[6, 0, 0, 0, 0, 0, 6, 1, 1, 0, 0, 0]);
        ms_blob[ms_at + VS_OUTPUT_COUNT..][..4].copy_from_slice(&2u32.to_le_bytes());
        ms_blob[ms_at + MS_INFO..][..8].copy_from_slice(&[128, 0, 128, 0, 64, 0, 0, 2]);
        let ps_code = words(&[
            0xC808_0000,
            0xC809_0001,
            0xF800_180F,
            0x0202_0202,
            0xBF81_0000,
        ]);
        let mut ps_blob = fssm(&[(HwStage::Ps, &ps_code)]);
        let ps_at = stage_data_at(&ps_blob, HwStage::Ps);
        ps_blob[ps_at + PS_INPUTS..][..8].copy_from_slice(&[6, 0, 1, 0, 0, 0, 0, 0]);
        ps_blob[ps_at + PS_INPUT_COUNT..][..4].copy_from_slice(&1u32.to_le_bytes());
        ps_blob[ps_at + PS_INPUT_ADDR..][..4].copy_from_slice(&2u32.to_le_bytes());
        let element = |name: &str, index, kind, row, cols| SigElement {
            name: name.into(),
            index,
            kind,
            row: Some(row),
            col: 0,
            cols,
            comp: 9,
            interp: 0,
            usage: 15,
            half: false,
        };
        let ms = dxbc::build(&[
            (FourCC::DXIL, &part(&[(KIND_NATIVE, &xbch(&ms_blob))])),
            (
                FourCC::OSG1,
                &signature(
                    &[
                        element("TEXCOORD", 0, 0, 0, 4),
                        element("TEXCOORD", 1, 0, 1, 4),
                        element("SV_Position", 0, 3, 2, 4),
                    ],
                    false,
                ),
            ),
        ]);
        let ps = dxbc::build(&[
            (FourCC::DXIL, &part(&[(KIND_NATIVE, &xbch(&ps_blob))])),
            (
                FourCC::ISG1,
                &signature(&[element("TEXCOORD", 0, 0, 0, 4)], true),
            ),
            (
                FourCC::OSG1,
                &signature(&[element("SV_Target", 0, 16, 0, 4)], false),
            ),
        ]);
        let options = emit::Options {
            wave32_host: true,
            zero_copy_memory: true,
            ..Default::default()
        };
        let full = emit::translate_with(&ms, options).unwrap();
        let (linked, pixel) = emit::translate_linked(&ms, Some(&ps), options).unwrap();
        assert_eq!(linked.stage, HwStage::Ms);
        assert_eq!(pixel.unwrap().stage, HwStage::Ps);
        assert!(
            emit::metal_mesh_bytes(&linked.dxil).unwrap() < emit::metal_mesh_bytes(&full.dxil).unwrap()
        );
        let (depth_only, pixel) = emit::translate_linked(&ms, None, options).unwrap();
        assert!(pixel.is_none());
        assert_eq!(emit::metal_mesh_bytes(&depth_only.dxil), Some(128 * 16));
        assert!(emit::translate_linked(&ps, Some(&ms), options).is_err());
    }

    #[test]
    fn mesh_stage_io_ignores_unused_vs_input_count() {
        let mut blob = fssm(&[(HwStage::Ms, &VS_CODE)]);
        let e = stage_data_at(&blob, HwStage::Ms);
        // Mesh stage data has no vertex inputs; E+0xc4 is unused by MS.
        blob[e + VS_INPUT_COUNT..][..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        assert!(matches!(p.io, StageIo::Ms(_)));
    }

    #[test]
    fn spilled_user_data_detects_only_the_builder_layout() {
        let mut p = NativeProgram {
            stage: HwStage::Cs, wave64: false, vgprs: 1,
            layout: vec![RootParam {
                root: RootType::Constants, table_offset_dwords: 0, sgprs: 2,
                base_register: 0, user_data: 16, slot: 0,
            }],
            used: vec![], io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [1; 3] }),
            code: vec![],
        };
        assert!(p.is_spilled());
        for registers in [0, 1, 17, 31] {
            p.io = StageIo::Cs(ComputeIo { rsrc2: registers << 1, threads: [1; 3] });
            assert!(!p.is_spilled(), "registers={registers}");
        }
        for registers in [2, 5, 16] {
            p.io = StageIo::Cs(ComputeIo { rsrc2: registers << 1, threads: [1; 3] });
            assert!(p.is_spilled());
        }
        for first in [0, 15, 17, 20] {
            p.layout[0].user_data = first;
            assert!(!p.is_spilled(), "first={first}");
        }
        p.layout[0].user_data = 16;
        p.layout[0].sgprs = 0;
        assert!(!p.is_spilled());
        p.layout[0].sgprs = 2;
        p.stage = HwStage::Ms;
        assert!(!p.is_spilled());
        p.stage = HwStage::Cs;
        p.io = StageIo::Vs { inputs: vec![], outputs: vec![] };
        assert!(!p.is_spilled());
        p.layout.clear();
        assert!(!p.is_spilled());
    }

    #[test]
    fn compute_dispatch_settings() {
        // 5 user SGPRs, group id x and y, thread ids in v0-v1, 1 KiB LDS.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.user_sgprs(), 5);
        assert_eq!(cs.system_sgprs(), ([Some(5), Some(6), None], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (2, 1024));
        // 6 user SGPRs, all three group ids, v0-v2, no LDS.
        let cs = ComputeIo {
            rsrc2: 0x138C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.system_sgprs(), ([Some(6), Some(7), Some(8)], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (3, 0));
    }

    #[test]
    fn initialized_sgprs_covers_user_system_and_scratch() {
        // 5 user SGPRs, group ids x and y (s5, s6), no scratch: s0..=s6.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 7);
        // All three group ids after 6 user SGPRs, plus the info SGPR: s0..=s9.
        let cs = ComputeIo {
            rsrc2: 0x78C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 10);
        // The same with scratch enabled adds the wave offset: s0..=s10.
        let cs = ComputeIo {
            rsrc2: 0x78D,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 11);
    }

    #[test]
    fn reads_every_native_blob() {
        let es = xbch(&fssm(&[(HwStage::Es, &VS_CODE)]));
        let vs = xbch(&fssm(&[(HwStage::Vs, &VS_CODE)]));
        let data = part(&[(0x12, &[0; 16]), (KIND_NATIVE, &es), (KIND_NATIVE, &vs)]);
        let stages: Vec<_> = native_programs(&data)
            .unwrap()
            .iter()
            .map(|p| p.stage)
            .collect();
        assert_eq!(stages, [HwStage::Es, HwStage::Vs]);
    }

    #[test]
    fn pc_layout_has_none() {
        assert!(native_programs(&[0u8; 64]).unwrap().is_empty());
        assert!(
            native_programs(&part(&[(0x0a, b"xbop")]))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn rejects_corrupt_blobs() {
        let good = xbch(&fssm(&[(HwStage::Ls, &VS_CODE)]));
        let corrupt = |at: usize, byte: u8| {
            let mut blob = good.clone();
            blob[at] = byte;
            native_programs(&part(&[(KIND_NATIVE, &blob)]))
        };
        assert!(corrupt(4, 9).is_err(), "unknown version");
        assert!(corrupt(16, 0xFF).is_err(), "stated size");
        assert!(corrupt(XBCH_HEADER + 2, 0xFF).is_err(), "zlib stream");
        assert!(native_programs(&part(&[(KIND_NATIVE, &good[..20])])).is_err());

        let mut bad_record = fssm(&[(HwStage::Ls, &VS_CODE)]);
        let at = FSSM_HEADER + slot(HwStage::Ls);
        bad_record[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&bad_record))])).is_err());
    }

    /// A metadata record of a resource the code reads.
    pub(crate) fn fspx_resource(
        kind: u8,
        root: u8,
        table_offset: u32,
        register: u32,
        user_data: u8,
        slot: u8,
    ) -> [u8; 32] {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4..6].copy_from_slice(&[kind, root]);
        r[8..12].copy_from_slice(&table_offset.to_le_bytes());
        r[12..16].copy_from_slice(&register.to_le_bytes());
        r[16] = 1;
        r[20..23].copy_from_slice(&[4, user_data, slot]);
        r[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        r
    }

    /// An `ACCC` part's data in the observed layout: `code` as a compute
    /// program with 16 VGPRs, `rsrc2` and `threads`, and `records`.
    pub(crate) fn fspx(
        code: &[u8],
        rsrc2: u32,
        threads: [u16; 3],
        wave32: bool,
        records: &[[u8; 32]],
    ) -> Vec<u8> {
        fspx_with(code, rsrc2, threads, wave32, records, None)
    }

    /// [`fspx`] with the host's root signature entry if `root` is some.
    pub(crate) fn fspx_with(
        code: &[u8],
        rsrc2: u32,
        threads: [u16; 3],
        wave32: bool,
        records: &[[u8; 32]],
        root: Option<&[u8]>,
    ) -> Vec<u8> {
        let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let flags = if wave32 { PACKET_WAVE32 } else { 0 };
        let packet = words(&[
            0,
            0,
            0,
            u32::from(threads[0]) | u32::from(threads[1]) << 16,
            u32::from(threads[2]) | u32::from(flags) << 16,
            // 16 VGPRs either way: 2 granules of 8, or 4 of 4.
            if wave32 { 1 } else { 3 },
            rsrc2,
        ]);
        let hash = {
            let mut r = [0u8; 32];
            r[0] = 0x43;
            r
        };
        let mut meta = words(&[0x403, 0, code.len() as u32 / 4, 0, 0]);
        let resources = records.iter().filter(|r| r[0] == 0x41).count() as u8;
        meta.extend_from_slice(&[0x40, 4, resources, 0]);
        records
            .iter()
            .chain([&hash])
            .for_each(|r| meta.extend_from_slice(r));
        let len = meta.len() as u32 - 0x14;
        meta[4..8].copy_from_slice(&len.to_le_bytes());
        let mut blobs: Vec<(u32, &[u8])> = vec![
            (FSPX_PACKET, &packet),
            (1, &[0; 0x14]),
            (FSPX_CODE, code),
            (FSPX_METADATA, &meta),
        ];
        blobs.extend(root.map(|r| (FSPX_ROOT_SIGNATURE, r)));
        let mut out = vec![0u8; FSPX_HEADER + 16 * blobs.len()];
        for (i, (kind, blob)) in blobs.iter().enumerate() {
            let at = out.len().next_multiple_of(16);
            out.resize(at, 0);
            let entry = words(&[*kind, at as u32, blob.len() as u32, 0]);
            out[FSPX_HEADER + 16 * i..FSPX_HEADER + 16 * (i + 1)].copy_from_slice(&entry);
            out.extend_from_slice(blob);
        }
        let header = words(&[
            u32::from_le_bytes(*b"FSPX"),
            FSPX_VERSION,
            blobs.len() as u32,
            out.len() as u32,
        ]);
        out[..16].copy_from_slice(&header);
        out
    }

    /// A version 1.0 `RTS0` blob of `params`, each (parameter type, `Num32BitValues` of a
    /// constants parameter); a table has no range.
    pub(crate) fn rts0(params: &[(u32, u32)]) -> Vec<u8> {
        let n = params.len() as u32;
        let mut head = vec![1, n, 24, 0, 0, 0];
        let mut tail = Vec::new();
        for (i, &(kind, values)) in params.iter().enumerate() {
            head.extend([kind, 0, 24 + 12 * n + 12 * i as u32]);
            tail.extend([0, 0, values]);
        }
        head.iter()
            .chain(&tail)
            .flat_map(|w| w.to_le_bytes())
            .collect()
    }

    /// Compute root constants take their root signature's dword count where the guess
    /// (`expand_constants`) is wrong: b0 is followed by a gap (the guess takes s2..s3), b1 by a
    /// table two slots on (the guess leaves it one dword). The table keeps its own user data.
    #[test]
    fn fspx_root_constants_are_sized_by_the_root_signature() {
        let code = [0x00, 0x00, 0x81, 0xBF];
        // b0 (1 dword) at s2, b1 (4 dwords) at s4..s7, a UAV table (slot 3) at s8; 9 user SGPRs.
        let records = [
            fspx_resource(2, 0, 0, 0, 2, 0),
            fspx_resource(2, 0, 0, 1, 4, 1),
            fspx_resource(3, 3, 0, 0, 8, 3),
        ];
        let program = |root: Option<&[u8]>| {
            native_programs(&fspx_with(&code, 9 << 1, [64, 1, 1], false, &records, root))
        };
        let roots = |p: &NativeProgram| -> Vec<_> {
            p.layout
                .iter()
                .map(|r| (r.root, r.sgprs, r.user_data, r.slot))
                .collect()
        };
        let root = rts0(&[(1, 1), (1, 4), (0, 0), (0, 0)]);
        let p = &program(Some(&root)).unwrap()[0];
        assert_eq!(
            roots(p),
            [
                (RootType::Constants, 1, 2, 0),
                (RootType::Constants, 4, 4, 1),
                (RootType::Table, 1, 8, 3)
            ]
        );
        // The same blob in a DXBC container.
        let container = crate::dxbc::build(&[(crate::FourCC::RTS0, &root)]);
        assert_eq!(program(Some(&container)).unwrap()[0].layout, p.layout);
        // Without a root signature, or with one that does not read as RTS0: the guess.
        let guess = [
            (RootType::Constants, 2, 2, 0),
            (RootType::Constants, 1, 4, 1),
            (RootType::Table, 1, 8, 3),
        ];
        assert_eq!(roots(&program(None).unwrap()[0]), guess);
        assert_eq!(roots(&program(Some(&root[..40])).unwrap()[0]), guess);
        let refusal = |root: &[u8]| program(Some(root)).unwrap_err().to_string();
        let what = |w: &str| format!("FSPX metadata resource of root type 0: {w}");
        let not_sized = what("root constants the root signature does not size");
        for root in [
            rts0(&[(1, 1), (0, 0), (0, 0), (0, 0)]),  // slot 1 is a table
            rts0(&[(1, 1)]),                          // slot 1 is missing
            rts0(&[(1, 1), (1, 0), (0, 0), (0, 0)]),  // no dwords
            rts0(&[(1, 1), (1, 65), (0, 0), (0, 0)]), // more than a root signature holds
        ] {
            assert_eq!(refusal(&root), not_sized);
        }
        let overlap = what("root constants overlapping another root parameter");
        assert_eq!(refusal(&rts0(&[(1, 1), (1, 5), (0, 0), (0, 0)])), overlap);
        assert_eq!(refusal(&rts0(&[(1, 3), (1, 4), (0, 0), (0, 0)])), overlap);
        // b1 alone, 6 dwords from s4 with 9 user SGPRs: s9 is a group id.
        let past = native_programs(&fspx_with(
            &code,
            9 << 1,
            [64, 1, 1],
            false,
            &records[1..2],
            Some(&rts0(&[(1, 1), (1, 6)])),
        ));
        assert_eq!(
            past.unwrap_err().to_string(),
            what("root constants past the user SGPRs")
        );
    }

    /// A root signature's flags are its header's sixth dword in versions 1.0 to 1.2, bare or in a
    /// DXBC container; a blob too short for them, of another version or no root signature at
    /// all has none.
    #[test]
    fn root_signature_flags_are_read_only_from_a_known_header() {
        let flagged = |version: u32, flags: u32| {
            let mut root = rts0(&[(0, 0)]);
            root[0..4].copy_from_slice(&version.to_le_bytes());
            root[20..24].copy_from_slice(&flags.to_le_bytes());
            root
        };
        for version in 1..=3 {
            assert_eq!(root_signature_flags(&flagged(version, 0xC00)), Some(0xC00));
        }
        let container = crate::dxbc::build(&[(crate::FourCC::RTS0, &flagged(2, 0x400))]);
        assert_eq!(root_signature_flags(&container), Some(0x400));
        for blob in [
            flagged(0, 0x400),
            flagged(4, 0x400),
            flagged(2, 0x400)[..20].to_vec(),
            Vec::new(),
            crate::dxbc::build(&[]),
        ] {
            assert_eq!(root_signature_flags(&blob), None, "{blob:x?}");
        }
    }

    /// A graphics program's heaps follow its root parameters, which start at user data 8: three
    /// tables, a root SRV and b500 (2 dwords) put the resource heap at 15 and the sampler heap at
    /// 16. A record elsewhere than the root signature lays its parameter out (moved, all shifted
    /// down by one, a slot the root signature lacks), a pixel program's user SGPR count that the
    /// heaps do not end, heaps past 32 dwords, or no root signature place none.
    #[test]
    fn graphics_heaps_follow_the_root_parameters() {
        use RootType::{Constants, Descriptor, ResourceHeap, SamplerHeap, Table};
        let param = |root, user_data, slot, sgprs| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        let root = |b500: u32, flags: u32| {
            let mut root = rts0(&[(0, 0), (0, 0), (0, 0), (3, 0), (1, b500)]);
            root[20..24].copy_from_slice(&flags.to_le_bytes());
            root
        };
        // Slot 2 (user data 10) has no record: it still takes its dword.
        let layout = [
            param(Table, 8, 0, 1),
            param(Table, 9, 1, 1),
            param(Descriptor, 11, 3, 2),
            param(Constants, 13, 4, 2),
        ];
        assert_eq!(graphics_heaps(&root(2, 0x400), &layout, None), [(15, ResourceHeap)]);
        assert_eq!(graphics_heaps(&root(2, 0xC00), &layout, None), [(15, ResourceHeap), (16, SamplerHeap)]);
        assert_eq!(graphics_heaps(&root(2, 0x800), &layout, None), [(15, SamplerHeap)]);
        assert_eq!(graphics_heaps(&root(2, 0xC00), &layout, Some(17)), [(15, ResourceHeap), (16, SamplerHeap)]);
        assert_eq!(graphics_heaps(&root(2, 0xC00), &layout, Some(16)), []);
        assert_eq!(graphics_heaps(&root(2, 0), &layout, None), []);
        assert_eq!(graphics_heaps(&root(1, 0x400), &layout[..2], None), [(14, ResourceHeap)]);
        // b500's record at 12 puts the start at 7, the others' at 8: they disagree.
        let mut moved = layout;
        moved[3].user_data = 12;
        assert_eq!(graphics_heaps(&root(2, 0x400), &moved, None), []);
        let shifted = layout.map(|p| RootParam { user_data: p.user_data - 1, ..p });
        assert_eq!(graphics_heaps(&root(2, 0x400), &shifted, None), []);
        let mut slotless = layout;
        slotless[0].slot = 5;
        assert_eq!(graphics_heaps(&root(2, 0x400), &slotless, None), []);
        let mut wide = rts0(&[(1, 30)]);
        wide[20..24].copy_from_slice(&0x400u32.to_le_bytes());
        assert_eq!(graphics_heaps(&wide, &[param(Constants, 8, 0, 30)], None), []);
        assert_eq!(graphics_heaps(&[], &layout, None), []);
        assert_eq!(graphics_heaps(&[7; 24], &layout, None), []);
        // A parameter visible to one stage only (the table of slot 2, to the pixel stage, 5):
        // how the console lays those out is not known, so nothing is placed.
        let mut pixel_only = root(2, 0x400);
        let at = 24 + 12 * 2 + 4;
        pixel_only[at..at + 4].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(graphics_heaps(&pixel_only, &layout, None), []);
    }

    /// A root signature's parameters take a dword per table, their values' count per root
    /// constants and two per root descriptor; a parameter of an unknown type or past the blob
    /// gives no count.
    #[test]
    fn root_signature_dwords_count_each_parameters_user_data() {
        assert_eq!(root_signature_dwords(&rts0(&[])), Some(0));
        assert_eq!(root_signature_dwords(&rts0(&[(0, 0), (0, 0)])), Some(2));
        assert_eq!(
            root_signature_dwords(&rts0(&[(1, 4), (0, 0), (2, 0), (3, 0), (4, 0)])),
            Some(11)
        );
        let container = crate::dxbc::build(&[(crate::FourCC::RTS0, &rts0(&[(1, 3)]))]);
        assert_eq!(root_signature_dwords(&container), Some(3));
        assert_eq!(root_signature_dwords(&rts0(&[(0, 0), (5, 0)])), None);
        let cut = rts0(&[(0, 0), (0, 0)]);
        assert_eq!(root_signature_dwords(&cut[..30]), None);
        assert_eq!(root_signature_dwords(&[]), None);
    }

    /// The heaps the flags let the shaders index follow the root signature's parameters and end
    /// the user SGPRs, the resource heap first; none at all when they would not end them
    /// exactly, or when a parameter holds one of their dwords.
    #[test]
    fn flagged_heaps_follow_the_parameters_and_end_the_user_sgprs() {
        use RootType::{ResourceHeap, SamplerHeap};
        let table = |user_data| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: 0,
        };
        // Two tables at s4 and s5: the parameters end at user data 6.
        let layout = [table(4), table(5)];
        assert_eq!(flagged_heaps(0, 6, &layout, 6), []);
        assert_eq!(flagged_heaps(0x400, 6, &layout, 7), [(6, ResourceHeap)]);
        assert_eq!(flagged_heaps(0x800, 6, &layout, 7), [(6, SamplerHeap)]);
        assert_eq!(
            flagged_heaps(0xC00, 6, &layout, 8),
            [(6, ResourceHeap), (7, SamplerHeap)]
        );
        // Other flags are not heaps.
        assert_eq!(
            flagged_heaps(0x400 | 0x1 | 0x20, 6, &layout, 7),
            [(6, ResourceHeap)]
        );
        // The count disagrees: one heap flagged, two SGPRs past the parameters, or two flagged
        // and one SGPR.
        assert_eq!(flagged_heaps(0x400, 6, &layout, 8), []);
        assert_eq!(flagged_heaps(0xC00, 6, &layout, 7), []);
        assert_eq!(flagged_heaps(0x400, 6, &layout, 6), []);
        // The count fits but a parameter of the metadata holds the dword: no heap, not just
        // the other one.
        assert_eq!(flagged_heaps(0xC00, 5, &layout, 7), []);
        assert_eq!(flagged_heaps(0x400, 5, &layout, 6), []);
        assert_eq!(flagged_heaps(0x400, 0, &[], 0), []);
        assert_eq!(flagged_heaps(0x400, u32::MAX, &[], 7), []);
    }

    #[test]
    fn reads_fspx_compute_programs() {
        let code = [0x00, 0x00, 0x81, 0xBF]; // s_endpgm
        let records = [
            fspx_resource(3, 3, 0x58, 11, 4, 0),
            fspx_resource(2, 1, 0, 0, 6, 2),
            // An immediate sampler: its words are in the code.
            fspx_resource(1, 4, 0, 0, 0, 0),
            [0x42; 32],
        ];
        let data = fspx(&code, 0x9c, [32, 1, 1], true, &records);
        let p = &native_programs(&data).unwrap()[0];
        assert_eq!((p.stage, p.wave64, p.vgprs), (HwStage::Cs, false, 16));
        assert_eq!(p.code, code);
        assert_eq!(
            p.io,
            StageIo::Cs(ComputeIo {
                rsrc2: 0x9c,
                threads: [32, 1, 1]
            })
        );
        let roots: Vec<_> = p
            .layout
            .iter()
            .map(|r| (r.root, r.sgprs, r.user_data, r.slot))
            .collect();
        assert_eq!(
            roots,
            [(RootType::Table, 1, 4, 0), (RootType::Descriptor, 2, 6, 2)]
        );
        assert_eq!(p.used.len(), 3);
        let uav = p.used[0];
        assert_eq!(
            (
                uav.kind,
                uav.table_offset_dwords,
                uav.lower_bound,
                uav.dwords
            ),
            (ResourceType::Uav, 0x58, 11, 4)
        );
        assert_eq!(p.used[2].root, RootType::ImmediateSampler);
        let wave64 = fspx(&code, 0, [64, 1, 1], false, &[]);
        assert!(native_programs(&wave64).unwrap()[0].wave64);
    }

    #[test]
    fn rejects_corrupt_fspx_parts() {
        let code = [0x00, 0x00, 0x81, 0xBF];
        let good = fspx(&code, 0, [64, 1, 1], false, &[]);
        let corrupt = |at: usize, byte: u8| {
            let mut data = good.clone();
            data[at] = byte;
            native_programs(&data)
        };
        assert!(corrupt(4, 2).is_err(), "unknown version");
        assert!(corrupt(8, 0xFF).is_err(), "entry count");
        // The code entry's size no longer matches the metadata's count.
        assert!(corrupt(FSPX_HEADER + 32 + 8, 8).is_err(), "code size");
        // Each refused root type names itself (after an accepted table).
        let refusal = |root: u8| {
            let records = [
                fspx_resource(0, 3, 0, 0, 4, 0),
                fspx_resource(2, root, 0, 0, 5, 1),
            ];
            native_programs(&fspx(&code, 0, [64, 1, 1], false, &records))
                .unwrap_err()
                .to_string()
        };
        for (root, what) in [
            (5, "a descriptor heap (SM 6.6 dynamic resources)"),
            (6, "a descriptor heap (SM 6.6 dynamic resources)"),
            (2, "an unknown root type"),
            (7, "an unknown root type"),
        ] {
            assert_eq!(
                refusal(root),
                format!("FSPX metadata resource of root type {root}: {what}")
            );
        }
        let mut root_constants = fspx(
            &code,
            0,
            [64, 1, 1],
            false,
            &[fspx_resource(2, 0, 0, 0, 4, 0)],
        );
        root_constants.truncate(40);
        assert!(native_programs(&root_constants).is_err(), "truncated");
    }

    /// Root constants (root type 0) in a compute shader were refused as
    /// "root constants in a compute shader"; they take user SGPRs as in a
    /// graphics shader, spanning up to the next parameter's first one.
    #[test]
    fn compute_root_constants_take_their_user_sgprs() {
        let code = [0x00, 0x00, 0x81, 0xBF];
        let records = [
            fspx_resource(2, 0, 0, 0, 0, 0),
            fspx_resource(3, 3, 0, 0, 4, 1),
        ];
        let p = &native_programs(&fspx(&code, 0, [64, 1, 1], false, &records)).unwrap()[0];
        let layout: Vec<_> = p.layout.iter().map(|r| (r.root, r.user_data, r.sgprs)).collect();
        assert_eq!(layout, [(RootType::Constants, 0, 4), (RootType::Table, 4, 1)]);
        assert_eq!(p.used.len(), 2);
        // Trailing constants fill the user SGPRs the program declares (`s1..s3` of 4): their
        // words after the first were "a hardware SGPR input".
        let trailing = [fspx_resource(3, 3, 0, 0, 0, 0), fspx_resource(2, 0, 0, 0, 1, 1)];
        let p = &native_programs(&fspx(&code, 4 << 1, [64, 1, 1], false, &trailing)).unwrap()[0];
        assert_eq!(p.layout[1].sgprs, 3);
        let p = &native_programs(&fspx(&code, 0, [64, 1, 1], false, &trailing)).unwrap()[0];
        assert_eq!(p.layout[1].sgprs, 1, "none declared");
    }

    /// Each FSPX entry problem is refused with its own message: an entry
    /// past the part, a missing code entry, and a metadata record the
    /// reader does not know.
    #[test]
    fn fspx_entry_problems_are_named() {
        let code = [0x00, 0x00, 0x81, 0xBF]; // s_endpgm
        let good = fspx(&code, 0, [64, 1, 1], false, &[]);
        // The code entry (the third) points past the part.
        let mut data = good.clone();
        let code_entry = FSPX_HEADER + 16 * 2;
        data[code_entry + 4..code_entry + 8].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        assert!(matches!(
            native_programs(&data),
            Err(ShaderError::Malformed("FSPX entry out of bounds"))
        ));
        // No entry of the code kind at all.
        let mut data = good.clone();
        data[code_entry] = 99;
        assert!(matches!(
            native_programs(&data),
            Err(ShaderError::Malformed("FSPX entry missing"))
        ));
        // The first metadata record's tag is not one the reader knows.
        let mut data = good.clone();
        let meta_entry = FSPX_HEADER + 16 * 3;
        let at = u32::from_le_bytes(data[meta_entry + 4..meta_entry + 8].try_into().unwrap()) as usize;
        data[at + FSPX_RECORDS] = 0x99;
        assert!(matches!(
            native_programs(&data),
            Err(ShaderError::Malformed("unknown FSPX metadata record"))
        ));
    }

    /// An XDAT part's entry count is bounded, and an entry pointing past
    /// the part is refused.
    #[test]
    fn xdat_entry_problems_are_named() {
        let good = || part(&[(KIND_NATIVE, &xbch(&fssm(&[(HwStage::Ls, &VS_CODE)])))]);
        let mut data = good();
        data[XDAT_OFFSET + 4..XDAT_OFFSET + 8].copy_from_slice(&65u32.to_le_bytes());
        assert!(matches!(
            native_programs(&data),
            Err(ShaderError::Malformed("implausible XDAT entry count"))
        ));
        let mut data = good();
        let at = XDAT_OFFSET + 12;
        data[at + 4..at + 8].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        assert!(matches!(
            native_programs(&data),
            Err(ShaderError::Malformed("XDAT entry out of bounds"))
        ));
    }
}
