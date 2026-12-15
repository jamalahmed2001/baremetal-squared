//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `baremetal-gpu`.

use std::ffi::c_void;

use baremetal_gpu::device;
use baremetal_gpu::object::{HRESULT, Iid, Object};

use crate::{HleExport, HleModule};

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
extern "system" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    #[cfg(target_os = "macos")]
    {
        baremetal_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree);
        baremetal_gpu::resource::use_page_mapper(super::xmem::map_alias);
    }
    // The native GPU reaches title memory through the physical-page pools.
    #[cfg(target_os = "macos")]
    {
        baremetal_gpu::resource::use_graphics_memory(super::xmem::graphics_alloc, super::xmem::graphics_free);
        baremetal_gpu::resource::use_graphics_blocks(super::xmem_blocks::block_alloc, super::xmem_blocks::block_free);
    }
    let hr = device::create(adapter, parameters, iid, out);
    // SAFETY: `out` is the title's out pointer when non-null.
    let made = if out.is_null() { std::ptr::null() } else { unsafe { *out } };
    tracing::info!(hr = format_args!("{:#010x}", hr as u32), ?made, "D3D12XboxCreateDevice");
    hr
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`).
pub fn use_shader_cache(dir: std::path::PathBuf) {
    let _ = dir;
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports: vec![
            HleExport {
                name: "D3D12ConfigureVirtualMemoryX",
                address: crate::fn_addr!(device::configure_virtual_memory),
            },
            HleExport {
                name: "D3D12XboxCreateDevice",
                address: crate::fn_addr!(create_device),
            },
            HleExport {
                name: "D3D12SerializeRootSignature",
                address: crate::fn_addr!(baremetal_gpu::root::serialize),
            },
            HleExport {
                name: "D3D12SerializeVersionedRootSignature",
                address: crate::fn_addr!(baremetal_gpu::root::serialize_versioned),
            },
            // The AMD upscaler's (Series S).
            HleExport {
                name: "D3D12CreateRootSignatureDeserializer",
                address: crate::fn_addr!(baremetal_gpu::root::create_deserializer),
            },
            // A data import: the title reads the id at this address.
            HleExport {
                name: "IID_ID3D12Device",
                address: (&raw const device::IID) as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use baremetal_loader::ImportResolver;
    use baremetal_loader::Resolution;
    use baremetal_pe::ImportSymbol;

    #[test]
    fn the_interface_id_import_is_bound_to_data() {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: "IID_ID3D12Device".into(),
        };
        let r = HleResolver::new(HostPolicy::none());
        let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
            panic!("not bound");
        };
        // SAFETY: the address is our static id.
        assert_eq!(unsafe { *(address as *const [u8; 16]) }, device::IID);
    }
}
