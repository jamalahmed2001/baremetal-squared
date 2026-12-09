//! `BAREMETAL_DESC_SITES` (#536): the title's own descriptor-record copies
//! announce themselves, at record time, instead of the host discovering them
//! by rescanning the tables at submission time.
//!
//! The descriptor-site map (the static scan credited on #280; per-build data in
//! `baremetal-game`) names the title's record-copying stores and the bulk-copy
//! imports they go through. How the instrument reaches the title's code depends
//! on the host: under Rosetta (x86-64) the loader rewrites each store with a
//! jump to a stub that performs the store and bumps the write generation of the
//! 4 KiB heap chunk it landed in ([`install`]); the lift (arm64) compiles the
//! notes in ahead of time — `examples/lift_input` verifies the map and writes
//! it for `lift-split --desc-sites`, whose lifted stores call the runtime's
//! note hook (`rt_desc_note`) right after themselves. Both hosts register each
//! descriptor heap in `baremetal_core::desc_writes` (the gpu side, unchanged)
//! and the notes bump the same lock-free range table.
//!
//! The bulk imports (`memcpy`, `memmove`, `memset` of `VCRUNTIME140.dll`)
//! resolve to host wrappers ([`interposed`]) that copy and announce the range,
//! on both hosts. Nothing is announced until the map has been verified against
//! the image ([`verify`]), so another build of the title keeps the whole
//! feature off and its imports bind as before.
//!
//! The stub saves `rax`, `rcx`, `rdx` and the flags (the site's code may read
//! them after the store), executes the original store bytes with the site's
//! registers intact, computes the destination, and walks the range table:
//! `dst in start..end` → bump every 4 KiB chunk covering `dst..dst+width`
//! (a 32-byte store at a chunk tail reaches the next chunk too). Bytes first,
//! generation second: a consumer that reads the generation before the records
//! cannot miss a write whose bump it has seen.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use baremetal_pe::{ImageInfo, ImportSymbol};

use crate::resolution::{self, Patched, Site};
use crate::resolve::Resolution;

// The x86-64 install's patching machinery (the arm64 host's lift carries the notes instead).
#[cfg(target_arch = "x86_64")]
use super::image::NativeImage;
#[cfg(target_arch = "x86_64")]
use baremetal_platform::mem::{self, Protect};

/// The bulk-copy import kind, mirroring the site map's (`baremetal-game`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BulkKind {
    Memcpy,
    Memmove,
    Memset,
}

/// One record-copying store of the site map: its RVA, its verified bytes, and
/// its destination's base and index registers (x86 numbers, `0..16`) and
/// displacement.
#[derive(Clone, Copy, Debug)]
pub struct Store {
    pub rva: u32,
    pub original: &'static [u8],
    pub base: u8,
    pub index: u8,
    pub disp: u8,
}

/// One bulk-copy import of the site map: the kind (which wrapper answers), the
/// import thunk's RVA and verified bytes, and the IAT slot the thunk jumps
/// through (checked against the import table, so the by-name interposition
/// below only happens on the build whose layout was mapped).
#[derive(Clone, Copy, Debug)]
pub struct Bulk {
    pub kind: BulkKind,
    pub thunk: u32,
    pub thunk_original: &'static [u8],
    pub iat: u32,
}

/// Whether the store sites are installed and the bulk imports resolve to the
/// announcing wrappers.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Whether [`install`] succeeded on this image: the import resolver consults
/// it ([`interposed`]), so nothing announces on a build whose sites differ.
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Relaxed)
}

/// Marks the instrument installed: the arm64 host calls it after it has
/// installed the runtime's note hook, since the lifted code carries the notes
/// the lift emitted (`--desc-sites`, #536).
pub fn set_installed() {
    INSTALLED.store(true, Ordering::Release);
}

/// What became of [`install`].
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Installed {
    /// The stubs are in and the bulk imports will announce.
    On { stores: usize },
    /// The site map does not match this image (another build): nothing was
    /// rewritten, and the imports bind as before. Says which check refused.
    Off(&'static str),
}

/// Verifies the site map against an image laid out at `base` (the mapped image,
/// or the lift input's own buffer of it): every store's and every bulk thunk's
/// bytes, and every bulk import's IAT slot, must match before the map is used,
/// all or nothing. `Err` names the check that refused. The x86-64 [`install`]
/// runs this before it rewrites anything; `examples/lift_input` runs it before
/// writing the map for the lift (#536).
///
/// # Safety
/// `base..base + size` holds the image's bytes at their RVAs, and nothing else
/// writes them.
pub unsafe fn verify(
    base: usize,
    size: usize,
    info: &ImageInfo,
    stores: &[Store],
    bulk: &[Bulk],
) -> Result<(), &'static str> {
    for s in stores {
        let site = Site {
            at: s.rva as usize,
            what: "the descriptor record store",
            bytes: s.original,
        };
        // SAFETY: the caller's promise.
        if unsafe { resolution::matches(base, size, &site) } != Patched::Done {
            return Err("a store site's bytes differ");
        }
    }
    for b in bulk {
        let site = Site {
            at: b.thunk as usize,
            what: "the bulk import's thunk",
            bytes: b.thunk_original,
        };
        // SAFETY: the caller's promise.
        if unsafe { resolution::matches(base, size, &site) } != Patched::Done {
            return Err("a bulk import's thunk differs");
        }
        let name = match b.kind {
            BulkKind::Memcpy => "memcpy",
            BulkKind::Memmove => "memmove",
            BulkKind::Memset => "memset",
        };
        if !import_slot_is(info, name, b.iat) {
            return Err("a bulk import's slot differs");
        }
    }
    Ok(())
}

/// Installs the site map's store stubs and verifies its bulk imports, all or
/// nothing: every store's bytes and every thunk are compared before anything is
/// rewritten, and one mismatch leaves the whole image (and the feature) alone.
/// `Err` means the host could not place or protect the stubs. Call while the
/// image is mapped, writable, and running nothing, before `NativeImage::finalize`.
#[cfg(target_arch = "x86_64")]
pub fn install(image: &NativeImage, stores: &[Store], bulk: &[Bulk]) -> Result<Installed> {
    let base = image.base();
    let size = image.info().size_of_image as usize;
    // The site map first ([`verify`]; `write_together` compares again before it
    // writes, so the rewrite below stays all-or-nothing on its own).
    if let Err(why) = unsafe { verify(base, size, image.info(), stores, bulk) } {
        tracing::warn!(why, "the descriptor site map differs: descriptor sites stay off");
        return Ok(Installed::Off(why));
    }
    let (table, live) = baremetal_core::desc_writes::table();
    let page = mem::page_size();
    // ~120 bytes a stub, rounded up; the pool must sit within ±2 GiB of the
    // image for the site jumps.
    let cap = (stores.len() * 160).next_multiple_of(page);
    let Some(pool) = super::image::alloc_stubs_near(base, size, cap) else {
        tracing::warn!(
            "no free range within ±2 GiB for the descriptor store stubs; descriptor sites stay off"
        );
        return Ok(Installed::Off("no free range within ±2 GiB for the stubs"));
    };
    let mut used = 0usize;
    let mut parts: Vec<(Site, Vec<u8>)> = Vec::with_capacity(stores.len());
    for s in stores {
        let at = (pool + used) as u64;
        let stub = store_stub(
            (base + s.rva as usize) as u64,
            at,
            s.original,
            s.base,
            s.index,
            s.disp,
            table as usize,
            live as usize,
        );
        let Some(stub) = stub else {
            tracing::warn!(
                rva = format!("{:#x}", s.rva),
                "a descriptor store site's destination form is not patchable: descriptor sites stay off"
            );
            return Ok(Installed::Off("a store's destination form is not patchable"));
        };
        // SAFETY: `pool..pool + cap` is ours and writable; nothing jumps here
        // until the site patches below point at it.
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), (pool + used) as *mut u8, stub.len())
        };
        used += stub.len();
        let patch = site_jump((base + s.rva as usize) as u64, at, s.original.len());
        let Some(patch) = patch else {
            return Ok(Installed::Off("a store is out of the stubs' jump reach"));
        };
        parts.push((
            Site {
                at: s.rva as usize,
                what: "the descriptor record store",
                bytes: s.original,
            },
            patch,
        ));
    }
    let refs: Vec<(&Site, &[u8])> = parts.iter().map(|(s, p)| (s, p.as_slice())).collect();
    // SAFETY: the image is mapped and writable, and nothing runs it yet.
    if unsafe { resolution::write_together(base, size, &refs) } != Patched::Done {
        tracing::warn!(
            "a descriptor store site differs: the image is left alone and descriptor sites stay off"
        );
        return Ok(Installed::Off("a store site's bytes differ"));
    }
    // SAFETY: the stub pool is ours; nothing entered it until the patches
    // above pointed at it, and nothing runs until the caller starts the title.
    unsafe {
        mem::protect(pool as *mut u8, cap, Protect::READ_EXECUTE)?;
        mem::flush_icache(pool as *mut u8, used);
    }
    INSTALLED.store(true, Ordering::Release);
    tracing::info!(
        stores = stores.len(),
        stubs = format!("{pool:#x}"),
        "the title's descriptor write sites announce their writes"
    );
    Ok(Installed::On { stores: stores.len() })
}

/// Whether the import table of `info` binds `symbol` of `VCRUNTIME140.dll`
/// through the IAT slot `iat`.
fn import_slot_is(info: &ImageInfo, symbol: &str, iat: u32) -> bool {
    info.imports.iter().any(|m| {
        m.dll.eq_ignore_ascii_case("VCRUNTIME140.dll")
            && m.entries.iter().any(|e| {
                matches!(&e.symbol, ImportSymbol::Name { name, .. } if name == symbol)
                    && e.iat_slot_rva == iat
            })
    })
}

/// The store at `site` rewritten: a `jmp rel32` to `stub`, padded to the
/// store's own length with `nop`s. `None` when `stub` is out of reach.
pub fn site_jump(site: u64, stub: u64, len: usize) -> Option<Vec<u8>> {
    let rel = i32::try_from(stub as i64 - (site as i64 + 5)).ok()?;
    let mut out = Vec::with_capacity(len);
    out.push(0xE9);
    out.extend_from_slice(&rel.to_le_bytes());
    while out.len() < len {
        out.push(0x90);
    }
    Some(out)
}

/// `lea rax, [base + index + disp]` for a descriptor store's destination.
fn lea_dst(base: u8, index: u8, disp: u8) -> Option<Vec<u8>> {
    if base >= 16 || index >= 16 || base == 4 || base == 5 || index == 4 {
        return None;
    }
    let rex = 0x48 | u64::from(index >= 8) * 2 | u64::from(base >= 8);
    let (mut modrm, mut out) = (0x04u8, vec![rex as u8, 0x8D, 0x04]);
    // SIB: scale 1, the index and the base's low three bits (REX.X and REX.B
    // carry the high one).
    out.push((index & 7) << 3 | base & 7);
    if disp != 0 {
        modrm |= 0x40;
        out.push(disp);
    }
    out[2] = modrm;
    Some(out)
}

/// Width in bytes of a mapped descriptor store (VEX.L: ymm=32, xmm=16).
fn store_byte_width(store: &[u8]) -> usize {
    let l_bit = match store {
        [0xc5, v, ..] => v & 4,
        [0xc4, _, v, ..] => v & 4,
        _ => 4,
    };
    if l_bit != 0 { 32 } else { 16 }
}

/// The stub placed at `at` for the store `store` at `site`: the store itself,
/// then the destination's chunk-generation bump when it lands in a registered
/// heap. `table` and `live` are `baremetal_core::desc_writes::table`'s
/// addresses; the stub embeds them.
pub fn store_stub(
    site: u64,
    at: u64,
    store: &[u8],
    base: u8,
    index: u8,
    disp: u8,
    table: usize,
    live: usize,
) -> Option<Vec<u8>> {
    let lea = lea_dst(base, index, disp)?;
    if store.len() < 5 {
        return None;
    }
    let width = store_byte_width(store);
    let tail = (width - 1) as u8;
    let mut c = Vec::with_capacity(192);
    c.push(0x9C); // pushfq
    c.extend([0x50, 0x51, 0x52]); // push rax, rcx, rdx
    c.extend_from_slice(store); // the store, with the site's registers intact
    c.extend_from_slice(&lea); // rax = its destination
    c.extend([0x48, 0xB9]); // mov rcx, <live count>
    c.extend_from_slice(&(live as u64).to_le_bytes());
    c.extend([0x48, 0xBA]); // mov rdx, <range table>
    c.extend_from_slice(&(table as u64).to_le_bytes());
    c.extend([0x48, 0x85, 0xC9]); // test rcx, rcx
    let jz_at = c.len();
    c.extend([0x74, 0x00]); // jz .done
    let iter = c.len();
    c.extend([0x48, 0x3B, 0x02]); // cmp rax, [rdx]
    let jb_next_at = c.len();
    c.extend([0x72, 0x00]); // jb .next
    c.extend([0x48, 0x3B, 0x42, 0x08]); // cmp rax, [rdx + 8]
    let jb_hit_at = c.len();
    c.extend([0x72, 0x00]); // jb .hit
    let next = c.len(); // .next:
    c.extend([
        0x48,
        0x83,
        0xC2,
        baremetal_core::desc_writes::ENTRY_SIZE as u8,
    ]); // add rdx, 24
    c.extend([0x48, 0xFF, 0xC9]); // dec rcx
    let jnz_at = c.len();
    c.extend([0x75, 0x00]); // jnz .iter
    let jmp_done_at = c.len();
    c.extend([0xEB, 0x00]); // jmp .done
    let hit = c.len(); // .hit: bump first and last chunk of dst..dst+width
    c.extend([0x48, 0x8B, 0x0A]); // mov rcx, [rdx] (start)
    c.extend([0x48, 0x29, 0xC8]); // sub rax, rcx (offset)
    c.extend([0x48, 0x8B, 0x4A, 0x10]); // mov rcx, [rdx + 0x10] (generations)
    c.extend([0x48, 0x89, 0xC2]); // mov rdx, rax
    c.extend([0x48, 0xC1, 0xEA, 0x0C]); // shr rdx, 12 (first chunk)
    c.extend([0xF0, 0x48, 0xFF, 0x04, 0xD1]); // lock inc qword [rcx + rdx * 8]
    c.extend([0x48, 0x83, 0xC0, tail]); // add rax, width-1
    c.extend([0x48, 0xC1, 0xE8, 0x0C]); // shr rax, 12 (last chunk)
    c.extend([0x48, 0x39, 0xD0]); // cmp rax, rdx
    let je_at = c.len();
    c.extend([0x74, 0x00]); // je .done (same chunk)
    c.extend([0xF0, 0x48, 0xFF, 0x04, 0xC1]); // lock inc qword [rcx + rax * 8]
    let done = c.len(); // .done:
    c.extend([0x5A, 0x59, 0x58]); // pop rdx, rcx, rax
    c.push(0x9D); // popfq
    let next_ip = (at + c.len() as u64) + 5;
    let rel = i32::try_from((site + store.len() as u64) as i64 - next_ip as i64).ok()?;
    c.push(0xE9); // jmp site + store.len()
    c.extend_from_slice(&rel.to_le_bytes());
    // The short jumps, now that every block's place is known.
    let short = |from: usize, to: usize| {
        i8::try_from(to as isize - (from as isize + 2))
            .ok()
            .map(|d| d as u8)
    };
    c[jz_at + 1] = short(jz_at, done)?;
    c[jb_next_at + 1] = short(jb_next_at, next)?;
    c[jb_hit_at + 1] = short(jb_hit_at, hit)?;
    c[jnz_at + 1] = short(jnz_at, iter)?;
    c[jmp_done_at + 1] = short(jmp_done_at, done)?;
    c[je_at + 1] = short(je_at, done)?;
    Some(c)
}

#[cfg(test)]
mod interposed_tests {
    use super::*;
    use crate::resolve::Provenance;

    /// The bulk-copy imports resolve to the announcing wrappers only when the instrument is
    /// installed and the import is a title DLL's export (#536): the arm64 host's bind path,
    /// whose failure mode was the thunk's signature, not the resolution.
    #[test]
    fn the_bulk_imports_resolve_to_the_wrappers_when_installed() {
        let name = |n: &str| ImportSymbol::Name { hint: 0, name: n.to_owned() };
        let found = |a: usize| Resolution::Found { address: a, provenance: Provenance::Title };
        let wrapped = |f: unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8| f as usize;
        set_installed();
        for (symbol, address) in [
            ("memcpy", wrapped(memcpy_wrapped)),
            ("memmove", wrapped(memmove_wrapped)),
        ] {
            assert_eq!(
                interposed("VCRUNTIME140.dll", &name(symbol), found(0x1000)),
                Resolution::Found { address, provenance: Provenance::Hle }
            );
        }
        assert_eq!(
            interposed("VCRUNTIME140.dll", &name("memset"), Resolution::Found { address: 0x1000, provenance: Provenance::Title }),
            Resolution::Found { address: memset_wrapped as usize, provenance: Provenance::Hle }
        );
        // On arm64, `VCRUNTIME140.dll` and `ucrtbase.dll` bulk-copy imports resolve via HLE/Host
        // (not only Title): those must also wrap so descriptor-heap `memcpy`/`memmove`/`memset`
        // announce (#536). Unrelated DLLs, symbols, ordinals, and uninstalled mode pass through.
        assert_eq!(
            interposed(
                "VCRUNTIME140.dll",
                &name("memcpy"),
                Resolution::Found { address: 0x1000, provenance: Provenance::Host }
            ),
            Resolution::Found { address: wrapped(memcpy_wrapped), provenance: Provenance::Hle }
        );
        assert_eq!(
            interposed("ucrtbase.dll", &name("memcpy"), found(0x1000)),
            Resolution::Found { address: wrapped(memcpy_wrapped), provenance: Provenance::Hle }
        );
        assert_eq!(interposed("user32.dll", &name("memcpy"), found(0x1000)), found(0x1000));
        assert_eq!(interposed("VCRUNTIME140.dll", &name("strcpy"), found(0x1000)), found(0x1000));
        assert_eq!(
            interposed("VCRUNTIME140.dll", &ImportSymbol::Ordinal(7), found(0x1000)),
            found(0x1000)
        );
        INSTALLED.store(false, Ordering::Release);
        assert_eq!(interposed("VCRUNTIME140.dll", &name("memcpy"), found(0x1000)), found(0x1000));
    }
}

#[cfg(test)]
mod verify_tests {
    use super::*;

    /// `ImageInfo` with one named import in one module, at `iat`.
    fn info_with_import(dll: &str, name: &str, iat: u32) -> ImageInfo {
        ImageInfo {
            machine: 0,
            characteristics: 0,
            timestamp: 0,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: 0,
            size_of_image: 0,
            entry_rva: 0,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![],
            imports: vec![baremetal_pe::ImportModule {
                dll: dll.to_owned(),
                entries: vec![baremetal_pe::ImportEntry {
                    symbol: baremetal_pe::ImportSymbol::Name { hint: 0, name: name.to_owned() },
                    iat_slot_rva: iat,
                }],
            }],
            delay_imports: vec![],
            exports: vec![],
            tls: None,
            has_relocations: false,
            has_exception_table: false,
            has_load_config: false,
            codeview: None,
        }
    }

    const THUNK: &[u8] = &[0xff, 0x25, 0xf2, 0x3d, 0x85, 0x00]; // jmp [rip + 0x853df2]
    const STORE: &[u8] = &[0xc5, 0xfc, 0x11, 0x04, 0x0a]; // vmovups [rdx+rcx], ymm0

    #[test]
    fn verify_accepts_a_matching_map_and_refuses_the_first_difference() {
        // One image: the store at 0x1000, the import thunk at 0x2000.
        let mut image = vec![0u8; 0x4000];
        image[0x1000..0x1000 + STORE.len()].copy_from_slice(STORE);
        image[0x2000..0x2000 + THUNK.len()].copy_from_slice(THUNK);
        let (base, size) = (image.as_ptr() as usize, image.len());
        let info = |iat: u32, dll: &str, name: &str| info_with_import(dll, name, iat);
        // SAFETY: the buffer is ours and holds an image at its RVAs.
        unsafe {
            assert!(verify(
                base,
                size,
                &info(0x3000, "VCRUNTIME140.dll", "memcpy"),
                &[Store { rva: 0x1000, original: STORE, base: 2, index: 1, disp: 0 }],
                &[Bulk { kind: BulkKind::Memcpy, thunk: 0x2000, thunk_original: THUNK, iat: 0x3000 }]
            )
            .is_ok());
            // A store whose bytes differ (an address outside the map's layout).
            assert_eq!(
                verify(base, size, &info(0x3000, "VCRUNTIME140.dll", "memcpy"), &[Store { rva: 0x1000, original: THUNK, base: 2, index: 1, disp: 0 }], &[]),
                Err("a store site's bytes differ")
            );
            // A thunk whose bytes differ.
            assert_eq!(
                verify(base, size, &info(0x3000, "VCRUNTIME140.dll", "memcpy"), &[], &[Bulk { kind: BulkKind::Memcpy, thunk: 0x2000, thunk_original: STORE, iat: 0x3000 }]),
                Err("a bulk import's thunk differs")
            );
            // An IAT slot the import table does not hold for this name.
            assert_eq!(
                verify(base, size, &info(0x3000, "VCRUNTIME140.dll", "memcpy"), &[], &[Bulk { kind: BulkKind::Memcpy, thunk: 0x2000, thunk_original: THUNK, iat: 0x4000 }]),
                Err("a bulk import's slot differs")
            );
            // The right name under another DLL is not the slot either.
            assert_eq!(
                verify(base, size, &info(0x3000, "ucrtbase.dll", "memcpy"), &[], &[Bulk { kind: BulkKind::Memcpy, thunk: 0x2000, thunk_original: THUNK, iat: 0x3000 }]),
                Err("a bulk import's slot differs")
            );
            // The wrong kind (name) against the slot.
            assert_eq!(
                verify(base, size, &info(0x3000, "VCRUNTIME140.dll", "memcpy"), &[], &[Bulk { kind: BulkKind::Memset, thunk: 0x2000, thunk_original: THUNK, iat: 0x3000 }]),
                Err("a bulk import's slot differs")
            );
        }
    }
}

/// Whether a title DLL's bulk-copy import resolves to the announcing wrapper:
/// the import resolver calls this with what it found (`WithTitleDlls`), and
/// only when the store sites are installed ([`install`] under Rosetta,
/// [`set_installed`] on the arm64 host, whose lift carries the notes) does a
/// `VCRUNTIME140.dll` title-DLL `memcpy`/`memmove`/`memset` become the host
/// wrapper that copies and announces. Everything else passes through.
pub fn interposed(dll: &str, symbol: &ImportSymbol, found: Resolution) -> Resolution {
    if !installed() {
        return found;
    }
    let bulk_crt = dll.eq_ignore_ascii_case("VCRUNTIME140.dll")
        || dll.eq_ignore_ascii_case("ucrtbase.dll")
        || dll.eq_ignore_ascii_case("api-ms-win-crt-string-l1-1-0.dll");
    let bulk_nt = dll.eq_ignore_ascii_case("ntdll.dll")
        || dll.eq_ignore_ascii_case("kernel32.dll")
        || dll.eq_ignore_ascii_case("kernelbase.dll");
    if !bulk_crt && !bulk_nt {
        return found;
    }
    let Resolution::Found { .. } = found else {
        return found;
    };
    let ImportSymbol::Name { name, .. } = symbol else {
        return found;
    };
    let wrapped: usize = match (bulk_crt, name.as_str()) {
        (true, "memcpy") | (false, "RtlCopyMemory") => {
            memcpy_wrapped as extern "C" fn(*mut u8, *const u8, usize) -> *mut u8 as usize
        }
        (true, "memmove") | (false, "RtlMoveMemory") => {
            memmove_wrapped as extern "C" fn(*mut u8, *const u8, usize) -> *mut u8 as usize
        }
        (true, "memset") => {
            memset_wrapped as extern "C" fn(*mut u8, i32, usize) -> *mut u8 as usize
        }
        _ => return found,
    };
    Resolution::Found {
        address: wrapped,
        provenance: crate::resolve::Provenance::Hle,
    }
}

pub extern "C" fn memcpy_wrapped(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    // SAFETY: the title called memcpy: `src` and `dst` name `len` bytes that do
    // not overlap.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    baremetal_core::desc_writes::note_range(dst as usize, len);
    dst
}

pub extern "C" fn memmove_wrapped(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    // SAFETY: the title called memmove: `src` and `dst` name `len` bytes that
    // may overlap.
    unsafe { std::ptr::copy(src, dst, len) };
    baremetal_core::desc_writes::note_range(dst as usize, len);
    dst
}

pub extern "C" fn memset_wrapped(dst: *mut u8, value: i32, len: usize) -> *mut u8 {
    // SAFETY: the title called memset: `dst` names `len` writable bytes; the
    // ABI fills with the value's low byte.
    unsafe { std::ptr::write_bytes(dst, value as u8, len) };
    baremetal_core::desc_writes::note_range(dst as usize, len);
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    const YMM_RDX_RCX: &[u8] = &[0xc5, 0xfc, 0x11, 0x04, 0x0a]; // vmovups [rdx+rcx], ymm0
    const YMM_R8_RCX: &[u8] = &[0xc4, 0xc1, 0x7c, 0x11, 0x04, 0x08]; // vmovups [r8+rcx], ymm0
    const XMM_R10_R8: &[u8] = &[0xc4, 0x81, 0x78, 0x29, 0x2c, 0x02]; // vmovaps [r10+r8], xmm5
    const YMM_RDX_RCX_20: &[u8] = &[0xc5, 0xfc, 0x11, 0x4c, 0x0a, 0x20]; // vmovups [rdx+rcx+0x20], ymm1

    #[test]
    fn lea_encodes_each_destination_form() {
        // lea rax, [rdx+rcx]
        assert_eq!(lea_dst(2, 1, 0).unwrap(), [0x48, 0x8D, 0x04, 0x0A]);
        // lea rax, [r8+rcx]
        assert_eq!(lea_dst(8, 1, 0).unwrap(), [0x49, 0x8D, 0x04, 0x08]);
        // lea rax, [rdx+rcx+0x20]
        assert_eq!(lea_dst(2, 1, 0x20).unwrap(), [0x48, 0x8D, 0x44, 0x0A, 0x20]);
        // lea rax, [r8+rcx+0x20]
        assert_eq!(lea_dst(8, 1, 0x20).unwrap(), [0x49, 0x8D, 0x44, 0x08, 0x20]);
        // lea rax, [r10+r8]
        assert_eq!(lea_dst(10, 8, 0).unwrap(), [0x4B, 0x8D, 0x04, 0x02]);
        // rsp or rbp as base, and rsp as index, are refused.
        assert!(lea_dst(4, 1, 0).is_none());
        assert!(lea_dst(5, 1, 0).is_none());
        assert!(lea_dst(2, 4, 0).is_none());
    }

    #[test]
    fn the_stub_performs_the_store_then_walks_the_table() {
        let site = 0x1_4000_1000u64;
        let at = 0x1_4000_2000u64;
        let table = 0x1_0000usize;
        let live = 0x2_0000usize;
        let stub = store_stub(site, at, YMM_RDX_RCX, 2, 1, 0, table, live).expect("a stub");
        // pushfq; push rax, rcx, rdx; the store itself; the lea.
        assert_eq!(&stub[..4], &[0x9C, 0x50, 0x51, 0x52]);
        assert_eq!(&stub[4..9], YMM_RDX_RCX);
        assert_eq!(&stub[9..13], &[0x48, 0x8D, 0x04, 0x0A]);
        // The embedded table addresses.
        assert_eq!(&stub[13..15], &[0x48, 0xB9]);
        assert_eq!(
            u64::from_le_bytes(stub[15..23].try_into().unwrap()),
            live as u64
        );
        assert_eq!(&stub[23..25], &[0x48, 0xBA]);
        assert_eq!(
            u64::from_le_bytes(stub[25..33].try_into().unwrap()),
            table as u64
        );
        // test rcx, rcx; jz .done (the empty table announces nothing).
        assert_eq!(&stub[33..36], &[0x48, 0x85, 0xC9]);
        assert_eq!(&stub[36..38], &[0x74, 0x3E]);
        // The range walk: cmp rax, [rdx]; jb .next; cmp rax, [rdx+8]; jb .hit.
        assert_eq!(&stub[38..41], &[0x48, 0x3B, 0x02]);
        assert_eq!(&stub[41..43], &[0x72, 0x06]);
        assert_eq!(&stub[43..47], &[0x48, 0x3B, 0x42, 0x08]);
        assert_eq!(&stub[47..49], &[0x72, 0x0B]);
        // .next: add rdx, 24; dec rcx; jnz .iter; jmp .done.
        assert_eq!(&stub[49..53], &[0x48, 0x83, 0xC2, 24]);
        assert_eq!(&stub[53..56], &[0x48, 0xFF, 0xC9]);
        assert_eq!(&stub[56..58], &[0x75, 0xEC]);
        assert_eq!(&stub[58..60], &[0xEB, 0x28]);
        // .hit: bump first chunk, then last if the store spans a boundary.
        assert_eq!(&stub[60..66], &[0x48, 0x8B, 0x0A, 0x48, 0x29, 0xC8]);
        assert_eq!(&stub[66..70], &[0x48, 0x8B, 0x4A, 0x10]);
        assert_eq!(&stub[70..77], &[0x48, 0x89, 0xC2, 0x48, 0xC1, 0xEA, 0x0C]);
        assert_eq!(&stub[77..82], &[0xF0, 0x48, 0xFF, 0x04, 0xD1]);
        assert_eq!(&stub[82..86], &[0x48, 0x83, 0xC0, 31]); // ymm width-1
        assert_eq!(&stub[86..93], &[0x48, 0xC1, 0xE8, 0x0C, 0x48, 0x39, 0xD0]);
        assert_eq!(&stub[93..95], &[0x74, 0x05]);
        assert_eq!(&stub[95..100], &[0xF0, 0x48, 0xFF, 0x04, 0xC1]);
        // .done: the pops and the flags, then the jump back past the store.
        assert_eq!(&stub[100..104], &[0x5A, 0x59, 0x58, 0x9D]);
        let back = stub.len() - 5;
        assert_eq!(stub[back], 0xE9);
        let rel = i32::from_le_bytes(stub[back + 1..].try_into().unwrap());
        assert_eq!(
            (at + back as u64 + 5) as i64 + rel as i64,
            (site + YMM_RDX_RCX.len() as u64) as i64
        );
        // The same walk with a +0x20 displacement, and the r10+r8 form (xmm → +15).
        let disp20 = store_stub(site, at, YMM_RDX_RCX_20, 2, 1, 0x20, table, live).expect("a stub");
        assert_eq!(&disp20[10..15], &[0x48, 0x8D, 0x44, 0x0A, 0x20]);
        let r10 = store_stub(site, at, XMM_R10_R8, 10, 8, 0, table, live).expect("a stub");
        assert_eq!(&r10[10..14], &[0x4B, 0x8D, 0x04, 0x02]);
        assert_eq!(store_byte_width(YMM_RDX_RCX), 32);
        assert_eq!(store_byte_width(XMM_R10_R8), 16);
        // xmm hit uses width-1 == 15.
        assert!(r10.windows(4).any(|w| w == [0x48, 0x83, 0xC0, 15]));
    }

    #[test]
    fn every_patch_is_a_jump_padded_to_the_store() {
        let stub = 0x1_4000_2000u64;
        for store in [YMM_RDX_RCX, YMM_R8_RCX, XMM_R10_R8, YMM_RDX_RCX_20] {
            let patch = site_jump(0x1_4000_1000, stub, store.len()).expect("a patch");
            assert_eq!(patch.len(), store.len());
            assert_eq!(patch[0], 0xE9);
            // The jump's rel32 and the nop padding: no original byte left.
            assert!(patch[5..].iter().all(|&b| b == 0x90));
        }
        // Out of ±2 GiB, no patch.
        assert!(site_jump(0x1_4000_1000, 0x5_0000_0000, 5).is_none());
    }

    #[test]
    fn a_shorter_than_jump_store_is_refused() {
        assert!(store_stub(0x1000, 0x2000, &[0x90, 0x90, 0x90], 2, 1, 0, 0, 0).is_none());
    }
}
