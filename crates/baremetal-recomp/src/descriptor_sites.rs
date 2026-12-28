//! Finds the title's shader-visible descriptor (view) heap fill stores.
//!
//! The title writes one 32-byte record at a time with:
//!
//! ```text
//! and   r32, 7FE0h              ; slot byte offset
//! vmovups ymm0, [record]
//! vmovups [table + r], ymm0     ; <- the store a later pass may patch
//! movzx ...
//! cmp   ...
//! ```
//!
//! A search for `and r32, 7FE0h` alone hits seven sites; requiring the `and`
//! result register (ModRM.rm) to appear as the store's base or index leaves
//! exactly six. Both VEX store forms occur (`C5 FC 11` and `C4 .. 7C 11`).
//! Finder only; no patching.

use crate::image::{Image, SCN_EXEC};

/// Bytes from the `and` through the following `cmp`, at most [`WINDOW`].
const WINDOW: usize = 48;

/// RVAs of the six fill stores in today's title build (graphics, then compute).
pub const SITE_RVAS: [u32; 6] = [0x4d9f04f, 0x4d9f10d, 0x4d9f19d, 0x4eec95e, 0x4eeca08, 0x4eeca83];

/// Exact window bytes at each [`SITE_RVAS`] entry (`and` through `cmp`) for today's build.
pub fn known_site_windows() -> &'static [(u32, &'static [u8])] {
    &[
        (
            0x4d9f04f,
            &[
                0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04, 0x31, 0x0f, 0xb6,
                0x47, 0x0b, 0x39, 0xc5,
            ],
        ),
        (
            0x4d9f10d,
            &[
                0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04, 0x31, 0x0f, 0xb6,
                0x47, 0x0f, 0x41, 0x39, 0xc5,
            ],
        ),
        // REX-prefixed `and r9d` in the image; finder starts at `81` (RVA+1).
        (
            0x4d9f19d,
            &[
                0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc4, 0xc1, 0x7c, 0x10, 0x02, 0xc4, 0xc1, 0x7c, 0x11, 0x04, 0x31,
                0x44, 0x0f, 0xb6, 0x4f, 0x0d, 0x44, 0x39, 0xc8,
            ],
        ),
        (
            0x4eec95e,
            &[
                0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01, 0x0f,
                0xb6, 0x42, 0x0b, 0x39, 0xc5,
            ],
        ),
        (
            0x4eeca08,
            &[
                0x81, 0xe7, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x06, 0xc4, 0xa1, 0x7c, 0x11, 0x04, 0x07, 0x0f,
                0xb6, 0x72, 0x0d, 0x39, 0xf0,
            ],
        ),
        (
            0x4eeca83,
            &[
                0x81, 0xe2, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11, 0x04, 0x02, 0x0f,
                0xb6, 0x42, 0x0f, 0x41, 0x39, 0xc6,
            ],
        ),
    ]
}

/// A patchable descriptor-heap store: image RVA of the `and`, its file offset,
/// the store's offset and length inside `window`, and the window bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    pub rva: u32,
    pub file_offset: u32,
    pub store: usize,
    pub store_len: usize,
    pub window: Vec<u8>,
}

/// Destination form of one known fill store (x86 low-3 SIB bits; emit uses the decoded addr).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiteDest {
    /// RVA of the correlated `and` (site window start).
    pub rva: u32,
    /// RVA of the `vmovups [mem], ymm0` store the Marks note must follow.
    pub store_rva: u32,
    pub base: u8,
    pub index: u8,
    pub disp: u8,
}

/// Today's six sites with the store destination the stub needs (fail closed if undecodable).
pub fn known_site_destinations() -> &'static [SiteDest] {
    // store_rva = and_rva + store offset inside the known window (see tests::six_windows).
    &[
        SiteDest { rva: 0x4d9f04f, store_rva: 0x4d9f059, base: 1, index: 6, disp: 0 },
        SiteDest { rva: 0x4d9f10d, store_rva: 0x4d9f117, base: 1, index: 6, disp: 0 },
        SiteDest { rva: 0x4d9f19d, store_rva: 0x4d9f1a8, base: 1, index: 6, disp: 0 },
        SiteDest { rva: 0x4eec95e, store_rva: 0x4eec968, base: 1, index: 0, disp: 0 },
        SiteDest { rva: 0x4eeca08, store_rva: 0x4eeca12, base: 7, index: 0, disp: 0 },
        SiteDest { rva: 0x4eeca83, store_rva: 0x4eeca8d, base: 2, index: 0, disp: 0 },
    ]
}

/// Low-3-bit base/index/disp from a site's VEX store, or `None` if undecodable.
pub fn site_destination(site: &Site) -> Option<SiteDest> {
    let pref = match site.window.get(site.store)? {
        0xc5 => 3usize,
        0xc4 => 4,
        _ => return None,
    };
    let modrm = *site.window.get(site.store + pref)?;
    if modrm & 7 != 4 {
        return None;
    }
    let sib = *site.window.get(site.store + pref + 1)?;
    let disp = match modrm >> 6 {
        0 => 0u8,
        1 => *site.window.get(site.store + pref + 2)?,
        _ => return None,
    };
    Some(SiteDest {
        rva: site.rva,
        store_rva: site.rva.checked_add(site.store as u32)?,
        base: sib & 7,
        index: (sib >> 3) & 7,
        disp,
    })
}

/// Scans executable sections of an already-loaded PE for the six descriptor-store
/// sites. Truncated or undecodable candidates are refused (omitted), never guessed.
pub fn find(img: &Image<'_>) -> Vec<Site> {
    let mut out = Vec::new();
    for sec in &img.info.sections {
        if sec.characteristics & SCN_EXEC == 0 || sec.file_size == 0 {
            continue;
        }
        let Some(code) = img.bytes(sec.rva, sec.file_size as usize) else {
            continue;
        };
        let mut i = 0;
        while i + 6 <= code.len() {
            if code[i] == 0x81 && (0xe0..=0xe7).contains(&code[i + 1]) && code[i + 2..i + 6] == [0xe0, 0x7f, 0x00, 0x00] {
                match site_at(code, i, sec.rva, sec.file_offset) {
                    Ok(Some(site)) => out.push(site),
                    Ok(None) => {}
                    Err(()) => {} // refused: truncated or undecodable
                }
                i += 1;
                continue;
            }
            i += 1;
        }
    }
    out
}

/// `Ok(Some(site))` on a correlated store, `Ok(None)` when the shape does not
/// match, `Err(())` when the window cannot be read or decoded (refused).
fn site_at(code: &[u8], start: usize, sec_rva: u32, sec_file: u32) -> Result<Option<Site>, ()> {
    let end = (start + WINDOW).min(code.len());
    let window = &code[start..end];
    if window.len() < 6 {
        return Err(());
    }
    let and_rm = window[1];
    if and_rm >> 6 != 3 {
        return Ok(None);
    }
    let and_reg = and_rm & 7;
    let Some(store_at) = find_vmovups_store(window) else {
        return Ok(None);
    };
    let Some(regs) = addressing_regs(window, store_at)? else {
        return Ok(None);
    };
    if !regs.contains(&and_reg) {
        return Ok(None);
    }
    let store_len = store_len(window, store_at)?;
    let win_len = window_through_cmp(window, store_at + store_len)?;
    Ok(Some(Site {
        rva: sec_rva + start as u32,
        file_offset: sec_file + start as u32,
        store: store_at,
        store_len,
        window: window[..win_len].to_vec(),
    }))
}

/// Offset of `vmovups [mem], ymm0` in `window`, either VEX form.
fn find_vmovups_store(window: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i + 3 <= window.len() {
        if window[i] == 0xc5 && window.get(i + 1) == Some(&0xfc) && window.get(i + 2) == Some(&0x11) {
            return Some(i);
        }
        if window[i] == 0xc4 {
            let b1 = *window.get(i + 1)?;
            let b2 = *window.get(i + 2)?;
            if b1 & 0x1f == 0x01 && b2 == 0x7c && window.get(i + 3) == Some(&0x11) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn op_prefix_len(window: &[u8], store_at: usize) -> Result<usize, ()> {
    match window.get(store_at) {
        Some(0xc5) => Ok(3),
        Some(0xc4) => Ok(4),
        _ => Err(()),
    }
}

/// Length of the vmovups store including VEX, ModRM, SIB and displacement.
fn store_len(window: &[u8], store_at: usize) -> Result<usize, ()> {
    let pref = op_prefix_len(window, store_at)?;
    let modrm = *window.get(store_at + pref).ok_or(())?;
    let mut n = pref + 1;
    let (mod_, rm) = (modrm >> 6, modrm & 7);
    if rm == 4 {
        n += 1; // SIB
    }
    match mod_ {
        0 if rm == 5 => n += 4, // disp32 (RIP-relative)
        1 => n += 1,            // disp8
        2 => n += 4,            // disp32
        _ => {}
    }
    if store_at + n > window.len() {
        return Err(());
    }
    Ok(n)
}

/// Low-3-bit registers the store's memory operand uses (base and index), or
/// `Ok(None)` for a register form. Truncation is `Err`.
fn addressing_regs(window: &[u8], store_at: usize) -> Result<Option<Vec<u8>>, ()> {
    let pref = op_prefix_len(window, store_at)?;
    let modrm = *window.get(store_at + pref).ok_or(())?;
    if modrm >> 6 == 3 {
        return Ok(None);
    }
    let rm = modrm & 7;
    if rm == 4 {
        let sib = *window.get(store_at + pref + 1).ok_or(())?;
        let mut regs = vec![sib & 7];
        let index = (sib >> 3) & 7;
        if index != 4 {
            regs.push(index);
        }
        // mod==0, base==5: no base register, disp32 only.
        if modrm >> 6 == 0 && sib & 7 == 5 {
            regs.retain(|&r| r != 5);
        }
        return Ok(Some(regs));
    }
    Ok(Some(vec![rm]))
}

/// End offset of the window: first `movzx` then `cmp` after the store. Refuses
/// when either instruction is missing or truncated inside [`WINDOW`].
fn window_through_cmp(window: &[u8], after_store: usize) -> Result<usize, ()> {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};
    let rest = window.get(after_store..).ok_or(())?;
    if rest.is_empty() {
        return Err(());
    }
    let mut dec = Decoder::with_ip(64, rest, 0, DecoderOptions::NONE);
    let movzx = dec.decode();
    if movzx.is_invalid() || movzx.mnemonic() != Mnemonic::Movzx {
        return Err(());
    }
    let cmp = dec.decode();
    if cmp.is_invalid() || cmp.mnemonic() != Mnemonic::Cmp {
        return Err(());
    }
    let end = after_store + cmp.next_ip() as usize;
    if end > window.len() || end > WINDOW {
        return Err(());
    }
    Ok(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Image;

    /// Store offsets/lengths relative to the `and` (`81`), matching the finder RVA rule.
    fn six_windows() -> Vec<(u32, usize, usize, &'static [u8])> {
        // (planted RVA of `81`, store_at, store_len, window from `and` through `cmp`)
        vec![
            (0x4d9f04f, 10, 5, known_site_windows()[0].1),
            (0x4d9f10d, 10, 5, known_site_windows()[1].1),
            (0x4d9f19d, 11, 6, known_site_windows()[2].1),
            (0x4eec95e, 10, 6, known_site_windows()[3].1),
            (0x4eeca08, 10, 6, known_site_windows()[4].1),
            (0x4eeca83, 10, 6, known_site_windows()[5].1),
        ]
    }

    /// Minimal PE32+ with one executable section at `text_rva` holding `text`.
    fn pe_with_text(text_rva: u32, text: &[u8]) -> Vec<u8> {
        let raw_off = 0x400u32;
        let raw_size = (text.len() as u32).next_multiple_of(0x200).max(0x200);
        let mut d = vec![0u8; raw_off as usize];
        d[0..2].copy_from_slice(b"MZ");
        d[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        d[0x80..0x84].copy_from_slice(b"PE\0\0");
        d[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        d[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // sections
        d[0x94..0x96].copy_from_slice(&240u16.to_le_bytes()); // optional size
        d[0x96..0x98].copy_from_slice(&0x22u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
        let opt = 0x98;
        d[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        d[opt + 16..opt + 20].copy_from_slice(&raw_size.to_le_bytes()); // SizeOfCode
        d[opt + 24..opt + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes());
        d[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        d[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
        d[opt + 56..opt + 60].copy_from_slice(&(text_rva + raw_size + 0x1000).to_le_bytes()); // SizeOfImage
        d[opt + 60..opt + 64].copy_from_slice(&raw_off.to_le_bytes()); // SizeOfHeaders
        d[opt + 92..opt + 94].copy_from_slice(&0x3u16.to_le_bytes()); // Subsystem
        d[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        let sec = opt + 240;
        d[sec..sec + 5].copy_from_slice(b".text");
        d[sec + 8..sec + 12].copy_from_slice(&raw_size.to_le_bytes());
        d[sec + 12..sec + 16].copy_from_slice(&text_rva.to_le_bytes());
        d[sec + 16..sec + 20].copy_from_slice(&raw_size.to_le_bytes());
        d[sec + 20..sec + 24].copy_from_slice(&raw_off.to_le_bytes());
        d[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE | EXECUTE | READ
        d.resize(raw_off as usize + raw_size as usize, 0);
        d[raw_off as usize..raw_off as usize + text.len()].copy_from_slice(text);
        d
    }

    #[test]
    fn finds_the_six_windows_with_store_offsets_and_both_vex_forms() {
        let wins = six_windows();
        // One section covering both clusters; plant each window at its RVA.
        let text_rva = 0x4d9f000u32;
        let span = 0x4eecb00 - text_rva;
        let mut text = vec![0xccu8; span as usize];
        for &(rva, _, _, bytes) in &wins {
            let off = (rva - text_rva) as usize;
            text[off..off + bytes.len()].copy_from_slice(bytes);
        }
        let pe = pe_with_text(text_rva, &text);
        let img = Image::parse(&pe).unwrap();
        let sites = find(&img);
        assert_eq!(sites.len(), 6, "correlated and+store sites");
        for (site, &(rva, store, store_len, bytes)) in sites.iter().zip(wins.iter()) {
            assert_eq!(site.rva, rva);
            assert_eq!(site.store, store);
            assert_eq!(site.store_len, store_len);
            assert_eq!(site.window, bytes);
            assert_eq!(site.file_offset, img.info.rva_to_file_offset(rva).unwrap());
        }
        assert!(sites.iter().any(|s| s.rva == 0x4d9f04f));
        assert!(sites.iter().any(|s| s.rva == 0x4eec95e));
        // Both VEX encodings: 2-byte (C5) and 3-byte (C4).
        assert!(sites.iter().any(|s| s.window[s.store] == 0xc5));
        assert!(sites.iter().any(|s| s.window[s.store] == 0xc4));
        // Sites that need the 3-byte store form (high registers in the SIB).
        let three_byte: Vec<u32> = sites
            .iter()
            .filter(|s| s.window[s.store] == 0xc4)
            .map(|s| s.rva)
            .collect();
        assert!(three_byte.contains(&0x4d9f19d));
        assert!(three_byte.contains(&0x4eec95e));
    }

    #[test]
    fn and_without_correlated_store_is_not_a_site() {
        // Seventh candidate shape: `and ecx, 7FE0h` then a store that does not
        // use ecx (base=rax, index=rdx).
        let mut text = vec![0xccu8; 64];
        text[0..6].copy_from_slice(&[0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00]);
        text[6..10].copy_from_slice(&[0xc5, 0xfc, 0x10, 0x00]); // vmovups ymm0, [rax]
        text[10..15].copy_from_slice(&[0xc5, 0xfc, 0x11, 0x04, 0x10]); // vmovups [rax+rdx], ymm0
        text[15..21].copy_from_slice(&[0x0f, 0xb6, 0x40, 0x0b, 0x39, 0xc5]); // movzx; cmp
        let pe = pe_with_text(0x2485000, &text);
        let img = Image::parse(&pe).unwrap();
        assert!(find(&img).is_empty());
    }

    #[test]
    fn truncated_window_is_refused_not_panicked() {
        // `and` + start of a 3-byte VEX store cut off before ModRM/SIB.
        let mut text = vec![0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11];
        let pe = pe_with_text(0x1000, &text);
        let img = Image::parse(&pe).unwrap();
        assert!(find(&img).is_empty());
        // Even shorter: only the `and`.
        text.truncate(6);
        let pe = pe_with_text(0x1000, &text);
        let img = Image::parse(&pe).unwrap();
        assert!(find(&img).is_empty());
    }

    #[test]
    fn known_destinations_match_decoded_windows() {
        let wins = six_windows();
        let text_rva = 0x4d9f000u32;
        let span = 0x4eecb00 - text_rva;
        let mut text = vec![0xccu8; span as usize];
        for &(rva, _, _, bytes) in &wins {
            let off = (rva - text_rva) as usize;
            text[off..off + bytes.len()].copy_from_slice(bytes);
        }
        let pe = pe_with_text(text_rva, &text);
        let sites = find(&Image::parse(&pe).unwrap());
        let known = known_site_destinations();
        assert_eq!(sites.len(), 6);
        for (site, expect) in sites.iter().zip(known.iter()) {
            assert_eq!(site_destination(site), Some(*expect));
            assert_eq!(expect.store_rva, site.rva + site.store as u32);
        }
    }
}
