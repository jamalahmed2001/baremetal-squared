//! The executable to lift for the arm64 host: a copy of the title's with the load-time patches the
//! host writes into the mapped image applied to its bytes (the hang watchdog and
//! `resolution::apply_asked`: settings' output size, the back buffer pool's check, the upscaler
//! picker and render scale, as the `BAREMETAL_*` switches ask, exactly as a run would).
//!
//! The arm64 host maps the original image and writes the same patches into it, but the recompiled
//! code was compiled from the file, so they never run there: without this, the lifted title picks its
//! own upscaler path (FidelityFX FSR4, about 29 compute passes a frame at the full internal size), the
//! hang watchdog stays on, and so on. See docs/recompiler.md, "Lifting what the title runs".
//!
//! `cargo run --release -p baremetal --example lift_input -- <title.exe> <out.exe>`, with the same
//! switches as the runs that will use the lift (for example `BAREMETAL_UPSCALER=6`). Then lift
//! `<out.exe>` with `lift-split ... --known <out.exe>.known`: the tool writes that file, listing the
//! picker's RVA when it patched it (see below). With `BAREMETAL_DESC_SITES` on (#536) it also
//! byte-verifies the build's descriptor-site map against the image and writes
//! `<out.exe>.desc-sites` for `lift-split --desc-sites`: the lift compiles the announce notes in
//! (no bytes are patched, so the map needs no `.known` entries). The output is game data: it stays
//! outside the repository, and the tool refuses a path inside it.
use anyhow::{Context, Result, bail};
use baremetal_loader::resolution::{self, Patched, Site};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, input, output] = args.as_slice() else { bail!("usage: lift_input <title.exe> <out.exe>") };
    // Game bytes never go in the repository: refuse an output path inside it.
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize()?;
    let out_dir = std::path::Path::new(output).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    if out_dir.canonicalize().with_context(|| format!("no folder for {output}"))?.starts_with(&repo) {
        bail!("{output} is inside the repository ({}): game data stays outside it", repo.display());
    }
    let bytes = std::fs::read(input).with_context(|| format!("reading {input}"))?;
    let hash = blake3::hash(&bytes).to_hex().to_string();
    let known = baremetal_game::identify(&hash);
    println!("build          {}", known.map_or("unknown", |b| b.label));
    let info = baremetal_pe::ImageInfo::parse(&bytes)?;
    // The image as the loader lays it out (sections at their RVAs), so the patches find their sites.
    let mut image = vec![0u8; info.size_of_image as usize];
    // A section's bytes in the file, up to its virtual size (file padding past it is not image), or
    // all of them when the virtual size is 0.
    let raw = |s: &baremetal_pe::SectionInfo| {
        let n = if s.virtual_size == 0 { s.file_size } else { s.file_size.min(s.virtual_size) };
        (s.file_offset as usize, s.rva as usize, n as usize)
    };
    for s in &info.sections {
        let (off, rva, n) = raw(s);
        let src = bytes.get(off..off + n).context("a section past the end of the file")?;
        image[rva..rva + n].copy_from_slice(src);
    }
    let original = image.clone();
    let (base, size) = (image.as_mut_ptr() as usize, image.len());
    if baremetal_core::switches::NO_HANG_WATCHDOG.on() {
        for p in known.map(|b| b.hang_watchdog).unwrap_or_default() {
            let site = Site { at: p.rva as usize, what: "hang watchdog", bytes: p.original };
            // SAFETY: `image` is this function's own buffer of the image's size.
            let r = unsafe { resolution::write(base, size, &site, p.replacement) };
            println!("hang watchdog  {} at +{:#x}", if matches!(r, Patched::Done) { "off" } else { "left on" }, p.rva);
        }
    }
    // SAFETY: as above.
    unsafe { resolution::apply_asked(base, size) };
    // `BAREMETAL_DESC_SITES` (#536): the store-site instrument is compiled in by the lift, not
    // patched into the mapped image. With the switch on, verify the build's site map against this
    // image and write it for `lift-split --desc-sites` (the lifter emits a note per store site, so
    // the lifted code announces); no bytes are patched, so nothing needs the `.known` list. A
    // mismatched map is left out (and says why): the lift then runs without the instrument, as a
    // run whose install refused would.
    #[cfg(target_os = "macos")]
    let mut desc_sites = String::new();
    #[cfg(not(target_os = "macos"))]
    let desc_sites = String::new();
    #[cfg(target_os = "macos")]
    if matches!(
        baremetal_core::switches::DESC_SITES.var().as_deref(),
        Ok("1") | Ok("check")
    ) {
        match known.and_then(|b| b.descriptor_sites) {
            Some(map) => {
                let stores: Vec<baremetal_loader::native::descriptor_sites::Store> = map
                    .stores
                    .iter()
                    .map(|s| baremetal_loader::native::descriptor_sites::Store {
                        rva: s.rva,
                        original: s.original,
                        base: s.base,
                        index: s.index,
                        disp: s.disp,
                    })
                    .collect();
                let bulk: Vec<baremetal_loader::native::descriptor_sites::Bulk> = map
                    .bulk
                    .iter()
                    .map(|b| baremetal_loader::native::descriptor_sites::Bulk {
                        kind: match b.kind {
                            baremetal_game::BulkKind::Memcpy => {
                                baremetal_loader::native::descriptor_sites::BulkKind::Memcpy
                            }
                            baremetal_game::BulkKind::Memmove => {
                                baremetal_loader::native::descriptor_sites::BulkKind::Memmove
                            }
                            baremetal_game::BulkKind::Memset => {
                                baremetal_loader::native::descriptor_sites::BulkKind::Memset
                            }
                        },
                        thunk: b.thunk,
                        thunk_original: b.thunk_original,
                        iat: b.iat,
                    })
                    .collect();
                // SAFETY: `image` is this function's own buffer of the image's size.
                match unsafe {
                    baremetal_loader::native::descriptor_sites::verify(base, size, &info, &stores, &bulk)
                } {
                    Ok(()) => {
                        desc_sites = desc_sites_lines(map.stores);
                        println!(
                            "desc sites     {} stores + {} bulk imports verified for the lift",
                            map.stores.len(),
                            map.bulk.len()
                        );
                    }
                    Err(why) => println!("desc sites     off: {why}"),
                }
            }
            None => println!("desc sites     off: this build's site map is not known"),
        }
    }
    // The picker's replacement (`mov eax, n; ret`) is shorter than its site, which runs to the old first
    // `ret`: a static lift decodes the whole function, and the old bytes past the new `ret` decode as
    // stray instructions (the lifter stubs the function). NOPs there; nothing reaches them.
    let p = resolution::PICKER;
    let site = p.at..p.at + p.bytes.len();
    let mut known = String::new();
    if image[site.clone()] != original[site.clone()] {
        let end = site.clone().rev().find(|&i| image[i] != original[i]).map_or(p.at, |i| i + 1);
        image[end..site.end].fill(0x90);
        known.push_str(&format!("{:#x}\n", p.at));
        println!("upscaler picker: {} bytes after the patch set to NOPs; {:#x} listed in {output}.known", site.end - end, p.at);
    }
    // The RVAs `lift-split --known` takes for this copy (empty when nothing needs one).
    std::fs::write(format!("{output}.known"), known).with_context(|| format!("writing {output}.known"))?;
    // The store-site map `lift-split --desc-sites` takes for this copy (empty when the instrument
    // is off for the lift, and `lift-all.sh` passes no map on).
    std::fs::write(format!("{output}.desc-sites"), desc_sites)
        .with_context(|| format!("writing {output}.desc-sites"))?;
    let mut out = bytes.clone();
    let mut changed = 0usize;
    for s in &info.sections {
        let (off, rva, n) = raw(s);
        changed += out[off..off + n].iter().zip(&image[rva..rva + n]).filter(|(a, b)| a != b).count();
        out[off..off + n].copy_from_slice(&image[rva..rva + n]);
    }
    std::fs::write(output, &out).with_context(|| format!("writing {output}"))?;
    println!("{changed} bytes changed; wrote {output}");
    Ok(())
}

/// The store-site map as `lift-split --desc-sites` takes it: one line a store,
/// `rva base index disp` (the RVA hex with `0x`, the x86 register numbers and
/// displacement decimal), the stores in the map's RVA order. What
/// `baremetal-recomp`'s `desc::parse` reads back.
#[cfg(target_os = "macos")]
fn desc_sites_lines(stores: &[baremetal_game::DescriptorStore]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for s in stores {
        let _ = writeln!(out, "{:#x} {} {} {}", s.rva, s.base, s.index, s.disp);
    }
    out
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// The map renders exactly its stores, in the form `lift-split --desc-sites` parses
    /// (#536): a line per store, the RVA hex, the destination form decimal, RVAs ascending.
    #[test]
    fn the_map_renders_one_line_a_store_in_the_lift_split_form() {
        let stores = [
            baremetal_game::DescriptorStore { rva: 0x4f6e262, original: &[0xc5, 0xfd, 0x11, 0x04, 0x0a], base: 2, index: 1, disp: 0 },
            baremetal_game::DescriptorStore { rva: 0x4f6e257, original: &[0xc4, 0xc1, 0x7c, 0x11, 0x04, 0x08], base: 8, index: 1, disp: 0x20 },
        ];
        assert_eq!(
            desc_sites_lines(&stores),
            "0x4f6e262 2 1 0\n0x4f6e257 8 1 32\n"
        );
        // The known build's own map, if this machine's checkout has one, is exactly its stores.
        let map = baremetal_game::KNOWN_BUILDS[0].descriptor_sites.expect("the build has a site map");
        assert_eq!(
            desc_sites_lines(map.stores).lines().count(),
            map.stores.len()
        );
        assert!(desc_sites_lines(map.stores).lines().all(|l| l.split_whitespace().count() == 4));
    }
}
