//! The executable to lift for the arm64 host: a copy of the title's with the load-time patches the
//! host writes into the mapped image applied to its bytes (the hang watchdog and
//! `resolution::apply_asked`: settings' output size, the back buffer pool's check, the upscaler
//! picker and render scale, the frame delta clamp (`frame_delta`), as the `BAREMETAL_*` switches ask,
//! exactly as a run would).
//!
//! The arm64 host maps the original image and writes the same patches into it, but the recompiled
//! code was compiled from the file, so they never run there: without this, the lifted title picks its
//! own upscaler path (FidelityFX FSR4, about 29 compute passes a frame at the full internal size), the
//! hang watchdog stays on, and so on. See docs/recompiler.md, "Lifting what the title runs".
//!
//! `cargo run --release -p baremetal --example lift_input -- <title.exe> <out.exe>`, with the same
//! switches as the runs that will use the lift (for example `BAREMETAL_UPSCALER=6`). Then lift
//! `<out.exe>` with `lift-split ... --known <out.exe>.known`: the tool writes that file, listing the
//! picker's RVA when it patched it (see below). The output is game data: it stays outside the
//! repository, and the tool refuses a path inside it.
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
