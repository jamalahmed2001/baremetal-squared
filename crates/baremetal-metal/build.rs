//! Compile the Metal 4 Objective-C shim on macOS (`src/mtl4_shim.m`).

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    println!("cargo:rerun-if-changed=src/mtl4_shim.m");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");

    cc::Build::new()
        .file("src/mtl4_shim.m")
        .flag("-ObjC")
        .flag("-fobjc-arc")
        .flag("-fmodules")
        .compile("baremetal_mtl4_shim");
}
