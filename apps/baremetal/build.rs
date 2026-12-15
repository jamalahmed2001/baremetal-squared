mod build_git;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_git.rs");
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    for path in build_git::watch_paths(&manifest_dir) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!(
        "cargo:rustc-env=BAREMETAL_GIT_COMMIT={}",
        build_git::short_commit(&manifest_dir)
    );
    println!(
        "cargo:rustc-env=BAREMETAL_GIT_BRANCH={}",
        build_git::branch(&manifest_dir)
    );

    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "macos" {
        println!("cargo:rerun-if-changed=src/startup_loading.m");
        cc::Build::new().file("src/startup_loading.m").flag("-fobjc-arc").compile("startup_loading");
        println!("cargo:rerun-if-changed=src/stats_hud.m");
        cc::Build::new().file("src/stats_hud.m").flag("-fobjc-arc").compile("stats_hud");
        println!("cargo:rerun-if-changed=src/launcher_settings.m");
        cc::Build::new()
            .file("src/launcher_settings.m")
            .define("BAREMETAL_EMBEDDED_SETTINGS", None)
            .flag("-fobjc-arc")
            .compile("launcher_settings");
        println!("cargo:rerun-if-changed=src/console_gpu.m");
        cc::Build::new().file("src/console_gpu.m").flag("-fobjc-arc").compile("console_gpu");
        for framework in ["GameController", "IOKit", "ImageIO", "Metal", "UniformTypeIdentifiers"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
}
