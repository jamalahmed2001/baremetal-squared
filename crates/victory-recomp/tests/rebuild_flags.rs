//! rebuild-lift-units.sh defaults stay correctness-safe; mcpu/LTO/PGO are opt-in.

#[test]
fn rebuild_lift_units_self_test() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root");
    let script = root.join("tools/macos/rebuild-lift-units.sh");
    let body = std::fs::read_to_string(&script).unwrap_or_else(|e| panic!("read {script:?}: {e}"));
    for needle in [
        "-ffp-contract=off",
        "-mllvm -disable-machine-sink",
        "-mllvm -enable-misched=false",
        "-DRT_TSO",
        "MCPU:-apple-m1",
        "VICTORY_LIFT_MCPU",
        "VICTORY_LIFT_LTO",
        "VICTORY_LIFT_PGO",
        "unset SAMPLE_N",
        "--sample",
        "restoring RT_HEADER",
        "rt_vec.h",
        "install_name",
        "otool -D",
    ] {
        assert!(
            body.contains(needle),
            "rebuild-lift-units.sh must contain {needle:?}"
        );
    }
    assert!(
        !body.contains("SAMPLE_N=${SAMPLE_N"),
        "rebuild-lift-units.sh must not read ambient SAMPLE_N from the environment"
    );
    let status = std::process::Command::new(&script)
        .arg("--self-test")
        .env("SAMPLE_N", "999")
        .status()
        .expect("spawn rebuild-lift-units.sh");
    assert!(status.success(), "rebuild-lift-units.sh --self-test failed");
}
