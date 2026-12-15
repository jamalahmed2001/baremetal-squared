use std::path::Path;

use anyhow::Result;

use crate::{Console, Unimplemented};

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    list_imports: bool,
    console: Console,
    title_args: &[String],
    headless: bool,
) -> Result<u32> {
    crate::native_run::run(
        exe,
        unimplemented,
        strict,
        execute,
        list_imports,
        console,
        title_args,
        headless,
    )
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn run(
    _: &Path,
    _: Unimplemented,
    _: bool,
    _: bool,
    _: bool,
    _: Console,
    _: &[String],
    _: bool,
) -> Result<u32> {
    anyhow::bail!("running titles requires macOS (native host)")
}
