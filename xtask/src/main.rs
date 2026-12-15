//! Repository maintenance. Run with `cargo xtask <command>`.

mod picture;
mod policy;
mod switches;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Enforce the asset policy: the repository holds only small text files
    /// we wrote. Checks tracked and untracked-but-not-ignored files.
    Policy {
        /// Check only what is staged for commit (used by the pre-commit hook).
        #[arg(long)]
        staged: bool,
    },
    /// Point git at .githooks/ so every commit runs the policy check.
    InstallHooks,
    /// Compare two folders of target dumps frame by frame (tools/picture/README.md, #59).
    /// Prints a line per frame and exits non-zero when a frame is flagged.
    PictureDiff {
        /// The approved frames.
        reference: PathBuf,
        /// The frames of the run under test.
        candidate: PathBuf,
        /// Flag a frame whose SSIM (0 to 1) is below this.
        #[arg(long, default_value_t = 0.8)]
        min_ssim: f64,
        /// Flag a frame whose largest change of a channel's mean (0 to 1) is above this.
        #[arg(long, default_value_t = 0.1)]
        max_shift: f64,
        /// Report frames dumped on one side only without flagging them.
        #[arg(long)]
        allow_missing: bool,
    },
    /// Write docs/switches.md from the switch registry (crates/baremetal-core/src/switches).
    Switches {
        /// Instead, check that the page, the code and the docs agree with the registry; fails on
        /// any disagreement (#22).
        #[arg(long)]
        check: bool,
        /// With --check, also list every line that names a switch as a string.
        #[arg(long)]
        verbose: bool,
        /// Instead, print the default-on seeded switches, one BAREMETAL_* name per line.
        #[arg(long, conflicts_with_all = ["check", "verbose"])]
        seeded: bool,
    },
}

fn main() -> Result<()> {
    let root = workspace_root();
    match Cli::parse().command {
        Cmd::Policy { staged } => policy::run(&root, staged),
        Cmd::Switches { seeded: true, .. } => switches::seeded(),
        Cmd::Switches { check: false, .. } => switches::write(&root),
        Cmd::Switches { check: true, verbose, .. } => switches::check(&root, verbose),
        Cmd::PictureDiff { reference, candidate, min_ssim, max_shift, allow_missing } => {
            let limits = picture::Limits { min_ssim, max_shift, allow_missing };
            if picture::run(&reference, &candidate, &limits)? > 0 {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::InstallHooks => {
            let status = Command::new("git")
                .args(["config", "core.hooksPath", ".githooks"])
                .current_dir(&root)
                .status()
                .context("running git")?;
            anyhow::ensure!(
                status.success(),
                "git config failed (is this a git repository?)"
            );
            println!("hooks installed: commits now run `cargo xtask policy --staged`");
            Ok(())
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace")
        .into()
}
