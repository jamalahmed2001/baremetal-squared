//! Where the user's files live.
//!
//! Resolution order for each value: environment variable, then the config
//! file (`BAREMETAL_CONFIG`, else `./baremetal.toml`), then the default.
//! See `baremetal.example.toml` at the repository root.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title.
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data. Always outside the repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep (persistent local storage). Never
    /// inside the cache, which may be deleted at any time.
    pub data_dir: PathBuf,
    /// Other titles used to exercise platform-level code.
    pub test_titles: Vec<PathBuf>,
    /// The user's copy of AMD FidelityFX for PC (the folder with its
    /// upscaler DLL), which replaces a title's console build.
    pub fidelityfx_dir: Option<PathBuf>,
    /// The config file that was read, if any.
    pub source: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
    fidelityfx_dir: Option<PathBuf>,
}

impl Config {
    /// Loads configuration from the environment and the config file.
    pub fn load() -> Result<Self> {
        let explicit = explicit_config_path(|k| std::env::var_os(k));
        let path = explicit
            .clone()
            .unwrap_or_else(|| PathBuf::from("baremetal.toml"));
        let file = if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            Some((path, text))
        } else if let Some(p) = explicit {
            anyhow::bail!(
                "BAREMETAL_CONFIG points at {}, which does not exist",
                p.display()
            );
        } else {
            None
        };
        let (source, parsed) = match file {
            Some((path, text)) => {
                let parsed: FileConfig =
                    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
                (Some(path), parsed)
            }
            None => (None, FileConfig::default()),
        };
        Self::resolve(parsed.paths, source, |k| std::env::var_os(k))
    }

    fn resolve(
        file: FilePaths,
        source: Option<PathBuf>,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let env_path = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let test_titles = match env(crate::switches::TEST_TITLES.name) {
            Some(v) if !v.is_empty() => std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect(),
            _ => file.test_titles,
        };
        let cache_dir = env_path(crate::switches::CACHE_DIR.name)
            .or(file.cache_dir)
            .map_or_else(|| default_dir("cache"), Ok)?;
        let data_dir = env_path(crate::switches::DATA_DIR.name)
            .or(file.data_dir)
            .map_or_else(|| default_dir("data"), Ok)?;
        Ok(Config {
            game_dir: env_path(crate::switches::GAME_DIR.name).or(file.game_dir),
            cache_dir,
            data_dir,
            test_titles,
            fidelityfx_dir: file.fidelityfx_dir,
            source,
        })
    }

    /// The game directory, or a helpful error if it is not configured.
    pub fn require_game_dir(&self) -> Result<&Path> {
        self.game_dir.as_deref().context(
            "no game directory configured: set BAREMETAL_GAME_DIR or [paths].game_dir in \
             baremetal.toml (see baremetal.example.toml)",
        )
    }

    /// Returns `<cache>/<sub>`, creating it, after checking the asset policy.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking the asset policy.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

/// The config file explicitly named by the environment, if any. An empty
/// `BAREMETAL_CONFIG` means unset, like the other path variables.
fn explicit_config_path(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    env(crate::switches::CONFIG.name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// `%LOCALAPPDATA%/baremetal/<name>` (elsewhere the XDG or home cache).
fn default_dir(name: &str) -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("cannot determine a user directory; set BAREMETAL_CACHE_DIR and BAREMETAL_DATA_DIR")?;
    let dir = base.join("baremetal");
    // The project was called victory: its folder (saves, caches) is moved over once.
    if !dir.exists() && base.join("victory").is_dir() {
        let _ = std::fs::rename(base.join("victory"), &dir);
    }
    Ok(dir.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn environment_overrides_file() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            cache_dir: Some("cache-from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == crate::switches::GAME_DIR.name).then(|| OsString::from("from-env"));
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-env"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache-from-file"));
    }

    #[test]
    fn empty_env_values_are_ignored() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == crate::switches::GAME_DIR.name).then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-file"));
    }

    #[test]
    fn empty_test_titles_env_is_ignored() {
        let file = FilePaths {
            test_titles: vec!["from-file".into()],
            ..Default::default()
        };
        let env = |k: &str| (k == crate::switches::TEST_TITLES.name).then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.test_titles, vec![PathBuf::from("from-file")]);
    }

    #[test]
    fn test_titles_env_splits_paths() {
        let value = std::env::join_paths(["first", "second"]).unwrap();
        let file = FilePaths::default();
        let env = |k: &str| (k == crate::switches::TEST_TITLES.name).then(|| value.clone());
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    #[test]
    fn empty_config_env_is_ignored() {
        let empty = |k: &str| (k == crate::switches::CONFIG.name).then(OsString::new);
        assert_eq!(explicit_config_path(empty), None);
        let set = |k: &str| (k == crate::switches::CONFIG.name).then(|| OsString::from("custom.toml"));
        assert_eq!(
            explicit_config_path(set),
            Some(PathBuf::from("custom.toml"))
        );
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../../baremetal.example.toml");
        let parsed: FileConfig = toml::from_str(text).unwrap();
        assert!(parsed.paths.game_dir.is_some());
    }

    #[test]
    fn cache_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        let cfg = Config {
            cache_dir: inside,
            ..Default::default()
        };
        assert!(cfg.cache_subdir("x").is_err());
    }

    #[test]
    fn data_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let cfg = Config {
            data_dir: inside,
            ..Default::default()
        };
        assert!(cfg.data_subdir("x").is_err());
    }

    /// With no environment variable, each value comes from the file, and
    /// the dirs fall back to the default under the user's data root.
    #[test]
    fn file_values_are_used_and_dirs_default() {
        let file = FilePaths {
            game_dir: Some("game".into()),
            cache_dir: Some("cache".into()),
            data_dir: Some("data".into()),
            fidelityfx_dir: Some("ffx".into()),
            test_titles: vec!["t".into()],
        };
        let cfg = Config::resolve(file, None, |_| None).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("game"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache"));
        assert_eq!(cfg.data_dir, PathBuf::from("data"));
        assert_eq!(cfg.fidelityfx_dir.unwrap(), PathBuf::from("ffx"));
        assert_eq!(cfg.test_titles, vec![PathBuf::from("t")]);

        let cfg = Config::resolve(FilePaths::default(), None, |_| None).unwrap();
        assert!(cfg.game_dir.is_none());
        assert!(cfg.fidelityfx_dir.is_none());
        assert!(cfg.test_titles.is_empty());
        assert!(
            cfg.cache_dir.ends_with(Path::new("baremetal").join("cache")),
            "{:?}",
            cfg.cache_dir
        );
        assert!(
            cfg.data_dir.ends_with(Path::new("baremetal").join("data")),
            "{:?}",
            cfg.data_dir
        );
    }

    /// An empty entry in `BAREMETAL_TEST_TITLES` is dropped, not kept as "".
    #[test]
    fn test_titles_env_drops_empty_entries() {
        let value = std::env::join_paths(["first", "", "second"]).unwrap();
        let env = |k: &str| (k == crate::switches::TEST_TITLES.name).then(|| value.clone());
        let cfg = Config::resolve(FilePaths::default(), None, env).unwrap();
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    /// The config file rejects unknown fields, at any level, and malformed
    /// TOML fails to parse.
    #[test]
    fn unknown_fields_and_bad_toml_are_refused() {
        assert!(toml::from_str::<FileConfig>("[paths]\ngame_dir = 'x'\nextra = 1").is_err());
        assert!(toml::from_str::<FileConfig>("[other]\nx = 1").is_err());
        assert!(toml::from_str::<FileConfig>("not toml at all = [").is_err());
        // Every documented key parses.
        let parsed: FileConfig = toml::from_str(
            "[paths]\ngame_dir = 'g'\ncache_dir = 'c'\ndata_dir = 'd'\nfidelityfx_dir = 'f'\ntest_titles = ['t']",
        )
        .unwrap();
        assert_eq!(parsed.paths.game_dir, Some(PathBuf::from("g")));
        assert_eq!(parsed.paths.cache_dir, Some(PathBuf::from("c")));
        assert_eq!(parsed.paths.data_dir, Some(PathBuf::from("d")));
        assert_eq!(parsed.paths.fidelityfx_dir, Some(PathBuf::from("f")));
        assert_eq!(parsed.paths.test_titles, vec![PathBuf::from("t")]);
    }

    /// An unconfigured game directory fails with the pointing message.
    #[test]
    fn require_game_dir_names_the_fix() {
        let cfg = Config::default();
        let err = cfg.require_game_dir().unwrap_err().to_string();
        assert!(err.contains("no game directory configured"), "{err}");
        assert!(err.contains(crate::switches::GAME_DIR.name), "{err}");
        let cfg = Config {
            game_dir: Some("g".into()),
            ..Default::default()
        };
        assert_eq!(cfg.require_game_dir().unwrap(), Path::new("g"));
    }
}
