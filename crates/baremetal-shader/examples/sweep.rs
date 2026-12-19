//! Translates every shader container of a folder as the native host does, one line each:
//! `cargo run --release -p baremetal-shader --example sweep -- <folder> [-j N] [--list FILE] [--sample N] [--show] [--timeout SECONDS] [--cache DIR | --no-cache] > sweep.tsv`.
//! Each distinct container is translated once, the slowest first, and results are kept in a cache
//! outside the repo (`~/.cache/baremetal-sweep-cache`), keyed on the container, the translator's
//! `SOURCE_HASH`, this file, the options and the `BAREMETAL_*` switches.
//! `BAREMETAL_PAIRED_WAVES=0` sweeps without lockstep's paired retry, as the native host translates with it.
//! A line is `<file> \t ok|refused|panic|timeout|missing \t <output fingerprint or reason> \t <ms>`;
//! `tools/corpus/compare.sh` tallies one sweep or compares two (docs/native-host.md, "Sweeping a
//! shader corpus"). The folder holds game data: keep it and `--show` output outside the repo.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use baremetal_shader::ShaderError;
use baremetal_shader::emit::{HostShader, Options, translate_with};

const USAGE: &str = "usage: sweep <folder> [-j N] [--list FILE] [--sample N] [--show] [--timeout SECONDS] [--cache DIR | --no-cache] [--no-if-convert] [--no-sync-loops] [--no-comm-waves]";

fn main() {
    let usage = || -> ! {
        eprintln!("{USAGE}");
        std::process::exit(2)
    };
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next().filter(|a| !a.starts_with('-')) else { usage() };
    let (mut jobs, mut list, mut show, mut limit, mut sample) = (4usize, None, false, 120u64, 0u64);
    let mut cache_dir = std::env::var_os("HOME").map(|h| Path::new(&h).join(".cache/baremetal-sweep-cache"));
    let mut options = Options { wave32_host: true, zero_copy_memory: true, ..Default::default() };
    // BAREMETAL_PAIRED_WAVES as the game reads it (`native::shaders::paired_waves`): on unless 0.
    options.paired_waves = std::env::var("BAREMETAL_PAIRED_WAVES").ok().is_none_or(|v| v.trim() != "0");
    // BAREMETAL_BARRIER_FENCE as the game reads it (`native::shaders::barrier_fence`).
    options.barrier_fence = baremetal_shader::emit::BarrierFence::from_switch(std::env::var("BAREMETAL_BARRIER_FENCE").ok().as_deref())
        .unwrap_or_else(|e| panic!("BAREMETAL_BARRIER_FENCE: {e}"));
    options.bvh_no_hit = !baremetal_core::switches::BVH_BUILDER.on();
    options.hw_rt = matches!(
        std::env::var("BAREMETAL_HW_RT").ok().as_deref(),
        Some("1") | Some("safe") | Some("2") | Some("vrt1") | Some("3")
    );
    options.particle_local_waves = baremetal_core::switches::SHADER_PARTICLE_LOCAL_WAVES.on();
    options.shadow_occlusion = baremetal_core::switches::SHADER_SHADOW_OCCLUSION.on();
    options.lds_bounds = baremetal_core::switches::LDS_BOUNDS.on();
    options.native_f16 = baremetal_core::switches::NATIVE_F16.on();
    options.rcp_fast = matches!(
        std::env::var("BAREMETAL_RCP_FAST").ok().as_deref().map(str::trim),
        Some("1" | "on")
    );
    while let Some(a) = args.next() {
        let mut number = || args.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or_else(|| usage());
        match a.as_str() {
            "-j" => jobs = number() as usize,
            // The files to translate, one name a line, instead of every `.bin` of the folder.
            "--list" => list = Some(args.next().unwrap_or_else(|| usage())),
            // The translation's host-side description (root parameters, flags), not its fingerprint.
            "--show" => show = true,
            // Seconds one shader may take: past that its line says "timeout" and the sweep goes on.
            "--timeout" => limit = number(),
            // Also sweep a fixed one in N of the folder's files (chosen by name, the same in every tree).
            "--sample" => sample = number(),
            "--cache" => cache_dir = Some(args.next().unwrap_or_else(|| usage()).into()),
            "--no-cache" => cache_dir = None,
            "--no-if-convert" => options.no_if_convert = true,
            "--no-sync-loops" => options.no_sync_loops = true,
            "--no-comm-waves" => options.no_comm_waves = true,
            _ => usage(),
        }
    }
    let folder = || -> Vec<String> {
        std::fs::read_dir(&dir)
            .expect("the folder of containers")
            .map(|e| e.expect("a folder entry").file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".bin"))
            .collect()
    };
    let mut names: Vec<String> = match list {
        Some(f) => std::fs::read_to_string(f).expect("the list file").lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect(),
        None if sample > 0 => Vec::new(),
        None => folder(),
    };
    if sample > 0 {
        names.extend(folder().into_iter().filter(|n| in_sample(n, sample)));
    }
    names.sort();
    names.dedup();
    // A translation that panics is a line of the sweep, not a message for each on stderr.
    std::panic::set_hook(Box::new(|_| {}));
    // `--show` lines are not what the cache holds.
    let cache = cache_dir.filter(|_| !show).map(|dir| Cache { dir, key: cache_key(baremetal_shader::SOURCE_HASH, &options, std::env::vars()) });
    let began = Instant::now();
    // The native host's options (`baremetal-gpu`, `native::shaders::translate`).
    let (lines, n) = run(&dir, names, jobs, Duration::from_secs(limit), show, cache.as_ref(), move |c| translate_with(c, options));
    let from = cache.as_ref().map(|c| format!(" ({})", c.results_file().display())).unwrap_or_default();
    eprintln!("sweep: {} distinct containers, {} from the cache{from}, {} translated in {:.1} s", n.distinct, n.cached, n.translated, began.elapsed().as_secs_f64());
    let mut text = String::new();
    let mut counts = std::collections::BTreeMap::new();
    for l in &lines {
        *counts.entry(l.split('\t').nth(1).unwrap_or_default()).or_insert(0usize) += 1;
        text.push_str(l);
        text.push('\n');
    }
    use std::io::Write;
    std::io::stdout().write_all(text.as_bytes()).expect("writable output");
    eprintln!("sweep: {} shaders:{}", lines.len(), counts.iter().map(|(k, v)| format!(" {k} {v}")).collect::<String>());
    // Not a return: a translation given up on may still be running.
    std::process::exit(0);
}

/// Whether `name` is in the fixed one-in-`n` sample (`--sample`): by a hash of the name alone, so
/// two trees sample the same files and their sweeps compare.
fn in_sample(name: &str, n: u64) -> bool {
    let mut k = std::collections::hash_map::DefaultHasher::new();
    name.hash(&mut k);
    k.finish().is_multiple_of(n.max(1))
}

/// What a container's result depends on besides its bytes: the translator (`SOURCE_HASH`, which
/// covers the compiler too), this file (the fingerprint and the line), the options, the loop limit
/// and every `BAREMETAL_*` variable (the translator reads several, `emit::TRANSLATION_SWITCHES`).
fn cache_key(source: &str, options: &Options, env: impl Iterator<Item = (String, String)>) -> String {
    let mut k = std::collections::hash_map::DefaultHasher::new();
    include_str!("sweep.rs").hash(&mut k);
    format!("{options:?}").hash(&mut k);
    baremetal_shader::emit::loop_limit().hash(&mut k);
    let mut env: Vec<_> = env.filter(|(name, _)| name.starts_with("BAREMETAL_")).collect();
    env.sort();
    env.hash(&mut k);
    format!("{source}-{:016x}", k.finish())
}

/// A container's identity in the cache: a hash of its bytes.
/// shortcut: 64 bits, a collision among ~10^5 containers is ~10^-9 likely; widen if corpora grow a thousandfold.
fn content(bytes: &[u8]) -> String {
    let mut k = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut k);
    format!("{:016x}", k.finish())
}

/// Results of earlier sweeps, outside the repo: `<key>.tsv` holds `<content> \t <status> \t <fingerprint or
/// reason> \t <ms>` for one key, `times.tsv` the last time each container took under any key (the
/// order of the next sweep). Only the newest `KEEP` result files stay.
struct Cache {
    dir: PathBuf,
    key: String,
}

const KEEP: usize = 32;

impl Cache {
    fn results_file(&self) -> PathBuf {
        self.dir.join(format!("{}.tsv", self.key))
    }

    /// First field of each line to the rest; nothing for a file not there or a line cut short.
    fn read(path: &Path) -> HashMap<String, String> {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        text.lines().filter_map(|l| l.split_once('\t')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    /// `map` added to what the file holds now (a sweep beside this one may have written since),
    /// written whole and renamed into place: a reader never sees half a file, and two sweeps
    /// writing at once lose entries at worst (a miss later).
    fn write(path: &Path, map: &HashMap<String, String>) {
        let mut all = Cache::read(path);
        all.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
        let mut text: Vec<String> = all.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect();
        text.sort();
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        if std::fs::create_dir_all(path.parent().unwrap_or(path)).is_ok() && std::fs::write(&tmp, text.concat()).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    /// Drops all but the `KEEP` result files written last (each sweep rewrites its own).
    fn prune(&self) {
        let Ok(entries) = std::fs::read_dir(&self.dir) else { return };
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "tsv") && p.file_name().is_some_and(|n| n != "times.tsv"))
            .filter_map(|p| Some((p.metadata().ok()?.modified().ok()?, p)))
            .collect();
        files.sort_by_key(|f| std::cmp::Reverse(f.0));
        for (_, p) in files.into_iter().skip(KEEP) {
            let _ = std::fs::remove_file(p);
        }
    }
}

struct Counts {
    distinct: usize,
    cached: usize,
    translated: usize,
}

/// One line for each of `names` (files of `dir`), in that order, as `sweep` gives them: each
/// distinct container translated once, the slowest first, and what `cache` already holds not at all.
fn run<F>(dir: &str, names: Vec<String>, jobs: usize, limit: Duration, show: bool, cache: Option<&Cache>, translate: F) -> (Vec<String>, Counts)
where
    F: Fn(&[u8]) -> Result<HostShader, ShaderError> + Send + Sync + 'static,
{
    // Each container's content hash, read on `jobs` threads; none for a file that cannot be read
    // (the sweep reads it again and says why).
    let chunk = names.len().div_ceil(jobs.max(1)).max(1);
    let contents: Vec<Option<String>> = std::thread::scope(|s| {
        let parts: Vec<_> = names.chunks(chunk).map(|part| s.spawn(move || part.iter().map(|n| std::fs::read(Path::new(dir).join(n)).ok().map(|b| content(&b))).collect::<Vec<_>>())).collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    });
    let (mut known, mut times) = cache.map(|c| (Cache::read(&c.results_file()), Cache::read(&c.dir.join("times.tsv")))).unwrap_or_default();
    // The file translated for each container not in the cache: its first name.
    let mut first: HashMap<&str, usize> = HashMap::new();
    let mut todo = Vec::new();
    for (i, c) in contents.iter().enumerate() {
        match c {
            Some(c) if known.contains_key(c) => {}
            Some(c) => {
                first.entry(c.as_str()).or_insert_with(|| {
                    todo.push(i);
                    i
                });
            }
            None => todo.push(i),
        }
    }
    let distinct = contents.iter().flatten().collect::<std::collections::HashSet<_>>().len() + contents.iter().filter(|c| c.is_none()).count();
    // Longest first, by the last time known; a container never timed before all.
    let last = |i: &usize| contents[*i].as_ref().and_then(|c| times.get(c)).and_then(|t| t.parse::<u64>().ok());
    todo.sort_by_key(|i| std::cmp::Reverse(last(i).unwrap_or(u64::MAX)));
    let lines = sweep(dir.to_string(), todo.iter().map(|&i| names[i].clone()).collect(), jobs, limit, show, translate);
    // What each translated file gave, without its name: the same for every file of its content.
    let fresh: HashMap<usize, String> = todo.iter().zip(&lines).map(|(&i, l)| (i, l.split_once('\t').map_or("", |(_, r)| r).to_string())).collect();
    let out = names
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let rest = match &contents[i] {
                Some(c) => known.get(c).unwrap_or_else(|| &fresh[&first[c.as_str()]]),
                None => &fresh[&i],
            };
            format!("{n}\t{rest}")
        })
        .collect();
    let counts = Counts { distinct, cached: contents.iter().flatten().filter(|c| known.contains_key(*c)).count(), translated: todo.len() };
    if let Some(cache) = cache {
        for &i in &todo {
            let (Some(c), rest) = (&contents[i], &fresh[&i]) else { continue };
            times.insert(c.clone(), rest.rsplit('\t').next().unwrap_or("0").to_string());
            // A timeout depends on the machine's load and a missing file on the folder: swept again.
            if ["ok\t", "refused\t", "panic\t"].iter().any(|s| rest.starts_with(s)) {
                known.insert(c.clone(), rest.clone());
            }
        }
        Cache::write(&cache.results_file(), &known);
        Cache::write(&cache.dir.join("times.tsv"), &times);
        cache.prune();
    }
    (out, counts)
}

struct State<F> {
    dir: String,
    names: Vec<String>,
    show: bool,
    translate: F,
    next: AtomicUsize,
    out: Vec<Mutex<Option<String>>>,
    /// Milliseconds since `began` plus one, when a worker took the shader; 0 before.
    started: Vec<AtomicU64>,
    /// Given up on: the worker that still holds it ends when it returns.
    left: Vec<AtomicBool>,
    began: Instant,
}

/// One line for each of `names` (files of `dir`), in that order, translated on `jobs` threads.
fn sweep<F>(dir: String, names: Vec<String>, jobs: usize, limit: Duration, show: bool, translate: F) -> Vec<String>
where
    F: Fn(&[u8]) -> Result<HostShader, ShaderError> + Send + Sync + 'static,
{
    let n = names.len();
    let st = Arc::new(State {
        dir,
        names,
        show,
        translate,
        next: AtomicUsize::new(0),
        out: (0..n).map(|_| Mutex::new(None)).collect(),
        started: (0..n).map(|_| AtomicU64::new(0)).collect(),
        left: (0..n).map(|_| AtomicBool::new(false)).collect(),
        began: Instant::now(),
    });
    for _ in 0..jobs.max(1) {
        let st = st.clone();
        std::thread::spawn(move || work(&st));
    }
    // A shader that takes longer than the limit is given up on (its thread is left running and a
    // new one takes its place), so one endless translation does not hold the sweep.
    let limit = limit.as_millis() as u64;
    loop {
        let now = st.began.elapsed().as_millis() as u64;
        let mut open = 0;
        for i in 0..n {
            let mut slot = st.out[i].lock().unwrap();
            if slot.is_some() {
                continue;
            }
            open += 1;
            let at = st.started[i].load(Ordering::Relaxed);
            if at != 0 && now.saturating_sub(at - 1) > limit {
                *slot = Some(format!("{}\ttimeout\tno result after {} s\t{limit}", st.names[i], limit / 1000));
                st.left[i].store(true, Ordering::Relaxed);
                open -= 1;
                let st = st.clone();
                std::thread::spawn(move || work(&st));
            }
        }
        if open == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    st.out.iter().map(|slot| slot.lock().unwrap().clone().unwrap_or_default()).collect()
}

/// What two sweeps compare: a hash of the DXIL and of everything else the host is told about the
/// shader (the `Debug` form of the other fields). Unchanged since the first sweeps posted, so
/// fingerprints of one toolchain stay comparable; a new `HostShader` field changes every one.
fn fingerprint(mut h: HostShader) -> (u64, String) {
    let mut k = std::collections::hash_map::DefaultHasher::new();
    std::mem::take(&mut h.dxil).hash(&mut k);
    let rest = format!("{h:?}");
    rest.hash(&mut k);
    (k.finish(), rest)
}

fn work<F: Fn(&[u8]) -> Result<HostShader, ShaderError>>(st: &State<F>) {
    loop {
        let i = st.next.fetch_add(1, Ordering::Relaxed);
        let Some(name) = st.names.get(i) else { break };
        st.started[i].store(st.began.elapsed().as_millis() as u64 + 1, Ordering::Relaxed);
        let clean = |s: String| s.replace(['\t', '\n', '\r'], " ");
        let line = match std::fs::read(std::path::Path::new(&st.dir).join(name)) {
            Err(e) => format!("{name}\tmissing\t{}\t0", clean(e.to_string())),
            Ok(bytes) => {
                let began = Instant::now();
                let r = catch_unwind(AssertUnwindSafe(|| (st.translate)(&bytes)));
                let ms = began.elapsed().as_millis();
                match r {
                    Ok(Ok(h)) => {
                        let (hash, rest) = fingerprint(h);
                        if st.show { format!("{name}\tok\t{}\t{ms}", clean(rest)) } else { format!("{name}\tok\t{hash:016x}\t{ms}") }
                    }
                    Ok(Err(e)) => format!("{name}\trefused\t{}\t{ms}", clean(e.to_string())),
                    Err(p) => {
                        let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                        format!("{name}\tpanic\t{}\t{ms}", clean(m))
                    }
                }
            }
        };
        let mut slot = st.out[i].lock().unwrap();
        if slot.is_none() {
            *slot = Some(line);
        }
        drop(slot);
        if st.left[i].load(Ordering::Relaxed) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baremetal_shader::HwStage;

    /// A guessed pixel container around a program made up for these tests.
    fn pixel(colour: u32) -> Vec<u8> {
        let code = [
            0x7E00_0280 | colour, // v_mov_b32_e32 v0, <colour>
            0xF800_180F,          // exp mrt0 v0, v0, v0, v0 done vm
            0x0000_0000,
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        baremetal_shader::emit::graphics::container(HwStage::Ps, &code, &[0u8; 0x10]).unwrap()
    }

    /// A folder of its own under the system's temporary one, holding `files`.
    fn folder(test: &str, files: &[(&str, &[u8])]) -> String {
        let dir = std::env::temp_dir().join(format!("baremetal-sweep-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in files {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        dir.to_string_lossy().into_owned()
    }

    fn host(c: &[u8]) -> Result<HostShader, ShaderError> {
        translate_with(c, Options { wave32_host: true, zero_copy_memory: true, ..Default::default() })
    }

    fn fields(line: &str) -> Vec<&str> {
        line.split('\t').collect()
    }

    #[test]
    fn each_container_gets_a_line_in_the_order_asked() {
        let (one, two) = (pixel(1), pixel(2));
        let dir = folder("lines", &[("pixel_0000000000000001.bin", &one), ("pixel_0000000000000002.bin", &two), ("vertex_0000000000000003.bin", b"not a container")]);
        let names = ["pixel_0000000000000001.bin", "pixel_0000000000000002.bin", "vertex_0000000000000003.bin", "vertex_0000000000000004.bin"];
        let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        let lines = sweep(dir.clone(), names.clone(), 3, Duration::from_secs(120), false, host);
        assert_eq!(lines.len(), 4);
        for (l, n) in lines.iter().zip(&names) {
            assert_eq!(fields(l).len(), 4, "{l}");
            assert_eq!(fields(l)[0], n);
        }
        // Translated: a fingerprint of 16 hex digits, another for another program.
        let (a, b) = (fields(&lines[0]), fields(&lines[1]));
        assert_eq!((a[1], b[1]), ("ok", "ok"));
        assert!(a[2].len() == 16 && a[2].chars().all(|c| c.is_ascii_hexdigit()), "{}", lines[0]);
        assert_ne!(a[2], b[2]);
        // Refused: the translator's own words. A file that is not there says so and costs nothing.
        assert_eq!(fields(&lines[2])[1..3], ["refused", "not a DXBC container"]);
        assert_eq!((fields(&lines[3])[1], fields(&lines[3])[3]), ("missing", "0"));
        // A sweep of the same build gives the same lines again, but for the times.
        let again = sweep(dir.clone(), names, 1, Duration::from_secs(120), false, host);
        let untimed = |ls: &[String]| ls.iter().map(|l| fields(l)[..3].join("\t")).collect::<Vec<_>>();
        assert_eq!(untimed(&lines), untimed(&again));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn show_prints_the_host_side_description_in_one_field() {
        let one = pixel(1);
        let dir = folder("show", &[("pixel_0000000000000001.bin", &one)]);
        let lines = sweep(dir.clone(), vec!["pixel_0000000000000001.bin".into()], 1, Duration::from_secs(120), true, host);
        let f = fields(&lines[0]);
        assert_eq!((f.len(), f[1]), (4, "ok"));
        assert!(f[2].starts_with("HostShader { stage: Ps, dxil: [], "), "{}", f[2]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_fingerprint_covers_the_dxil_and_what_the_host_is_told() {
        let h = host(&pixel(1)).unwrap();
        let print = fingerprint(h.clone()).0;
        assert_eq!(print, fingerprint(h.clone()).0);
        let mut other = h.clone();
        *other.dxil.last_mut().unwrap() ^= 1;
        assert_ne!(print, fingerprint(other).0);
        let mut other = h.clone();
        other.memory = !other.memory;
        assert_ne!(print, fingerprint(other).0);
        // The definition, on its own: the DXIL as a byte vector, then the rest's `Debug` text, in
        // std's default hasher. Sweeps already posted were made with it, so it must not move.
        let mut k = std::collections::hash_map::DefaultHasher::new();
        h.dxil.hash(&mut k);
        format!("{:?}", HostShader { dxil: Vec::new(), ..h.clone() }).hash(&mut k);
        assert_eq!(print, k.finish());
        let mut k = std::collections::hash_map::DefaultHasher::new();
        vec![1u8, 2, 3].hash(&mut k);
        "rest".to_string().hash(&mut k);
        assert_eq!(k.finish(), PINNED);
    }

    fn untimed(ls: &[String]) -> Vec<String> {
        ls.iter().map(|l| fields(l)[..3].join("\t")).collect()
    }

    #[test]
    fn the_cache_serves_an_unchanged_container_and_misses_after_a_source_change() {
        let (one, two) = (pixel(1), pixel(2));
        let files: [(&str, &[u8]); 4] = [("pixel_01.bin", &one), ("pixel_02.bin", &two), ("pixel_03.bin", &one), ("vertex_04.bin", b"not a container")];
        let dir = folder("cache", &files);
        let names: Vec<String> = ["pixel_01.bin", "pixel_02.bin", "pixel_03.bin", "vertex_04.bin", "vertex_05.bin"].iter().map(|n| n.to_string()).collect();
        let options = Options { wave32_host: true, zero_copy_memory: true, ..Default::default() };
        let cache = Cache { dir: Path::new(&dir).join("cache"), key: cache_key("source one", &options, std::iter::empty()) };
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = |calls: &Arc<AtomicUsize>| {
            let calls = calls.clone();
            move |c: &[u8]| {
                calls.fetch_add(1, Ordering::Relaxed);
                host(c)
            }
        };
        // Cold: each distinct container is translated once (pixel_03 is pixel_01 again), and the
        // lines are those of a plain sweep, each under its own name.
        let (cold, n) = run(&dir, names.clone(), 2, Duration::from_secs(120), false, Some(&cache), counted(&calls));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!((n.distinct, n.cached, n.translated), (4, 0, 4));
        let plain = sweep(dir.clone(), names.clone(), 1, Duration::from_secs(120), false, host);
        assert_eq!(untimed(&cold), untimed(&plain));
        assert_eq!(fields(&cold[2])[..3], ["pixel_03.bin", "ok", fields(&cold[0])[2]]);
        // Warm, unchanged: nothing translated but the missing file, every line as before.
        let (warm, n) = run(&dir, names.clone(), 2, Duration::from_secs(120), false, Some(&cache), counted(&calls));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!((n.cached, n.translated), (4, 1));
        assert_eq!(warm, cold);
        // Another translator source: another key, so every container is translated again.
        let other = Cache { dir: cache.dir.clone(), key: cache_key("source two", &options, std::iter::empty()) };
        let (again, _) = run(&dir, names, 2, Duration::from_secs(120), false, Some(&other), counted(&calls));
        assert_eq!(calls.load(Ordering::Relaxed), 6);
        assert_eq!(untimed(&again), untimed(&cold));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_key_follows_the_source_the_options_and_the_switches() {
        let options = Options::default();
        let env = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>().into_iter();
        let key = cache_key("a", &options, env(&[("HOME", "/x")]));
        assert_eq!(key, cache_key("a", &options, env(&[])), "a variable the translator does not read");
        assert_ne!(key, cache_key("b", &options, env(&[])));
        assert_ne!(key, cache_key("a", &Options { no_if_convert: true, ..options }, env(&[])));
        assert_ne!(key, cache_key("a", &options, env(&[("BAREMETAL_DEBUG_PS_RED", "1")])));
    }

    #[test]
    fn the_slowest_container_known_starts_first() {
        let (one, two, three) = (pixel(1), pixel(2), pixel(3));
        let dir = folder("order", &[("pixel_01.bin", &one), ("pixel_02.bin", &two), ("pixel_03.bin", &three)]);
        let cache = Cache { dir: Path::new(&dir).join("cache"), key: "k".into() };
        let times = HashMap::from([(content(&three), "500".to_string()), (content(&one), "10".to_string())]);
        Cache::write(&cache.dir.join("times.tsv"), &times);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let names: Vec<String> = ["pixel_01.bin", "pixel_02.bin", "pixel_03.bin"].iter().map(|n| n.to_string()).collect();
        let (lines, _) = run(&dir, names, 1, Duration::from_secs(120), false, Some(&cache), move |c| {
            log.lock().unwrap().push(c.to_vec());
            host(c)
        });
        // Never timed first, then the slowest; the lines stay in the order asked.
        assert_eq!(*seen.lock().unwrap(), [two, three, one]);
        assert_eq!(lines.iter().map(|l| fields(l)[0]).collect::<Vec<_>>(), ["pixel_01.bin", "pixel_02.bin", "pixel_03.bin"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_sample_is_fixed_by_name() {
        let names: Vec<String> = (0..2000).map(|i| format!("pixel_{i:016x}.bin")).collect();
        let picked = names.iter().filter(|n| in_sample(n, 10)).count();
        assert!((100..300).contains(&picked), "{picked}");
        assert_eq!(picked, names.iter().filter(|n| in_sample(n, 10)).count());
        assert!(names.iter().all(|n| in_sample(n, 1)));
    }

    /// `DefaultHasher` over the bytes 1, 2, 3 as a vector and then the string "rest" (Rust 1.98.1).
    /// A toolchain that gives another value gives other fingerprints too: sweeps made before it
    /// compare with none made after, so sweep the base again and put the new value here.
    const PINNED: u64 = 0x9ED0_8042_2937_F2C2;

    #[test]
    fn a_panic_is_a_line_and_the_sweep_goes_on() {
        let dir = folder("panic", &[("compute_0000000000000001.bin", b"panics"), ("compute_0000000000000002.bin", b"refused")]);
        let names = vec!["compute_0000000000000001.bin".to_string(), "compute_0000000000000002.bin".to_string()];
        let lines = sweep(dir.clone(), names, 1, Duration::from_secs(120), false, |c| {
            assert!(c != b"panics", "made up\tfor the test");
            Err(ShaderError::Malformed("made up"))
        });
        assert_eq!(fields(&lines[0])[1..3], ["panic", "made up for the test"]);
        assert_eq!(fields(&lines[1])[1..3], ["refused", "malformed shader: made up"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_translation_past_the_limit_is_given_up_on_and_the_sweep_goes_on() {
        let dir = folder("limit", &[("compute_0000000000000001.bin", b"endless"), ("compute_0000000000000002.bin", b"refused")]);
        let names = vec!["compute_0000000000000001.bin".to_string(), "compute_0000000000000002.bin".to_string()];
        // One worker, and it is stuck in the first shader: the second needs the worker's stand-in.
        let lines = sweep(dir.clone(), names, 1, Duration::from_secs(1), false, |c| {
            if c == b"endless" {
                std::thread::sleep(Duration::from_secs(20));
            }
            Err(ShaderError::Malformed("made up"))
        });
        assert_eq!(lines[0], "compute_0000000000000001.bin\ttimeout\tno result after 1 s\t1000");
        assert_eq!(fields(&lines[1])[1], "refused");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
