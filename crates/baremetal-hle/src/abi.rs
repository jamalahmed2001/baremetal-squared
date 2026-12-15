//! Signatures of our host functions, for the arm64 host.
//!
//! Recompiled title code calls an import with the Windows x64 argument registers in its register file, and
//! the runtime (`baremetal-rt`) needs to know, per function, which arguments are integers and which are
//! floats to call it as a plain AAPCS64 function. The string is `baremetal_rt::Binding::Typed`'s: one letter
//! per argument (`i` integer or pointer, `d` double, `f` float), `>`, then the result (`i` 64-bit, `w`
//! 32-bit, `d`, `f`, `v` none).
//!
//! Nothing is kept by hand. `build.rs` reads the declaration of every `extern "system"` and
//! `extern "efiapi"` function in `src/` and writes the strings into a table keyed by source file and
//! function name; [`fn_addr!`] is what the lookup tables write instead of `f as *const () as usize`, and
//! records the string under the address ([`sig_of`]). The same functions are `extern "efiapi"` where floats
//! must arrive in the Windows registers on x86-64 and plain C on arm64, where the signature
//! string does the remapping.
//!
//! A function that appears in a lookup table (`fn_addr!`) has its signature recorded by address. Method tables
//! that are static arrays of bare addresses record nothing; for those slots the arm64 host finds the declaration
//! by the function's symbol name ([`declared_at`]: our binaries keep their symbol tables), and only a function with
//! neither is called with [`METHOD_SIG`] (sixteen integers, an integer result: `this` and the Windows arguments,
//! four in registers and the rest on the stack), which is right for every method without a float argument. The
//! host logs a warning for each such function. A method with more than eight integer arguments must declare
//! those past the eighth as 64-bit (AAPCS64 on Apple packs smaller ones into the stack slot); one with more than
//! sixteen is a trap.

#[cfg(target_arch = "aarch64")]
mod derived {
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};

    include!(concat!(env!("OUT_DIR"), "/sigs.rs"));

    /// A declaration: file, inline module path in it, signature.
    type Declaration = (&'static str, &'static str, &'static str);

    static BY_NAME: LazyLock<HashMap<&'static str, Vec<Declaration>>> = LazyLock::new(|| {
        let mut m: HashMap<_, Vec<_>> = HashMap::new();
        for &(file, module, name, sig) in SIGS {
            m.entry(name).or_default().push((file, module, sig));
        }
        m
    });

    /// The signature all of `sigs` agree on: none if they disagree (or there are none).
    fn agreed<'a>(mut sigs: impl Iterator<Item = &'a Declaration>) -> Option<&'static str> {
        let first = sigs.next()?.2;
        sigs.all(|d| d.2 == first).then_some(first)
    }

    /// The number of inline modules in a module path (`""` is 0).
    fn depth(module: &str) -> usize {
        module.split("::").filter(|s| !s.is_empty()).count()
    }

    /// The signature string of the function `name` written in `file` (a path as `file!()` gives it).
    /// Another file's function of that name stands in when this one's declaration was not found and the
    /// name is unambiguous. Within the file, a path (`state::draw`) picks the inline module; without one,
    /// the declarations of that name in the file must agree.
    pub fn declared(file: &str, name: &str) -> Option<&'static str> {
        // `device::configure_virtual_memory`, `api::lookup_function_entry`: the function is the last segment.
        let mut path: Vec<&str> = name
            .split("::")
            .map(str::trim)
            .filter(|s| !matches!(*s, "" | "self" | "super" | "crate"))
            .collect();
        let name = path.pop()?;
        let rel = file.rsplit_once("src/").map_or(file, |(_, r)| r);
        let candidates = BY_NAME.get(name)?;
        let here = || candidates.iter().filter(|d| d.0 == rel);
        if here().next().is_none() {
            return match candidates.as_slice() {
                [only] => Some(only.2),
                _ => None,
            };
        }
        let module = path.join("::");
        if here().any(|d| d.1 == module) {
            agreed(here().filter(|d| d.1 == module))
        } else {
            agreed(here())
        }
    }

    #[repr(C)]
    struct DlInfo {
        file: *const std::ffi::c_char,
        base: *mut std::ffi::c_void,
        symbol: *const std::ffi::c_char,
        address: *mut std::ffi::c_void,
    }

    unsafe extern "C" {
        fn dladdr(address: *const std::ffi::c_void, info: *mut DlInfo) -> i32;
    }

    /// The name of the symbol that starts exactly at `address`.
    pub fn symbol_at(address: usize) -> Option<String> {
        let mut info = DlInfo {
            file: std::ptr::null(),
            base: std::ptr::null_mut(),
            symbol: std::ptr::null(),
            address: std::ptr::null_mut(),
        };
        // SAFETY: a valid out pointer; the name is a NUL-terminated string owned by dyld.
        unsafe {
            if dladdr(address as *const _, &mut info) == 0 || info.symbol.is_null() || info.address as usize != address
            {
                return None;
            }
            Some(std::ffi::CStr::from_ptr(info.symbol).to_string_lossy().into_owned())
        }
    }

    /// The path of a Rust function from its symbol name, crate first: `baremetal_hle::host_posix::xaudio2::set_volume`
    /// as `["baremetal_hle", "host_posix", "xaudio2", "set_volume"]`. Both manglings (v0, legacy); `None` for
    /// anything that is not a plain path of modules and functions (methods of impls, closures, shims).
    pub fn symbol_path(symbol: &str) -> Option<Vec<String>> {
        let s = symbol.trim_start_matches('_');
        let mut path = vec![];
        if let Some(legacy) = s.strip_prefix("ZN") {
            let mut b = legacy.as_bytes();
            while b.first() != Some(&b'E') {
                path.push(ident(&mut b)?);
            }
            // The last segment is the hash, `h` and 16 hex digits.
            path.pop().filter(|h| h.len() == 17 && h.starts_with('h'))?;
        } else {
            let mut b = s.strip_prefix('R')?.trim_start_matches(|c: char| c.is_ascii_digit()).as_bytes();
            // A generic function's arguments follow its path.
            if b.first() == Some(&b'I') {
                b = &b[1..];
            }
            v0_path(&mut b, &mut path)?;
        }
        (path.len() >= 2).then_some(path)
    }

    fn v0_path(b: &mut &[u8], out: &mut Vec<String>) -> Option<()> {
        let (&tag, rest) = b.split_first()?;
        *b = rest;
        match tag {
            b'C' => out.push(v0_ident(b)?),
            // `t` a module, `v` a function; upper case are closures and shims, not functions of ours.
            b'N' if b.first().is_some_and(u8::is_ascii_lowercase) => {
                *b = &b[1..];
                v0_path(b, out)?;
                out.push(v0_ident(b)?);
            }
            _ => return None,
        }
        Some(())
    }

    /// `[s<base-62>_]<length>[_]<bytes>`: the disambiguator is dropped, and `_` separates a length from bytes
    /// that start with a digit or `_`. Punycode (`u`) is not one of ours.
    fn v0_ident(b: &mut &[u8]) -> Option<String> {
        if b.first() == Some(&b's') {
            *b = &b[b.iter().position(|&c| c == b'_')? + 1..];
        }
        let length = b.iter().take_while(|c| c.is_ascii_digit()).count();
        let n: usize = std::str::from_utf8(&b[..length]).ok()?.parse().ok()?;
        *b = &b[length..];
        if b.first() == Some(&b'_') {
            *b = &b[1..];
        }
        let s = std::str::from_utf8(b.get(..n)?).ok()?.to_string();
        *b = &b[n..];
        Some(s)
    }

    /// `<length><bytes>`, legacy mangling.
    fn ident(b: &mut &[u8]) -> Option<String> {
        let length = b.iter().take_while(|c| c.is_ascii_digit()).count();
        let n: usize = std::str::from_utf8(&b[..length]).ok()?.parse().ok()?;
        let s = std::str::from_utf8(b.get(length..length + n)?).ok()?.to_string();
        *b = &b[length + n..];
        Some(s)
    }

    /// The declared signature of the function of ours at `address`, found by its symbol: for a function no table
    /// recorded, such as a method-table slot taken with a plain cast. The file is the longest prefix of the module
    /// path that is a source file; the rest of the path is inline modules in it (and, for a function inside a
    /// function, that function), and the declaration in the deepest inline module on that path is the one.
    /// `None` without a symbol, outside this crate and the GPU crate, with no declaration, or with declarations
    /// that disagree there.
    pub fn declared_at(address: usize) -> Option<&'static str> {
        let path = symbol_path(&symbol_at(address)?)?;
        let (krate, rest) = path.split_first()?;
        let (name, modules) = rest.split_last()?;
        let prefix = match krate.as_str() {
            "baremetal_hle" => "",
            "baremetal_gpu" => "gpu/",
            _ => return None,
        };
        let (file, inner) = (0..=modules.len()).rev().find_map(|k| {
            let stem = modules[..k].join("/");
            let names = if k == 0 {
                vec![format!("{prefix}lib.rs")]
            } else {
                vec![format!("{prefix}{stem}.rs"), format!("{prefix}{stem}/mod.rs")]
            };
            names.into_iter().find(|n| FILES.contains(&n.as_str())).map(|f| (f, &modules[k..]))
        })?;
        let on_path = |module: &str| {
            let m: Vec<&str> = module.split("::").filter(|s| !s.is_empty()).collect();
            m.len() <= inner.len() && m.iter().zip(inner).all(|(a, b)| a == b)
        };
        let fits: Vec<&Declaration> =
            BY_NAME.get(name.as_str())?.iter().filter(|d| d.0 == file && on_path(d.1)).collect();
        let deepest = fits.iter().map(|d| depth(d.1)).max()?;
        agreed(fits.into_iter().filter(|d| depth(d.1) == deepest))
    }

    static NOTED: LazyLock<Mutex<HashMap<usize, &'static str>>> = LazyLock::new(Default::default);

    /// Records `sig` for the function at `address`.
    pub fn record(address: usize, sig: &'static str) {
        NOTED.lock().unwrap_or_else(|e| e.into_inner()).insert(address, sig);
    }

    /// The recorded signature of the function at `address`.
    pub fn sig_of(address: usize) -> Option<&'static str> {
        NOTED.lock().unwrap_or_else(|e| e.into_inner()).get(&address).copied()
    }

    /// Records the declared signature of function `name` of `file` under `address`, and returns the address.
    pub fn note(file: &str, name: &str, address: usize) -> usize {
        if let Some(sig) = declared(file, name) {
            record(address, sig);
        }
        address
    }
}

#[cfg(target_arch = "aarch64")]
pub use derived::{declared, declared_at, note, record, sig_of, symbol_at, symbol_path};

/// What a method table's slots are called with when nothing says otherwise: the Windows x64 integer
/// arguments (four registers, then the stack), an integer result.
#[cfg(target_arch = "aarch64")]
pub const METHOD_SIG: &str = "iiiiiiiiiiiiiiii>i";

/// Elsewhere the address is all there is (the Windows host needs no signature).
#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn note(_file: &str, _name: &str, address: usize) -> usize {
    address
}

/// The address of a host function, recording its signature for the arm64 host (a plain cast elsewhere).
#[macro_export]
macro_rules! fn_addr {
    ($f:expr) => {
        $crate::abi::note(file!(), stringify!($f), $f as *const () as usize)
    };
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn declared_signatures_follow_the_rust_types() {
        // Integers and pointers, a 32-bit and a 64-bit result, no result.
        assert_eq!(declared("src/host_posix.rs", "GetTickCount64"), Some(">i"));
        assert_eq!(declared("src/host_posix.rs", "GetCurrentThreadId"), Some(">w"));
        assert_eq!(declared("src/host_posix.rs", "QueryPerformanceCounter"), Some("i>w"));
        assert_eq!(declared("src/host_posix.rs", "Sleep"), Some("i>v"));
        // Floats where the Windows ABI has them: `double sin(double)`, `ldexp(double, int)`.
        assert_eq!(declared("src/host_posix/ucrt/math.rs", "sin"), Some("d>d"));
        assert_eq!(declared("src/host_posix/ucrt/math.rs", "ldexp"), Some("di>d"));
        assert_eq!(declared("src/host_posix/ucrt/math.rs", "sinf"), Some("f>f"));
        // Method slots with floats by value (the GDK reference: `SetVolume(float, UINT)`).
        assert_eq!(declared("src/host_posix/xaudio2.rs", "set_volume"), Some("ifi>w"));
        assert_eq!(declared("src/host_posix/wasapi/spatial.rs", "object_position"), Some("ifff>w"));
    }

    #[test]
    fn a_noted_address_has_its_signature() {
        extern "efiapi" fn probe(_: f64, _: *const u8, _: u32) -> u32 {
            0
        }
        // Not in a table of ours: the signature comes from nothing and the address is untouched.
        let at = fn_addr!(probe);
        assert_eq!(at, probe as *const () as usize);
        assert_eq!(sig_of(at), declared(file!(), "probe"));
        assert_eq!(declared(file!(), "probe"), Some("dii>w"));
    }

    #[test]
    fn every_registry_export_has_a_signature() {
        let unsigned: Vec<_> = crate::registry()
            .iter()
            .flat_map(|m| m.exports.iter().map(move |e| (m.name, e)))
            // `IID_*` are data, not functions.
            .filter(|(_, e)| !e.name.starts_with("IID_") && sig_of(e.address).is_none())
            .map(|(m, e)| format!("{m}::{}", e.name))
            .collect();
        assert!(unsigned.is_empty(), "no signature: {unsigned:?}");
    }

    /// With `BAREMETAL_IMPORTS` naming a `--list-imports` dry-run output, every import in it that we serve
    /// (the HLE registry or the POSIX host) has a signature.
    #[test]
    fn every_served_import_of_a_dry_run_has_a_signature() {
        use baremetal_loader::{ImportResolver, Resolution};
        let Some(list) = baremetal_core::switches::IMPORTS.var_os() else {
            return;
        };
        let text = std::fs::read_to_string(list).unwrap();
        let resolver = crate::HleResolver::new(crate::HostPolicy::default());
        let (mut served, mut unsigned, mut missing) = (0, vec![], 0);
        for item in text.lines().filter_map(|l| l.split_whitespace().last()) {
            let Some((dll, name)) = item.split_once('!') else {
                continue;
            };
            let symbol = baremetal_pe::ImportSymbol::Name { hint: 0, name: name.into() };
            match resolver.resolve(dll, &symbol) {
                Resolution::Found { address, .. } => {
                    served += 1;
                    if sig_of(address).is_none() {
                        unsigned.push(item.to_string());
                    }
                }
                Resolution::Missing => missing += 1,
            }
        }
        eprintln!("{served} served, {missing} not served, {} unsigned", unsigned.len());
        assert!(served > 50, "only {served} imports served");
        assert!(unsigned.is_empty(), "no signature: {unsigned:?}");
    }
}
