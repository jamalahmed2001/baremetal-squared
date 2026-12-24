//! Overrides of shared Windows APIs whose console meaning differs.
//!
//! Only the differences live here; everything else passes through to the
//! host (see `HostPolicy`).
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};

use crate::{HleModule, HostPolicy, hle_export, registry, runtime};

/// `GetModuleHandleW(NULL)` must return the title's image, not our exe;
/// title images and our console modules are found by name.
pub extern "system" fn GetModuleHandleW(name: *const u16) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    find_module(&wide(name), false).unwrap_or_else(|| host::get_module_handle_w(name))
}

/// See [`GetModuleHandleW`].
pub extern "system" fn GetModuleHandleA(name: *const u8) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    find_module(&narrow(name), false).unwrap_or_else(|| host::get_module_handle_a(name))
}

/// A NUL-terminated string from the title.
fn narrow(text: *const u8) -> String {
    // SAFETY: the title passes a NUL-terminated string.
    unsafe { CStr::from_ptr(text.cast()) }
        .to_string_lossy()
        .into_owned()
}

/// See [`narrow`].
fn wide(text: *const u16) -> String {
    // SAFETY: the title passes a NUL-terminated string.
    unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    }
}

/// A title image's path is its original file, not our cache copy;
/// `NULL` means the title's exe.
pub extern "system" fn GetModuleFileNameW(module: *mut c_void, out: *mut u16, size: u32) -> u32 {
    let Some(path) = title_path(module) else {
        return host::get_module_file_name_w(module, out, size);
    };
    let wide: Vec<u16> = path.encode_utf16().collect();
    copy_truncated(&wide, title_buffer(out, size))
}

/// See [`GetModuleFileNameW`].
pub extern "system" fn GetModuleFileNameA(module: *mut c_void, out: *mut u8, size: u32) -> u32 {
    let Some(path) = title_path(module) else {
        return host::get_module_file_name_a(module, out, size);
    };
    copy_truncated(path.as_bytes(), title_buffer(out, size))
}

/// The title's buffer of `size` elements; none for a null pointer (a slice
/// may not start at null, even an empty one, so `(NULL, 0)` would be
/// undefined behaviour).
fn title_buffer<'a, T>(out: *mut T, size: u32) -> &'a mut [T] {
    if out.is_null() {
        return &mut [];
    }
    // SAFETY: the title passes a buffer of `size` elements.
    unsafe { std::slice::from_raw_parts_mut(out, size as usize) }
}

fn title_path(module: *mut c_void) -> Option<String> {
    let base = if module.is_null() {
        runtime::main_image()?
    } else {
        module as usize
    };
    let path = runtime::image_path(base)?;
    Some(host::format_title_path(&path))
}

/// `GetModuleFileName`'s contract: copy with a NUL; if it does not fit,
/// truncate to the buffer, report `ERROR_INSUFFICIENT_BUFFER` and return
/// the buffer size. A name that fits clears the last error, as the host
/// does: titles tell a truncated name from a whole one by it.
fn copy_truncated<T: Copy + Default>(text: &[T], out: &mut [T]) -> u32 {
    let Some(room) = out.len().checked_sub(1) else {
        host::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    };
    let n = text.len().min(room);
    out[..n].copy_from_slice(&text[..n]);
    out[n] = T::default();
    if n < text.len() {
        host::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return out.len() as u32;
    }
    host::set_last_error(ERROR_SUCCESS);
    n as u32
}

const ERROR_SUCCESS: u32 = 0;

const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

/// Console-only DLLs we implement load as a pseudo handle (titles load
/// `xgameruntime.dll` this way), the title's DLLs as the images we map
/// (on first use if nothing imports them); anything else loads on the host.
pub extern "system" fn LoadLibraryExA(
    name: *const u8,
    file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let Some(handle) = find_module(&narrow(name), runs_code(flags))
    {
        return handle;
    }
    host::load_library_ex_a(name, file, flags)
}

/// See [`LoadLibraryExA`].
pub extern "system" fn LoadLibraryExW(
    name: *const u16,
    file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let Some(handle) = find_module(&wide(name), runs_code(flags))
    {
        return handle;
    }
    host::load_library_ex_w(name, file, flags)
}

/// False for loads as data or resources (`DONT_RESOLVE_DLL_REFERENCES`,
/// `LOAD_LIBRARY_AS_DATAFILE(_EXCLUSIVE)`, `AS_IMAGE_RESOURCE`): those run
/// no code, so a title DLL we have not mapped can go to the host.
fn runs_code(flags: u32) -> bool {
    flags & (0x1 | 0x2 | 0x20 | 0x40) == 0
}

pub extern "system" fn LoadLibraryA(name: *const u8) -> *mut c_void {
    LoadLibraryExA(name, std::ptr::null_mut(), 0)
}

pub extern "system" fn LoadLibraryW(name: *const u16) -> *mut c_void {
    LoadLibraryExW(name, std::ptr::null_mut(), 0)
}

/// Looks up our implementations behind a pseudo handle; real modules go to
/// the host.
pub extern "system" fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void {
    if name.is_null() {
        host::set_last_error(ERROR_PROC_NOT_FOUND);
        return std::ptr::null_mut();
    }
    // `NULL` is the process's exe, which for the title is its own image.
    let module = if module.is_null() {
        runtime::main_image().unwrap_or(0) as *mut c_void
    } else {
        module
    };
    let Some(m) = registry().iter().find(|m| handle(m) == module) else {
        return host::get_proc_address(module, name);
    };
    // Values below 0x10000 are ordinals (stored as `"#<n>"`, e.g. `gameinput.dll` `#1`).
    let lookup = if (name as usize) < 0x1_0000 {
        std::borrow::Cow::Owned(format!("#{}", name as usize))
    } else {
        // SAFETY: not an ordinal, so the title passes a NUL-terminated name.
        unsafe { CStr::from_ptr(name.cast()) }.to_string_lossy()
    };
    match m.exports.iter().find(|e| e.name == lookup) {
        #[allow(clippy::unnecessary_cast)] // `usize` here, a pointer elsewhere
        Some(e) => title_callable(e.address as usize),
        None => {
            tracing::warn!(module = m.name, name = %lookup, "GetProcAddress: not implemented");
            host::set_last_error(ERROR_PROC_NOT_FOUND);
            std::ptr::null_mut()
        }
    }
}

/// Natively our functions run with the host's GS, so title code calls them
/// through a bridge stub; elsewhere the address itself.
fn title_callable(address: usize) -> *mut c_void {
    #[cfg(target_os = "macos")]
    let address = crate::host_posix::fake_dll::bridged(address).unwrap_or(0);
    address as *mut c_void
}

/// Our pseudo modules and the title's images stay loaded: `LoadLibrary`
/// took no reference on them, so the host's count must not drop.
pub extern "system" fn FreeLibrary(module: *mut c_void) -> i32 {
    if registry().iter().any(|m| handle(m) == module)
        || runtime::image_path(module as usize).is_some()
    {
        return 1;
    }
    host::free_library(module)
}

/// Title images hear of thread starts and ends from us, not from the
/// Windows loader (`baremetal_loader::disable_thread_calls`).
pub extern "system" fn DisableThreadLibraryCalls(module: *mut c_void) -> i32 {
    host::disable_thread_library_calls(module)
}

/// Title debug output goes to our log (no debugger needs to be attached).
pub extern "system" fn OutputDebugStringA(text: *const u8) {
    if !text.is_null() {
        let text = narrow(text);
        host::note_title_output(text.trim());
        tracing::info!(target: "title", "{}", text.trim_end());
    }
}

/// See [`OutputDebugStringA`].
pub extern "system" fn OutputDebugStringW(text: *const u16) {
    if !text.is_null() {
        let text = wide(text);
        host::note_title_output(text.trim());
        tracing::info!(target: "title", "{}", text.trim_end());
    }
}

/// The CRT's `exit`, through which the title's entry point returns: logs
/// the code and the caller, then exits on the host.
pub extern "C" fn exit(code: i32) -> ! {
    tracing::warn!(code, from = %host::callers(), "title exits");
    host::exit(code)
}

/// The CRT's `abort` (also reached from `terminate`): logged like [`exit`].
pub extern "C" fn abort() -> ! {
    tracing::error!(from = %host::callers(), "title aborts");
    host::abort()
}

/// The CRT's `terminate` and the STL's invalid-argument exit: logged, then
/// the host's `abort`.
pub extern "C" fn terminate() -> ! {
    tracing::error!(from = %host::callers(), "title calls terminate");
    host::abort()
}

/// See [`terminate`].
pub extern "C" fn _invalid_parameter_noinfo_noreturn() -> ! {
    tracing::error!(from = %host::callers(), "title passed an invalid parameter");
    host::abort()
}

/// The title's unhandled-exception filter. Ours stands in front of it and
/// reports the crash first; the title still gets its own back.
static TITLE_FILTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub extern "system" fn SetUnhandledExceptionFilter(filter: usize) -> usize {
    host::set_unhandled_exception_filter(report_unhandled);
    TITLE_FILTER.swap(filter, std::sync::atomic::Ordering::AcqRel)
}

extern "system" fn report_unhandled(info: *const c_void) -> i32 {
    host::report_unhandled(info);
    match TITLE_FILTER.load(std::sync::atomic::Ordering::Acquire) {
        0 => 0, // EXCEPTION_CONTINUE_SEARCH
        filter => {
            // SAFETY: the title registered this filter.
            unsafe { crate::title::call(filter, &[info as u64]) as u32 as i32 }
        }
    }
}

/// See [`exit`]; only the current process is logged.
pub extern "system" fn TerminateProcess(process: *mut c_void, code: u32) -> i32 {
    if process as isize == -1 {
        tracing::warn!(code, from = %host::callers(), "title terminates the process");
    }
    host::terminate_process(process, code)
}

/// The pseudo handle of one of our modules: its address, never a real image.
fn handle(m: &HleModule) -> *mut c_void {
    m as *const HleModule as *mut c_void
}

/// The title's images and our console modules by name; `None` leaves the
/// name to the host, which only DLLs `HostPolicy` passes through get (as at
/// import binding); others fail. With `load`, a title DLL not mapped yet is
/// mapped now.
fn find_module(path: &str, load: bool) -> Option<*mut c_void> {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    // As the Windows loader does, a name without extension means a DLL.
    let file = if file.contains('.') {
        file.to_owned()
    } else {
        format!("{file}.dll")
    };
    // Loads go through the title DLL loader first: it waits for a DLL that
    // another thread is still initialising, as the Windows loader lock does.
    if load {
        match runtime::load_title_dll(&file) {
            Ok(Some(base)) => return Some(base as *mut c_void),
            Ok(None) => {}
            // Not the host: it would load the unpatched DLL from the title's folder.
            Err(error) => {
                tracing::error!(dll = file, %error, "mapping a title DLL failed");
                host::set_last_error(ERROR_MOD_NOT_FOUND);
                return Some(std::ptr::null_mut());
            }
        }
    }
    if let Some(base) = runtime::image_named(&file) {
        return Some(base as *mut c_void);
    }
    // DLLs the host has too are real host modules, whatever `--strict` says.
    let host_dll = HostPolicy::default().allows(&file);
    if !host_dll && let Some(m) = registry().iter().find(|m| m.serves(&file)) {
        if load {
            tracing::info!(dll = file, "loaded as a pseudo module");
        }
        return Some(handle(m));
    }
    if host_dll {
        return None;
    }
    // Any other host DLL (wininet, urlmon, ...) is beyond what we guard, and
    // the console does not have it.
    refuse(&file);
    host::set_last_error(ERROR_MOD_NOT_FOUND);
    Some(std::ptr::null_mut())
}

/// Logs a DLL name the title is refused, once.
fn refuse(file: &str) {
    static REFUSED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let file = file.to_ascii_lowercase();
    let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if refused.contains(&file) {
        return;
    }
    refused.push(file.clone());
    drop(refused);
    tracing::warn!(dll = file, from = %host::callers(), "a host DLL outside the host policy: refused");
}

const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;

/// Suspends only the title's own threads. Under Wine on Rosetta, a thread
/// of ours suspended while Wine held its virtual memory lock left the lock
/// held for good, and every thread that allocated or faulted waited on it
/// (#50: a shader pipeline worker suspended inside a server call made from
/// `NtQueryVolumeInformationFile`). Threads that start outside the title's
/// images (baremetal's, Wine's, D3DMetal's) are reported as suspended
/// without being stopped; the title cannot tell, as it never made them.
pub extern "system" fn SuspendThread(thread: *mut c_void) -> u32 {
    host::suspend_thread(thread)
}

pub(crate) fn module() -> HleModule {
    #[allow(unused_mut)]
    let mut module = HleModule {
        name: "kernel",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-libraryloader-*",
            "api-ms-win-core-processthreads-*",
            "api-ms-win-core-debug-*",
            "api-ms-win-core-errorhandling-*",
            "api-ms-win-crt-runtime-*",
        ],
        exports: vec![
            hle_export!(GetModuleHandleW),
            hle_export!(GetModuleHandleA),
            hle_export!(GetModuleFileNameW),
            hle_export!(GetModuleFileNameA),
            hle_export!(LoadLibraryExA),
            hle_export!(LoadLibraryExW),
            hle_export!(LoadLibraryA),
            hle_export!(LoadLibraryW),
            hle_export!(GetProcAddress),
            hle_export!(FreeLibrary),
            hle_export!(DisableThreadLibraryCalls),
            hle_export!(OutputDebugStringA),
            hle_export!(OutputDebugStringW),
            hle_export!(exit),
            hle_export!(abort),
            hle_export!(terminate),
            hle_export!(_invalid_parameter_noinfo_noreturn),
            hle_export!(TerminateProcess),
        ],
    };
    // On macOS the host's own versions (`host_posix`) are the real ones: the
    // exception dispatcher and Mach thread control live there.
    module
}

/// The return addresses above the caller, as `module+rva`, for logs.
#[cfg(feature = "diagnostics")]
pub(crate) fn callers() -> String {
    host::callers()
}

mod host {
    use std::ffi::c_void;

    /// The system DLLs we serve (kernel32, the API sets, ucrt, ...) have no
    /// image here: they get a fake module handle, see `host_posix::fake_dll`.
    fn system_dll(name: &str) -> *mut c_void {
        #[cfg(target_os = "macos")]
        if let Some(handle) = crate::host_posix::fake_dll::handle(name) {
            return handle;
        }
        let _ = name;
        set_last_error(super::ERROR_MOD_NOT_FOUND);
        std::ptr::null_mut()
    }

    pub(super) fn get_module_handle_w(name: *const u16) -> *mut c_void {
        system_dll(&super::wide(name))
    }

    pub(super) fn get_module_handle_a(name: *const u8) -> *mut c_void {
        system_dll(&super::narrow(name))
    }

    pub(super) fn load_library_ex_a(name: *const u8, _: *mut c_void, _: u32) -> *mut c_void {
        if name.is_null() {
            set_last_error(super::ERROR_MOD_NOT_FOUND);
            return std::ptr::null_mut();
        }
        system_dll(&super::narrow(name))
    }

    pub(super) fn load_library_ex_w(name: *const u16, _: *mut c_void, _: u32) -> *mut c_void {
        if name.is_null() {
            set_last_error(super::ERROR_MOD_NOT_FOUND);
            return std::ptr::null_mut();
        }
        system_dll(&super::wide(name))
    }

    /// `C:\Windows\System32\<name>` for a fake module handle.
    fn system_path(_module: *mut c_void) -> Option<Vec<u16>> {
        #[cfg(target_os = "macos")]
        return crate::host_posix::fake_dll::path(_module);
        #[cfg(not(target_os = "macos"))]
        None
    }

    pub(super) fn format_title_path(path: &std::path::Path) -> String {
        #[cfg(target_os = "macos")]
        return crate::host_posix::files::win32_path(path);
        #[cfg(not(target_os = "macos"))]
        path.to_string_lossy().replace('/', "\\")
    }

    pub(super) fn get_module_file_name_w(module: *mut c_void, out: *mut u16, size: u32) -> u32 {
        match system_path(module) {
            Some(path) => super::copy_truncated(&path, super::title_buffer(out, size)),
            None => {
                set_last_error(super::ERROR_MOD_NOT_FOUND);
                0
            }
        }
    }

    pub(super) fn get_module_file_name_a(module: *mut c_void, out: *mut u8, size: u32) -> u32 {
        match system_path(module) {
            Some(path) => {
                let path: Vec<u8> = String::from_utf16_lossy(&path).into_bytes();
                super::copy_truncated(&path, super::title_buffer(out, size))
            }
            None => {
                set_last_error(super::ERROR_MOD_NOT_FOUND);
                0
            }
        }
    }

    pub(super) fn set_last_error(_code: u32) {
        #[cfg(target_os = "macos")]
        crate::host_posix::SetLastError(_code);
    }

    /// Exports of the title's own images (main executable and title DLLs) and fake system DLLs.
    pub(super) fn get_proc_address(_module: *mut c_void, _name: *const u8) -> *mut c_void {
        #[cfg(target_os = "macos")]
        {
            let symbol = if (_name as usize) < 0x1_0000 {
                baremetal_pe::ImportSymbol::Ordinal(_name as usize as u16)
            } else {
                baremetal_pe::ImportSymbol::Name {
                    hint: 0,
                    name: super::narrow(_name),
                }
            };
            let resolver = crate::runtime::NATIVE_TITLE_RESOLVER.get_or_init(Default::default);
            if let Some(res) = baremetal_loader::native::dll::resolve_mapped_export(
                _module as usize,
                &symbol,
                resolver,
            ) {
                use baremetal_loader::{Provenance, Resolution};
                return match res {
                    Resolution::Found {
                        address,
                        provenance: Provenance::Title,
                    } => address as *mut c_void,
                    Resolution::Found { address, .. } => super::title_callable(address),
                    Resolution::Missing => {
                        set_last_error(super::ERROR_PROC_NOT_FOUND);
                        std::ptr::null_mut()
                    }
                };
            }
            if let Some(found) = crate::host_posix::fake_dll::proc_address(_module, symbol) {
                return found;
            }
        }
        set_last_error(super::ERROR_MOD_NOT_FOUND);
        std::ptr::null_mut()
    }

    pub(super) fn free_library(_module: *mut c_void) -> i32 {
        #[cfg(target_os = "macos")]
        return i32::from(crate::host_posix::fake_dll::is_fake(_module));
        #[cfg(not(target_os = "macos"))]
        0
    }

    pub(super) fn disable_thread_library_calls(_module: *mut c_void) -> i32 {
        #[cfg(target_os = "macos")]
        {
            const ERROR_INVALID_HANDLE: u32 = 6;
            const ERROR_RING2_STACK_IN_USE: u32 = 207;
            match baremetal_loader::native::disable_thread_calls(_module as usize) {
                Some(true) => 1,
                Some(false) => {
                    set_last_error(ERROR_RING2_STACK_IN_USE);
                    0
                }
                None if crate::host_posix::fake_dll::is_fake(_module) => 1,
                None => {
                    set_last_error(ERROR_INVALID_HANDLE);
                    0
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        0
    }

    pub(super) fn exit(code: i32) -> ! {
        crate::run_pre_exit_hook();
        #[cfg(target_os = "macos")]
        crate::host_posix::ucrt::run_exit_handlers();
        std::process::exit(code)
    }

    pub(super) fn abort() -> ! {
        std::process::abort()
    }

    pub(super) fn terminate_process(_: *mut c_void, code: u32) -> i32 {
        crate::run_pre_exit_hook();
        std::process::exit(code as i32)
    }

    pub(super) fn set_unhandled_exception_filter(_: extern "system" fn(*const c_void) -> i32) {}

    pub(super) fn report_unhandled(_: *const c_void) {}

    pub(super) fn note_title_output(_: &str) {}

    pub(super) fn callers() -> String {
        String::new()
    }

    pub(super) fn suspend_thread(_: *mut c_void) -> u32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // The title names its images with Windows paths.
    fn title_images_report_their_original_path() {
        let base = 0x7000_0000_0000;
        runtime::set_image_path(base, std::path::Path::new(r"C:\title\game.exe"));
        let module = base as *mut c_void;
        let mut buf = [0xFFFFu16; 32];
        let n = GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32);
        assert_eq!(
            String::from_utf16_lossy(&buf[..n as usize]),
            r"C:\title\game.exe"
        );
        assert_eq!(buf[n as usize], 0);

        // Too small: truncated, NUL-terminated, the buffer size returned.
        let mut small = [0u8; 4];
        assert_eq!(GetModuleFileNameA(module, small.as_mut_ptr(), 4), 4);
        assert_eq!(&small, &[b'C', b':', b'\\', 0]);
    }

    /// No buffer: nothing written, the error says it was too small.
    #[test]
    fn a_title_image_name_into_no_buffer() {
        let base = 0x7300_0000_0000;
        runtime::set_image_path(base, std::path::Path::new(r"C:\title\game.exe"));
        let module = base as *mut c_void;
        assert_eq!(GetModuleFileNameW(module, std::ptr::null_mut(), 0), 0);
        assert_eq!(GetModuleFileNameA(module, std::ptr::null_mut(), 0), 0);
    }

    #[test]
    fn null_load_library_and_pseudo_module_ordinals_behave_safely() {
        assert!(LoadLibraryA(std::ptr::null()).is_null());
        assert!(LoadLibraryW(std::ptr::null()).is_null());
        assert!(LoadLibraryExA(std::ptr::null(), std::ptr::null_mut(), 0).is_null());
        assert!(LoadLibraryExW(std::ptr::null(), std::ptr::null_mut(), 0).is_null());

        let gameinput = LoadLibraryA(c"gameinput.dll".as_ptr().cast());
        assert!(!gameinput.is_null());
        assert!(GetProcAddress(gameinput, std::ptr::null()).is_null());
        assert!(!GetProcAddress(gameinput, std::ptr::without_provenance(1)).is_null());
        assert!(GetProcAddress(gameinput, std::ptr::without_provenance(2)).is_null());
    }

}
