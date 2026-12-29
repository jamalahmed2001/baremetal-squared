//! The rest of what title code (and the DLLs it ships) calls in kernel32 and
//! its API sets, advapi32, bcrypt, crypt32 and the window and message
//! calls of user32, on POSIX: time and time zones, strings and locales,
//! system information, processes and threads, mutexes, waitable timers,
//! the thread pool, FLS, interlocked lists, and stubs where the console
//! has nothing to answer (registry, ETW, COM, named pipes, window messages).
//!
//! Stubs say so in their failure: the registry has no keys, a COM class is
//! not registered, no window ever receives a message. Real work is only
//! where a title cannot go on without it.
//!
//! The C runtime (`api-ms-win-crt-*`) is not here.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant};

use baremetal_gpu::clock;
use baremetal_loader::native::{self, seh, teb};
use baremetal_platform::mem::{self, Protect};
use baremetal_platform::sync::{Event, Semaphore};
use baremetal_platform::thread;

use super::{Object, files, lock, new_handle, set_error};

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NOT_OWNER: u32 = 288;
const ERROR_INVALID_FLAGS: u32 = 1004;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;

/// 100 ns ticks from 1601 to 1970.
const EPOCH_DIFFERENCE: u64 = 116_444_736_000_000_000;
const TICKS_PER_SECOND: u64 = 10_000_000;
const TICKS_PER_DAY: u64 = 86_400 * TICKS_PER_SECOND;
/// Days from 1601-01-01 to 1970-01-01.
const DAYS_1601_TO_1970: i64 = 134_774;

unsafe extern "C" {
    fn arc4random_buf(buf: *mut c_void, len: usize);
    fn localtime_r(time: *const i64, out: *mut Tm) -> *mut Tm;
}

/// libc's `struct tm` on macOS.
#[repr(C)]
struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
    gmtoff: i64,
    zone: *const u8,
}

// SAFETY (every function below): the title passes the pointers its Windows
// call takes, valid for the structures named in each signature.

// Strings.

/// `n` units at `p`, or up to the NUL if `n` is negative.
unsafe fn units<'a, T: Copy + Default + PartialEq>(p: *const T, n: i32) -> &'a [T] {
    // SAFETY: as above.
    unsafe {
        let len = if n < 0 {
            (0..).take_while(|&i| *p.add(i) != T::default()).count()
        } else {
            n as usize
        };
        std::slice::from_raw_parts(p, len)
    }
}

/// Copies `text` out as `WideCharToMultiByte` and friends do: the count
/// needed if `size` is 0, else the count written, 0 with
/// `ERROR_INSUFFICIENT_BUFFER` if it does not fit.
fn copy_out<T: Copy>(text: &[T], out: *mut T, size: i32) -> i32 {
    if size < 0 {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if size == 0 {
        return text.len() as i32;
    }
    if out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if text.len() > size as usize {
        set_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` elements.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len()) };
    text.len() as i32
}

// shortcut: every code page is read and written as UTF-8 (or Latin-1 for
// 28591 and 1252); the title's own text is ASCII or UTF-8.
pub extern "system" fn MultiByteToWideChar(
    code_page: u32,
    _flags: u32,
    src: *const u8,
    src_len: i32,
    out: *mut u16,
    size: i32,
) -> i32 {
    if src.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: see above.
    let bytes = unsafe { units(src, if src_len < 0 { -1 } else { src_len }) };
    let mut text: Vec<u16> = if matches!(code_page, 1252 | 28591) {
        bytes.iter().map(|&b| u16::from(b)).collect()
    } else {
        String::from_utf8_lossy(bytes).encode_utf16().collect()
    };
    if src_len < 0 {
        text.push(0);
    }
    copy_out(&text, out, size)
}

pub extern "system" fn WideCharToMultiByte(
    code_page: u32,
    _flags: u32,
    src: *const u16,
    src_len: i32,
    out: *mut u8,
    size: i32,
    default: *const u8,
    used_default: *mut i32,
) -> i32 {
    if src.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !used_default.is_null() {
        // SAFETY: see above.
        unsafe { used_default.write(0) };
    }
    // SAFETY: see above.
    let text =
        String::from_utf16_lossy(unsafe { units(src, if src_len < 0 { -1 } else { src_len }) });
    let mut replaced = false;
    let fallback = if default.is_null() {
        b'?'
    } else {
        // SAFETY: the title passes a pointer to a single default byte.
        unsafe { default.read() }
    };
    let mut bytes: Vec<u8> = if matches!(code_page, 1252 | 28591) {
        text.chars()
            .map(|c| match u8::try_from(u32::from(c)) {
                Ok(b) => b,
                Err(_) => {
                    replaced = true;
                    fallback
                }
            })
            .collect()
    } else {
        text.into_bytes()
    };
    if replaced && !used_default.is_null() {
        // SAFETY: see above.
        unsafe { used_default.write(1) };
    }
    if src_len < 0 {
        bytes.push(0);
    }
    copy_out(&bytes, out, size)
}

pub extern "system" fn lstrcmpW(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: see above.
    let (a, b) = unsafe { (units(a, -1), units(b, -1)) };
    a.cmp(b) as i32
}

const NORM_IGNORECASE: u32 = 1;
const LINGUISTIC_IGNORECASE: u32 = 0x10;

fn fold(unit: u16) -> u16 {
    char::from_u32(u32::from(unit))
        .and_then(|c| c.to_lowercase().next())
        .map_or(unit, |c| c as u32 as u16)
}

// shortcut: code unit order, with case folded when asked; no linguistic
// collation.
pub extern "system" fn CompareStringEx(
    _locale: *const u16,
    flags: u32,
    a: *const u16,
    a_len: i32,
    b: *const u16,
    b_len: i32,
    _version: *const c_void,
    _reserved: *const c_void,
    _param: isize,
) -> i32 {
    // SAFETY: see above.
    let (a, b) = unsafe { (units(a, a_len), units(b, b_len)) };
    let ignore = flags & (NORM_IGNORECASE | LINGUISTIC_IGNORECASE) != 0;
    let key = |s: &[u16]| -> Vec<u16> {
        s.iter()
            .map(|&u| if ignore { fold(u) } else { u })
            .collect()
    };
    match key(a).cmp(&key(b)) {
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Equal => 2,
        std::cmp::Ordering::Greater => 3,
    }
}

const CT_CTYPE1: u32 = 1;

pub extern "system" fn GetStringTypeW(kind: u32, src: *const u16, len: i32, out: *mut u16) -> i32 {
    if kind != CT_CTYPE1 || src.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: see above.
    for (i, &unit) in unsafe { units(src, len) }.iter().enumerate() {
        let c = char::from_u32(u32::from(unit)).unwrap_or('\0');
        let mut t = 0u16;
        if c.is_uppercase() {
            t |= 1;
        }
        if c.is_lowercase() {
            t |= 2;
        }
        if c.is_ascii_digit() {
            t |= 4;
        }
        if c.is_whitespace() {
            t |= 8;
        }
        if c.is_ascii_punctuation() {
            t |= 0x10;
        }
        if c.is_control() {
            t |= 0x20;
        }
        if c == ' ' || c == '\t' {
            t |= 0x40;
        }
        if c.is_ascii_hexdigit() {
            t |= 0x80;
        }
        if c.is_alphabetic() {
            t |= 0x100;
        }
        // SAFETY: the title's output array has one word per unit.
        unsafe { out.add(i).write(t) };
    }
    1
}

pub extern "system" fn GetCPInfo(code_page: u32, info: *mut u8) -> i32 {
    if info.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // CPINFO: MaxCharSize u32, DefaultChar[2], LeadByte[12].
    // SAFETY: a 18-byte structure.
    unsafe {
        std::ptr::write_bytes(info, 0, 18);
        info.cast::<u32>()
            .write_unaligned(if code_page == 65001 { 4 } else { 1 });
        info.add(4).write(b'?');
    }
    1
}

const LCMAP_LOWERCASE: u32 = 0x100;
const LCMAP_UPPERCASE: u32 = 0x200;

pub extern "system" fn LCMapStringEx(
    _locale: *const u16,
    flags: u32,
    src: *const u16,
    len: i32,
    out: *mut u16,
    size: i32,
    _version: *const c_void,
    _reserved: *const c_void,
    _param: isize,
) -> i32 {
    if src.is_null() || len == 0 {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: see above.
    let mut text = unsafe { units(src, len) }.to_vec();
    for unit in &mut text {
        let Some(c) = char::from_u32(u32::from(*unit)) else {
            continue;
        };
        let mapped = if flags & LCMAP_LOWERCASE != 0 {
            c.to_lowercase().next()
        } else if flags & LCMAP_UPPERCASE != 0 {
            c.to_uppercase().next()
        } else {
            None
        };
        if let Some(m) = mapped.filter(|m| (*m as u32) < 0x1_0000) {
            *unit = m as u32 as u16;
        }
    }
    if len < 0 {
        text.push(0);
    }
    copy_out(&text, out, size)
}

fn write_wide(text: &str, out: *mut u16, size: i32) -> i32 {
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    copy_out(&units, out, size)
}

pub extern "system" fn GetUserDefaultLocaleName(out: *mut u16, size: i32) -> i32 {
    write_wide("en-US", out, size)
}

pub extern "system" fn GetUserDefaultGeoName(out: *mut u16, size: i32) -> i32 {
    write_wide("US", out, size)
}

pub extern "system" fn LocaleNameToLCID(_name: *const u16, _flags: u32) -> u32 {
    0x0409
}

const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;

// shortcut: en-US; only the separators and names titles format with.
pub extern "system" fn GetLocaleInfoEx(
    _name: *const u16,
    kind: u32,
    out: *mut u16,
    size: i32,
) -> i32 {
    let text = match kind & !LOCALE_RETURN_NUMBER {
        0x0E => ".",
        0x0F => ",",
        0x10 => "3;0",
        0x5C | 0x59 => "en-US",
        0x02 | 0x04 => "English (United States)",
        _ => {
            set_error(ERROR_INVALID_FLAGS);
            return 0;
        }
    };
    write_wide(text, out, size)
}

/// `FormatMessage` with no message table: the id as text.
pub extern "system" fn FormatMessageA(
    flags: u32,
    _source: *const c_void,
    id: u32,
    _language: u32,
    out: *mut u8,
    size: u32,
    _args: *const c_void,
) -> u32 {
    const ALLOCATE_BUFFER: u32 = 0x100;
    let text = format!("Error {id}\0");
    if flags & ALLOCATE_BUFFER != 0 {
        // The title frees it with `LocalFree`, which keeps nothing to free.
        let leaked: &'static mut [u8] = Box::leak(text.into_bytes().into_boxed_slice());
        // SAFETY: with ALLOCATE_BUFFER `out` is a `char **`.
        unsafe { out.cast::<*mut u8>().write(leaked.as_mut_ptr()) };
        return (leaked.len() - 1) as u32;
    }
    if text.len() > size as usize {
        set_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len()) };
    (text.len() - 1) as u32
}

/// `FormatMessageW`, the part a library uses (Microsoft Learn): `FROM_SYSTEM`, `FROM_STRING`
/// with `%1`..`%99` inserts, `IGNORE_INSERTS`, `ARGUMENT_ARRAY`, `ALLOCATE_BUFFER` and
/// `MAX_WIDTH_MASK` (other widths do not wrap: guess, `docs/native-host.md`). Other sources
/// (`FROM_HMODULE`) or flags fail with `ERROR_INVALID_PARAMETER`.
pub extern "system" fn FormatMessageW(
    flags: u32,
    source: *const c_void,
    id: u32,
    _language: u32,
    out: *mut u16,
    size: u32,
    args: *const c_void,
) -> u32 {
    const ALLOCATE_BUFFER: u32 = 0x100;
    const IGNORE_INSERTS: u32 = 0x200;
    const FROM_STRING: u32 = 0x400;
    const FROM_SYSTEM: u32 = 0x1000;
    const ARGUMENT_ARRAY: u32 = 0x2000;
    const MAX_WIDTH_MASK: u32 = 0xFF;
    let known = ALLOCATE_BUFFER | IGNORE_INSERTS | FROM_STRING | FROM_SYSTEM | ARGUMENT_ARRAY;
    let text = match flags & (FROM_STRING | FROM_SYSTEM) {
        _ if flags & !(known | MAX_WIDTH_MASK) != 0 || out.is_null() => None,
        FROM_SYSTEM => {
            let text = system_message(id);
            Some(if flags & MAX_WIDTH_MASK == MAX_WIDTH_MASK {
                text.trim_end_matches("\r\n").to_owned()
            } else {
                text
            })
        }
        FROM_STRING if !source.is_null() => {
            let format = files::wide_str(source.cast());
            let args = match () {
                () if flags & IGNORE_INSERTS != 0 => None,
                () if flags & ARGUMENT_ARRAY != 0 => Some(args.cast::<u64>()),
                // SAFETY: without `ARGUMENT_ARRAY`, `args` is a `va_list *`.
                () if !args.is_null() => Some(unsafe { args.cast::<*const u64>().read() }),
                () => Some(std::ptr::null()),
            };
            expand(&format, args)
        }
        _ => None,
    };
    let Some(text) = text else {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    let len = (units.len() - 1) as u32;
    if flags & ALLOCATE_BUFFER != 0 {
        // shortcut: leaked, as `FormatMessageA`'s, since `LocalFree` keeps nothing to free; give
        // them a heap if a title formats many messages.
        let leaked: &'static mut [u16] = Box::leak(units.into_boxed_slice());
        // SAFETY: with ALLOCATE_BUFFER `out` is a `wchar_t **`.
        unsafe { out.cast::<*mut u16>().write(leaked.as_mut_ptr()) };
        return len;
    }
    if units.len() > size as usize {
        set_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` UTF-16 units.
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len()) };
    len
}

/// `FROM_SYSTEM`'s text for `id`, a Win32 error or the `HRESULT` of one, ending in "\r\n" as
/// Windows' do: its English text for common errors, else "Error 0x%08X". Guess: Windows fails
/// with `ERROR_MR_MID_NOT_FOUND` for an id it has no text for; a title that logs it is better
/// served by the number.
fn system_message(id: u32) -> String {
    let code = if id & 0xFFFF_0000 == 0x8007_0000 {
        id & 0xFFFF
    } else {
        id
    };
    let text = match code {
        0 => "The operation completed successfully.",
        1 => "Incorrect function.",
        2 => "The system cannot find the file specified.",
        3 => "The system cannot find the path specified.",
        4 => "The system cannot open the file.",
        5 => "Access is denied.",
        6 => "The handle is invalid.",
        8 => "Not enough memory resources are available to process this command.",
        14 => "Not enough memory resources are available to complete this operation.",
        50 => "The request is not supported.",
        87 => "The parameter is incorrect.",
        120 => "This function is not supported on this system.",
        122 => "The data area passed to a system call is too small.",
        0x8000_4001 => "Not implemented",
        0x8000_4002 => "No such interface supported",
        0x8000_4003 => "Invalid pointer",
        0x8000_4005 => "Unspecified error",
        _ => return format!("Error 0x{id:08X}\r\n"),
    };
    format!("{text}\r\n")
}

/// Expands a `FROM_STRING` message: `%1`..`%99` with an optional `!printf!` of `s`, `ls`, `ws`,
/// `d`, `i`, `u`, `x` or `X` (`!s!` when absent), and the escapes `%0` (ends the text), `%n`,
/// `%t`, `%%`, `%.`, `%!` and `% `. Arguments are 64-bit slots from `args`; `None` passes the
/// inserts through (`IGNORE_INSERTS`). `None` back for another `printf` or no arguments.
fn expand(format: &[u16], args: Option<*const u64>) -> Option<String> {
    let chars: Vec<char> = String::from_utf16_lossy(format).chars().collect();
    let mut text = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        if c != '%' {
            text.push(c);
            continue;
        }
        let Some(&next) = chars.get(i) else {
            text.push('%');
            break;
        };
        i += 1;
        match next {
            '0' => return Some(text),
            'n' => text.push_str("\r\n"),
            't' => text.push('\t'),
            '1'..='9' => {
                let start = i - 2;
                let mut n = next as usize - '0' as usize;
                if let Some(d) = chars.get(i).and_then(|c| c.to_digit(10)) {
                    n = n * 10 + d as usize;
                    i += 1;
                }
                let mut spec = String::from("s");
                if chars.get(i) == Some(&'!') {
                    let end = chars[i + 1..].iter().position(|&c| c == '!')? + i + 1;
                    spec = chars[i + 1..end].iter().collect();
                    i = end + 1;
                }
                let Some(args) = args else {
                    text.extend(&chars[start..i]);
                    continue;
                };
                if args.is_null() {
                    return None;
                }
                // SAFETY: the title passes an argument for each insert it uses.
                let arg = unsafe { args.add(n - 1).read_unaligned() };
                match spec.as_str() {
                    "s" | "ls" | "ws" if arg == 0 => return None,
                    "s" | "ls" | "ws" => {
                        text.push_str(&String::from_utf16_lossy(&files::wide_str(arg as _)));
                    }
                    "d" | "i" => text.push_str(&(arg as u32 as i32).to_string()),
                    "u" => text.push_str(&(arg as u32).to_string()),
                    "x" => text.push_str(&format!("{:x}", arg as u32)),
                    "X" => text.push_str(&format!("{:X}", arg as u32)),
                    _ => return None,
                }
            }
            other => text.push(other),
        }
    }
    Some(text)
}

pub extern "system" fn LocalFree(memory: *mut c_void) -> *mut c_void {
    let _ = memory;
    std::ptr::null_mut()
}

pub extern "system" fn GlobalFree(memory: *mut c_void) -> *mut c_void {
    LocalFree(memory)
}

pub extern "system" fn EncodePointer(pointer: *mut c_void) -> *mut c_void {
    pointer
}

pub extern "system" fn DecodePointer(pointer: *mut c_void) -> *mut c_void {
    pointer
}

// Time.

pub(super) fn now_ticks() -> u64 {
    EPOCH_DIFFERENCE + (clock::unix_time().as_nanos() / 100) as u64
}

/// Seconds east of UTC at the current time.
fn local_offset() -> i64 {
    let now = (now_ticks() - EPOCH_DIFFERENCE) / TICKS_PER_SECOND;
    let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
    // SAFETY: `localtime_r` fills the structure it is given.
    unsafe {
        localtime_r(&raw const now as *const i64, tm.as_mut_ptr());
        tm.assume_init().gmtoff
    }
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = i64::from(if m > 2 { m - 3 } else { m + 9 });
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `SYSTEMTIME`: year, month, day of week, day, hour, minute, second, ms.
type SystemTimeFields = [u16; 8];

fn to_system_time(ticks: u64) -> SystemTimeFields {
    let days = (ticks / TICKS_PER_DAY) as i64;
    let rest = ticks % TICKS_PER_DAY;
    let (y, m, d) = civil_from_days(days - DAYS_1601_TO_1970);
    let seconds = rest / TICKS_PER_SECOND;
    [
        y as u16,
        m as u16,
        ((days + 1) % 7) as u16,
        d as u16,
        (seconds / 3600) as u16,
        (seconds / 60 % 60) as u16,
        (seconds % 60) as u16,
        (rest % TICKS_PER_SECOND / 10_000) as u16,
    ]
}

fn days_in_month(year: u16, month: u16) -> u16 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap =
                (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
            if leap { 29 } else { 28 }
        }
        _ => 0,
    }
}

fn from_system_time(t: &SystemTimeFields) -> Option<u64> {
    let [y, m, _, d, h, mi, s, ms] = *t;
    if !(1601..=30827).contains(&y)
        || !(1..=12).contains(&m)
        || d == 0
        || d > days_in_month(y, m)
        || h > 23
        || mi > 59
        || s > 59
        || ms > 999
    {
        return None;
    }
    let days = days_from_civil(i64::from(y), u32::from(m), u32::from(d)) + DAYS_1601_TO_1970;
    let days = u64::try_from(days).ok()?;
    let seconds = u64::from(h) * 3600 + u64::from(mi) * 60 + u64::from(s);
    Some(days * TICKS_PER_DAY + seconds * TICKS_PER_SECOND + u64::from(ms) * 10_000)
}

pub extern "system" fn GetSystemTimeAsFileTime(out: *mut u64) {
    // SAFETY: a FILETIME (two words, 4-byte aligned).
    unsafe { out.write_unaligned(now_ticks()) };
}

pub extern "system" fn GetSystemTimePreciseAsFileTime(out: *mut u64) {
    GetSystemTimeAsFileTime(out);
}

pub extern "system" fn GetSystemTime(out: *mut SystemTimeFields) {
    // SAFETY: a SYSTEMTIME.
    unsafe { out.write_unaligned(to_system_time(now_ticks())) };
}

pub extern "system" fn GetLocalTime(out: *mut SystemTimeFields) {
    let ticks = now_ticks().wrapping_add_signed(local_offset() * TICKS_PER_SECOND as i64);
    // SAFETY: a SYSTEMTIME.
    unsafe { out.write_unaligned(to_system_time(ticks)) };
}

pub extern "system" fn FileTimeToSystemTime(ft: *const u64, out: *mut SystemTimeFields) -> i32 {
    if ft.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a FILETIME and a SYSTEMTIME.
    unsafe { out.write_unaligned(to_system_time(ft.read_unaligned())) };
    1
}

pub extern "system" fn SystemTimeToFileTime(st: *const SystemTimeFields, out: *mut u64) -> i32 {
    if st.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a SYSTEMTIME and a FILETIME.
    let fields = unsafe { st.read_unaligned() };
    match from_system_time(&fields) {
        Some(ticks) => {
            // SAFETY: as above.
            unsafe { out.write_unaligned(ticks) };
            1
        }
        None => {
            set_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

pub extern "system" fn FileTimeToLocalFileTime(ft: *const u64, out: *mut u64) -> i32 {
    if ft.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: two FILETIMEs.
    unsafe {
        out.write_unaligned(
            ft.read_unaligned()
                .wrapping_add_signed(local_offset() * TICKS_PER_SECOND as i64),
        )
    };
    1
}

pub extern "system" fn LocalFileTimeToFileTime(ft: *const u64, out: *mut u64) -> i32 {
    if ft.is_null() || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: two FILETIMEs.
    unsafe {
        out.write_unaligned(
            ft.read_unaligned()
                .wrapping_add_signed(-local_offset() * TICKS_PER_SECOND as i64),
        )
    };
    1
}

/// `GetDateFormatEx` and `GetTimeFormatEx`: ISO 8601, whatever the format
/// asked for.
fn format_time(time: *const SystemTimeFields, date: bool, out: *mut u16, size: i32) -> i32 {
    let t = if time.is_null() {
        to_system_time(now_ticks().wrapping_add_signed(local_offset() * TICKS_PER_SECOND as i64))
    } else {
        // SAFETY: a SYSTEMTIME.
        unsafe { time.read_unaligned() }
    };
    let text = if date {
        format!("{:04}-{:02}-{:02}", t[0], t[1], t[3])
    } else {
        format!("{:02}:{:02}:{:02}", t[4], t[5], t[6])
    };
    write_wide(&text, out, size)
}

pub extern "system" fn GetDateFormatEx(
    _locale: *const u16,
    _flags: u32,
    time: *const SystemTimeFields,
    _format: *const u16,
    out: *mut u16,
    size: i32,
    _calendar: *const u16,
) -> i32 {
    format_time(time, true, out, size)
}

pub extern "system" fn GetTimeFormatEx(
    _locale: *const u16,
    _flags: u32,
    time: *const SystemTimeFields,
    _format: *const u16,
    out: *mut u16,
    size: i32,
) -> i32 {
    format_time(time, false, out, size)
}

// System information.

fn cpus() -> u32 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as u32)
}

pub extern "system" fn GetNativeSystemInfo(out: *mut u8) {
    // SYSTEM_INFO, 48 bytes.
    let n = cpus();
    let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    // SAFETY: the title's SYSTEM_INFO.
    unsafe {
        std::ptr::write_bytes(out, 0, 48);
        out.cast::<u16>().write_unaligned(9); // PROCESSOR_ARCHITECTURE_AMD64
        out.add(4).cast::<u32>().write_unaligned(4096);
        out.add(8).cast::<u64>().write_unaligned(0x1_0000);
        out.add(16).cast::<u64>().write_unaligned(0x7FFF_FFFE_FFFF);
        out.add(24).cast::<u64>().write_unaligned(mask);
        out.add(32).cast::<u32>().write_unaligned(n.min(64));
        out.add(36).cast::<u32>().write_unaligned(8664);
        out.add(40).cast::<u32>().write_unaligned(0x1_0000);
        out.add(44).cast::<u16>().write_unaligned(0x17);
    }
}

pub extern "system" fn GetSystemInfo(out: *mut u8) {
    GetNativeSystemInfo(out);
}

pub extern "system" fn GlobalMemoryStatusEx(out: *mut u8) -> i32 {
    let (fast, standard) = baremetal_gpu::console::current().title_memory();
    let total = (fast + standard) as u64;
    // MEMORYSTATUSEX, 64 bytes.
    // SAFETY: the title's structure.
    unsafe {
        out.add(4).cast::<u32>().write_unaligned(25);
        for (at, value) in [
            (8, total),
            (16, total * 3 / 4),
            (24, total),
            (32, total * 3 / 4),
            (40, 0x7FFF_FFFE_0000),
            (48, 0x7FFF_0000_0000),
            (56, 0),
        ] {
            out.add(at).cast::<u64>().write_unaligned(value);
        }
    }
    1
}

pub extern "system" fn GetLogicalProcessorInformation(out: *mut u8, length: *mut u32) -> i32 {
    if length.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION is 32 bytes: one entry per
    // core, and one for the package.
    let n = cpus().min(64);
    let needed = (n + 1) * 32;
    // SAFETY: the title's length word and buffer.
    unsafe {
        if out.is_null() || length.read_unaligned() < needed {
            length.write_unaligned(needed);
            set_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        std::ptr::write_bytes(out, 0, needed as usize);
        for i in 0..n {
            out.add(i as usize * 32)
                .cast::<u64>()
                .write_unaligned(1 << i);
        }
        let package = out.add(n as usize * 32);
        package
            .cast::<u64>()
            .write_unaligned(if n == 64 { u64::MAX } else { (1 << n) - 1 });
        package.add(8).cast::<u32>().write_unaligned(3);
        length.write_unaligned(needed);
    }
    1
}

pub extern "system" fn IsProcessorFeaturePresent(feature: u32) -> i32 {
    // SSE and later, RDTSC, NX, cmpxchg16b, XSAVE, RDRAND: the console's CPU has them.
    // AVX and AVX2 (39, 40) too: the recompiled code lifts them (#166).
    // The GDK reference says the Series X|S CPU supports AVX2, BMI and FMA, and not AVX-512.
    // guess: the console's own `IsProcessorFeaturePresent` also answers yes for AVX and AVX2;
    // the reference gives the instruction sets, not that function's answers.
    // Not `__fastfail` (23): a failure then goes through `abort`, which we log.
    i32::from(
        matches!(feature, 6 | 8 | 10 | 12 | 13 | 14 | 17 | 28 | 36 | 37 | 38 | 39 | 40),
    )
}

pub extern "system" fn IsDebuggerPresent() -> i32 {
    0
}

pub extern "system" fn UnhandledExceptionFilter(_info: *const c_void) -> i32 {
    0 // EXCEPTION_CONTINUE_SEARCH
}

pub extern "system" fn RtlCaptureStackBackTrace(
    _skip: u32,
    _count: u32,
    _frames: *mut *mut c_void,
    hash: *mut u32,
) -> u16 {
    if !hash.is_null() {
        // SAFETY: the title's hash word.
        unsafe { hash.write(0) };
    }
    0
}

/// The old form of `RtlUnwindEx`, with no context to start from.
pub extern "system" fn RtlUnwind(
    target_frame: u64,
    target_ip: usize,
    record: *mut seh::context::ExceptionRecord,
    value: u64,
) {
    // SAFETY: the title's own call; the unwinder checks what it walks.
    unsafe {
        seh::api::unwind_ex(
            target_frame,
            target_ip,
            record,
            value,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
}

pub extern "system" fn WerRegisterFile(_file: *const u16, _kind: u32, _flags: u32) -> i32 {
    0
}

// Processes and threads.

pub extern "system" fn GetCurrentProcess() -> isize {
    -1
}

pub extern "system" fn GetCurrentThread() -> isize {
    -2
}

pub extern "system" fn GetProcessId(process: isize) -> u32 {
    if super::is_current_process(process as *mut c_void) {
        std::process::id()
    } else {
        set_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub extern "system" fn OpenThread(_access: u32, _inherit: i32, id: u32) -> *mut c_void {
    if id == 0 {
        set_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    if id == thread::current_id() {
        return new_handle(Object::Thread(super::current_thread_object()));
    }
    match super::thread_by_id(id) {
        Some(t) => new_handle(Object::Thread(t)),
        None => {
            set_error(ERROR_INVALID_PARAMETER);
            std::ptr::null_mut()
        }
    }
}

pub extern "system" fn GetThreadPriority(_thread: *mut c_void) -> i32 {
    0
}

pub extern "system" fn SetThreadPriority(_thread: *mut c_void, _priority: i32) -> i32 {
    1
}

pub extern "system" fn SetProcessPriorityBoost(_process: isize, _disable: i32) -> i32 {
    1
}

pub extern "system" fn SetThreadIdealProcessorEx(
    _thread: *mut c_void,
    _ideal: *const u8,
    previous: *mut u8,
) -> i32 {
    if !previous.is_null() {
        // SAFETY: a PROCESSOR_NUMBER (group u16, number u8, reserved u8).
        unsafe { std::ptr::write_bytes(previous, 0, 4) };
    }
    1
}

pub extern "system" fn GetThreadGroupAffinity(_thread: *mut c_void, out: *mut u8) -> i32 {
    let n = cpus().min(64);
    // GROUP_AFFINITY: Mask u64, Group u16, 6 reserved bytes.
    // SAFETY: the title's structure.
    unsafe {
        std::ptr::write_bytes(out, 0, 16);
        out.cast::<u64>()
            .write_unaligned(if n == 64 { u64::MAX } else { (1 << n) - 1 });
    }
    1
}

pub extern "system" fn SetThreadGroupAffinity(
    _thread: *mut c_void,
    _affinity: *const u8,
    previous: *mut u8,
) -> i32 {
    if !previous.is_null() {
        GetThreadGroupAffinity(_thread, previous);
    }
    1
}

pub extern "system" fn SetThreadAffinityMask(_thread: *mut c_void, _mask: usize) -> usize {
    usize::MAX >> (64 - cpus().min(64))
}

pub extern "system" fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize) {
    // SAFETY: the calling thread's own TEB, and the title's two words.
    unsafe {
        let teb = teb::current();
        high.write(teb.add(teb::OFF_STACK_BASE).cast::<usize>().read());
        low.write(teb.add(teb::OFF_STACK_LIMIT).cast::<usize>().read());
    }
}

pub extern "system" fn GetStartupInfoW(out: *mut u8) {
    // STARTUPINFOW is 104 bytes, `cb` first.
    // SAFETY: the title's structure.
    unsafe {
        std::ptr::write_bytes(out, 0, 104);
        out.cast::<u32>().write_unaligned(104);
    }
}

fn command_line() -> &'static [u16] {
    static LINE: LazyLock<Vec<u16>> = LazyLock::new(|| {
        let name = crate::runtime::main_image()
            .and_then(crate::runtime::image_path)
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "title.exe".into());
        format!("\"{name}\"").encode_utf16().chain([0]).collect()
    });
    &LINE
}

pub extern "system" fn GetCommandLineW() -> *const u16 {
    command_line().as_ptr()
}

pub extern "system" fn GetCommandLineA() -> *const u8 {
    static LINE: LazyLock<Vec<u8>> = LazyLock::new(|| {
        let text = String::from_utf16_lossy(&command_line()[..command_line().len() - 1]);
        text.into_bytes().into_iter().chain([0]).collect()
    });
    LINE.as_ptr()
}

/// The host's environment as the title first sees it; entries that are not UTF-8 are converted
/// with losses rather than panicking.
pub(crate) fn host_env() -> Vec<(String, String)> {
    std::env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect()
}

/// The title's environment (#26): a copy of the host's taken at first use. The title's sets and
/// removes change only this copy, so they never reach the host's environment, where our own
/// switches are read and where `set_var` is unsafe once threads run.
static GUEST_ENV: LazyLock<Mutex<Vec<(String, String)>>> = LazyLock::new(|| Mutex::new(host_env()));

/// The variable `name` of the title's environment, which the C runtime's `getenv` reads too:
/// its own name and its value, matched ignoring case as Windows does.
pub(crate) fn env_entry(name: &str) -> Option<(String, String)> {
    let env = lock(&GUEST_ENV);
    env.iter()
        .find(|(k, _)| k == name)
        .or_else(|| env.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)))
        .cloned()
}

/// Sets `name` in the title's environment (an existing variable of any case keeps its name), or
/// removes every variable of that name in any case for `None`. The caller checks the name.
pub(crate) fn put_guest_env(name: &str, value: Option<&str>) {
    let mut env = lock(&GUEST_ENV);
    let key = env
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map_or_else(|| name.to_string(), |(k, _)| k.clone());
    env.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
    if let Some(v) = value {
        env.push((key, v.to_string()));
    }
}

/// `GetEnvironmentVariable`'s result for `value` and the title's buffer of `size` units: the
/// units written without the NUL, or the room the value and its NUL need.
fn put_env_value<T: Copy + Default>(value: Option<Vec<T>>, buf: *mut T, size: u32) -> u32 {
    let Some(v) = value else {
        set_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    if buf.is_null() || (size as usize) <= v.len() {
        return v.len() as u32 + 1;
    }
    // SAFETY: the title's buffer of `size` units, which holds the value and its NUL.
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), buf, v.len());
        buf.add(v.len()).write(T::default());
    }
    v.len() as u32
}

/// Sets `name` (an existing variable of any case) to `value`, or removes it for `None`.
fn set_env(name: &str, value: Option<&str>) -> i32 {
    // No `=` in a name, as on Windows (its hidden `=C:` ones included).
    if name.is_empty() || name.contains('=') {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    put_guest_env(name, value);
    1
}

pub extern "system" fn GetEnvironmentVariableA(name: *const u8, buf: *mut u8, size: u32) -> u32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a NUL-terminated name.
    let name = String::from_utf8_lossy(unsafe { units(name, -1) });
    put_env_value(env_entry(&name).map(|(_, v)| v.into_bytes()), buf, size)
}

pub extern "system" fn GetEnvironmentVariableW(name: *const u16, buf: *mut u16, size: u32) -> u32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: a NUL-terminated name.
    let name = String::from_utf16_lossy(unsafe { units(name, -1) });
    put_env_value(env_entry(&name).map(|(_, v)| v.encode_utf16().collect()), buf, size)
}

pub extern "system" fn SetEnvironmentVariableA(name: *const u8, value: *const u8) -> i32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: NUL-terminated strings; a null value removes the variable.
    let (name, value) = unsafe {
        (
            String::from_utf8_lossy(units(name, -1)).into_owned(),
            (!value.is_null()).then(|| String::from_utf8_lossy(units(value, -1)).into_owned()),
        )
    };
    set_env(&name, value.as_deref())
}

pub extern "system" fn SetEnvironmentVariableW(name: *const u16, value: *const u16) -> i32 {
    if name.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: NUL-terminated strings; a null value removes the variable.
    let (name, value) = unsafe {
        (
            String::from_utf16_lossy(units(name, -1)),
            (!value.is_null()).then(|| String::from_utf16_lossy(units(value, -1))),
        )
    };
    set_env(&name, value.as_deref())
}

pub extern "system" fn GetModuleHandleExW(
    flags: u32,
    name: *const u16,
    out: *mut *mut c_void,
) -> i32 {
    const FROM_ADDRESS: u32 = 4;
    let module = if flags & FROM_ADDRESS != 0 {
        seh::unwind::image_base_of(name as usize).unwrap_or(0) as *mut c_void
    } else {
        crate::modules::kernel::GetModuleHandleW(name)
    };
    if module.is_null() {
        set_error(ERROR_MOD_NOT_FOUND);
        return 0;
    }
    if !out.is_null() {
        // SAFETY: the title's output word.
        unsafe { out.write(module) };
    }
    1
}

/// `MEMORY_BASIC_INFORMATION` (48 bytes) of the page at `address`.
pub extern "system" fn VirtualQuery(address: *const c_void, out: *mut u8, length: usize) -> usize {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_FREE: u32 = 0x10000;
    const MEM_PRIVATE: u32 = 0x20000;
    if length < 48 || out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let page = mem::page_size();
    let at = address as usize & !(page - 1);
    let (base, size, state, protect) = match mem::next_region(at) {
        Some(r) if r.base <= at => {
            let flags = match r.protect {
                Protect::NO_ACCESS => 0x01,
                Protect::READ => 0x02,
                Protect::READ_WRITE => 0x04,
                Protect::READ_EXECUTE => 0x20,
                _ => 0x40,
            };
            let state = if r.protect == Protect::NO_ACCESS {
                MEM_RESERVE
            } else {
                MEM_COMMIT
            };
            // The allocation: the image or the region of ours around it; the Mach region, a
            // run of one protection, only for memory that is neither.
            let base = seh::unwind::image_base_of(at)
                .or_else(|| super::region_at(at).map(|(base, _)| base))
                .unwrap_or(r.base);
            (base, r.base + r.len - at, state, flags)
        }
        next => (
            at,
            next.map_or(1 << 47, |r| r.base).saturating_sub(at),
            MEM_FREE,
            0x01,
        ),
    };
    // SAFETY: the title's 48-byte structure.
    unsafe {
        std::ptr::write_bytes(out, 0, 48);
        out.cast::<usize>().write_unaligned(at);
        out.add(8)
            .cast::<usize>()
            .write_unaligned(if state == MEM_FREE { 0 } else { base });
        out.add(16)
            .cast::<u32>()
            .write_unaligned(if state == MEM_FREE { 0 } else { protect });
        out.add(24).cast::<usize>().write_unaligned(size);
        out.add(32).cast::<u32>().write_unaligned(state);
        out.add(36)
            .cast::<u32>()
            .write_unaligned(if state == MEM_FREE { 1 } else { protect });
        out.add(40)
            .cast::<u32>()
            .write_unaligned(if state == MEM_FREE { 0 } else { MEM_PRIVATE });
    }
    48
}

pub extern "system" fn VirtualQueryEx(
    _process: isize,
    address: *const c_void,
    out: *mut u8,
    length: usize,
) -> usize {
    VirtualQuery(address, out, length)
}

// Synchronisation objects.

/// A mutex object: owned by a thread, recursive, released by that thread.
pub(crate) struct MutexObject {
    free: Semaphore,
    owner: AtomicU32,
    count: AtomicU32,
}

impl MutexObject {
    pub(super) fn new() -> MutexObject {
        MutexObject {
            free: Semaphore::new(1, 1).expect("semaphore"),
            owner: AtomicU32::new(0),
            count: AtomicU32::new(0),
        }
    }

    /// Takes it for the calling thread (again, if it has it).
    pub(crate) fn acquire(&self, timeout: Option<Duration>) -> bool {
        let me = thread::current_id();
        if self.owner.load(Ordering::Acquire) == me {
            self.count.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if !self.free.wait(timeout) {
            return false;
        }
        self.owner.store(me, Ordering::Release);
        self.count.store(1, Ordering::Relaxed);
        true
    }

    /// One release by the owner: `Some(true)` if the mutex is now free for
    /// another thread, `Some(false)` if still recursively owned, or `None` if
    /// the caller does not own it.
    pub(crate) fn release(&self) -> Option<bool> {
        if self.owner.load(Ordering::Acquire) != thread::current_id() {
            return None;
        }
        if self.count.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.owner.store(0, Ordering::Release);
            self.free.release(1);
            Some(true)
        } else {
            Some(false)
        }
    }
}

pub extern "system" fn CreateMutexW(
    _attributes: *const c_void,
    initial_owner: i32,
    _name: *const u16,
) -> *mut c_void {
    let mutex = Arc::new(MutexObject::new());
    if initial_owner != 0 {
        mutex.acquire(Some(Duration::ZERO));
    }
    new_handle(Object::Mutex(mutex))
}

pub extern "system" fn CreateMutexA(
    attributes: *const c_void,
    initial_owner: i32,
    _name: *const u8,
) -> *mut c_void {
    CreateMutexW(attributes, initial_owner, std::ptr::null())
}

pub extern "system" fn CreateMutexExW(
    attributes: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    CreateMutexW(attributes, i32::from(flags & 1 != 0), name)
}

pub extern "system" fn ReleaseMutex(handle: *mut c_void) -> i32 {
    let mutex = super::handle_get(handle, |o| match o {
        Some(Object::Mutex(m)) => Some(m.clone()),
        _ => None,
    });
    let Some(mutex) = mutex else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let Some(freed) = mutex.release() else {
        set_error(ERROR_NOT_OWNER);
        return 0;
    };
    if freed {
        super::sync::signalled();
    }
    1
}

pub extern "system" fn CreateEventA(
    attributes: *const c_void,
    manual_reset: i32,
    initial: i32,
    _name: *const u8,
) -> *mut c_void {
    super::CreateEventW(attributes, manual_reset, initial, std::ptr::null())
}

pub extern "system" fn CreateEventExW(
    attributes: *const c_void,
    _name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    // CREATE_EVENT_MANUAL_RESET 1, CREATE_EVENT_INITIAL_SET 2.
    super::CreateEventW(
        attributes,
        i32::from(flags & 1 != 0),
        i32::from(flags & 2 != 0),
        std::ptr::null(),
    )
}

pub extern "system" fn CreateSemaphoreExW(
    attributes: *const c_void,
    initial: i32,
    max: i32,
    _name: *const u16,
    _flags: u32,
    _access: u32,
) -> *mut c_void {
    super::CreateSemaphoreW(attributes, initial, max, std::ptr::null())
}

/// A waitable timer: an event driven by at most one worker thread per timer,
/// with `reset`, `set`, re-arm and cancellation serialised under `state`.
pub(crate) struct TimerObject {
    pub(crate) event: Arc<Event>,
    inner: Arc<TimerInner>,
}

struct TimerInner {
    event: Arc<Event>,
    state: Mutex<TimerState>,
    changed: Condvar,
}

#[derive(Default)]
struct TimerState {
    generation: u64,
    arm: Option<(Instant, Duration)>,
    worker_running: bool,
    closed: bool,
}

impl Drop for TimerObject {
    fn drop(&mut self) {
        let mut st = lock(&self.inner.state);
        st.closed = true;
        st.arm = None;
        self.inner.changed.notify_all();
    }
}

fn timer_worker(inner: Arc<TimerInner>) {
    let mut st = lock(&inner.state);
    loop {
        if st.closed {
            st.worker_running = false;
            return;
        }
        let Some((deadline, period)) = st.arm else {
            st.worker_running = false;
            return;
        };
        let generation = st.generation;
        let now = Instant::now();
        if now >= deadline {
            inner.event.set();
            st.arm = (!period.is_zero()).then(|| (now + period, period));
            drop(st);
            super::sync::signalled();
            st = lock(&inner.state);
            continue;
        }
        st = inner
            .changed
            .wait_timeout_while(st, deadline - now, |s| !s.closed && s.generation == generation)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

pub extern "system" fn CreateWaitableTimerW(
    _attributes: *const c_void,
    manual_reset: i32,
    _name: *const u16,
) -> *mut c_void {
    let Ok(event) = Event::new(manual_reset != 0, false) else {
        set_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let event = Arc::new(event);
    let inner = Arc::new(TimerInner {
        event: event.clone(),
        state: Mutex::default(),
        changed: Condvar::new(),
    });
    new_handle(Object::Timer(Arc::new(TimerObject { event, inner })))
}

pub extern "system" fn CreateWaitableTimerExW(
    attributes: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> *mut c_void {
    CreateWaitableTimerW(attributes, i32::from(flags & 1 != 0), name)
}

/// How long until `due` (negative: relative, 100 ns; positive: an absolute FILETIME).
fn until(due: i64) -> Duration {
    let ticks = if due < 0 {
        due.unsigned_abs()
    } else {
        // shortcut: waits use host time at debug rates, scale wait durations if virtual deadlines must match them.
        (due as u64).saturating_sub(now_ticks())
    };
    Duration::from_nanos(ticks.saturating_mul(100))
}

fn timer_of(handle: *mut c_void) -> Option<Arc<TimerObject>> {
    super::handle_get(handle, |o| match o {
        Some(Object::Timer(t)) => Some(t.clone()),
        _ => None,
    })
}

// shortcut: the completion routine of `SetWaitableTimer` never runs (it
// needs an alertable wait); the event is what titles wait on.
pub extern "system" fn SetWaitableTimer(
    handle: *mut c_void,
    due: *const i64,
    period_ms: i32,
    _routine: *const c_void,
    _arg: *const c_void,
    _resume: i32,
) -> i32 {
    if due.is_null() || period_ms < 0 {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(timer) = timer_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: checked non-null; the title's due time.
    let first = until(unsafe { due.read_unaligned() });
    let period = Duration::from_millis(period_ms as u64);
    let now = Instant::now();
    let mut st = lock(&timer.inner.state);
    st.generation = st.generation.wrapping_add(1);
    timer.event.reset();
    let fired_now = first.is_zero();
    if fired_now {
        timer.event.set();
        st.arm = (!period.is_zero()).then(|| (now + period, period));
    } else {
        st.arm = Some((now + first, period));
    }
    if st.arm.is_some() && !st.worker_running {
        st.worker_running = true;
        let inner = timer.inner.clone();
        std::thread::spawn(move || timer_worker(inner));
    } else {
        timer.inner.changed.notify_all();
    }
    drop(st);
    if fired_now {
        super::sync::signalled();
    }
    1
}

pub extern "system" fn SetWaitableTimerEx(
    handle: *mut c_void,
    due: *const i64,
    period_ms: i32,
    routine: *const c_void,
    arg: *const c_void,
    _context: *const c_void,
    _tolerable: u32,
) -> i32 {
    SetWaitableTimer(handle, due, period_ms, routine, arg, 0)
}

pub extern "system" fn CancelWaitableTimer(handle: *mut c_void) -> i32 {
    let Some(timer) = timer_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut st = lock(&timer.inner.state);
    st.generation = st.generation.wrapping_add(1);
    st.arm = None;
    timer.inner.changed.notify_all();
    1
}

// Interlocked singly linked lists: the header is ours (head pointer, depth),
// every access goes through one lock.

static SLISTS: Mutex<()> = Mutex::new(());

pub extern "system" fn InitializeSListHead(head: *mut usize) {
    // SAFETY: a 16-byte SLIST_HEADER.
    unsafe {
        head.write(0);
        head.add(1).write(0);
    }
}

pub extern "system" fn InterlockedPushEntrySList(
    head: *mut usize,
    entry: *mut usize,
) -> *mut usize {
    let _held = lock(&SLISTS);
    // SAFETY: the header and the entry (whose first word links to the next).
    unsafe {
        let first = head.read();
        entry.write(first);
        head.write(entry as usize);
        head.add(1).write(head.add(1).read() + 1);
        first as *mut usize
    }
}

pub extern "system" fn InterlockedPopEntrySList(head: *mut usize) -> *mut usize {
    let _held = lock(&SLISTS);
    // SAFETY: as above.
    unsafe {
        let first = head.read() as *mut usize;
        if !first.is_null() {
            head.write(first.read());
            head.add(1).write(head.add(1).read() - 1);
        }
        first
    }
}

pub extern "system" fn InterlockedFlushSList(head: *mut usize) -> *mut usize {
    let _held = lock(&SLISTS);
    // SAFETY: as above.
    unsafe {
        let first = head.read();
        head.write(0);
        head.add(1).write(0);
        first as *mut usize
    }
}

pub extern "system" fn QueryDepthSList(head: *const usize) -> u16 {
    let _held = lock(&SLISTS);
    // SAFETY: as above.
    unsafe { head.add(1).read() as u16 }
}

const INIT_ONCE_CHECK_ONLY: u32 = 0x1;
const INIT_ONCE_ASYNC: u32 = 0x2;
const INIT_ONCE_INIT_FAILED: u32 = 0x4;
const ERROR_GEN_FAILURE: u32 = 31;

pub extern "system" fn InitOnceInitialize(once: *mut AtomicU64) {
    if !once.is_null() {
        // SAFETY: the caller's pointer-sized `INIT_ONCE` word.
        unsafe { (*once).store(0, Ordering::Release) };
    }
}

/// `InitOnce` state machine over a 64-bit word: low two bits hold `0` (new), `1` (synchronous
/// init running), `2` (done, context in `state & !3`), or `3` (`INIT_ONCE_ASYNC` running).
pub extern "system" fn InitOnceBeginInitialize(
    once: *mut AtomicU64,
    flags: u32,
    pending: *mut i32,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null()
        || pending.is_null()
        || flags & !(INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC) != 0
        || flags & (INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC)
            == (INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC)
    {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the caller's pointer-sized `INIT_ONCE` word.
    let word = unsafe { &*once };
    if flags & INIT_ONCE_CHECK_ONLY != 0 {
        let state = word.load(Ordering::Acquire);
        if state & 3 == 2 {
            // SAFETY: validated non-null `pending`; optional `context`.
            unsafe {
                pending.write(0);
                if !context.is_null() {
                    context.write((state & !3) as *mut c_void);
                }
            }
            return 1;
        }
        set_error(ERROR_GEN_FAILURE);
        return 0;
    }
    if flags & INIT_ONCE_ASYNC != 0 {
        loop {
            let state = word.load(Ordering::Acquire);
            if state & 3 == 2 {
                // SAFETY: as above.
                unsafe {
                    pending.write(0);
                    if !context.is_null() {
                        context.write((state & !3) as *mut c_void);
                    }
                }
                return 1;
            }
            if state & 3 == 1 {
                set_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if state == 3
                || word
                    .compare_exchange_weak(0, 3, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                // SAFETY: validated non-null `pending`.
                unsafe { pending.write(1) };
                return 1;
            }
        }
    }
    loop {
        let state = word.load(Ordering::Acquire);
        if state & 3 == 2 {
            // SAFETY: as above.
            unsafe {
                pending.write(0);
                if !context.is_null() {
                    context.write((state & !3) as *mut c_void);
                }
            }
            return 1;
        }
        if state & 3 == 3 {
            set_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if state == 0 {
            if word
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                // SAFETY: validated non-null `pending`.
                unsafe { pending.write(1) };
                return 1;
            }
            continue;
        }
        let in_progress = 1u64;
        super::sync::WaitOnAddress(
            once.cast(),
            (&raw const in_progress).cast(),
            8,
            super::INFINITE,
        );
    }
}

pub extern "system" fn InitOnceComplete(
    once: *mut AtomicU64,
    flags: u32,
    context: *mut c_void,
) -> i32 {
    if once.is_null()
        || flags & !(INIT_ONCE_ASYNC | INIT_ONCE_INIT_FAILED) != 0
        || flags & (INIT_ONCE_ASYNC | INIT_ONCE_INIT_FAILED)
            == (INIT_ONCE_ASYNC | INIT_ONCE_INIT_FAILED)
        || (flags & INIT_ONCE_INIT_FAILED != 0 && !context.is_null())
        || (flags & INIT_ONCE_INIT_FAILED == 0 && (context as usize) & 3 != 0)
    {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the caller's pointer-sized `INIT_ONCE` word.
    let word = unsafe { &*once };
    if flags & INIT_ONCE_ASYNC != 0 {
        return match word.compare_exchange(3, context as u64 | 2, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => 1,
            Err(state) => {
                set_error(if state & 3 == 2 {
                    ERROR_GEN_FAILURE
                } else {
                    ERROR_INVALID_PARAMETER
                });
                0
            }
        };
    }
    let next = if flags & INIT_ONCE_INIT_FAILED != 0 {
        0
    } else {
        context as u64 | 2
    };
    match word.compare_exchange(1, next, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {
            super::sync::WakeByAddressAll(once.cast());
            1
        }
        Err(_) => {
            set_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

/// `InitOnceExecuteOnce`: synchronous callback wrapper over [`InitOnceBeginInitialize`].
pub extern "system" fn InitOnceExecuteOnce(
    once: *mut AtomicU64,
    init: usize,
    parameter: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    let mut pending = 0;
    if InitOnceBeginInitialize(once, 0, &mut pending, context) == 0 {
        return 0;
    }
    if pending == 0 {
        return 1;
    }
    // SAFETY: validated non-null in `InitOnceBeginInitialize`.
    let word = unsafe { &*once };
    let mut result: *mut c_void = std::ptr::null_mut();
    // SAFETY: the title's own init routine, `BOOL (INIT_ONCE *, PVOID, PVOID *)`.
    let ok = unsafe {
        crate::title::call_win64(
            init,
            &[once as u64, parameter as u64, &raw mut result as u64],
        )
    } as u32
        != 0;
    if ok {
        word.store((result as u64 & !3) | 2, Ordering::Release);
        super::sync::WakeByAddressAll(once.cast());
        if !context.is_null() {
            // SAFETY: the title's output word.
            unsafe { context.write((result as usize & !3) as *mut c_void) };
        }
        1
    } else {
        word.store(0, Ordering::Release);
        super::sync::WakeByAddressAll(once.cast());
        0
    }
}

// Fiber local storage, per thread (a fiber is a thread here), with `PFLS_CALLBACK_FUNCTION`
// destructors invoked on `FlsFree` and at thread exit.

const FLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
const FLS_SLOTS: usize = 4096;

#[derive(Clone, Copy)]
struct FlsSlot {
    used: bool,
    generation: u32,
    callback: usize,
}

#[derive(Default)]
struct FlsTable {
    slots: Vec<FlsSlot>,
    threads: std::collections::HashMap<u64, Arc<Mutex<Vec<(u32, usize)>>>>,
}

static FLS: LazyLock<Mutex<FlsTable>> = LazyLock::new(Default::default);
static NEXT_FLS_THREAD: AtomicU64 = AtomicU64::new(1);

/// Active generation for each allocated slot (`0` while unallocated), allowing lock-free
/// fast-path checks in `FlsGetValue`.
static FLS_GENERATION: [AtomicU32; FLS_SLOTS] = [const { AtomicU32::new(0) }; FLS_SLOTS];

struct FlsThread {
    id: u64,
    values: Arc<Mutex<Vec<(u32, usize)>>>,
    cleaned: std::cell::Cell<bool>,
}

impl Drop for FlsThread {
    fn drop(&mut self) {
        if !self.cleaned.replace(true) {
            let _ = std::panic::catch_unwind(|| {
                drain_fls_thread(self.id, &self.values);
            });
        }
    }
}

thread_local! {
    static FLS_THREAD: FlsThread = {
        let id = NEXT_FLS_THREAD.fetch_add(1, Ordering::Relaxed);
        let values = Arc::new(Mutex::new(Vec::new()));
        lock(&FLS).threads.insert(id, values.clone());
        FlsThread {
            id,
            values,
            cleaned: std::cell::Cell::new(false),
        }
    };
}

fn drain_fls_thread(id: u64, values: &Arc<Mutex<Vec<(u32, usize)>>>) {
    // Allow up to two passes in case an FLS callback writes another allocated slot.
    for _ in 0..2 {
        let len = lock(values).len();
        let mut ran = false;
        for index in 0..len {
            let call = {
                let table = lock(&FLS);
                let mut vals = lock(values);
                match (table.slots.get(index), vals.get_mut(index)) {
                    (Some(slot), Some(entry))
                        if slot.used && entry.0 == slot.generation && entry.1 != 0 =>
                    {
                        let value = entry.1;
                        *entry = (0, 0);
                        (slot.callback != 0).then_some((slot.callback, value))
                    }
                    _ => None,
                }
            };
            if let Some((cb, value)) = call {
                ran = true;
                // SAFETY: `PFLS_CALLBACK_FUNCTION` (`void WINAPI(PVOID)`) in title/bridge ABI.
                unsafe { native::call_win64(cb, &[value as u64]) };
            }
        }
        if !ran {
            break;
        }
    }
    lock(&FLS).threads.remove(&id);
}

/// Runs FLS destructors on the exiting thread before its handle signals completion.
pub(crate) fn fls_thread_exit() {
    let _ = FLS_THREAD.try_with(|t| {
        if !t.cleaned.replace(true) {
            drain_fls_thread(t.id, &t.values);
        }
    });
}

pub extern "system" fn FlsAlloc(callback: usize) -> u32 {
    let mut table = lock(&FLS);
    let free = table
        .slots
        .iter()
        .position(|s| !s.used)
        .unwrap_or(table.slots.len());
    if free >= FLS_SLOTS {
        set_error(ERROR_INVALID_PARAMETER);
        return FLS_OUT_OF_INDEXES;
    }
    if free == table.slots.len() {
        table.slots.push(FlsSlot {
            used: false,
            generation: 0,
            callback: 0,
        });
    }
    let slot = &mut table.slots[free];
    slot.generation = slot.generation.wrapping_add(1).max(1);
    slot.used = true;
    slot.callback = callback;
    FLS_GENERATION[free].store(slot.generation, Ordering::Release);
    free as u32
}

pub extern "system" fn FlsFree(index: u32) -> i32 {
    let i = index as usize;
    let (callback, pending) = {
        let mut table = lock(&FLS);
        let Some(slot) = table.slots.get_mut(i) else {
            set_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if !slot.used {
            set_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let generation = slot.generation;
        let callback = std::mem::replace(&mut slot.callback, 0);
        slot.used = false;
        FLS_GENERATION[i].store(0, Ordering::Release);
        let mut pending = Vec::new();
        for values in table.threads.values() {
            let mut vals = lock(values);
            if let Some(entry) = vals.get_mut(i)
                && entry.0 == generation
            {
                let v = entry.1;
                *entry = (0, 0);
                if callback != 0 && v != 0 {
                    pending.push(v);
                }
            }
        }
        (callback, pending)
    };
    for value in pending {
        // SAFETY: `PFLS_CALLBACK_FUNCTION` (`void WINAPI(PVOID)`) in title/bridge ABI.
        unsafe { native::call_win64(callback, &[value as u64]) };
    }
    1
}

pub extern "system" fn FlsGetValue(index: u32) -> usize {
    set_error(0);
    let Some(slot_gen) = FLS_GENERATION.get(index as usize) else {
        return 0;
    };
    let generation = slot_gen.load(Ordering::Acquire);
    if generation == 0 {
        return 0;
    }
    FLS_THREAD
        .try_with(|t| match lock(&t.values).get(index as usize) {
            Some(&(set_in, value)) if set_in == generation => value,
            _ => 0,
        })
        .unwrap_or(0)
}

pub extern "system" fn FlsSetValue(index: u32, value: usize) -> i32 {
    // Ensure the thread's TEB is created before `FLS_THREAD` so TLS teardown runs `FlsThread`
    // before `ThreadTeb`.
    let _ = teb::current();
    let generation = {
        let table = lock(&FLS);
        match table.slots.get(index as usize) {
            Some(slot) if slot.used => slot.generation,
            _ => {
                set_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        }
    };
    let ok = FLS_THREAD
        .try_with(|t| {
            if t.cleaned.get() {
                t.cleaned.set(false);
                lock(&FLS).threads.insert(t.id, t.values.clone());
            }
            let mut v = lock(&t.values);
            if v.len() <= index as usize {
                v.resize(index as usize + 1, (0, 0));
            }
            v[index as usize] = (generation, value);
        })
        .is_ok();
    if !ok {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    1
}

// Reusable 8 MiB workers for `SubmitThreadpoolWork`, and 8 MiB timer workers for
// `SetThreadpoolTimer`. Callbacks use the Windows ABI `(instance, context, object)`.
// Create/queue/timer hold Arc clones; Close drops the create handle only (cancel may leave queue refs).
pub(crate) struct PoolObject {
    callback: usize,
    context: usize,
    state: Mutex<PoolState>,
    changed: Condvar,
    /// Set on the first `Close*`; further submit/set is fail-closed.
    closed: AtomicBool,
}

#[derive(Default)]
struct PoolState {
    /// Replacing the deadline retires workers still waiting for it.
    timer_generation: u64,
    /// Canceling queued callbacks invalidates their tickets, including after a rearm.
    cancel_generation: u64,
    queued: u32,
    running: u32,
}

impl PoolState {
    fn queue_callback(&mut self) -> u64 {
        self.queued += 1;
        self.cancel_generation
    }

    fn take_queued(&mut self, ticket: u64) -> bool {
        if ticket != self.cancel_generation {
            return false;
        }
        self.queued -= 1;
        true
    }
}

/// What a callback gets as its instance: nothing it can use, but not null.
static INSTANCE: u64 = 0;

struct WorkPool {
    state: Mutex<(std::collections::VecDeque<(Arc<PoolObject>, u64)>, usize)>,
    ready: Condvar,
}

static WORK_POOL: WorkPool = WorkPool {
    state: Mutex::new((std::collections::VecDeque::new(), 0)),
    ready: Condvar::new(),
};

impl WorkPool {
    fn submit(&self, object: Arc<PoolObject>, ticket: u64) {
        let mut state = lock(&self.state);
        state.0.push_back((object, ticket));
        if state.0.len() > state.1 {
            let _ = thread::spawn("win32-pool", super::MIN_STACK, move || {
                WORK_POOL.work();
                0
            });
        } else {
            self.ready.notify_one();
        }
    }

    fn work(&self) {
        let mut state = lock(&self.state);
        loop {
            while state.0.is_empty() {
                state.1 += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.1 -= 1;
            }
            let item = state.0.pop_front();
            drop(state);
            if let Some((object, ticket)) = item {
                object.run_queued(ticket);
            }
            state = lock(&self.state);
        }
    }
}

fn new_pool_object(kind: &str, callback: usize, context: usize) -> *mut PoolObject {
    let object = Arc::new(PoolObject {
        callback,
        context,
        state: Mutex::default(),
        changed: Condvar::new(),
        closed: AtomicBool::new(false),
    });
    let ptr = Arc::into_raw(object) as *mut PoolObject;
    super::thread_race::log_pool_create(kind, callback, context, ptr as usize);
    ptr
}

/// One borrowed `Arc` for a live create-handle pointer (null → none).
fn pool_arc(ptr: *mut PoolObject) -> Option<Arc<PoolObject>> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: a pointer from `new_pool_object` whose create handle is still held, or
    // an outstanding queue/timer clone still keeps the allocation alive.
    unsafe {
        Arc::increment_strong_count(ptr);
        Some(Arc::from_raw(ptr))
    }
}

impl PoolObject {
    fn invoke(&self) {
        let instance = &raw const INSTANCE as u64;
        super::thread_race::log_pool_invoke(
            self as *const Self as usize,
            self.callback,
            self.context,
            instance,
        );
        // SAFETY: the title's `TP_WORK_CALLBACK` or `TP_TIMER_CALLBACK`.
        unsafe {
            native::call_win64(
                self.callback,
                &[instance, self.context as u64, self as *const Self as u64],
            )
        };
    }

    fn run_queued(self: &Arc<Self>, ticket: u64) {
        let mut state = lock(&self.state);
        if !state.take_queued(ticket) {
            return;
        }
        state.running += 1;
        drop(state);
        self.invoke();
        let mut state = lock(&self.state);
        state.running -= 1;
        self.changed.notify_all();
    }

    fn submit_work(self: &Arc<Self>) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let ticket = lock(&self.state).queue_callback();
        super::thread_race::log_pool_submit(
            Arc::as_ptr(self) as usize,
            self.callback,
            self.context,
            ticket,
        );
        WORK_POOL.submit(Arc::clone(self), ticket);
    }

    fn submit_timer(self: &Arc<Self>, state: &mut PoolState, delay: Duration, period: Duration) {
        let generation = state.timer_generation;
        let armed = Instant::now();
        // An immediately due callback is queued before the submitting call returns.
        let mut ticket = delay.is_zero().then(|| state.queue_callback());
        let object = Arc::clone(self);
        let _ = thread::spawn("win32-timer", super::MIN_STACK, move || {
            let mut state = lock(&object.state);
            let mut delay = delay.saturating_sub(armed.elapsed());
            loop {
                let run = if let Some(epoch) = ticket.take() {
                    state.take_queued(epoch)
                } else {
                    (state, _) = object
                        .changed
                        .wait_timeout_while(state, delay, |s| s.timer_generation == generation)
                        .unwrap_or_else(|e| e.into_inner());
                    if state.timer_generation != generation {
                        break;
                    }
                    // The waiting worker starts the callback directly at expiry.
                    true
                };
                if run {
                    state.running += 1;
                    drop(state);
                    object.invoke();
                    state = lock(&object.state);
                    state.running -= 1;
                    object.changed.notify_all();
                }
                if period.is_zero() || state.timer_generation != generation {
                    break;
                }
                delay = period;
            }
            drop(state);
            fls_thread_exit();
            0
        });
    }

    fn wait_idle(&self, cancel: bool) {
        let mut state = lock(&self.state);
        if cancel && state.queued != 0 {
            state.cancel_generation = state.cancel_generation.wrapping_add(1);
            state.queued = 0;
            self.changed.notify_all();
        }
        drop(
            self.changed
                .wait_while(state, |s| s.queued != 0 || s.running != 0)
                .unwrap_or_else(|e| e.into_inner()),
        );
    }

    /// First close only: wait out running work, then drop the create-handle ref.
    fn close_handle(self: &Arc<Self>, ptr: *mut PoolObject, cancel: bool) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        if cancel {
            let mut state = lock(&self.state);
            state.timer_generation = state.timer_generation.wrapping_add(1);
            self.changed.notify_all();
            drop(state);
        }
        self.wait_idle(cancel);
        // SAFETY: drops the `Arc::into_raw` from create; queue/timer clones may remain.
        unsafe { Arc::decrement_strong_count(ptr) };
    }
}

pub extern "system" fn CreateThreadpoolWork(
    callback: usize,
    context: usize,
    _environment: *const c_void,
) -> *mut PoolObject {
    new_pool_object("work", callback, context)
}

pub extern "system" fn SubmitThreadpoolWork(work: *mut PoolObject) {
    let Some(o) = pool_arc(work) else {
        return;
    };
    o.submit_work();
}

pub extern "system" fn WaitForThreadpoolWorkCallbacks(work: *mut PoolObject, cancel: i32) {
    let Some(o) = pool_arc(work) else {
        return;
    };
    o.wait_idle(cancel != 0);
}

pub extern "system" fn CloseThreadpoolWork(work: *mut PoolObject) {
    let Some(o) = pool_arc(work) else {
        return;
    };
    o.close_handle(work, false);
}

pub extern "system" fn CreateThreadpoolTimer(
    callback: usize,
    context: usize,
    _environment: *const c_void,
) -> *mut PoolObject {
    new_pool_object("timer", callback, context)
}

pub extern "system" fn SetThreadpoolTimer(
    timer: *mut PoolObject,
    due: *const i64,
    period_ms: u32,
    _window_ms: u32,
) {
    let Some(o) = pool_arc(timer) else {
        return;
    };
    if o.closed.load(Ordering::Acquire) {
        return;
    }
    let mut state = lock(&o.state);
    state.timer_generation = state.timer_generation.wrapping_add(1);
    o.changed.notify_all();
    if !due.is_null() {
        // SAFETY: the title's due time.
        let delay = until(unsafe { due.read_unaligned() });
        o.submit_timer(
            &mut state,
            delay,
            Duration::from_millis(u64::from(period_ms)),
        );
    }
}

pub extern "system" fn WaitForThreadpoolTimerCallbacks(timer: *mut PoolObject, cancel: i32) {
    let Some(o) = pool_arc(timer) else {
        return;
    };
    o.wait_idle(cancel != 0);
}

pub extern "system" fn CloseThreadpoolTimer(timer: *mut PoolObject) {
    let Some(o) = pool_arc(timer) else {
        return;
    };
    o.close_handle(timer, true);
}

pub extern "system" fn CallbackMayRunLong(_instance: *const c_void) -> i32 {
    0
}

pub extern "system" fn DisassociateCurrentThreadFromCallback(_instance: *const c_void) {}

pub extern "system" fn FreeLibraryWhenCallbackReturns(
    _instance: *const c_void,
    _module: *mut c_void,
) {
}

// Files the file module has no answer for.

pub extern "system" fn GetFileInformationByHandle(handle: *mut c_void, out: *mut u8) -> i32 {
    let Some(m) = files::metadata_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    use std::os::unix::fs::MetadataExt;
    // BY_HANDLE_FILE_INFORMATION, 52 bytes.
    // SAFETY: the title's structure.
    unsafe {
        let put = |at: usize, v: u32| out.add(at).cast::<u32>().write_unaligned(v);
        let put64 = |at: usize, v: u64| out.add(at).cast::<u64>().write_unaligned(v);
        put(0, files::attributes_of(&m));
        put64(4, files::filetime(m.created()));
        put64(12, files::filetime(m.accessed()));
        put64(20, files::filetime(m.modified()));
        put(28, 1);
        put(32, (m.len() >> 32) as u32);
        put(36, m.len() as u32);
        put(40, m.nlink() as u32);
        put(44, (m.ino() >> 32) as u32);
        put(48, m.ino() as u32);
    }
    1
}

pub extern "system" fn GetFileTime(
    handle: *mut c_void,
    created: *mut u64,
    accessed: *mut u64,
    written: *mut u64,
) -> i32 {
    let Some(m) = files::metadata_of(handle) else {
        set_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    for (out, time) in [
        (created, m.created()),
        (accessed, m.accessed()),
        (written, m.modified()),
    ] {
        if !out.is_null() {
            // SAFETY: the title's FILETIME or null.
            unsafe { out.write_unaligned(files::filetime(time)) };
        }
    }
    1
}

// shortcut: times and attributes are not changed (the host's own stay), so a read-back after a
// set returns the old values; each call says so once in the log.
pub extern "system" fn SetFileTime(
    _handle: *mut c_void,
    _created: *const u64,
    _accessed: *const u64,
    _written: *const u64,
) -> i32 {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("SetFileTime changes nothing (shortcut): the host's times stay");
    }
    1
}

pub extern "system" fn SetFileAttributesW(_path: *const u16, _attributes: u32) -> i32 {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("SetFileAttributesW changes nothing (shortcut): the host's attributes stay");
    }
    1
}

pub extern "system" fn GetDiskFreeSpaceExW(
    _path: *const u16,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> i32 {
    const TB: u64 = 1 << 40;
    for (out, value) in [(available, TB / 2), (total, TB), (free, TB / 2)] {
        if !out.is_null() {
            // SAFETY: the title's output word or null.
            unsafe { out.write_unaligned(value) };
        }
    }
    1
}

pub extern "system" fn GetTempPathW(size: u32, out: *mut u16) -> u32 {
    // The console's temporary files drive.
    let text: Vec<u16> = r"T:\".encode_utf16().chain([0]).collect();
    if (size as usize) < text.len() {
        return text.len() as u32;
    }
    if out.is_null() {
        set_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the title's buffer of `size` units.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len()) };
    (text.len() - 1) as u32
}

const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
const ERROR_ALREADY_EXISTS: u32 = 183;

/// Without `MOVEFILE_REPLACE_EXISTING` an existing destination fails the move with
/// `ERROR_ALREADY_EXISTS` and nothing moves, as Win32's `MoveFileExW` documents; with it the
/// destination is replaced. The other flags change nothing here: `MOVEFILE_WRITE_THROUGH` (the
/// rename is done when the call returns), `MOVEFILE_COPY_ALLOWED` (a move between host volumes
/// still fails, `ERROR_NOT_SAME_DEVICE`; the drives are folders on one volume in practice),
/// `MOVEFILE_DELAY_UNTIL_REBOOT` and the rest.
pub extern "system" fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32 {
    let (Some(from), Some(to)) = (files::wide_path(from), files::wide_path(to)) else {
        set_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let moved = if flags & MOVEFILE_REPLACE_EXISTING != 0 {
        std::fs::rename(&from, &to)
    } else {
        rename_exclusive(&from, &to)
    };
    match moved {
        Ok(()) => 1,
        Err(e) => {
            set_error(match e.kind() {
                std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
                _ => files::win32_error(&e, &from),
            });
            0
        }
    }
}

/// `rename` that fails with `EEXIST` when `to` exists: `renamex_np(RENAME_EXCL)`, so no other
/// thread can create `to` between a check and the rename. A rename onto the same file under its
/// one name (a case change on a case-insensitive volume) is allowed, as on Windows; two hard
/// links to one file are two names, so that is a collision. A volume without exclusive renames
/// (`ENOTSUP`, exFAT) gets a check, then `rename`.
fn rename_exclusive(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;
    let c = |p: &std::path::Path| {
        std::ffi::CString::new(p.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))
    };
    let (c_from, c_to) = (c(from)?, c(to)?);
    // SAFETY: two NUL-terminated paths.
    if unsafe { libc::renamex_np(c_from.as_ptr(), c_to.as_ptr(), libc::RENAME_EXCL) } == 0 {
        return Ok(());
    }
    let e = std::io::Error::last_os_error();
    // `to` names `from`'s file, which has no other name: `to` is `from` in another case. (POSIX
    // `rename` between two hard links of one file does nothing and succeeds.)
    let same_name = || {
        let id = |p: &std::path::Path| {
            std::fs::symlink_metadata(p).map(|m| (m.dev(), m.ino(), m.nlink()))
        };
        matches!((id(from), id(to)), (Ok(a), Ok(b)) if a == b && a.2 == 1)
    };
    match e.raw_os_error() {
        Some(libc::EEXIST) if same_name() => std::fs::rename(from, to),
        Some(libc::ENOTSUP) if std::fs::symlink_metadata(to).is_ok() && !same_name() => {
            Err(std::io::ErrorKind::AlreadyExists.into())
        }
        Some(libc::ENOTSUP) => std::fs::rename(from, to),
        _ => Err(e),
    }
}

pub extern "system" fn CreateFile2(
    path: *const u16,
    access: u32,
    share: u32,
    disposition: u32,
    _parameters: *const c_void,
) -> *mut c_void {
    files::CreateFileW(
        path,
        access,
        share,
        std::ptr::null(),
        disposition,
        0,
        std::ptr::null_mut(),
    )
}

const COPY_FILE_FAIL_IF_EXISTS: u32 = 0x1;

/// `parameters` is a `COPYFILE2_EXTENDED_PARAMETERS` (`dwSize`, `dwCopyFlags`, then the cancel
/// flag, progress routine and its context) or null. With `COPY_FILE_FAIL_IF_EXISTS` an existing
/// destination fails the copy with `HRESULT_FROM_WIN32(ERROR_FILE_EXISTS)` and is left alone,
/// as Win32's `CopyFile2` documents; without it the destination is overwritten. The other copy
/// flags change nothing, and the progress routine is never called.
pub extern "system" fn CopyFile2(
    from: *const u16,
    to: *const u16,
    parameters: *const c_void,
) -> i32 {
    let (Some(from), Some(to)) = (files::wide_path(from), files::wide_path(to)) else {
        return 0x8007_0002_u32 as i32; // HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)
    };
    let flags = if parameters.is_null() {
        0
    } else {
        // SAFETY: the title's COPYFILE2_EXTENDED_PARAMETERS: `dwSize`, then `dwCopyFlags`.
        let [size, flags] = unsafe { parameters.cast::<[u32; 2]>().read_unaligned() };
        // A `dwSize` below 8 is read as no flags (Windows would return E_INVALIDARG).
        if size >= 8 { flags } else { 0 }
    };
    let copied = if flags & COPY_FILE_FAIL_IF_EXISTS != 0 {
        copy_new(&from, &to)
    } else {
        std::fs::copy(&from, &to).map(drop)
    };
    match copied {
        Ok(()) => 0,
        Err(e) => 0x8007_0000_u32 as i32 | files::win32_error(&e, &from) as i32,
    }
}

/// `std::fs::copy` into a file it creates: `EEXIST` if `to` exists, with no window between a
/// check and the create (`O_EXCL`). A failed copy removes what it created.
fn copy_new(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    let mut source = std::fs::File::open(from)?;
    let metadata = source.metadata()?;
    if !metadata.is_file() {
        // As `std::fs::copy`, which copies only files.
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    let mut destination = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(to)?;
    let copied = std::io::copy(&mut source, &mut destination)
        .and_then(|_| destination.set_permissions(metadata.permissions()));
    if copied.is_err() {
        let _ = std::fs::remove_file(to);
    }
    copied
}

pub extern "system" fn CreateHardLinkW(
    _link: *const u16,
    _target: *const u16,
    _security: *const c_void,
) -> i32 {
    set_error(ERROR_NOT_SUPPORTED);
    0
}

pub extern "system" fn CreateSymbolicLinkW(
    _link: *const u16,
    _target: *const u16,
    _flags: u32,
) -> u8 {
    set_error(ERROR_NOT_SUPPORTED);
    0
}

// Named pipes: the console has none to connect to.

pub extern "system" fn SetNamedPipeHandleState(
    _pipe: *mut c_void,
    _mode: *const u32,
    _max_collection: *const u32,
    _timeout: *const u32,
) -> i32 {
    set_error(ERROR_INVALID_HANDLE);
    0
}

pub extern "system" fn WaitNamedPipeW(_name: *const u16, _timeout: u32) -> i32 {
    set_error(ERROR_FILE_NOT_FOUND);
    0
}

// Process state notifications: the title is told of nothing.

pub extern "system" fn RegisterAppStateChangeNotification(
    _routine: usize,
    _context: *const c_void,
    registration: *mut *mut c_void,
) -> u32 {
    if !registration.is_null() {
        // SAFETY: the title's output word.
        unsafe { registration.write(0x10 as *mut c_void) };
    }
    0
}

pub extern "system" fn UnregisterAppStateChangeNotification(_registration: *mut c_void) {}

pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: usize,
    context: *const c_void,
    registration: *mut *mut c_void,
) -> u32 {
    RegisterAppStateChangeNotification(routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(_registration: *mut c_void) {}

// COM: nothing is registered.

pub extern "system" fn CoInitializeEx(_reserved: *const c_void, _model: u32) -> i32 {
    0
}

pub extern "system" fn CoUninitialize() {}

pub extern "system" fn CoCreateInstance(
    class: *const c_void,
    _outer: *const c_void,
    _context: u32,
    interface: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if let Some(hr) = super::wasapi::create(class, interface, out) {
        return hr;
    }
    static SEEN: Mutex<Vec<([u8; 16], [u8; 16])>> = Mutex::new(Vec::new());
    let guid = |p: *const c_void| {
        let mut g = [0u8; 16];
        if !p.is_null() {
            // SAFETY: a 16-byte GUID.
            g.copy_from_slice(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 16) });
        }
        g
    };
    let key = (guid(class), guid(interface));
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&key) {
        seen.push(key);
        tracing::info!(class = ?key.0, interface = ?key.1, "CoCreateInstance: class not registered");
    }
    drop(seen);
    if !out.is_null() {
        // SAFETY: the title's output pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    0x8004_0154_u32 as i32 // REGDB_E_CLASSNOTREG
}

pub extern "system" fn CoTaskMemFree(_memory: *mut c_void) {}

pub extern "system" fn CoCreateGuid(out: *mut u8) -> i32 {
    // SAFETY: a 16-byte GUID.
    unsafe {
        arc4random_buf(out.cast(), 16);
        // Version 4, variant 1.
        *out.add(7) = *out.add(7) & 0x0F | 0x40;
        *out.add(8) = *out.add(8) & 0x3F | 0x80;
    }
    0
}

pub extern "system" fn StringFromGUID2(guid: *const u8, out: *mut u16, size: i32) -> i32 {
    if guid.is_null() || out.is_null() || size <= 0 {
        return 0;
    }
    // SAFETY: a 16-byte GUID.
    let g = unsafe { std::slice::from_raw_parts(guid, 16) };
    let text = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        u32::from_le_bytes([g[0], g[1], g[2], g[3]]),
        u16::from_le_bytes([g[4], g[5]]),
        u16::from_le_bytes([g[6], g[7]]),
        g[8],
        g[9],
        g[10],
        g[11],
        g[12],
        g[13],
        g[14],
        g[15]
    );
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    if (size as usize) < units.len() {
        return 0;
    }
    // SAFETY: the title's buffer of `size` units.
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len()) };
    units.len() as i32
}

pub extern "system" fn PropVariantClear(variant: *mut u8) -> i32 {
    // SAFETY: a 24-byte PROPVARIANT; clearing leaves VT_EMPTY.
    unsafe { std::ptr::write_bytes(variant, 0, 24) };
    0
}

// Registry: no keys, but the one the title reads its device type from (see
// `modules::xsystem`).

const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;
const OEM_KEY: &str = r"Software\Microsoft\Windows NT\CurrentVersion\OEM";
/// Stands for the opened OEM key.
static OEM: u8 = 0;

fn wide_is(text: *const u16, expected: &str) -> bool {
    if text.is_null() {
        return false;
    }
    // SAFETY: the title passes a NUL-terminated string.
    let text = unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    };
    text.eq_ignore_ascii_case(expected)
}

fn open_key(key: isize, sub: *const u16, result: *mut *mut c_void) -> i32 {
    if key == HKEY_LOCAL_MACHINE && wide_is(sub, OEM_KEY) && !result.is_null() {
        // SAFETY: the title passes room for a key.
        unsafe { result.write((&raw const OEM).cast_mut().cast()) };
        return 0;
    }
    ERROR_FILE_NOT_FOUND as i32
}

pub extern "system" fn RegOpenKeyExW(
    key: isize,
    sub_key: *const u16,
    _options: u32,
    _access: u32,
    result: *mut *mut c_void,
) -> i32 {
    open_key(key, sub_key, result)
}

pub extern "system" fn RegOpenKeyW(
    key: isize,
    sub_key: *const u16,
    result: *mut *mut c_void,
) -> i32 {
    open_key(key, sub_key, result)
}

pub extern "system" fn RegQueryValueExW(
    key: isize,
    name: *const u16,
    _reserved: *const u32,
    kind: *mut u32,
    data: *mut u8,
    size: *mut u32,
) -> i32 {
    if key != (&raw const OEM) as isize || !wide_is(name, "ConsoleMode") {
        return ERROR_FILE_NOT_FOUND as i32;
    }
    const ERROR_MORE_DATA: i32 = 234;
    // SAFETY: the title passes valid or null pointers, sized by `size`.
    unsafe {
        if !kind.is_null() {
            kind.write(4); // REG_DWORD
        }
        if size.is_null() {
            return 0;
        }
        let room = size.read();
        size.write(4);
        if data.is_null() {
            return 0;
        }
        if room < 4 {
            return ERROR_MORE_DATA;
        }
        data.cast::<u32>().write_unaligned(crate::modules::xsystem::console_mode(
            baremetal_gpu::console::current(),
        ));
    }
    0
}

pub extern "system" fn RegCloseKey(_key: isize) -> i32 {
    0
}

// ETW: no listeners, so every event is dropped.

pub extern "system" fn EventRegister(
    _provider: *const c_void,
    _callback: usize,
    _context: *const c_void,
    handle: *mut u64,
) -> u32 {
    if !handle.is_null() {
        // SAFETY: the title's REGHANDLE.
        unsafe { handle.write(0) };
    }
    0
}

pub extern "system" fn EventUnregister(_handle: u64) -> u32 {
    0
}

pub extern "system" fn EventSetInformation(
    _handle: u64,
    _class: u32,
    _info: *const c_void,
    _len: u32,
) -> u32 {
    0
}

pub extern "system" fn EventWriteTransfer(
    _handle: u64,
    _descriptor: *const c_void,
    _activity: *const c_void,
    _related: *const c_void,
    _count: u32,
    _data: *const c_void,
) -> u32 {
    0
}

// bcrypt.

pub extern "system" fn BCryptOpenAlgorithmProvider(
    handle: *mut *mut c_void,
    _algorithm: *const u16,
    _implementation: *const u16,
    _flags: u32,
) -> i32 {
    // SAFETY: the title's output word. Only the RNG is real: the handle
    // is an opaque non-null value.
    unsafe { handle.write(0x20 as *mut c_void) };
    0
}

pub extern "system" fn BCryptCloseAlgorithmProvider(_handle: *mut c_void, _flags: u32) -> i32 {
    0
}

pub extern "system" fn BCryptGenRandom(
    _algorithm: *mut c_void,
    buffer: *mut u8,
    len: u32,
    _flags: u32,
) -> i32 {
    // SAFETY: the title's buffer of `len` bytes.
    unsafe { arc4random_buf(buffer.cast(), len as usize) };
    0
}

// crypt32: no certificates.

pub extern "system" fn CertOpenSystemStoreW(_provider: usize, _store: *const u16) -> *mut c_void {
    set_error(ERROR_FILE_NOT_FOUND);
    std::ptr::null_mut()
}

pub extern "system" fn CertCloseStore(_store: *mut c_void, _flags: u32) -> i32 {
    1
}

pub extern "system" fn CertFindChainInStore(
    _store: *mut c_void,
    _encoding: u32,
    _flags: u32,
    _kind: u32,
    _parameter: *const c_void,
    _previous: *const c_void,
) -> *const c_void {
    set_error(ERROR_FILE_NOT_FOUND);
    std::ptr::null()
}

pub extern "system" fn CertFreeCertificateChain(_chain: *const c_void) {}

// user32: the console has one window of the title's own; these are for
// libraries that make a message window and pump it.

static WINDOWS: AtomicU64 = AtomicU64::new(1);

pub extern "system" fn RegisterClassExA(_class: *const c_void) -> u16 {
    0xC001
}

pub extern "system" fn CreateWindowExA(
    _ex_style: u32,
    _class: *const u8,
    _name: *const u8,
    _style: u32,
    _x: i32,
    _y: i32,
    _width: i32,
    _height: i32,
    _parent: *mut c_void,
    _menu: *mut c_void,
    _instance: *mut c_void,
    _param: *mut c_void,
) -> *mut c_void {
    ((WINDOWS.fetch_add(1, Ordering::Relaxed) as usize) << 4) as *mut c_void
}

pub extern "system" fn DefWindowProcA(
    _window: *mut c_void,
    _message: u32,
    _w: usize,
    _l: isize,
) -> isize {
    0
}

pub extern "system" fn ShowWindow(_window: *mut c_void, _command: i32) -> i32 {
    0
}

pub extern "system" fn PeekMessageA(
    _message: *mut c_void,
    _window: *mut c_void,
    _min: u32,
    _max: u32,
    _remove: u32,
) -> i32 {
    0
}

pub extern "system" fn TranslateMessage(_message: *const c_void) -> i32 {
    0
}

pub extern "system" fn DispatchMessageA(_message: *const c_void) -> isize {
    0
}

/// The function table of the DLLs this module answers for.
pub(super) fn lookup(dll: &str, name: &str) -> Option<usize> {
    macro_rules! table {
        ($($f:ident),* $(,)?) => {
            match name {
                $(stringify!($f) => Some(crate::fn_addr!($f)),)*
                _ => None,
            }
        };
    }
    let kernel = dll == "kernel32.dll"
        || dll == "kernelbase.dll"
        || dll.starts_with("api-ms-win-core-")
        || dll.starts_with("api-ms-win-eventing-");
    if kernel {
        return table!(
            MultiByteToWideChar,
            WideCharToMultiByte,
            lstrcmpW,
            CompareStringEx,
            GetStringTypeW,
            GetCPInfo,
            LCMapStringEx,
            GetUserDefaultLocaleName,
            GetUserDefaultGeoName,
            LocaleNameToLCID,
            GetLocaleInfoEx,
            FormatMessageA,
            FormatMessageW,
            LocalFree,
            GlobalFree,
            EncodePointer,
            DecodePointer,
            GetSystemTimeAsFileTime,
            GetSystemTimePreciseAsFileTime,
            GetSystemTime,
            GetLocalTime,
            FileTimeToSystemTime,
            SystemTimeToFileTime,
            FileTimeToLocalFileTime,
            LocalFileTimeToFileTime,
            GetDateFormatEx,
            GetTimeFormatEx,
            GetNativeSystemInfo,
            GetSystemInfo,
            GlobalMemoryStatusEx,
            GetLogicalProcessorInformation,
            IsProcessorFeaturePresent,
            IsDebuggerPresent,
            UnhandledExceptionFilter,
            RtlCaptureStackBackTrace,
            RtlUnwind,
            WerRegisterFile,
            GetCurrentProcess,
            GetCurrentThread,
            GetProcessId,
            OpenThread,
            GetThreadPriority,
            SetThreadPriority,
            SetProcessPriorityBoost,
            SetThreadIdealProcessorEx,
            GetThreadGroupAffinity,
            SetThreadGroupAffinity,
            SetThreadAffinityMask,
            GetCurrentThreadStackLimits,
            GetStartupInfoW,
            GetCommandLineW,
            GetCommandLineA,
            GetEnvironmentVariableA,
            GetEnvironmentVariableW,
            SetEnvironmentVariableA,
            SetEnvironmentVariableW,
            GetModuleHandleExW,
            VirtualQuery,
            VirtualQueryEx,
            CreateMutexW,
            CreateMutexA,
            CreateMutexExW,
            ReleaseMutex,
            CreateEventA,
            CreateEventExW,
            CreateSemaphoreExW,
            CreateWaitableTimerW,
            CreateWaitableTimerExW,
            SetWaitableTimer,
            SetWaitableTimerEx,
            CancelWaitableTimer,
            InitializeSListHead,
            InterlockedPushEntrySList,
            InterlockedPopEntrySList,
            InterlockedFlushSList,
            QueryDepthSList,
            InitOnceInitialize,
            InitOnceBeginInitialize,
            InitOnceComplete,
            InitOnceExecuteOnce,
            FlsAlloc,
            FlsFree,
            FlsGetValue,
            FlsSetValue,
            CreateThreadpoolWork,
            SubmitThreadpoolWork,
            WaitForThreadpoolWorkCallbacks,
            CloseThreadpoolWork,
            CreateThreadpoolTimer,
            SetThreadpoolTimer,
            WaitForThreadpoolTimerCallbacks,
            CloseThreadpoolTimer,
            CallbackMayRunLong,
            DisassociateCurrentThreadFromCallback,
            FreeLibraryWhenCallbackReturns,
            GetFileInformationByHandle,
            GetFileTime,
            SetFileTime,
            SetFileAttributesW,
            GetDiskFreeSpaceExW,
            GetTempPathW,
            MoveFileExW,
            CreateFile2,
            CopyFile2,
            CreateHardLinkW,
            CreateSymbolicLinkW,
            SetNamedPipeHandleState,
            WaitNamedPipeW,
            RegisterAppStateChangeNotification,
            UnregisterAppStateChangeNotification,
            RegisterAppConstrainedChangeNotification,
            UnregisterAppConstrainedChangeNotification,
            CoInitializeEx,
            CoUninitialize,
            CoCreateInstance,
            CoTaskMemFree,
            CoCreateGuid,
            StringFromGUID2,
            PropVariantClear,
            EventRegister,
            EventUnregister,
            EventSetInformation,
            EventWriteTransfer,
        );
    }
    if dll == "advapi32.dll" || dll == "api-ms-win-eventing-provider-l1-1-0.dll" {
        return table!(
            RegOpenKeyExW,
            RegOpenKeyW,
            RegQueryValueExW,
            RegCloseKey,
            EventRegister,
            EventUnregister,
            EventSetInformation,
            EventWriteTransfer,
        );
    }
    if dll == "bcrypt.dll" {
        return table!(
            BCryptOpenAlgorithmProvider,
            BCryptCloseAlgorithmProvider,
            BCryptGenRandom
        );
    }
    if dll == "crypt32.dll" {
        return table!(
            CertOpenSystemStoreW,
            CertCloseStore,
            CertFindChainInStore,
            CertFreeCertificateChain
        );
    }
    if dll.starts_with("ext-ms-win-rtcore-ntuser-") || dll == "user32.dll" {
        return table!(
            RegisterClassExA,
            CreateWindowExA,
            DefWindowProcA,
            ShowWindow,
            PeekMessageA,
            TranslateMessage,
            DispatchMessageA,
        );
    }
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_consoles_cpu_has_avx_and_avx2() {
        use super::IsProcessorFeaturePresent as present;
        // The SSE levels AVX builds on, then PF_AVX_INSTRUCTIONS_AVAILABLE and
        // PF_AVX2_INSTRUCTIONS_AVAILABLE, which the recompiled code lifts (#166).
        for feature in [6, 10, 13, 36, 37, 38, 39, 40] {
            assert_eq!(present(feature), 1, "feature {feature}");
        }
        // AVX-512 (41) and the ARM codes are not.
        assert_eq!(present(41), 0);
        assert_eq!(present(29), 0);
    }

    use super::*;

    /// What `amd_fidelityfx_upscaler_xbox.dll` imports by these names resolves (#123's run).
    #[test]
    fn the_upscaler_dll_finds_its_debug_localization_and_math_imports() {
        for (dll, name) in [
            ("api-ms-win-core-debug-l1-1-0.dll", "DebugBreak"),
            ("api-ms-win-core-localization-l1-2-0.dll", "FormatMessageW"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_ldsign"),
        ] {
            assert!(super::super::lookup(dll, name).is_some(), "{dll}!{name}");
        }
    }

    /// `FormatMessageW` as a library logs with it: system texts (from an `HRESULT` too), the
    /// inserts of a string with an argument array or a `va_list`, an allocated buffer, and the
    /// documented failures.
    #[test]
    fn format_message_w_formats_system_errors_and_inserts() {
        const SYSTEM: u32 = 0x1000 | 0x200; // FROM_SYSTEM | IGNORE_INSERTS
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let format = |flags, source: &[u16], id, args: *const c_void| {
            let mut out = [0u16; 128];
            let n = FormatMessageW(
                flags,
                source.as_ptr().cast(),
                id,
                0,
                out.as_mut_ptr(),
                128,
                args,
            );
            (n, String::from_utf16_lossy(&out[..n as usize]))
        };
        assert_eq!(
            format(SYSTEM, &[0], 5, std::ptr::null()),
            (19, "Access is denied.\r\n".into())
        );
        let missing = format(SYSTEM, &[0], 0x8007_0002, std::ptr::null()).1;
        assert_eq!(missing, "The system cannot find the file specified.\r\n");
        assert_eq!(
            format(SYSTEM, &[0], 0xDEAD, std::ptr::null()).1,
            "Error 0x0000DEAD\r\n"
        );
        assert_eq!(
            format(SYSTEM | 0xFF, &[0], 5, std::ptr::null()).1,
            "Access is denied."
        );

        // %1 is a wide string by default, %2!d! an int; %n, %t, %% and %0 are escapes.
        let name = wide("dll");
        let args = [name.as_ptr() as u64, u64::from(-3i32 as u32)];
        let source = wide("%1%t%2!d!%n100%%%0 never");
        let expanded = "dll\t-3\r\n100%";
        assert_eq!(
            format(0x400 | 0x2000, &source, 0, args.as_ptr().cast()).1,
            expanded
        );
        let list = args.as_ptr();
        assert_eq!(
            format(0x400, &source, 0, (&raw const list).cast()).1,
            expanded,
            "va_list"
        );
        let kept = format(0x400 | 0x200, &wide("%1!x! %n"), 0, std::ptr::null()).1;
        assert_eq!(kept, "%1!x! \r\n", "IGNORE_INSERTS keeps the inserts");

        let mut allocated: *mut u16 = std::ptr::null_mut();
        let n = FormatMessageW(
            SYSTEM | 0x100,
            std::ptr::null(),
            6,
            0,
            (&raw mut allocated).cast(),
            0,
            std::ptr::null(),
        );
        // SAFETY: `n` units and a NUL, leaked for good.
        let text = unsafe { std::slice::from_raw_parts(allocated, n as usize + 1) };
        assert_eq!(
            String::from_utf16_lossy(text),
            "The handle is invalid.\r\n\0"
        );

        let mut small = [0u16; 4];
        assert_eq!(
            FormatMessageW(
                SYSTEM,
                std::ptr::null(),
                5,
                0,
                small.as_mut_ptr(),
                4,
                std::ptr::null()
            ),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(
            format(0x800, &[0], 5, std::ptr::null()).0,
            0,
            "FROM_HMODULE"
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
        assert_eq!(
            format(0x400 | 0x2000, &wide("%1!f!"), 0, args.as_ptr().cast()).0,
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn environment_variables_are_set_read_and_removed_ignoring_case() {
        // The AMD upscaler imports them through this API set.
        let api = "api-ms-win-core-processenvironment-l1-1-0.dll";
        assert!(lookup(api, "GetEnvironmentVariableA").is_some());
        assert!(lookup(api, "SetEnvironmentVariableA").is_some());
        let (name, lower) = (b"BAREMETAL_TEST_ENV_5E2B\0", b"baremetal_test_env_5e2b\0");
        let get = |size: u32| {
            let mut buf = [b'x'; 8];
            let n = GetEnvironmentVariableA(lower.as_ptr(), buf.as_mut_ptr(), size);
            (n, buf)
        };
        assert_eq!(SetEnvironmentVariableA(name.as_ptr(), c"abc".as_ptr().cast()), 1);
        // The title's set stays in its own environment, which the C runtime's getenv reads
        // too, and never reaches the host's (#26).
        assert!(std::env::var_os("BAREMETAL_TEST_ENV_5E2B").is_none());
        assert_eq!(
            env_entry("BAREMETAL_TEST_ENV_5E2B")
                .map(|(_, v)| v)
                .as_deref(),
            Some("abc")
        );
        assert_eq!(get(8), (3, *b"abc\0xxxx"));
        // Too small for the value and its NUL: the room needed, nothing written.
        assert_eq!(get(3), (4, *b"xxxxxxxx"));
        assert_eq!(GetEnvironmentVariableA(name.as_ptr(), std::ptr::null_mut(), 0), 4);
        let wide: Vec<u16> = "baremetal_test_env_5e2b".encode_utf16().chain([0]).collect();
        let mut out = [0xFFFFu16; 8];
        assert_eq!(GetEnvironmentVariableW(wide.as_ptr(), out.as_mut_ptr(), 8), 3);
        assert_eq!(out[..4], [97, 98, 99, 0]);
        // Another case names the same variable.
        let value: Vec<u16> = "xyzw".encode_utf16().chain([0]).collect();
        assert_eq!(SetEnvironmentVariableW(wide.as_ptr(), value.as_ptr()), 1);
        assert_eq!(
            env_entry("baremetal_test_env_5e2b"),
            Some(("BAREMETAL_TEST_ENV_5E2B".into(), "xyzw".into()))
        );
        assert!(std::env::var_os("BAREMETAL_TEST_ENV_5E2B").is_none());
        assert_eq!(SetEnvironmentVariableA(name.as_ptr(), c"".as_ptr().cast()), 1);
        assert_eq!(get(8), (0, *b"\0xxxxxxx"));
        // A null value removes it.
        assert_eq!(SetEnvironmentVariableA(name.as_ptr(), std::ptr::null()), 1);
        assert_eq!(get(8), (0, *b"xxxxxxxx"));
        assert_eq!(super::super::GetLastError(), ERROR_ENVVAR_NOT_FOUND);
        assert_eq!(SetEnvironmentVariableA(c"".as_ptr().cast(), c"v".as_ptr().cast()), 0);
        assert_eq!(SetEnvironmentVariableA(c"A=B".as_ptr().cast(), c"v".as_ptr().cast()), 0);
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn file_times_and_system_times_round_trip() {
        // 2024-02-29 13:45:07.250, a Thursday.
        let st: SystemTimeFields = [2024, 2, 4, 29, 13, 45, 7, 250];
        let ticks = from_system_time(&st).unwrap();
        assert_eq!(to_system_time(ticks), st);
        // The Unix epoch is 116444736000000000 ticks after 1601.
        assert_eq!(
            from_system_time(&[1970, 1, 4, 1, 0, 0, 0, 0]),
            Some(EPOCH_DIFFERENCE)
        );
        assert_eq!(from_system_time(&[2024, 13, 0, 1, 0, 0, 0, 0]), None);
    }

    #[test]
    fn strings_convert_and_report_the_size_needed() {
        let text = b"h\xC3\xA9llo\0";
        let n = MultiByteToWideChar(65001, 0, text.as_ptr(), -1, std::ptr::null_mut(), 0);
        assert_eq!(n, 6);
        let mut wide = [0u16; 6];
        assert_eq!(
            MultiByteToWideChar(65001, 0, text.as_ptr(), -1, wide.as_mut_ptr(), 6),
            6
        );
        assert_eq!(wide[1], 0xE9);
        let mut small = [0u16; 2];
        assert_eq!(
            MultiByteToWideChar(65001, 0, text.as_ptr(), -1, small.as_mut_ptr(), 2),
            0
        );
        let mut back = [0u8; 8];
        assert_eq!(
            WideCharToMultiByte(
                65001,
                0,
                wide.as_ptr(),
                6,
                back.as_mut_ptr(),
                8,
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            7
        );
        assert_eq!(&back[..7], b"h\xC3\xA9llo\0");
    }

    #[test]
    fn a_mutex_is_recursive_and_only_its_owner_releases_it() {
        let m = Arc::new(MutexObject::new());
        assert!(m.acquire(None));
        assert!(m.acquire(None));
        let other = m.clone();
        let blocked = std::thread::spawn(move || other.acquire(Some(Duration::from_millis(20))));
        assert!(!blocked.join().unwrap());
        assert_eq!(m.release(), Some(false));
        assert_eq!(m.release(), Some(true));
        assert_eq!(m.release(), None);
        let other = m.clone();
        assert!(
            std::thread::spawn(move || other.acquire(Some(Duration::ZERO)))
                .join()
                .unwrap()
        );
    }

    #[test]
    fn interlocked_lists_are_last_in_first_out() {
        let mut head = [0usize; 2];
        let mut a = [0usize; 2];
        let mut b = [0usize; 2];
        InterlockedPushEntrySList(head.as_mut_ptr(), a.as_mut_ptr());
        InterlockedPushEntrySList(head.as_mut_ptr(), b.as_mut_ptr());
        assert_eq!(QueryDepthSList(head.as_ptr()), 2);
        assert_eq!(InterlockedPopEntrySList(head.as_mut_ptr()), b.as_mut_ptr());
        assert_eq!(InterlockedFlushSList(head.as_mut_ptr()), a.as_mut_ptr());
        assert!(InterlockedPopEntrySList(head.as_mut_ptr()).is_null());
    }

    /// `AllocationBase` is the base `VirtualAlloc` returned, not where a run of one protection
    /// starts.
    #[test]
    fn virtual_query_names_the_allocation_base() {
        let g = super::super::GRANULARITY;
        let p = super::super::VirtualAlloc(std::ptr::null_mut(), 2 * g, 0x3000, 0x04);
        assert!(!p.is_null());
        let mut old = 0;
        let second = p.cast::<u8>().wrapping_add(g).cast();
        assert_eq!(super::super::VirtualProtect(second, g, 0x02, &mut old), 1);
        let mut info = [0u8; 48];
        assert_eq!(VirtualQuery(second, info.as_mut_ptr(), 48), 48);
        let field = |at: usize| usize::from_le_bytes(info[at..at + 8].try_into().unwrap());
        assert_eq!((field(0), field(8)), (second as usize, p as usize));
        assert_eq!(super::super::VirtualFree(p, 0, 0x8000), 1);
    }

    #[test]
    fn fiber_local_storage_is_per_thread() {
        let slot = FlsAlloc(0);
        assert_ne!(slot, FLS_OUT_OF_INDEXES);
        assert_eq!(FlsSetValue(slot, 7), 1);
        let other = std::thread::spawn(move || FlsGetValue(slot))
            .join()
            .unwrap();
        assert_eq!((FlsGetValue(slot), other), (7, 0));
        assert_eq!(FlsFree(slot), 1);
        assert_eq!(FlsSetValue(slot, 1), 0);
    }

    /// An FLS slot freed and handed out again reads 0 in every thread, not what it held before.
    #[test]
    fn a_reused_fls_slot_reads_zero_in_every_thread() {
        let slot = FlsAlloc(0);
        assert_ne!(slot, FLS_OUT_OF_INDEXES);
        let (set, go) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<u32>());
        let (set_tx, go_rx) = (set.0, go.1);
        let other = std::thread::spawn(move || {
            assert_eq!(FlsSetValue(slot, 5), 1);
            set_tx.send(()).unwrap();
            FlsGetValue(go_rx.recv().unwrap())
        });
        set.1.recv().unwrap();
        assert_eq!(FlsFree(slot), 1);
        let again = FlsAlloc(0);
        assert_ne!(again, FLS_OUT_OF_INDEXES);
        go.0.send(again).unwrap();
        assert_eq!(other.join().unwrap(), 0);
        assert_eq!(FlsFree(again), 1);
    }

    const ONE_HOUR_DUE: i64 = -3600 * TICKS_PER_SECOND as i64;

    #[test]
    fn a_waitable_timer_signals_when_due() {
        let timer = CreateWaitableTimerW(std::ptr::null(), 1, std::ptr::null());
        let due = -(TICKS_PER_SECOND as i64) / 100; // 10 ms
        assert_eq!(
            SetWaitableTimer(timer, &due, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(super::super::WaitForSingleObject(timer, 5000), 0);
        let start = std::time::Instant::now();
        assert_eq!(CancelWaitableTimer(timer), 1);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(super::super::CloseHandle(timer), 1);
    }

    #[test]
    fn rearming_and_canceling_waitable_timers_retire_old_deadlines_cleanly() {
        assert_eq!(
            SetWaitableTimer(std::ptr::null_mut(), &0, 0, std::ptr::null(), std::ptr::null(), 0),
            0
        );
        let timer = CreateWaitableTimerW(std::ptr::null(), 0, std::ptr::null());
        assert_eq!(
            SetWaitableTimer(timer, std::ptr::null(), 0, std::ptr::null(), std::ptr::null(), 0),
            0
        );
        assert_eq!(
            SetWaitableTimer(timer, &0, -1, std::ptr::null(), std::ptr::null(), 0),
            0
        );

        // Re-arming from a short deadline to a far deadline must prevent the superseded short
        // deadline from signalling the reset event.
        let short_due = -((TICKS_PER_SECOND as i64) * 15 / 1000); // 15 ms
        assert_eq!(
            SetWaitableTimer(timer, &short_due, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(
            SetWaitableTimer(timer, &ONE_HOUR_DUE, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(
            super::super::WaitForSingleObject(timer, 35),
            super::super::WAIT_TIMEOUT
        );

        // Re-arming from a far deadline down to a short periodic deadline wakes the existing
        // worker immediately, fires at `due = 0` and on period, and stops on cancel + close.
        assert_eq!(
            SetWaitableTimer(timer, &0, 10, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        assert_eq!(super::super::WaitForSingleObject(timer, 0), 0);
        assert_eq!(super::super::WaitForSingleObject(timer, 5000), 0);
        assert_eq!(CancelWaitableTimer(timer), 1);
        let _ = super::super::WaitForSingleObject(timer, 0);
        assert_eq!(
            super::super::WaitForSingleObject(timer, 30),
            super::super::WAIT_TIMEOUT
        );

        // Closing an armed timer wakes and retires its worker thread promptly.
        assert_eq!(
            SetWaitableTimer(timer, &ONE_HOUR_DUE, 0, std::ptr::null(), std::ptr::null(), 0),
            1
        );
        let inner = timer_of(timer).unwrap().inner.clone();
        assert_eq!(super::super::CloseHandle(timer), 1);
        let deadline = Instant::now() + Duration::from_secs(1);
        while lock(&inner.state).worker_running && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!lock(&inner.state).worker_running);
    }

    #[test]
    fn system_time_rejects_pre_1601_and_invalid_calendar_dates() {
        let mut ft = 0u64;
        for bad in [
            [1600, 12, 0, 31, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 0, 0, 0],
            [2023, 2, 0, 29, 0, 0, 0, 0],
            [1900, 2, 0, 29, 0, 0, 0, 0],
            [2024, 4, 0, 31, 0, 0, 0, 0],
            [30828, 1, 0, 1, 0, 0, 0, 0],
        ] {
            assert_eq!(SystemTimeToFileTime(&bad, &mut ft), 0, "accepted {bad:?}");
            assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
        }
        // Leap-year 2000-02-29 and epoch 1601-01-01 are valid.
        assert_eq!(SystemTimeToFileTime(&[1601, 1, 0, 1, 0, 0, 0, 0], &mut ft), 1);
        assert_eq!(ft, 0);
        assert_eq!(SystemTimeToFileTime(&[2000, 2, 0, 29, 0, 0, 0, 0], &mut ft), 1);
        assert_eq!(SystemTimeToFileTime(std::ptr::null(), &mut ft), 0);
        assert_eq!(FileTimeToSystemTime(&ft, std::ptr::null_mut()), 0);
    }

    #[test]
    fn string_guid_and_processor_helpers_guard_edge_cases() {
        // LCMapStringEx with len < 0 includes the terminating NUL.
        let src: Vec<u16> = "AbC\0".encode_utf16().collect();
        let mut out = [0xFFFFu16; 8];
        let n = LCMapStringEx(
            std::ptr::null(),
            LCMAP_LOWERCASE,
            src.as_ptr(),
            -1,
            out.as_mut_ptr(),
            8,
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        assert_eq!(n, 4);
        assert_eq!(&out[..4], &[b'a' as u16, b'b' as u16, b'c' as u16, 0]);
        assert_eq!(
            LCMapStringEx(
                std::ptr::null(),
                LCMAP_LOWERCASE,
                src.as_ptr(),
                -1,
                out.as_mut_ptr(),
                -1,
                std::ptr::null(),
                std::ptr::null(),
                0,
            ),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);

        // WideCharToMultiByte reports used_default and honors a custom default byte.
        let wide: Vec<u16> = "A\u{20AC}B".encode_utf16().collect();
        let mut mb = [0u8; 8];
        let mut used = 0i32;
        let def = b'#';
        assert_eq!(
            WideCharToMultiByte(1252, 0, wide.as_ptr(), 3, mb.as_mut_ptr(), 8, &def, &mut used),
            3
        );
        assert_eq!((&mb[..3], used), (&b"A#B"[..], 1));

        // Negative buffer size in copy_out / StringFromGUID2 and null buffer in GetLogicalProcessorInformation.
        assert_eq!(
            MultiByteToWideChar(65001, 0, c"hi".as_ptr().cast(), -1, out.as_mut_ptr(), -1),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
        let guid = [0u8; 16];
        assert_eq!(StringFromGUID2(guid.as_ptr(), out.as_mut_ptr(), -1), 0);
        assert_eq!(StringFromGUID2(std::ptr::null(), out.as_mut_ptr(), 64), 0);

        let mut len = 1024u32;
        assert_eq!(GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len), 0);
        assert_eq!(super::super::GetLastError(), ERROR_INSUFFICIENT_BUFFER);
        assert!(len >= 64);
        assert_eq!(GetLogicalProcessorInformation(std::ptr::null_mut(), std::ptr::null_mut()), 0);
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn init_once_begin_and_complete_cover_sync_retry_check_only_and_async() {
        for dll in ["kernel32.dll", "api-ms-win-core-synch-l1-2-0.dll"] {
            for sym in ["InitOnceInitialize", "InitOnceBeginInitialize", "InitOnceComplete"] {
                assert!(super::super::lookup(dll, sym).is_some(), "missing {dll}!{sym}");
            }
        }

        let once = Box::leak(Box::new(AtomicU64::new(99)));
        InitOnceInitialize(once);
        assert_eq!(once.load(Ordering::Acquire), 0);

        let mut pending = -1;
        let mut ctx = std::ptr::null_mut();
        assert_eq!(InitOnceBeginInitialize(once, INIT_ONCE_CHECK_ONLY, &mut pending, &mut ctx), 0);
        assert_eq!(super::super::GetLastError(), ERROR_GEN_FAILURE);
        assert_eq!(
            InitOnceBeginInitialize(
                once,
                INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC,
                &mut pending,
                &mut ctx
            ),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_INVALID_PARAMETER);

        // Failed synchronous init resets the word and wakes blocked contenders to take over.
        assert_eq!(InitOnceBeginInitialize(once, 0, &mut pending, &mut ctx), 1);
        assert_eq!(pending, 1);
        let once_addr = once as *mut AtomicU64 as usize;
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let once = once_addr as *mut AtomicU64;
            let mut pending = 0;
            let mut ctx = std::ptr::null_mut();
            entered_tx.send(()).unwrap();
            assert_eq!(InitOnceBeginInitialize(once, 0, &mut pending, &mut ctx), 1);
            assert_eq!(pending, 1);
            let chosen = 0x1234_5670usize as *mut c_void;
            assert_eq!(InitOnceComplete(once, 0, chosen), 1);
        });
        entered_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(InitOnceComplete(once, INIT_ONCE_INIT_FAILED, std::ptr::null_mut()), 1);
        waiter.join().unwrap();

        assert_eq!(InitOnceBeginInitialize(once, INIT_ONCE_CHECK_ONLY, &mut pending, &mut ctx), 1);
        assert_eq!((pending, ctx as usize), (0, 0x1234_5670));
        assert_eq!(InitOnceBeginInitialize(once, 0, &mut pending, &mut ctx), 1);
        assert_eq!((pending, ctx as usize), (0, 0x1234_5670));

        // Async init allows multiple pending starters; the first completer wins.
        let async_once = AtomicU64::new(0);
        let (mut p1, mut p2) = (0, 0);
        assert_eq!(
            InitOnceBeginInitialize(&raw const async_once as *mut AtomicU64, INIT_ONCE_ASYNC, &mut p1, std::ptr::null_mut()),
            1
        );
        assert_eq!(
            InitOnceBeginInitialize(&raw const async_once as *mut AtomicU64, INIT_ONCE_ASYNC, &mut p2, std::ptr::null_mut()),
            1
        );
        assert_eq!((p1, p2), (1, 1));
        assert_eq!(
            InitOnceComplete(
                &raw const async_once as *mut AtomicU64,
                INIT_ONCE_ASYNC,
                0xABCD_0000usize as *mut c_void
            ),
            1
        );
        assert_eq!(
            InitOnceComplete(
                &raw const async_once as *mut AtomicU64,
                INIT_ONCE_ASYNC,
                0xDEAD_0000usize as *mut c_void
            ),
            0
        );
        assert_eq!(super::super::GetLastError(), ERROR_GEN_FAILURE);
    }

    /// Close must drop the create ref while a cancelled `WORK_POOL` entry may still hold an Arc
    /// (#pool lifetime / transition crash). Reverting to leak-forever or `Box::from_raw` fails this.
    #[test]
    fn poollife_close_drops_create_ref_while_cancelled_queue_arc_keeps_alive() {
        let work = CreateThreadpoolWork(0x10, 0x20, std::ptr::null());
        assert!(!work.is_null());
        let keep = pool_arc(work).expect("live handle");
        assert_eq!(Arc::strong_count(&keep), 2, "create handle + keep");

        let ticket = lock(&keep.state).queue_callback();
        {
            let mut state = lock(&keep.state);
            state.cancel_generation = state.cancel_generation.wrapping_add(1);
            state.queued = 0;
        }
        WORK_POOL.submit(Arc::clone(&keep), ticket);
        assert!(
            Arc::strong_count(&keep) >= 3,
            "queue clone must outlive cancel accounting"
        );

        CloseThreadpoolWork(work);
        assert!(keep.closed.load(Ordering::Acquire));
        // Create handle is gone; only `keep` and possibly an in-flight queue clone remain.
        let after_close = Arc::strong_count(&keep);
        assert!(
            after_close == 1 || after_close == 2,
            "create ref must be dropped (count={after_close})"
        );
        assert_eq!(lock(&keep.state).queued, 0);
        // Second close must not drop again while our keep Arc still owns the allocation.
        CloseThreadpoolWork(work);
        assert!(
            Arc::strong_count(&keep) <= after_close,
            "idempotent Close must not over-decrement"
        );

        // Wake a worker so the cancelled ticket is drained without invoking the fake callback.
        let wake = CreateThreadpoolWork(0x10, 0x20, std::ptr::null());
        {
            let wake_arc = pool_arc(wake).expect("wake");
            let stale = lock(&wake_arc.state).queue_callback();
            {
                let mut state = lock(&wake_arc.state);
                state.cancel_generation = state.cancel_generation.wrapping_add(1);
                state.queued = 0;
            }
            WORK_POOL.submit(wake_arc, stale);
        }
        CloseThreadpoolWork(wake);

        let deadline = Instant::now() + Duration::from_secs(2);
        while Arc::strong_count(&keep) > 1 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            Arc::strong_count(&keep),
            1,
            "cancelled queue entry must release its Arc without invoking"
        );
        assert_eq!(keep.callback, 0x10);
        assert_eq!(keep.context, 0x20);
    }

    #[test]
    fn poollife_submit_after_close_is_fail_closed() {
        let work = CreateThreadpoolWork(0x10, 0x20, std::ptr::null());
        let keep = pool_arc(work).expect("live");
        CloseThreadpoolWork(work);
        SubmitThreadpoolWork(work);
        assert_eq!(lock(&keep.state).queued, 0);
        assert_eq!(lock(&keep.state).running, 0);
    }
}

#[cfg(test)]
mod console_mode_tests {
    use super::*;

    #[test]
    fn device_type_key_answers_console_mode() {
        let w = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
        let mut key = std::ptr::null_mut();
        assert_eq!(RegOpenKeyW(HKEY_LOCAL_MACHINE, w("software\\other").as_ptr(), &mut key), 2);
        assert_eq!(RegOpenKeyW(HKEY_LOCAL_MACHINE, w(OEM_KEY).as_ptr(), &mut key), 0);
        let (mut kind, mut value, mut size) = (0u32, 0u32, 4u32);
        let got = RegQueryValueExW(
            key as isize,
            w("ConsoleMode").as_ptr(),
            std::ptr::null(),
            &mut kind,
            (&raw mut value).cast(),
            &mut size,
        );
        assert_eq!((got, kind, size), (0, 4, 4));
        assert_eq!(value, crate::modules::xsystem::console_mode(baremetal_gpu::console::current()));
    }
}

#[cfg(test)]
mod file_collision_tests {
    use super::*;

    fn wide(path: &std::path::Path) -> Vec<u16> {
        path.to_str().unwrap().encode_utf16().chain([0]).collect()
    }

    /// `MoveFileExW` replaces an existing destination only with `MOVEFILE_REPLACE_EXISTING`;
    /// without it the move fails with `ERROR_ALREADY_EXISTS` and both files stay (#497).
    #[test]
    fn move_file_ex_replaces_only_when_asked() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a.dat"), dir.path().join("b.dat"));
        std::fs::write(&a, b"new").unwrap();
        std::fs::write(&b, b"old").unwrap();

        set_error(0);
        assert_eq!(MoveFileExW(wide(&a).as_ptr(), wide(&b).as_ptr(), 0), 0);
        assert_eq!(super::super::GetLastError(), 183, "ERROR_ALREADY_EXISTS");
        assert_eq!(std::fs::read(&a).unwrap(), b"new");
        assert_eq!(std::fs::read(&b).unwrap(), b"old");

        // MOVEFILE_COPY_ALLOWED | MOVEFILE_WRITE_THROUGH change nothing about a collision.
        assert_eq!(MoveFileExW(wide(&a).as_ptr(), wide(&b).as_ptr(), 0xA), 0);
        assert_eq!(super::super::GetLastError(), 183);
        assert_eq!(std::fs::read(&b).unwrap(), b"old");

        assert_eq!(MoveFileExW(wide(&a).as_ptr(), wide(&b).as_ptr(), 0x1), 1);
        assert!(!a.exists());
        assert_eq!(std::fs::read(&b).unwrap(), b"new");

        // A free destination needs no flag.
        let c = dir.path().join("c.dat");
        assert_eq!(MoveFileExW(wide(&b).as_ptr(), wide(&c).as_ptr(), 0), 1);
        assert!(!b.exists());
        assert_eq!(std::fs::read(&c).unwrap(), b"new");

        // A case change is a move onto the same file (on a case-insensitive volume): allowed.
        let upper = dir.path().join("C.DAT");
        assert_eq!(MoveFileExW(wide(&c).as_ptr(), wide(&upper).as_ptr(), 0), 1);
        assert_eq!(std::fs::read(&upper).unwrap(), b"new");
        assert_eq!(MoveFileExW(wide(&upper).as_ptr(), wide(&c).as_ptr(), 0), 1);

        // Two hard links to one file are two names: a collision, and both stay.
        let link = dir.path().join("link.dat");
        std::fs::hard_link(&c, &link).unwrap();
        set_error(0);
        assert_eq!(MoveFileExW(wide(&c).as_ptr(), wide(&link).as_ptr(), 0), 0);
        assert_eq!(super::super::GetLastError(), 183);
        assert!(c.exists() && link.exists());
        std::fs::remove_file(&link).unwrap();

        // A missing source is still that, flag or not.
        set_error(0);
        assert_eq!(MoveFileExW(wide(&a).as_ptr(), wide(&c).as_ptr(), 0), 0);
        assert_eq!(super::super::GetLastError(), 2, "ERROR_FILE_NOT_FOUND");
        assert_eq!(std::fs::read(&c).unwrap(), b"new");
    }

    /// `COPYFILE2_EXTENDED_PARAMETERS`: `dwSize`, `dwCopyFlags`, then pointers.
    #[repr(C)]
    struct CopyParameters {
        size: u32,
        flags: u32,
        cancel: *const i32,
        progress: *const c_void,
        context: *const c_void,
    }

    /// `CopyFile2` with `COPY_FILE_FAIL_IF_EXISTS` leaves an existing destination alone and
    /// returns `HRESULT_FROM_WIN32(ERROR_FILE_EXISTS)`; without it (or without parameters) it
    /// overwrites (#497).
    #[test]
    fn copy_file2_fails_on_an_existing_file_only_when_asked() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a.dat"), dir.path().join("b.dat"));
        std::fs::write(&a, b"new").unwrap();
        std::fs::write(&b, b"old").unwrap();
        let parameters = |flags| CopyParameters {
            size: size_of::<CopyParameters>() as u32,
            flags,
            cancel: std::ptr::null(),
            progress: std::ptr::null(),
            context: std::ptr::null(),
        };
        let copy = |p: Option<&CopyParameters>| {
            let p = p.map_or(std::ptr::null(), |p| std::ptr::from_ref(p).cast());
            CopyFile2(wide(&a).as_ptr(), wide(&b).as_ptr(), p)
        };

        let fail = parameters(0x1);
        assert_eq!(copy(Some(&fail)) as u32, 0x8007_0050, "ERROR_FILE_EXISTS");
        assert_eq!(std::fs::read(&b).unwrap(), b"old");

        // A free destination is made.
        std::fs::remove_file(&b).unwrap();
        assert_eq!(copy(Some(&fail)), 0);
        assert_eq!(std::fs::read(&b).unwrap(), b"new");

        std::fs::write(&b, b"old").unwrap();
        assert_eq!(copy(Some(&parameters(0))), 0);
        assert_eq!(std::fs::read(&b).unwrap(), b"new");

        std::fs::write(&b, b"old").unwrap();
        assert_eq!(copy(None), 0);
        assert_eq!(std::fs::read(&b).unwrap(), b"new");

        // A missing source wins over an existing destination, as before.
        std::fs::remove_file(&a).unwrap();
        let missing = copy(Some(&fail)) as u32;
        assert_eq!(missing, 0x8007_0002, "ERROR_FILE_NOT_FOUND");
        assert_eq!(std::fs::read(&b).unwrap(), b"new");
    }
}
