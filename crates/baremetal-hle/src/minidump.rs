//! The minidump `dbghelp!MiniDumpWriteDump` writes for the title's crash reporter (#10).
//!
//! A small dump in Microsoft's minidump format (`minidumpapiset.h`), not the full one Windows
//! writes. It has no thread list, module list or memory. It holds:
//!
//! - a system-information stream (AMD64, Windows 10);
//! - the exception stream with the faulting thread's context, when the caller passes a readable
//!   `MINIDUMP_EXCEPTION_INFORMATION`;
//! - the caller's own streams (`MINIDUMP_USER_STREAM_INFORMATION`): a crash reporter such as
//!   Breakpad passes its own there.
//!
//! The structures are `#pragma pack(4)` in the SDK headers, so the pointers in them can sit at
//! offset 4. Everything the caller points at is read through `read`, which fails on unmapped
//! memory instead of faulting: a crash reporter calls this with whatever state the crash left.
#![cfg(any(target_os = "macos", test))]

/// `MINIDUMP_SIGNATURE` ("MDMP") and `MINIDUMP_VERSION`.
pub(crate) const SIGNATURE: u32 = 0x504D_444D;
pub(crate) const VERSION: u32 = 0xA793;
/// `MINIDUMP_STREAM_TYPE` values.
pub(crate) const EXCEPTION_STREAM: u32 = 6;
pub(crate) const SYSTEM_INFO_STREAM: u32 = 7;
/// Sizes of the x64 records: `EXCEPTION_RECORD` (which `MINIDUMP_EXCEPTION` matches field for
/// field on x64) and `CONTEXT`.
const EXCEPTION_RECORD: usize = 152;
const CONTEXT: usize = 1232;
/// `EXCEPTION_MAXIMUM_PARAMETERS`.
const MAX_PARAMETERS: u32 = 15;
/// Limits on what the caller's streams may ask us to copy: a count or size read from a broken
/// structure must not make a dump of gigabytes. Ours, not Windows'.
const MAX_USER_STREAMS: u32 = 256;
const MAX_USER_STREAM_BYTES: u32 = 64 << 20;
/// What the system-information stream says. Guess: the console's system reports itself as
/// Windows 10 (10.0); the build is the one the GDK the title was built with names (26100).
const WINDOWS_MAJOR: u32 = 10;
const WINDOWS_BUILD: u32 = 26100;

/// Reads `out.len()` bytes at an address; false if they cannot all be read.
pub(crate) type Read<'a> = &'a dyn Fn(usize, &mut [u8]) -> bool;

fn read_u32(read: Read, at: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    read(at, &mut b).then(|| u32::from_le_bytes(b))
}

fn read_u64(read: Read, at: usize) -> Option<u64> {
    let mut b = [0u8; 8];
    read(at, &mut b).then(|| u64::from_le_bytes(b))
}

fn read_bytes(read: Read, at: usize, len: usize) -> Option<Vec<u8>> {
    let mut v = vec![0u8; len];
    (at != 0 && read(at, &mut v)).then_some(v)
}

/// The exception stream (`MINIDUMP_EXCEPTION_STREAM`) and the thread context it points at, from
/// a `MINIDUMP_EXCEPTION_INFORMATION` at `info`: `None` when the information or its exception
/// record cannot be read. A context that cannot be read is left out (an empty location).
fn exception(read: Read, info: usize) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    if info == 0 {
        return None;
    }
    // MINIDUMP_EXCEPTION_INFORMATION (pack 4): ThreadId, ExceptionPointers at 4, ClientPointers.
    let thread = read_u32(read, info)?;
    let pointers = read_u64(read, info + 4)? as usize;
    if pointers == 0 {
        return None;
    }
    // EXCEPTION_POINTERS: ExceptionRecord, ContextRecord.
    let record = read_u64(read, pointers)? as usize;
    let context = read_u64(read, pointers + 8)? as usize;
    let mut record = read_bytes(read, record, EXCEPTION_RECORD)?;
    // NumberParameters at 24: no more than the record holds.
    let n = u32::from_le_bytes(record[24..28].try_into().unwrap()).min(MAX_PARAMETERS);
    record[24..28].copy_from_slice(&n.to_le_bytes());
    let mut stream = Vec::with_capacity(8 + EXCEPTION_RECORD + 8);
    stream.extend_from_slice(&thread.to_le_bytes());
    stream.extend_from_slice(&0u32.to_le_bytes());
    stream.extend_from_slice(&record);
    // ThreadContext (MINIDUMP_LOCATION_DESCRIPTOR): filled in by `build` once placed.
    stream.extend_from_slice(&[0u8; 8]);
    Some((stream, read_bytes(read, context, CONTEXT)))
}

/// The caller's streams, from a `MINIDUMP_USER_STREAM_INFORMATION` at `info`: (type, bytes)
/// each, in order. A stream whose buffer cannot be read is left out.
fn user_streams(read: Read, info: usize) -> Vec<(u32, Vec<u8>)> {
    if info == 0 {
        return Vec::new();
    }
    // MINIDUMP_USER_STREAM_INFORMATION (pack 4): UserStreamCount, UserStreamArray at 4.
    let (Some(count), Some(array)) = (read_u32(read, info), read_u64(read, info + 4)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for i in 0..count.min(MAX_USER_STREAMS) as usize {
        // MINIDUMP_USER_STREAM (pack 4, 16 bytes): Type, BufferSize, Buffer at 8.
        let at = array as usize + 16 * i;
        let (Some(kind), Some(size), Some(buffer)) = (read_u32(read, at), read_u32(read, at + 4), read_u64(read, at + 8)) else {
            break;
        };
        if size > MAX_USER_STREAM_BYTES {
            continue;
        }
        let bytes = if size == 0 { Some(Vec::new()) } else { read_bytes(read, buffer as usize, size as usize) };
        if let Some(bytes) = bytes {
            out.push((kind, bytes));
        }
    }
    out
}

/// `MINIDUMP_SYSTEM_INFO` (56 bytes); its service-pack string's place is patched by `build`.
fn system_info(cpus: u32) -> Vec<u8> {
    let mut s = Vec::with_capacity(56);
    s.extend_from_slice(&9u16.to_le_bytes()); // PROCESSOR_ARCHITECTURE_AMD64
    s.extend_from_slice(&6u16.to_le_bytes()); // ProcessorLevel
    s.extend_from_slice(&0u16.to_le_bytes()); // ProcessorRevision
    s.push(cpus.min(255) as u8); // NumberOfProcessors
    s.push(1); // ProductType: VER_NT_WORKSTATION
    s.extend_from_slice(&WINDOWS_MAJOR.to_le_bytes());
    s.extend_from_slice(&0u32.to_le_bytes()); // MinorVersion
    s.extend_from_slice(&WINDOWS_BUILD.to_le_bytes());
    s.extend_from_slice(&2u32.to_le_bytes()); // VER_PLATFORM_WIN32_NT
    s.extend_from_slice(&0u32.to_le_bytes()); // CSDVersionRva, patched
    s.extend_from_slice(&0u16.to_le_bytes()); // SuiteMask
    s.extend_from_slice(&0u16.to_le_bytes()); // Reserved2
    s.extend_from_slice(&[0u8; 24]); // Cpu (OtherCpuInfo)
    debug_assert_eq!(s.len(), 56);
    s
}

/// A whole minidump: header, stream directory, then each stream's bytes (8-byte aligned).
/// `dump_type` goes in the header's flags, `time` (seconds since 1970) in its time stamp.
pub(crate) fn build(dump_type: u32, exception_info: usize, user_info: usize, time: u32, cpus: u32, read: Read) -> Vec<u8> {
    let exception = exception(read, exception_info);
    let users = user_streams(read, user_info);
    let streams = 1 + usize::from(exception.is_some()) + users.len();
    let mut out = vec![0u8; 32 + 12 * streams];
    let header: [u32; 6] = [SIGNATURE, VERSION, streams as u32, 32, 0, time];
    for (i, v) in header.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    out[24..32].copy_from_slice(&u64::from(dump_type).to_le_bytes());
    // Appends `bytes` 8-byte aligned; returns its place.
    fn place(out: &mut Vec<u8>, bytes: &[u8]) -> u32 {
        out.resize(out.len().next_multiple_of(8), 0);
        let at = out.len() as u32;
        out.extend_from_slice(bytes);
        at
    }
    fn entry(out: &mut [u8], n: usize, kind: u32, size: usize, at: u32) {
        let e = 32 + 12 * n;
        out[e..e + 4].copy_from_slice(&kind.to_le_bytes());
        out[e + 4..e + 8].copy_from_slice(&(size as u32).to_le_bytes());
        out[e + 8..e + 12].copy_from_slice(&at.to_le_bytes());
    }
    // The service-pack string: an empty MINIDUMP_STRING (length 0, then its terminating null).
    let csd = place(&mut out, &[0, 0, 0, 0, 0, 0]);
    let mut info = system_info(cpus);
    info[24..28].copy_from_slice(&csd.to_le_bytes());
    let at = place(&mut out, &info);
    entry(&mut out, 0, SYSTEM_INFO_STREAM, info.len(), at);
    let mut n = 1;
    if let Some((mut stream, context)) = exception {
        if let Some(context) = context {
            let rva = place(&mut out, &context);
            let loc = 8 + EXCEPTION_RECORD;
            stream[loc..loc + 4].copy_from_slice(&(CONTEXT as u32).to_le_bytes());
            stream[loc + 4..loc + 8].copy_from_slice(&rva.to_le_bytes());
        }
        let at = place(&mut out, &stream);
        entry(&mut out, n, EXCEPTION_STREAM, stream.len(), at);
        n += 1;
    }
    for (kind, bytes) in &users {
        let at = place(&mut out, bytes);
        entry(&mut out, n, *kind, bytes.len(), at);
        n += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Memory for the reader: `(address, bytes)` regions; anything else is unreadable.
    fn reader(regions: &[(usize, Vec<u8>)]) -> impl Fn(usize, &mut [u8]) -> bool + '_ {
        move |at, out| {
            regions.iter().any(|(base, bytes)| {
                let ok = at >= *base && at + out.len() <= base + bytes.len();
                if ok {
                    out.copy_from_slice(&bytes[at - base..at - base + out.len()]);
                }
                ok
            })
        }
    }

    fn u32_at(d: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
    }

    /// The directory: (type, size, place) of each stream.
    fn directory(d: &[u8]) -> Vec<(u32, u32, u32)> {
        let (n, at) = (u32_at(d, 8) as usize, u32_at(d, 12) as usize);
        (0..n).map(|i| (u32_at(d, at + 12 * i), u32_at(d, at + 12 * i + 4), u32_at(d, at + 12 * i + 8))).collect()
    }

    #[test]
    fn a_dump_without_an_exception_holds_the_system_information() {
        let d = build(2, 0, 0, 1234, 12, &reader(&[]));
        assert_eq!((u32_at(&d, 0), u32_at(&d, 4), u32_at(&d, 20)), (SIGNATURE, VERSION, 1234));
        assert_eq!(u64::from_le_bytes(d[24..32].try_into().unwrap()), 2, "the dump type is the header's flags");
        let dir = directory(&d);
        assert_eq!(dir.len(), 1);
        let (kind, size, at) = dir[0];
        assert_eq!((kind, size), (SYSTEM_INFO_STREAM, 56));
        let s = &d[at as usize..][..56];
        assert_eq!(u16::from_le_bytes([s[0], s[1]]), 9, "AMD64");
        assert_eq!(s[6], 12, "processors");
        assert_eq!((u32_at(s, 8), u32_at(s, 16), u32_at(s, 20)), (10, WINDOWS_BUILD, 2));
        let csd = u32_at(s, 24) as usize;
        assert_eq!(&d[csd..csd + 6], &[0; 6], "an empty service-pack string");
    }

    /// The exception stream carries the record and the thread's context, read through the
    /// pointers of a pack(4) MINIDUMP_EXCEPTION_INFORMATION.
    #[test]
    fn the_exception_stream_carries_the_record_and_the_context() {
        let mut record = vec![0u8; EXCEPTION_RECORD];
        record[0..4].copy_from_slice(&0xC000_0005u32.to_le_bytes());
        record[16..24].copy_from_slice(&0x1_423c_f683_u64.to_le_bytes());
        record[24..28].copy_from_slice(&99u32.to_le_bytes()); // more than a record holds
        let context: Vec<u8> = (0..CONTEXT).map(|i| i as u8).collect();
        let mut pointers = Vec::new();
        pointers.extend_from_slice(&0x3000u64.to_le_bytes());
        pointers.extend_from_slice(&0x4000u64.to_le_bytes());
        let mut info = Vec::new();
        info.extend_from_slice(&77u32.to_le_bytes());
        info.extend_from_slice(&0x2000u64.to_le_bytes()); // at offset 4: pack(4)
        info.extend_from_slice(&1u32.to_le_bytes());
        let regions = [(0x1000, info), (0x2000, pointers), (0x3000, record.clone()), (0x4000, context.clone())];
        let d = build(0, 0x1000, 0, 0, 1, &reader(&regions));
        let dir = directory(&d);
        assert_eq!(dir.iter().map(|e| e.0).collect::<Vec<_>>(), [SYSTEM_INFO_STREAM, EXCEPTION_STREAM]);
        let (_, size, at) = dir[1];
        assert_eq!(size as usize, 8 + EXCEPTION_RECORD + 8);
        let s = &d[at as usize..][..size as usize];
        assert_eq!(u32_at(s, 0), 77, "thread");
        assert_eq!(u32_at(s, 8), 0xC000_0005, "code");
        assert_eq!(u64::from_le_bytes(s[24..32].try_into().unwrap()), 0x1_423c_f683, "address");
        assert_eq!(u32_at(s, 32), MAX_PARAMETERS, "parameters clamped");
        let (len, rva) = (u32_at(s, 8 + EXCEPTION_RECORD) as usize, u32_at(s, 8 + EXCEPTION_RECORD + 4) as usize);
        assert_eq!(len, CONTEXT);
        assert_eq!(&d[rva..rva + len], &context[..]);
    }

    #[test]
    fn unreadable_exception_information_leaves_the_stream_out() {
        // The information points at pointers nothing maps.
        let mut info = vec![0u8; 16];
        info[4..12].copy_from_slice(&0xdead_0000u64.to_le_bytes());
        let d = build(0, 0x1000, 0, 0, 1, &reader(&[(0x1000, info)]));
        assert_eq!(directory(&d).len(), 1);
        // A record that reads but a context that does not: the stream, with no context.
        let mut info = vec![0u8; 16];
        info[4..12].copy_from_slice(&0x2000u64.to_le_bytes());
        let mut pointers = 0x3000u64.to_le_bytes().to_vec();
        pointers.extend_from_slice(&0xdead_0000u64.to_le_bytes());
        let regions = [(0x1000, info), (0x2000, pointers), (0x3000, vec![0u8; EXCEPTION_RECORD])];
        let d = build(0, 0x1000, 0, 0, 1, &reader(&regions));
        let (_, size, at) = directory(&d)[1];
        let s = &d[at as usize..][..size as usize];
        assert_eq!(&s[8 + EXCEPTION_RECORD..], &[0; 8], "an empty context location");
    }

    /// Breakpad passes its own streams: they are written as given, a stream whose buffer cannot be
    /// read is left out, and a count past the limit does not read past it.
    #[test]
    fn the_callers_streams_are_written_as_given() {
        let mut array = Vec::new();
        for (kind, size, buffer) in [(0x4767_0001u32, 5u32, 0x3000u64), (0x4767_0002, 4, 0xdead_0000), (0x4767_0003, 0, 0)] {
            array.extend_from_slice(&kind.to_le_bytes());
            array.extend_from_slice(&size.to_le_bytes());
            array.extend_from_slice(&buffer.to_le_bytes());
        }
        let mut info = 3u32.to_le_bytes().to_vec();
        info.extend_from_slice(&0x2000u64.to_le_bytes()); // at offset 4: pack(4)
        let regions = [(0x1000, info), (0x2000, array), (0x3000, b"hello".to_vec())];
        let d = build(0, 0, 0x1000, 0, 1, &reader(&regions));
        let dir = directory(&d);
        assert_eq!(dir.iter().map(|e| (e.0, e.1)).collect::<Vec<_>>(), [(SYSTEM_INFO_STREAM, 56), (0x4767_0001, 5), (0x4767_0003, 0)]);
        let (_, size, at) = dir[1];
        assert_eq!(&d[at as usize..at as usize + size as usize], b"hello");
        // A count of four billion over an array nothing maps: nothing is read past it.
        let mut info = u32::MAX.to_le_bytes().to_vec();
        info.extend_from_slice(&0x2000u64.to_le_bytes());
        let d = build(0, 0, 0x1000, 0, 1, &reader(&[(0x1000, info)]));
        assert_eq!(directory(&d).len(), 1);
    }

    #[test]
    fn every_stream_lies_inside_the_dump() {
        let d = build(0, 0, 0, 0, 1, &reader(&[]));
        for (_, size, at) in directory(&d) {
            assert!(at as usize + size as usize <= d.len());
            assert_eq!(at % 8, 0);
        }
    }
}
