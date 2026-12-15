//! `BAREMETAL_FAULT_STACK=1`: at each first-chance fault, one more line (`fault stack`) that says
//! how the thread got there and what the address it touched is (#366).
//!
//! * `chain`: the return addresses up the stack by the unwind tables, each as `<module>+<rva>`.
//! * `stack`: return addresses found on the raw stack above `rsp` (the first 16 KiB), each a
//!   qword that points into an image just after a `call` instruction, with its offset from
//!   `rsp`. The unwind chain stops at the first frame it cannot follow (a frame in host code, a
//!   bridge, a table the title did not register); the scan does not, at the cost of stale
//!   entries a frame left behind.
//! * `address`: for an access violation, the address read or written, whether the host has it
//!   mapped (and how), and what the HLE knows about it (see [`set_address_describer`]).
//!
//! Off by default; off, the cost is one read of the switch per first-chance fault.

use std::sync::OnceLock;

use super::context::{Context, EXCEPTION_ACCESS_VIOLATION, ExceptionRecord, RSP};
use super::unwind::{self, Bounds};

/// How many bytes from a frame's `pc` the unwinder may read while it looks for an epilogue (at
/// most 12 steps of up to 7 bytes, then the `ret` or jump): all must be readable before it is
/// asked to unwind that frame.
const EPILOGUE_SCAN: usize = 96;

/// How much of the stack above `rsp` is scanned for return addresses.
const SCAN_BYTES: usize = 16 << 10;
/// At most this many return addresses from the scan.
const SCAN_MAX: usize = 32;

/// Whether `BAREMETAL_FAULT_STACK` is set.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::FAULT_STACK.on())
}

static DESCRIBER: OnceLock<fn(usize) -> String> = OnceLock::new();

/// Lets another crate (the HLE, which owns title memory) say what it knows about a faulting
/// address: the region that holds it, the last releases over it. Called on the faulting thread,
/// inside the dispatch: it must not fault or wait on a lock the title may hold.
pub fn set_address_describer(describe: fn(usize) -> String) {
    let _ = DESCRIBER.set(describe);
}

/// Whether a `call` ends right before `ret`, given the 8 bytes before it (`before[7]` is the
/// byte just before `ret`): `call rel32`, or `call r/m64` (`ff /2`) in any of its addressing
/// forms. A prefix in front of the `ff` (REX, segment) does not change where the instruction
/// ends, so it is not checked.
pub fn ends_in_call(before: [u8; 8]) -> bool {
    if before[3] == 0xe8 {
        return true;
    }
    (2..=7).any(|len| {
        let at = 8 - len;
        before[at] == 0xff && call_rm_len(&before[at + 1..]) == Some(len)
    })
}

/// The length of an `ff /2` instruction from its `ff`, given the bytes after it; `None` if the
/// ModRM byte is not `/2`.
fn call_rm_len(rest: &[u8]) -> Option<usize> {
    let modrm = *rest.first()?;
    if modrm >> 3 & 7 != 2 {
        return None;
    }
    let (md, rm) = (modrm >> 6, modrm & 7);
    let sib = rm == 4 && md != 3;
    let disp = match md {
        0 if rm == 5 => 4,
        0 if sib => match rest.get(1) {
            Some(s) if s & 7 == 5 => 4,
            Some(_) => 0,
            None => return None,
        },
        0 | 3 => 0,
        1 => 1,
        _ => 4,
    };
    Some(2 + usize::from(sib) + disp)
}

/// Whether the code an unwind step reads at `pc` can be read. The unwinder reads it with plain
/// reads, and on the faulting thread a read of a page with no access (an execute fault on such a
/// page) would fault in host code before the title's handlers could make the page readable. The
/// window is shorter than a page, so its first and last qwords cover every page it touches.
fn code_readable(pc: usize) -> bool {
    let read = |at: usize| super::super::read_checked(at & !7).is_some();
    read(pc) && read(pc.saturating_add(EPILOGUE_SCAN))
}

/// `pc` as `<module>+<rva>` in an image the title mapped (`image` for the title's executable),
/// or the address itself outside them.
pub fn location(pc: usize) -> String {
    match unwind::image_base_of(pc) {
        Some(base) => {
            let name = super::super::dll::find_base(base).map_or("image", |d| d.name.as_str());
            format!("{name}+{:#x}", pc - base)
        }
        None => format!("{pc:#x}"),
    }
}

/// The qwords from `rsp` up that look like return addresses, as `(offset from rsp, address)`.
/// `read` reads a qword (and says when it cannot); `stack_top` is where the stack ends.
pub fn scan_stack(
    rsp: usize,
    stack_top: usize,
    read: &dyn Fn(usize) -> Option<usize>,
    in_image: &dyn Fn(usize) -> bool,
) -> Vec<(usize, usize)> {
    let end = stack_top.min(rsp.saturating_add(SCAN_BYTES));
    let mut found = Vec::new();
    let mut at = rsp;
    while at + 8 <= end && found.len() < SCAN_MAX {
        let Some(v) = read(at) else { break };
        if v > 8
            && in_image(v)
            && let Some(word) = read(v - 8)
            && ends_in_call(word.to_le_bytes())
        {
            found.push((at - rsp, v));
        }
        at += 8;
    }
    found
}

/// What the host's address space has at `at`: `unmapped`, or the protection of the region
/// holding it (`r`, `w`, `x` or `-`), with the region's start and length.
#[cfg(target_os = "macos")]
fn host_mapping(at: usize) -> String {
    let Some(region) = baremetal_platform::mem::query(at) else {
        return "unmapped".to_string();
    };
    let p = region.protect.0;
    let flags: String = [(1, 'r'), (2, 'w'), (4, 'x')]
        .iter()
        .map(|&(bit, c)| if p & bit != 0 { c } else { '-' })
        .collect();
    format!("{flags} region {:#x}+{:#x}", region.base, region.len)
}

#[cfg(not(target_os = "macos"))]
fn host_mapping(_at: usize) -> String {
    String::new()
}

/// The `fault stack` line for a fault with this context and record.
pub fn line(c: &Context, r: &ExceptionRecord, bounds: Bounds) -> String {
    let chain: Vec<String> = super::dispatch::backtrace_where(*c, bounds, &code_readable)
        .into_iter()
        .map(location)
        .collect();
    let rsp = c.gpr[RSP] as usize;
    let top = bounds.map_or(usize::MAX, |(_, high)| high);
    let stack: Vec<String> = scan_stack(rsp, top, &|at| super::super::read_checked(at), &|pc| {
        unwind::image_base_of(pc).is_some()
    })
    .into_iter()
    .map(|(off, pc)| format!("+{off:#x}:{}", location(pc)))
    .collect();
    let unreadable = if code_readable(c.rip as usize) {
        ""
    } else {
        " (code unreadable)"
    };
    let mut out = format!("chain={chain:?}{unreadable} stack={stack:?}");
    if r.code == EXCEPTION_ACCESS_VIOLATION && r.number_parameters >= 2 {
        let at = r.information[1];
        out.push_str(&format!(" address={at:#x} host={}", host_mapping(at)));
        if let Some(describe) = DESCRIBER.get() {
            out.push_str(&format!(" hle={}", describe(at)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that reserve and give back address space take turns: one gives a range back to
    /// get an address nothing maps, and another would map it again in between.
    static ADDRESS_SPACE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn address_space() -> std::sync::MutexGuard<'static, ()> {
        ADDRESS_SPACE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Each `call` form, as the 8 bytes before its return address.
    fn ending(code: &[u8]) -> [u8; 8] {
        let mut b = [0x90u8; 8];
        b[8 - code.len()..].copy_from_slice(code);
        b
    }

    #[test]
    fn every_call_form_is_seen_where_it_ends() {
        let calls: &[&[u8]] = &[
            &[0xe8, 1, 2, 3, 4],             // call rel32
            &[0xff, 0xd0],                   // call rax
            &[0x41, 0xff, 0xd3],             // call r11
            &[0xff, 0x10],                   // call [rax]
            &[0xff, 0x15, 1, 2, 3, 4],       // call [rip+disp32]
            &[0xff, 0x14, 0x24],             // call [rsp]
            &[0xff, 0x14, 0x25, 1, 2, 3, 4], // call [disp32] (SIB, no base)
            &[0xff, 0x50, 0x18],             // call [rax+0x18]
            &[0xff, 0x54, 0x24, 0x08],       // call [rsp+8]
            &[0xff, 0x90, 1, 2, 3, 4],       // call [rax+disp32]
            &[0xff, 0x94, 0xc8, 1, 2, 3, 4], // call [rax+rcx*8+disp32]
            &[0x48, 0xff, 0x15, 1, 2, 3, 4], // REX.W call [rip+disp32]
        ];
        for code in calls {
            assert!(ends_in_call(ending(code)), "{code:02x?}");
        }
    }

    #[test]
    fn other_instructions_are_not_calls() {
        let others: &[&[u8]] = &[
            &[0x90, 0x90],             // nops
            &[0xff, 0xe0],             // jmp rax (ff /4)
            &[0xff, 0x25, 1, 2, 3, 4], // jmp [rip+disp32]
            &[0xff, 0xc0],             // inc eax (ff /0)
            &[0xe8, 1, 2, 3],          // a call rel32 one byte short
            &[0xff, 0x50],             // call [rax+disp8] missing its byte
            &[0xff, 0x15, 1, 2, 3],    // call [rip+disp32] one byte short
            &[0x48, 0x89, 0xc8],       // mov rax, rcx
        ];
        for code in others {
            assert!(!ends_in_call(ending(code)), "{code:02x?}");
        }
    }

    /// The scan keeps the qwords that point into an image just after a call, with their offset
    /// from `rsp`, and stops at the end of the stack and at memory it cannot read.
    #[test]
    fn the_scan_keeps_call_preceded_image_addresses() {
        const IMAGE: usize = 0x1_4000_0000;
        let code = |pc: usize| -> Option<[u8; 8]> {
            match pc {
                // a `call rel32` ends at 0x1_4000_1005, a `call [rax+0x18]` at 0x1_4000_2003
                0x1_4000_0ffd => Some(ending(&[0xe8, 0, 0, 0, 0])),
                0x1_4000_1ffb => Some(ending(&[0xff, 0x50, 0x18])),
                0x1_4000_2ffd => Some(ending(&[0x48, 0x89, 0xc8])),
                _ => None,
            }
        };
        let rsp = 0x7000_0000;
        let stack = [
            0x1_4000_1005usize, // return address
            0x1234,             // data
            0x1_4000_3005,      // in the image, after no call
            0x1_4000_2003,      // return address
            0x9_0000_0000,      // outside the image
        ];
        let read = |at: usize| -> Option<usize> {
            if at >= rsp {
                return stack.get((at - rsp) / 8).copied();
            }
            None
        };
        let read_all = |at: usize| read(at).or_else(|| code(at).map(usize::from_le_bytes));
        let in_image = |pc: usize| (IMAGE..IMAGE + 0x10_0000).contains(&pc);
        let found = scan_stack(rsp, rsp + 5 * 8, &read_all, &in_image);
        assert_eq!(found, vec![(0, 0x1_4000_1005), (0x18, 0x1_4000_2003)]);
        // The stack's end cuts the scan short.
        assert_eq!(
            scan_stack(rsp, rsp + 8, &read_all, &in_image),
            vec![(0, 0x1_4000_1005)]
        );
    }

    /// The whole line for an access violation in a leaf function: the chain through the return
    /// address at `rsp`, the same address found by the scan, and the address read, which nothing
    /// maps any more, with what the describer says about it.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_line_names_the_chain_the_stack_and_the_address() {
        let _turn = address_space();
        use super::super::context::{Context, ExceptionRecord};
        use baremetal_platform::mem;
        let mut code = vec![0x90u8; 0x100];
        code[0x40..0x45].copy_from_slice(&[0xe8, 0, 0, 0, 0]);
        let base = code.as_ptr() as usize;
        unwind::add_image(base, code.len(), None);
        let stack = [base as u64 + 0x45, 0, 0, 0];
        let low = stack.as_ptr() as usize;
        let mut c = Context::zeroed();
        c.rip = base as u64 + 0x10;
        c.gpr[RSP] = low as u64;
        // SAFETY: fresh address space, given back at once: an address nothing maps.
        let gone = unsafe { mem::reserve(None, 1 << 16) }.expect("reserved");
        // SAFETY: as above.
        unsafe { mem::release(gone, 1 << 16) }.expect("released");
        let mut r = ExceptionRecord::new(EXCEPTION_ACCESS_VIOLATION, 0, c.rip as usize);
        r.number_parameters = 2;
        r.information[1] = gone as usize + 0x3d0;
        set_address_describer(|at| format!("asked about {at:#x}"));
        let got = line(&c, &r, Some((low, low + stack.len() * 8)));
        unwind::remove_image(base);
        let at = gone as usize + 0x3d0;
        assert_eq!(
            got,
            format!(
                "chain=[\"image+0x10\", \"image+0x45\"] stack=[\"+0x0:image+0x45\"] address={at:#x} \
                 host=unmapped hle=asked about {at:#x}"
            )
        );
    }

    /// An execute fault on a page with no access, inside a function the image's table covers,
    /// past its prologue: the unwinder would look for an epilogue in the code at `rip` with plain
    /// reads and fault in host code. The chain stops at `rip` instead, and the line says why.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_chain_stops_at_code_it_cannot_read() {
        let _turn = address_space();
        use super::super::context::{Context, ExceptionRecord};
        use baremetal_platform::mem;
        let page = mem::page_size();
        // Page 0: the function table and its unwind info. Page 1: the function's code, no access.
        // SAFETY: fresh address space; page 0 is committed before it is written.
        let base = unsafe { mem::reserve(None, 2 * page) }.expect("reserved");
        // SAFETY: as above.
        unsafe { mem::commit(base, page, mem::Protect::READ_WRITE) }.expect("committed");
        let entry = unwind::RuntimeFunction {
            begin: page as u32,
            end: page as u32 + 0x100,
            unwind: 0x40,
        };
        // SAFETY: page 0 is read-write: the entry at 0x20 (an exception directory at RVA 0 reads
        // as none), then version 1 unwind info with a prologue of 0 bytes and no codes.
        unsafe {
            base.add(0x20)
                .cast::<unwind::RuntimeFunction>()
                .write(entry);
            base.add(0x40).cast::<[u8; 4]>().write([1, 0, 0, 0]);
        }
        let base = base as usize;
        unwind::add_image(base, 2 * page, Some((0x20, 12)));
        assert!(unwind::lookup(base + page + 0x10).is_some());
        let stack = [0u64; 4];
        let low = stack.as_ptr() as usize;
        let mut c = Context::zeroed();
        c.rip = (base + page + 0x10) as u64;
        c.gpr[RSP] = low as u64;
        let mut r = ExceptionRecord::new(EXCEPTION_ACCESS_VIOLATION, 0, c.rip as usize);
        r.number_parameters = 2;
        r.information = [8, c.rip as usize, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let got = line(&c, &r, Some((low, low + stack.len() * 8)));
        unwind::remove_image(base);
        // SAFETY: the reservation made above.
        unsafe { mem::release(base as *mut u8, 2 * page) }.expect("released");
        let want = format!(
            "chain=[\"image+{:#x}\"] (code unreadable) stack=[] address={:#x} host=---",
            page + 0x10,
            c.rip
        );
        assert!(got.starts_with(&want), "{got}");
    }

    /// Committed memory names its protection, a reservation with no access shows `---` (what a
    /// title view becomes once unmapped), and released address space reads as unmapped.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_host_mapping_is_named() {
        let _turn = address_space();
        use baremetal_platform::mem;
        let len = 1 << 16;
        // SAFETY: fresh address space, then the same range given back.
        let p = unsafe { mem::reserve(None, len) }.expect("reserved");
        let got = host_mapping(p as usize + 0x10);
        assert!(got.starts_with("--- region"), "{got}");
        // SAFETY: the reservation just made.
        unsafe { mem::commit(p, len, mem::Protect::READ_WRITE) }.expect("committed");
        let got = host_mapping(p as usize + 0x10);
        assert!(got.starts_with("rw- region"), "{got}");
        // SAFETY: as above.
        unsafe { mem::release(p, len) }.expect("released");
        assert_eq!(host_mapping(p as usize + 0x10), "unmapped");
    }
}
