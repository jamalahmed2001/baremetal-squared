//! Title-tex trap: Mach `EXC_BAD_ACCESS` port + host thread (not SIGSEGV). Flag off installs nothing.

use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static HOOK: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

pub type FaultHook = fn(addr: usize, is_write: bool) -> bool;

pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Register the restore hook and, on macOS, install the task `EXC_BAD_ACCESS` port.
/// Panics if the port cannot be installed (fail closed when the flag asked for a trap).
pub fn install(hook: FaultHook) {
    HOOK.store(hook as *mut (), Ordering::Release);
    #[cfg(target_os = "macos")]
    mach::install_port();
    ACTIVE.store(true, Ordering::Release);
}

/// Legacy name: same as [`install`].
pub fn set_hook(hook: Option<FaultHook>) {
    match hook {
        Some(h) => install(h),
        None => {
            ACTIVE.store(false, Ordering::Release);
            HOOK.store(std::ptr::null_mut(), Ordering::Release);
        }
    }
}

fn call_hook(addr: usize, is_write: bool) -> bool {
    if !active() {
        return false;
    }
    let p = HOOK.load(Ordering::Acquire);
    if p.is_null() {
        return false;
    }
    // SAFETY: install stores only FaultHook.
    let hook: FaultHook = unsafe { std::mem::transmute(p) };
    hook(addr, is_write)
}

/// Direct restore entry for host paths / tests (never from a Unix signal handler).
pub fn on_fault(addr: usize, is_write: bool) -> bool {
    call_hook(addr, is_write)
}

#[cfg(target_os = "macos")]
mod mach {
    use super::call_hook;
    use std::sync::OnceLock;

    type KernReturn = i32;
    type MachPort = u32;
    type MachMsgBits = u32;
    type MachMsgSize = u32;
    type MachMsgId = i32;

    const KERN_SUCCESS: KernReturn = 0;
    const KERN_FAILURE: KernReturn = 5;
    const MACH_PORT_RIGHT_RECEIVE: u32 = 1;
    const MACH_MSG_TYPE_MAKE_SEND: u32 = 20;
    const MACH_MSG_TYPE_MOVE_SEND_ONCE: u32 = 18;
    const MACH_RCV_MSG: MachMsgBits = 2;
    const MACH_SEND_MSG: MachMsgBits = 1;
    const MACH_MSG_TIMEOUT_NONE: u32 = 0;
    const EXC_MASK_BAD_ACCESS: u32 = 1 << 1;
    const EXCEPTION_DEFAULT: u32 = 1;
    const MACH_EXCEPTION_CODES: u32 = 0x8000_0000;
    const THREAD_STATE_NONE: u32 = 13;
    const MACH_EXCEPTION_RAISE_ID: MachMsgId = 2405;
    const MACH_MSGH_BITS_COMPLEX: MachMsgBits = 0x8000_0000;

    #[repr(C)]
    struct MachMsgHeader {
        bits: MachMsgBits,
        size: MachMsgSize,
        remote: MachPort,
        local: MachPort,
        voucher: MachPort,
        id: MachMsgId,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NdrRecord {
        mig_vers: u8,
        if_vers: u8,
        reserved1: u8,
        mig_encoding: u8,
        int_rep: u8,
        char_rep: u8,
        float_rep: u8,
        reserved2: u8,
    }

    #[repr(C)]
    struct PortDescriptor {
        name: MachPort,
        pad1: u32,
        pad2: u16,
        disposition: u8,
        type_: u8,
    }

    #[repr(C)]
    struct MsgBody {
        descriptor_count: u32,
    }

    /// `EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES` request (mig `__Request__mach_exception_raise_t`).
    #[repr(C)]
    struct RaiseRequest {
        head: MachMsgHeader,
        body: MsgBody,
        thread: PortDescriptor,
        task: PortDescriptor,
        ndr: NdrRecord,
        exception: i32,
        code_cnt: u32,
        code: [i64; 2],
    }

    #[repr(C)]
    struct RaiseReply {
        head: MachMsgHeader,
        ndr: NdrRecord,
        ret: KernReturn,
    }

    unsafe extern "C" {
        static mut mach_task_self_: MachPort;
        static NDR_record: NdrRecord;
        fn mach_port_allocate(task: MachPort, right: u32, name: *mut MachPort) -> KernReturn;
        fn mach_port_insert_right(
            task: MachPort,
            name: MachPort,
            right: MachPort,
            disposition: u32,
        ) -> KernReturn;
        fn mach_port_deallocate(task: MachPort, name: MachPort) -> KernReturn;
        fn task_set_exception_ports(
            task: MachPort,
            exception_mask: u32,
            new_port: MachPort,
            behavior: u32,
            new_flavor: u32,
        ) -> KernReturn;
        fn mach_msg(
            msg: *mut MachMsgHeader,
            option: MachMsgBits,
            send_size: MachMsgSize,
            rcv_size: MachMsgSize,
            rcv_name: MachPort,
            timeout: u32,
            notify: MachPort,
        ) -> KernReturn;
    }

    fn task() -> MachPort {
        // SAFETY: libsystem exports the task port cell.
        unsafe { mach_task_self_ }
    }

    fn msgh_bits(remote: u32, local: u32) -> MachMsgBits {
        remote | (local << 8)
    }

    pub(super) fn install_port() {
        static ONCE: OnceLock<Result<(), KernReturn>> = OnceLock::new();
        let r = ONCE.get_or_init(|| {
            let mut port: MachPort = 0;
            // SAFETY: standard Mach receive-right setup for a user exception port.
            let kr = unsafe { mach_port_allocate(task(), MACH_PORT_RIGHT_RECEIVE, &mut port) };
            if kr != KERN_SUCCESS {
                return Err(kr);
            }
            let kr = unsafe {
                mach_port_insert_right(task(), port, port, MACH_MSG_TYPE_MAKE_SEND)
            };
            if kr != KERN_SUCCESS {
                return Err(kr);
            }
            let behavior = EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES;
            let kr = unsafe {
                task_set_exception_ports(task(), EXC_MASK_BAD_ACCESS, port, behavior, THREAD_STATE_NONE)
            };
            if kr != KERN_SUCCESS {
                return Err(kr);
            }
            std::thread::Builder::new()
                .name("victory-tex-trap".into())
                .spawn(move || server_loop(port))
                .expect("VICTORY_TITLE_TEX_RELEASE: spawn Mach exception thread");
            Ok(())
        });
        if let Err(kr) = r {
            panic!("VICTORY_TITLE_TEX_RELEASE: task_set_exception_ports failed kr={kr}");
        }
    }

    fn server_loop(port: MachPort) {
        loop {
            let mut buf = [0u8; 512];
            let head = buf.as_mut_ptr().cast::<MachMsgHeader>();
            // SAFETY: buffer owns the receive; port is our receive right.
            let kr = unsafe {
                mach_msg(
                    head,
                    MACH_RCV_MSG,
                    0,
                    buf.len() as MachMsgSize,
                    port,
                    MACH_MSG_TIMEOUT_NONE,
                    0,
                )
            };
            if kr != KERN_SUCCESS {
                continue;
            }
            // SAFETY: kernel wrote a Mach message into buf.
            let id = unsafe { (*head).id };
            if id != MACH_EXCEPTION_RAISE_ID {
                // Unexpected raise_state*: decline so Unix signals still fire.
                reply_failure(head);
                continue;
            }
            // SAFETY: layout matches EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES.
            let req = unsafe { &*head.cast::<RaiseRequest>() };
            let code0 = req.code[0] as u64;
            let fault = req.code[1] as usize;
            // Exc codes: bit0 type; write faults set bit 1 in the kernel protection code.
            let is_write = code0 & 2 != 0;
            let handled = call_hook(fault, is_write);
            let thread = req.thread.name;
            let task_port = req.task.name;
            reply(head, if handled { KERN_SUCCESS } else { KERN_FAILURE });
            // SAFETY: descriptors were move-sent to us; drop the rights.
            unsafe {
                let _ = mach_port_deallocate(task(), thread);
                let _ = mach_port_deallocate(task(), task_port);
            }
        }
    }

    fn reply(req: *mut MachMsgHeader, ret: KernReturn) {
        // SAFETY: req is the message we just received.
        let remote = unsafe { (*req).remote };
        let id = unsafe { (*req).id };
        let mut out = RaiseReply {
            head: MachMsgHeader {
                bits: msgh_bits(MACH_MSG_TYPE_MOVE_SEND_ONCE, 0),
                size: std::mem::size_of::<RaiseReply>() as MachMsgSize,
                remote,
                local: 0,
                voucher: 0,
                id: id.wrapping_add(100),
            },
            // SAFETY: libsystem NDR_record.
            ndr: unsafe { NDR_record },
            ret,
        };
        // Complex bit must be clear on a simple reply.
        out.head.bits &= !MACH_MSGH_BITS_COMPLEX;
        // SAFETY: reply to kernel's send-once right from the request.
        let _ = unsafe {
            mach_msg(
                &mut out.head,
                MACH_SEND_MSG,
                out.head.size,
                0,
                0,
                MACH_MSG_TIMEOUT_NONE,
                0,
            )
        };
    }

    fn reply_failure(req: *mut MachMsgHeader) {
        reply(req, KERN_FAILURE);
    }
}
