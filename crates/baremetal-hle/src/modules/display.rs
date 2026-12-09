//! The display and what the system shell does for a title: HDR mode, screen
//! timeout deferrals, launching URIs, screenshots.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, add_ref, missing, put, text,
};

/// HDR mode; asked for with this interface id since 2020.
pub const HDR_PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
pub const HDR_IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);
/// Launching URIs and screen timeout deferrals; the interface id is the
/// provider's.
pub const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);
/// Screenshots and clips.
pub const CAPTURE_PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// As the title (2026) asks for it; it calls 0x28 (take a
/// screenshot) with the public API's arguments.
pub const CAPTURE_IID_2026: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);

pub static HDR_OBJECT: Object = Object::new("hdr", &HDR_VTABLE);
pub static SHELL_OBJECT: Object = Object::new("shell", &SHELL_VTABLE);
pub static CAPTURE_OBJECT: Object = Object::new("capture", &CAPTURE_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

type This = *const Object;

/// Native HDR is opt-in, and on only when the window's screen can show it (#951): the presenter
/// then tags 10-bit output as PQ/BT.2020.
extern "system" fn try_enable_hdr(_: This, preference: u32, info: *mut c_void) -> u32 {
    let asked = baremetal_core::switches::REPORT_HDR.on();
    let screen = baremetal_core::display::screen_hdr();
    let headroom = baremetal_core::display::edr_headroom();
    if asked && screen.is_none() {
        tracing::warn!(preference, ?headroom, "HDR mode: off, this screen shows no HDR (BAREMETAL_REPORT_HDR, #951)");
    } else {
        tracing::info!(preference, enabled = asked, ?headroom, ?screen, "HDR mode (BAREMETAL_REPORT_HDR)");
    }
    // SAFETY: the title passes a writable XDisplayHdrModeInfo or null.
    unsafe { report_hdr(screen.filter(|_| asked), info) }
}

/// # Safety
/// `info` is null or writable for three f32 values (XDisplayHdrModeInfo).
unsafe fn report_hdr(hdr: Option<baremetal_core::display::HdrLuminance>, info: *mut c_void) -> u32 {
    let Some(hdr) = hdr else { return 2 };
    if !info.is_null() {
        // SAFETY: the caller's writable XDisplayHdrModeInfo, possibly unaligned.
        unsafe {
            info.cast::<[f32; 3]>()
                .write_unaligned([hdr.min, hdr.peak, hdr.full_frame])
        };
    }
    1
}

#[cfg(test)]
mod hdr_tests {
    use super::*;

    #[test]
    fn hdr_report_preserves_sdr_and_writes_unaligned_info() {
        use baremetal_core::display::{HdrLuminance, NO_SCREEN};
        let mut data = [0u8; 13];
        // SAFETY: twelve writable bytes, deliberately unaligned, and null is allowed.
        unsafe {
            let info = data.as_mut_ptr().add(1).cast();
            assert_eq!(report_hdr(None, info), 2);
            assert_eq!(data, [0; 13]);
            assert_eq!(report_hdr(Some(NO_SCREEN), info), 1);
            assert_eq!(
                info.cast::<[f32; 3]>().read_unaligned(),
                [0.0, 1600.0, 1000.0]
            );
            let hdr400 = HdrLuminance { min: 0.0, peak: 400.0, full_frame: 400.0 };
            assert_eq!(report_hdr(Some(hdr400), info), 1);
            assert_eq!(info.cast::<[f32; 3]>().read_unaligned(), [0.0, 400.0, 400.0]);
            assert_eq!(report_hdr(Some(NO_SCREEN), std::ptr::null_mut()), 1);
            assert_eq!(report_hdr(None, std::ptr::null_mut()), 2);
        }
    }
}

/// Nothing launches URIs for the title: no store, browser or console app
/// exists here, and the console's are online services.
extern "system" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> HRESULT {
    tracing::info!(uri = text(uri).unwrap_or_default(), "URI not launched");
    NOT_SUPPORTED
}

extern "system" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return super::xasync::E_INVALIDARG;
    }
    put(out, std::ptr::null_mut());
    NOT_SUPPORTED
}

extern "system" fn close_deferral(_: This, _handle: *mut c_void) {}

// shortcut: screenshots fail as if capture were unavailable. Taking one needs
// a hook in the GPU side: the last presented frame read back as BGRA8 (size,
// row pitch, bytes) on request, e.g. `baremetal_gpu::last_frame() ->
// Option<Frame>`, copied from the back buffer after `PresentX`.
extern "system" fn take_screenshot(_: This, _user: *const c_void, _result: *mut c_void) -> HRESULT {
    tracing::info!("screenshot not taken");
    NOT_SUPPORTED
}

static HDR_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);

static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);

static CAPTURE_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),    // 0x18 diagnostic screenshot
    missing::<4> as *const (),    // 0x20 diagnostic clip
    take_screenshot as *const (), // 0x28
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    #[test]
    fn sdr_and_display_deferrals() {
        type Hdr = extern "system" fn(This, u32, *mut c_void) -> u32;
        assert_eq!(
            method::<Hdr>(&HDR_OBJECT, 0x20)(&HDR_OBJECT, 0, std::ptr::null_mut()),
            2
        );
        type Acquire = extern "system" fn(This, *mut *mut c_void) -> HRESULT;
        type Close = extern "system" fn(This, *mut c_void);
        assert_eq!(
            method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, std::ptr::null_mut()),
            super::super::xasync::E_INVALIDARG
        );
        let mut handle = std::ptr::dangling_mut::<c_void>();
        match method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, &mut handle) {
            // Non-Windows hosts (and some Windows hosts) report display deferrals unsupported.
            NOT_SUPPORTED => {
                assert!(handle.is_null());
                method::<Close>(&SHELL_OBJECT, 0x28)(&SHELL_OBJECT, handle);
            }
            hr => panic!("unexpected display deferral HRESULT {:#010x}", hr as u32),
        }
    }
}
