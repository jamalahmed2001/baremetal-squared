//! The window of the native macOS host: an `NSWindow` (1920x1080 content, "baremetal") whose view
//! is the `CAMetalLayer` the GPU presents into, driven by an AppKit event loop on the process
//! main thread while the title runs on its own threads. Closing the window ends the process.
//!
//! AppKit is reached through the Objective-C runtime (`objc2`'s `msg_send!`), with no binding
//! crate for it. The loop is `nextEventMatchingMask:` by hand rather than `[NSApp run]`, so the
//! title finishing is noticed without entering the application run loop.

use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// No binding crate links AppKit or GameController, so their classes would not be registered
// without this.
#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}

#[link(name = "GameController", kind = "framework")]
unsafe extern "C" {}

/// `CGColorRef`'s target, opaque, encoded as Core Animation returns it.
#[cfg(test)]
#[repr(C)]
struct CGColor([u8; 0]);
// SAFETY: the encoding of a `CGColorRef` (`^{CGColor=}`).
#[cfg(test)]
unsafe impl objc2::encode::RefEncode for CGColor {
    const ENCODING_REF: objc2::encode::Encoding =
        objc2::encode::Encoding::Pointer(&objc2::encode::Encoding::Struct("CGColor", &[]));
}

#[repr(C)]
struct CGEvent([u8; 0]);
// SAFETY: the encoding of a `CGEventRef`.
unsafe impl objc2::encode::RefEncode for CGEvent {
    const ENCODING_REF: objc2::encode::Encoding =
        objc2::encode::Encoding::Pointer(&objc2::encode::Encoding::Struct("CGEvent", &[]));
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGAssociateMouseAndMouseCursorPosition(connected: u32) -> i32;
    fn CGEventGetDoubleValueField(event: *const CGEvent, field: u32) -> f64;
}

use anyhow::{Context, Result};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{class, msg_send};
use objc2_foundation::{
    NSActivityOptions, NSObjectProtocol, NSPoint, NSProcessInfo, NSRect, NSSize, NSString,
};

/// Content size in points.
pub const WIDTH: usize = 1920;
pub const HEIGHT: usize = 1080;

/// A process activity for the lifetime of the windowed run. Idle system sleep is allowed.
struct WindowActivity {
    process: Retained<NSProcessInfo>,
    token: Retained<ProtocolObject<dyn NSObjectProtocol>>,
}

impl WindowActivity {
    fn begin(enabled: bool) -> Option<Self> {
        enabled.then(|| autoreleasepool(|_| {
            let process = NSProcessInfo::processInfo();
            let token = process.beginActivityWithOptions_reason(
                NSActivityOptions::UserInitiatedAllowingIdleSystemSleep
                    | NSActivityOptions::LatencyCritical,
                &NSString::from_str("baremetal windowed runtime"),
            );
            Self { process, token }
        }))
    }
}

impl Drop for WindowActivity {
    fn drop(&mut self) {
        // SAFETY: the activity token came from this NSProcessInfo instance.
        unsafe { self.process.endActivity(&self.token) };
    }
}

/// Shows a window over `layer` (a `CAMetalLayer`) and runs `title` on a thread of its own until
/// it returns, or the window is closed (then the process exits). Call on the main thread.
pub fn run<T: Send + 'static>(
    layer: *mut std::ffi::c_void,
    engagement_menu: Option<(usize, baremetal_game::EngagementMenu)>,
    title: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<Option<T>> {
    anyhow::ensure!(
        // SAFETY: a plain libc query.
        unsafe { pthread_main_np() } != 0,
        "the window needs the process main thread"
    );
    let frame_preference = SavedPreference::new(
        std::env::var_os("BAREMETAL_SETTINGS_WINDOW_FRAME_PATH").map(PathBuf::from),
        Instant::now(),
        enabled,
    );
    let hud_path = settings_hud_path(
        std::env::var_os("BAREMETAL_SETTINGS_HUD_PATH").map(PathBuf::from),
        std::env::var_os("BAREMETAL_SETTINGS_ICON_PATH").map(PathBuf::from),
    );
    let silent_preference = SavedPreference::new(
        hud_path.as_ref().map(|path| path.with_file_name("SilentMode")),
        Instant::now(),
        enabled,
    );
    let mute_switch = &baremetal_core::switches::MUTE;
    let mute_override = mute_switch.is_set().then(|| mute_switch.on());
    // SAFETY: AppKit calls on the main thread with objects of the right classes.
    let window = unsafe { open(layer, frame_preference.saved) }?;
    if mute_override.is_none() {
        baremetal_hle::posix::set_windowed_mute(silent_preference.saved);
    }
    let activity = WindowActivity::begin(baremetal_core::switches::NATIVE_NO_APPNAP.on());
    if engagement_menu.is_none() {
        baremetal_gpu::watch_first_window_drawable();
    }
    let done: Arc<Mutex<Option<Result<T>>>> = Arc::default();
    let slot = done.clone();
    std::thread::Builder::new()
        .name("title-launch".into())
        .spawn(move || {
            let result = title();
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
        })
        .context("starting the title")?;
    // SAFETY: as above.
    unsafe {
        event_loop(&window, engagement_menu, frame_preference, hud_path, silent_preference, mute_override, || {
            done.lock().is_ok_and(|d| d.is_some())
        })
    };
    let finished = done.lock().unwrap_or_else(|e| e.into_inner()).take();
    match finished {
        Some(result) => result.map(Some),
        None => {
            // The window was closed.
            use std::io::Write;
            let _ = std::io::stdout().flush();
            crate::shutdown_gpu();
            drop(activity);
            std::process::exit(0);
        }
    }
}

#[test]
fn window_activity_is_opt_in_and_can_end_without_a_window() {
    assert!(WindowActivity::begin(false).is_none());
    let activity = WindowActivity::begin(true).expect("a process activity");
    drop(activity);
}

#[test]
fn window_layer_refresh_enables_display_sync_and_triple_buffering() {
    autoreleasepool(|_| {
        // SAFETY: CAMetalLayer class method; properties match QuartzCore.
        unsafe {
            let layer: *mut AnyObject = msg_send![class!(CAMetalLayer), layer];
            assert!(!layer.is_null());
            let _: () = msg_send![layer, setDisplaySyncEnabled: Bool::NO];
            let _: () = msg_send![layer, setMaximumDrawableCount: 2usize];
            configure_layer_refresh(layer);
            let sync: Bool = msg_send![layer, displaySyncEnabled];
            let drawables: usize = msg_send![layer, maximumDrawableCount];
            assert!(sync.as_bool());
            assert_eq!(drawables, 3);
        }
    });
}

unsafe extern "C" {
    fn pthread_main_np() -> i32;
}

fn app_display_name() -> &'static str {
    static NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NAME.get_or_init(|| {
        // SAFETY: the main bundle provides the display name from its Info.plist.
        let name: Option<Retained<NSString>> = unsafe {
            let bundle: *mut AnyObject = msg_send![class!(NSBundle), mainBundle];
            msg_send![bundle, objectForInfoDictionaryKey: &*NSString::from_str("CFBundleDisplayName")]
        };
        name.map_or_else(|| "baremetal".into(), |name| name.to_string())
    })
}

const GAME_WINDOW_FRAME: &str = "BareMetalVI Game Window";

fn set_frame_autosave(window: &AnyObject, remember: bool) {
    let name = NSString::from_str(if remember { GAME_WINDOW_FRAME } else { "" });
    // SAFETY: the caller owns the NSWindow on the main thread.
    unsafe {
        let registered: Bool = msg_send![window, setFrameAutosaveName: &*name];
        if remember && registered.as_bool() {
            let style: usize = msg_send![window, styleMask];
            // NSWindowStyleMaskFullScreen (1 << 14) uses separate geometry.
            if style & (1 << 14) == 0 {
                let _: () = msg_send![window, saveFrameUsingName: &*name];
            }
        }
    }
}

extern "C" fn shutdown_for_termination() {
    crate::shutdown_gpu();
}

unsafe extern "C" fn release_mouse_on_deactivation(window: *const AnyObject) {
    // SAFETY: the AppKit delegate calls on the main thread with its live game window or null.
    if let Some(window) = unsafe { window.as_ref() } {
        unsafe { set_capture(window, false) };
    }
}

/// The application, its menu (Quit) and the window, shown.
unsafe fn open(layer: *mut std::ffi::c_void, remember_frame: bool) -> Result<Retained<AnyObject>> {
    // SAFETY: documented AppKit calls; every receiver is a class or an object just made.
    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        anyhow::ensure!(!app.is_null(), "no NSApplication");
        let _: () = msg_send![class!(NSWindow), setAllowsAutomaticWindowTabbing: Bool::NO];
        let _: Bool = msg_send![app, setActivationPolicy: 0isize]; // regular: a Dock icon and menu
        let menubar: Retained<AnyObject> = msg_send![class!(NSMenu), new];
        let item: Retained<AnyObject> = msg_send![class!(NSMenuItem), new];
        let app_name = app_display_name();
        let _: () = msg_send![&*item, setTitle: &*NSString::from_str(app_name)];
        let _: () = msg_send![&*menubar, addItem: &*item];
        let menu: Retained<AnyObject> = msg_send![class!(NSMenu), new];
        let _: () = msg_send![&*menu, setTitle: &*NSString::from_str(app_name)];
        unsafe extern "C" {
            fn bm_settings_install_menus(
                menubar: *const AnyObject,
                app_menu: *const AnyObject,
                version: *const std::ffi::c_char,
                revision: *const std::ffi::c_char,
            );
        }
        bm_settings_install_menus(
            &*menubar,
            &*menu,
            concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast(),
            concat!(env!("BAREMETAL_GIT_COMMIT"), "\0").as_ptr().cast(),
        );
        let quit: Retained<AnyObject> = msg_send![
            msg_send![class!(NSMenuItem), alloc],
            initWithTitle: &*NSString::from_str(&format!("Quit {app_name}")),
            action: objc2::sel!(terminate:),
            keyEquivalent: &*NSString::from_str("q")
        ];
        let _: () = msg_send![&*menu, addItem: &*quit];
        let _: () = msg_send![&*item, setSubmenu: &*menu];
        let _: () = msg_send![app, setMainMenu: &*menubar];

        let rect = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(WIDTH as f64, HEIGHT as f64),
        );
        // titled | closable | miniaturizable | resizable; buffered.
        let window: Retained<AnyObject> = msg_send![
            msg_send![class!(NSWindow), alloc],
            initWithContentRect: rect,
            styleMask: 15usize,
            backing: 2usize,
            defer: Bool::NO
        ];
        unsafe extern "C" {
            fn bm_game_install_termination_delegate(
                window: *const AnyObject,
                shutdown: extern "C" fn(),
                release_mouse: unsafe extern "C" fn(*const AnyObject),
            );
        }
        bm_game_install_termination_delegate(
            &*window,
            shutdown_for_termination,
            release_mouse_on_deactivation,
        );
        let title = live_title(None, &HostStats::UNAVAILABLE, None);
        let _: () = msg_send![&*window, setTitle: &*NSString::from_str(&title)];
        // NSWindowCollectionBehaviorFullScreenPrimary (1 << 7): enables Full Screen Spaces so
        // macOS Game Mode engages when the bundled host enters full screen (#29).
        let _: () = msg_send![&*window, setCollectionBehavior: 1usize << 7];
        // The view hosts our layer: set the layer first, then ask for layers.
        let view: *mut AnyObject = msg_send![&*window, contentView];
        let layer = layer.cast::<AnyObject>();
        let _: () = msg_send![layer, setFrame: rect];
        let _: () = msg_send![layer, setAutoresizingMask: 18u32]; // width and height sizable
        // ProMotion VRR: sync to the display refresh (up to 120 Hz). Headless/create_layer
        // leaves sync off; try_present already skips when no drawable is ready.
        configure_layer_refresh(layer);
        let _: () = msg_send![view, setLayer: layer];
        let _: () = msg_send![view, setWantsLayer: Bool::YES];
        let _: () = msg_send![&*window, center];
        if remember_frame {
            let name = NSString::from_str(GAME_WINDOW_FRAME);
            let _: Bool = msg_send![&*window, setFrameUsingName: &*name];
            set_frame_autosave(&window, true);
        }
        let _: () = msg_send![&*window, makeKeyAndOrderFront: std::ptr::null::<AnyObject>()];
        let _: () = msg_send![app, finishLaunching];
        let bundle: *mut AnyObject = msg_send![class!(NSBundle), mainBundle];
        let icon_path: Option<Retained<NSString>> = msg_send![
            bundle,
            pathForResource: &*NSString::from_str("AppIcon"),
            ofType: &*NSString::from_str("icns")
        ];
        if let Some(path) = icon_path {
            let icon: Option<Retained<AnyObject>> = msg_send![
                msg_send![class!(NSImage), alloc],
                initWithContentsOfFile: &*path
            ];
            if let Some(icon) = icon {
                let _: () = msg_send![app, setApplicationIconImage: &*icon];
            }
        }
        let _: () = msg_send![app, activateIgnoringOtherApps: Bool::YES];
        if std::env::var("BAREMETAL_SETTINGS_WINDOW_MODE").as_deref() == Ok("fullscreen") {
            let _: () = msg_send![&*window, toggleFullScreen: std::ptr::null::<AnyObject>()];
        }
        Ok(window)
    }
}

/// Windowed CAMetalLayer pacing: vsync/ProMotion on, triple-buffered. Keeps the default
/// drawable timeout so a missing drawable is a skipped present, not a stall.
fn configure_layer_refresh(layer: *mut AnyObject) {
    // SAFETY: caller passes a live CAMetalLayer on the main thread.
    unsafe {
        let _: () = msg_send![layer, setDisplaySyncEnabled: Bool::YES];
        let _: () = msg_send![layer, setMaximumDrawableCount: 3usize];
    }
}

/// macOS Carbon virtual key code (`kVK_*`) to Windows virtual key (`VK_*`).
fn virtual_key(code: u16) -> Option<u8> {
    Some(match code {
        0 => b'A',
        1 => b'S',
        2 => b'D',
        3 => b'F',
        4 => b'H',
        5 => b'G',
        6 => b'Z',
        7 => b'X',
        8 => b'C',
        9 => b'V',
        11 => b'B',
        12 => b'Q',
        13 => b'W',
        14 => b'E',
        15 => b'R',
        16 => b'Y',
        17 => b'T',
        18 => b'1',
        19 => b'2',
        20 => b'3',
        21 => b'4',
        22 => b'6',
        23 => b'5',
        24 => 0xBB, // =
        25 => b'9',
        26 => b'7',
        27 => 0xBD, // -
        28 => b'8',
        29 => b'0',
        30 => 0xDD, // ]
        31 => b'O',
        32 => b'U',
        33 => 0xDB, // [
        34 => b'I',
        35 => b'P',
        36 | 76 => 0x0D, // Return, keypad Enter
        37 => b'L',
        38 => b'J',
        39 => 0xDE, // '
        40 => b'K',
        41 => 0xBA, // ;
        42 => 0xDC, // \
        43 => 0xBC, // ,
        44 => 0xBF, // /
        45 => b'N',
        46 => b'M',
        47 => 0xBE, // .
        48 => 0x09, // Tab
        49 => 0x20, // Space
        51 => 0x08, // Delete (Backspace)
        53 => 0x1B, // Escape
        96 => 0x74, // F5
        97 => 0x75, // F6
        98 => 0x76, // F7
        99 => 0x72, // F3
        100 => 0x77, // F8
        101 => 0x78, // F9
        103 => 0x7A, // F11
        109 => 0x79, // F10
        111 => 0x7B, // F12
        115 => 0x24, // Home
        116 => 0x21, // Page Up
        117 => 0x2E, // Forward Delete
        118 => 0x73, // F4
        119 => 0x23, // End
        120 => 0x71, // F2
        121 => 0x22, // Page Down
        122 => 0x70, // F1
        123 => 0x25, // Left Arrow
        124 => 0x27, // Right Arrow
        125 => 0x28, // Down Arrow
        126 => 0x26, // Up Arrow
        _ => return None,
    })
}

/// Maps a macOS Carbon modifier key code (`kVK_*`) to its Windows virtual key
/// and corresponding `NSEventModifierFlags` bit.
fn modifier_key(code: u16) -> Option<(u8, usize)> {
    match code {
        0x38 => Some((0xA0, 1 << 17)), // Left Shift
        0x3C => Some((0xA1, 1 << 17)), // Right Shift
        0x3B => Some((0xA2, 1 << 18)), // Left Control
        0x3E => Some((0xA3, 1 << 18)), // Right Control
        0x3A => Some((0xA4, 1 << 19)), // Left Option -> Left Alt
        0x3D => Some((0xA5, 1 << 19)), // Right Option -> Right Alt
        _ => None,
    }
}

/// Hands a key-down, key-up or modifier flags-changed event to `GameInput`.
/// Returns `true` when it was a gameplay key-down/key-up (Command shortcuts
/// such as Cmd+Q and flags-changed events are left to AppKit), so the caller
/// does not forward it and AppKit does not beep.
unsafe fn key_event(event: *mut AnyObject, capture: impl Fn(bool)) -> bool {
    use baremetal_hle::modules::gameinput as input;
    // SAFETY: `event` is a live NSEvent; `type` is valid for every event.
    let kind: usize = unsafe { msg_send![event, type] };
    if kind == 12 {
        // NSEventTypeFlagsChanged: modifier key pressed or released.
        // SAFETY: `keyCode` and `modifierFlags` are valid on flags-changed events.
        let (code, flags): (u16, usize) =
            unsafe { (msg_send![event, keyCode], msg_send![event, modifierFlags]) };
        if let Some((vk, mask)) = modifier_key(code) {
            baremetal_hle::modules::gameinput::set_live_key(vk, flags & mask != 0);
        }
        return false;
    }
    if !matches!(kind, 10 | 11) {
        return false;
    }
    // Only key events have a key code: NSEvent raises for any other kind.
    // SAFETY: a key-down or key-up NSEvent; these are its plain getters.
    let (code, flags): (u16, usize) =
        unsafe { (msg_send![event, keyCode], msg_send![event, modifierFlags]) };
    if flags & (1 << 20) != 0 {
        if code == 48 && kind == 10 {
            capture(false);
        }
        return false;
    }
    if code == 53 && kind == 10 && !unsafe { msg_send![event, isARepeat] } {
        capture(false);
    }
    // F12 (kVK_F12) lets the cursor go, or takes it again (`BAREMETAL_MOUSE` / `BAREMETAL_MOUSE_LOOK`).
    if code == 111 && (input::mouse_on() || input::mouse_look_on()) {
        // SAFETY: `isARepeat` is valid on key-down events.
        if kind == 10 && !unsafe { msg_send![event, isARepeat] } {
            capture(!CAPTURED.load(Ordering::Relaxed));
        }
        return true;
    }
    // F9 (kVK_F9) opens a pass-trace window instead of reaching the title
    // (`BAREMETAL_TRACE_PASSES_KEY=1`, docs/native-host-2.md).
    if code == 101 && pass_key_on() {
        // A held key repeats its key-down: only the first opens a window.
        // SAFETY: `isARepeat` is valid on key-down events.
        if kind == 10 && !unsafe { msg_send![event, isARepeat] } {
            baremetal_gpu::native::pass_key();
        }
        return true;
    }
    if let Some(vk) = virtual_key(code) {
        baremetal_hle::modules::gameinput::set_live_key(vk, kind == 10);
    }
    true
}

/// Whether the window holds the cursor: hidden, parted from the mouse, which then only
/// moves the title's view.
static CAPTURED: AtomicBool = AtomicBool::new(false);

/// Holds the cursor (`on`) or lets it go, with every mouse button.
unsafe fn set_capture(window: &AnyObject, on: bool) {
    if CAPTURED.load(Ordering::Relaxed) == on {
        return;
    }
    // SAFETY: AppKit calls on the main thread, with the live game window.
    unsafe {
        let status = CGAssociateMouseAndMouseCursorPosition(u32::from(!on));
        if status != 0 {
            tracing::warn!(status, capture = on, "could not change cursor association");
            if on {
                return;
            }
        }
        let _: () = msg_send![window, setAcceptsMouseMovedEvents: Bool::new(on)];
        if on {
            let _: () = msg_send![class!(NSCursor), hide];
        } else {
            let _: () = msg_send![class!(NSCursor), unhide];
        }
    }
    CAPTURED.store(on, Ordering::Relaxed);
    if !on {
        baremetal_hle::modules::gameinput::release_live_mouse();
    }
}

/// Hands a mouse event to `GameInput` while the window holds the cursor.
/// The click that takes the cursor is not passed on. Returns `true` when it took the event;
/// others (title bar, scroll bars, a free cursor) go to AppKit.
unsafe fn mouse_event(window: &AnyObject, event: *mut AnyObject) -> bool {
    use baremetal_hle::modules::gameinput as input;
    if !input::mouse_on() && !input::mouse_look_on() {
        return false;
    }
    // SAFETY: `event` is a live NSEvent; `type` is valid for every event.
    let kind: usize = unsafe { msg_send![event, type] };
    let held = CAPTURED.load(Ordering::Relaxed);
    match kind {
        // Left, right and other buttons down.
        1 | 3 | 25 => {
            if !held {
                // SAFETY: a mouse event, and the window has a content view.
                if kind != 1 || !unsafe { in_content(window, event) } {
                    return false;
                }
                // SAFETY: AppKit calls on the main thread.
                unsafe { set_capture(window, true) };
                return CAPTURED.load(Ordering::Relaxed);
            }
            // SAFETY: a mouse event.
            let button: i64 = unsafe { msg_send![event, buttonNumber] };
            input::set_live_mouse_button(button, true);
            true
        }
        // Buttons up.
        2 | 4 | 26 if held => {
            // SAFETY: a mouse event.
            let button: i64 = unsafe { msg_send![event, buttonNumber] };
            input::set_live_mouse_button(button, false);
            true
        }
        // Moved and dragged: the cursor is parted from the mouse, but the deltas still come.
        5 | 6 | 7 | 27 if held => {
            // SAFETY: a mouse event.
            let (dx, dy) = unsafe { mouse_motion(event) };
            input::add_live_mouse_motion(dx, dy);
            true
        }
        // Scroll wheel.
        22 if held => {
            // SAFETY: a scroll-wheel event.
            let (dx, dy, momentum): (f64, f64, usize) = unsafe {
                (msg_send![event, deltaX], msg_send![event, deltaY], msg_send![event, momentumPhase])
            };
            input::add_live_mouse_wheel(dx, dy, momentum != 0);
            true
        }
        _ => false,
    }
}

/// Read unaccelerated relative motion when WindowServer supplies it.
unsafe fn mouse_motion(event: *mut AnyObject) -> (f64, f64) {
    const UNACCELERATED_X: u32 = 170;
    const UNACCELERATED_Y: u32 = 171;
    // SAFETY: a live NSEvent for mouse motion or drag; the CGEvent is borrowed.
    unsafe {
        let cg_event: *const CGEvent = msg_send![event, CGEvent];
        if !cg_event.is_null() {
            let dx = CGEventGetDoubleValueField(cg_event, UNACCELERATED_X);
            let dy = CGEventGetDoubleValueField(cg_event, UNACCELERATED_Y);
            if dx != 0.0 || dy != 0.0 {
                return (dx, dy);
            }
        }
        (msg_send![event, deltaX], msg_send![event, deltaY])
    }
}

/// Whether `event` lies in the window's content view and not its title bar.
unsafe fn in_content(window: &AnyObject, event: *mut AnyObject) -> bool {
    // SAFETY: `event` is a mouse event; the window has a content view.
    unsafe {
        let ours: *mut AnyObject = msg_send![event, window];
        if !std::ptr::eq(ours, window) {
            return false;
        }
        let at: NSPoint = msg_send![event, locationInWindow];
        let view: *mut AnyObject = msg_send![window, contentView];
        let frame: NSRect = msg_send![view, frame];
        at.x >= 0.0 && at.y >= 0.0 && at.x <= frame.size.width && at.y <= frame.size.height
    }
}

/// `BAREMETAL_TRACE_PASSES_KEY=1`, read once.
fn pass_key_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| baremetal_core::switches::TRACE_PASSES_KEY.on())
}

/// The controller `poll_controller` read last (its address, 0 for none), so
/// that a change of controller is logged once.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// The `GCController` that drives the pad: the one used last
/// (`GCController.current`) when it has an extended gamepad, otherwise the
/// first connected one that has. Null when none is connected.
unsafe fn active_controller() -> *mut AnyObject {
    // SAFETY: documented GameController class methods and getters.
    unsafe {
        let current: *mut AnyObject = msg_send![class!(GCController), current];
        if !current.is_null() {
            let gp: *mut AnyObject = msg_send![current, extendedGamepad];
            if !gp.is_null() {
                return current;
            }
        }
        let controllers: *mut AnyObject = msg_send![class!(GCController), controllers];
        if controllers.is_null() {
            return std::ptr::null_mut();
        }
        let count: usize = msg_send![controllers, count];
        for i in 0..count {
            let ctrl: *mut AnyObject = msg_send![controllers, objectAtIndex: i];
            if ctrl.is_null() {
                continue;
            }
            let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
            if !gp.is_null() {
                return ctrl;
            }
        }
        std::ptr::null_mut()
    }
}

/// Whether `gamepad` is a PlayStation profile (`GCDualShockGamepad` or
/// `GCDualSenseGamepad`), which add a touchpad to the extended gamepad.
unsafe fn has_touchpad(gamepad: *mut AnyObject) -> bool {
    // SAFETY: `respondsToSelector:` is valid on every NSObject.
    let responds: Bool =
        unsafe { msg_send![gamepad, respondsToSelector: objc2::sel!(touchpadButton)] };
    responds.as_bool()
}

/// Reads a `GCExtendedGamepad` (Xbox, DualShock 4, DualSense or MFi) into a
/// snapshot in the Xbox layout. On a DualShock 4, Cross/Circle/Square/Triangle
/// are A/B/X/Y, Options is Menu, and Share and the touchpad click are View.
unsafe fn snapshot_of(gp: *mut AnyObject) -> baremetal_hle::modules::gameinput::ControllerSnapshot {
    use baremetal_hle::modules::gameinput::ControllerSnapshot;
    // SAFETY: documented GameController getters on a live extended gamepad;
    // every element is checked for null before use.
    unsafe {
        let pressed = |btn: *mut AnyObject| -> bool {
            !btn.is_null() && {
                let b: Bool = msg_send![btn, isPressed];
                b.as_bool()
            }
        };
        let trigger = |btn: *mut AnyObject| -> f32 {
            if btn.is_null() { 0.0 } else { msg_send![btn, value] }
        };
        let axis = |dpad: *mut AnyObject| -> (f32, f32) {
            if dpad.is_null() {
                return (0.0, 0.0);
            }
            let x_axis: *mut AnyObject = msg_send![dpad, xAxis];
            let y_axis: *mut AnyObject = msg_send![dpad, yAxis];
            let x: f32 = if x_axis.is_null() { 0.0 } else { msg_send![x_axis, value] };
            let y: f32 = if y_axis.is_null() { 0.0 } else { msg_send![y_axis, value] };
            (x, y)
        };
        let dpad: *mut AnyObject = msg_send![gp, dpad];
        let (up, down, left, right) = if dpad.is_null() {
            (false, false, false, false)
        } else {
            (
                pressed(msg_send![dpad, up]),
                pressed(msg_send![dpad, down]),
                pressed(msg_send![dpad, left]),
                pressed(msg_send![dpad, right]),
            )
        };
        let (left_x, left_y) = axis(msg_send![gp, leftThumbstick]);
        let (right_x, right_y) = axis(msg_send![gp, rightThumbstick]);
        let touchpad = has_touchpad(gp) && pressed(msg_send![gp, touchpadButton]);
        ControllerSnapshot {
            a: pressed(msg_send![gp, buttonA]),
            b: pressed(msg_send![gp, buttonB]),
            x: pressed(msg_send![gp, buttonX]),
            y: pressed(msg_send![gp, buttonY]),
            up,
            down,
            left,
            right,
            left_shoulder: pressed(msg_send![gp, leftShoulder]),
            right_shoulder: pressed(msg_send![gp, rightShoulder]),
            left_stick: pressed(msg_send![gp, leftThumbstickButton]),
            right_stick: pressed(msg_send![gp, rightThumbstickButton]),
            menu: pressed(msg_send![gp, buttonMenu]),
            view: pressed(msg_send![gp, buttonOptions]),
            touchpad,
            left_trigger: trigger(msg_send![gp, leftTrigger]),
            right_trigger: trigger(msg_send![gp, rightTrigger]),
            left_x,
            left_y,
            right_x,
            right_y,
        }
    }
}

/// `s` (an `NSString`, or null) as text.
unsafe fn text(s: *mut AnyObject) -> String {
    if s.is_null() {
        return "unknown".into();
    }
    // SAFETY: the caller passes an NSString.
    unsafe { (*s.cast::<NSString>()).to_string() }
}

/// Logs, once per change, which controller now drives the pad, so a tester
/// can see in the run log that their controller was recognised.
unsafe fn note_controller(ctrl: *mut AnyObject) {
    let id = ctrl as usize;
    if ACTIVE.swap(id, Ordering::Relaxed) == id {
        return;
    }
    if ctrl.is_null() {
        tracing::info!("controller: none connected, the keyboard drives the pad");
        return;
    }
    // SAFETY: documented GCController getters on a live controller.
    unsafe {
        let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
        let vendor = text(msg_send![ctrl, vendorName]);
        let category = text(msg_send![ctrl, productCategory]);
        let touchpad = !gp.is_null() && has_touchpad(gp);
        tracing::info!(vendor, category, touchpad, "controller: drives the pad");
    }
}

/// Polls the active `GCController` (see `active_controller`) and updates
/// `GameInput`. Releases controller state when no extended gamepad is
/// connected.
unsafe fn poll_controller() {
    // SAFETY: GameController queries on the main thread.
    unsafe {
        let ctrl = active_controller();
        note_controller(ctrl);
        if ctrl.is_null() {
            baremetal_hle::modules::gameinput::release_live_pad();
            return;
        }
        let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
        baremetal_hle::modules::gameinput::set_live_pad(snapshot_of(gp));
    }
}

const FPS_REFRESH_SECONDS: f64 = 0.5;
const HOST_STATS_REFRESH: Duration = Duration::from_secs(1);

/// One sample of game presents for both the window title and the HUD.
struct FrameSample {
    /// Unavailable until the game has issued its first present.
    fps: Option<f64>,
    worst_ms: f64,
    /// Real and generated pictures presented a second, with `BAREMETAL_PRESENT_INTERPOLATION=on`.
    shown_fps: Option<f64>,
}

impl FrameSample {
    fn average_ms(&self) -> f64 {
        self.fps.filter(|&fps| fps > 0.0).map_or(f64::NAN, |fps| 1000.0 / fps)
    }

    fn reported_worst_ms(&self) -> f64 {
        if self.worst_ms > 0.0 { self.worst_ms } else { f64::NAN }
    }
}

#[derive(Default)]
struct FrameStats {
    since: Option<(std::time::Instant, u64, Option<u64>)>,
}

impl FrameStats {
    /// `read` gives the real frames presented so far, the worst frame time, and the generated
    /// pictures shown so far when interpolation is on.
    fn sample(&mut self, now: std::time::Instant, read: impl FnOnce() -> (u64, f64, Option<u64>)) -> Option<FrameSample> {
        if self.since.is_some_and(|(then, ..)| now.duration_since(then).as_secs_f64() < FPS_REFRESH_SECONDS) {
            // Reading the stats resets the worst frame time.
            return None;
        }
        let (frames, worst_ms, generated) = read();
        let (then, before, generated_before) = self.since.replace((now, frames, generated))?;
        let secs = now.duration_since(then).as_secs_f64();
        let fps = (frames > 0).then(|| (frames - before) as f64 / secs);
        let shown_fps = match (fps, generated, generated_before) {
            (Some(fps), Some(g), Some(b)) => Some(fps + g.saturating_sub(b) as f64 / secs),
            _ => None,
        };
        Some(FrameSample { fps, worst_ms, shown_fps })
    }
}

/// [`baremetal_gpu::native::frame_stats`] and the generated pictures shown.
fn frame_and_generated_stats() -> (u64, f64, Option<u64>) {
    let (frames, worst_ms) = baremetal_gpu::native::frame_stats();
    (frames, worst_ms, baremetal_gpu::native::generated_shown())
}

/// Keep this layout in sync with BMHostStats in stats_hud.m.
#[repr(C)]
struct HostStats {
    footprint_gb: f64,
    gpu_memory_gb: f64,
    cpu_percent: f64,
    gpu_percent: f64,
}

impl HostStats {
    const UNAVAILABLE: Self = Self {
        footprint_gb: f64::NAN,
        gpu_memory_gb: f64::NAN,
        cpu_percent: f64::NAN,
        gpu_percent: f64::NAN,
    };
}

fn live_title(frame: Option<&FrameSample>, host: &HostStats, prewarm: Option<&str>) -> String {
    title_text_for(
        app_display_name(),
        env!("BAREMETAL_GIT_COMMIT"),
        env!("BAREMETAL_GIT_BRANCH"),
        baremetal_hle::console::current(),
        frame,
        host,
        prewarm,
    )
}

/// Formats a known finite counter; `None` when the counter has no reading yet.
fn metric(value: f64, precision: usize, suffix: &str) -> Option<String> {
    value
        .is_finite()
        .then(|| format!("{value:.precision$}{suffix}"))
}

fn title_text_for(
    name: &str,
    commit: &str,
    branch: &str,
    console: baremetal_hle::console::Console,
    frame: Option<&FrameSample>,
    host: &HostStats,
    prewarm: Option<&str>,
) -> String {
    use baremetal_hle::console::Console;
    let model = match console {
        Console::SeriesX => "Series X",
        Console::SeriesS => "Series S",
    };
    let branch_suffix = if branch == "main" { String::new() } else { format!(" ({branch})") };
    let mut parts = vec![
        name.to_owned(),
        format!("{commit}{branch_suffix}"),
        model.to_owned(),
    ];
    if let Some(prewarm) = prewarm {
        parts.push(prewarm.to_owned());
    } else if let Some(fps) = frame.and_then(|sample| sample.fps) {
        // shown_fps is only set with present interpolation; omit rather than invent a count.
        let shown = frame
            .and_then(|sample| sample.shown_fps)
            .and_then(|shown| metric(shown, 1, ""))
            .map_or_else(String::new, |shown| format!(" ({shown} shown)"));
        parts.push(format!("{fps:.1} fps{shown}"));
    }
    let avg = frame.and_then(|sample| metric(sample.average_ms(), 1, " ms"));
    let worst = frame.and_then(|sample| metric(sample.reported_worst_ms(), 1, " ms"));
    match (avg, worst) {
        (Some(avg), Some(worst)) => parts.push(format!("{avg} avg / {worst} worst")),
        (Some(avg), None) => parts.push(format!("{avg} avg")),
        (None, Some(worst)) => parts.push(format!("{worst} worst")),
        (None, None) => {}
    }
    if let Some(mem) = metric(host.footprint_gb, 1, " GB") {
        // GPU bytes come from the Metal device; omit when unsampled rather than a dash reading.
        let gpu = (prewarm.is_none())
            .then(|| metric(host.gpu_memory_gb, 1, ""))
            .flatten()
            .map_or_else(String::new, |gpu| format!(" (GPU {gpu})"));
        parts.push(format!("Mem {mem}{gpu}"));
    }
    let cpu = metric(host.cpu_percent, 0, "%");
    let gpu = metric(host.gpu_percent, 0, "%");
    match (cpu, gpu) {
        (Some(cpu), Some(gpu)) => parts.push(format!("CPU {cpu} / GPU {gpu}")),
        (Some(cpu), None) => parts.push(format!("CPU {cpu}")),
        (None, Some(gpu)) => parts.push(format!("GPU {gpu}")),
        (None, None) => {}
    }
    parts.join(" | ")
}

/// The prewarm before the title (`warm::PROGRESS`) drawn over the layer, before the title draws
/// anything: a line of text over a bar, as Core Animation sublayers of the `CAMetalLayer`.
struct Bar {
    track: Retained<AnyObject>,
    fill: Retained<AnyObject>,
    text: Retained<AnyObject>,
}

impl Bar {
    /// The bar's layers, added to `layer`.
    unsafe fn new(layer: &AnyObject) -> Bar {
        // SAFETY: Core Animation classes and setters, on the window thread.
        unsafe {
            let rounded_layer = || -> Retained<AnyObject> {
                let l: Retained<AnyObject> = msg_send![class!(CALayer), layer];
                let _: () = msg_send![&*l, setCornerRadius: 4.0f64];
                let _: () = msg_send![layer, addSublayer: &*l];
                l
            };
            let (track, fill) = (rounded_layer(), rounded_layer());
            let text: Retained<AnyObject> = msg_send![class!(CATextLayer), layer];
            let _: () = msg_send![&*text, setFontSize: 28.0f64];
            let _: () = msg_send![&*text, setAlignmentMode: &*NSString::from_str("center")];
            let _: () = msg_send![&*text, setContentsScale: 2.0f64];
            let _: () = msg_send![layer, addSublayer: &*text];
            Bar { track, fill, text }
        }
    }

    /// Shows `text` over a bar `fraction` full, in the middle of `layer`.
    unsafe fn show(&self, layer: &AnyObject, appearance: &AnyObject, text: &str, fraction: f64) {
        unsafe extern "C" {
            fn bm_prewarm_colors(
                appearance: *const AnyObject,
                track: *const AnyObject,
                fill: *const AnyObject,
                text: *const AnyObject,
            );
        }
        // SAFETY: as in `new`.
        unsafe {
            let bounds: NSRect = msg_send![layer, bounds];
            let (w, h) = (bounds.size.width, bounds.size.height);
            let rect = |x: f64, y: f64, width: f64, height: f64| NSRect::new(NSPoint::new(x, y), NSSize::new(width, height));
            let _: () = msg_send![class!(CATransaction), begin];
            let _: () = msg_send![class!(CATransaction), setDisableActions: Bool::YES];
            // CGColors are snapshots. Resolve them under the view's current appearance on update.
            bm_prewarm_colors(appearance, &*self.track, &*self.fill, &*self.text);
            let _: () = msg_send![&*self.track, setFrame: rect(w * 0.25, h * 0.45, w * 0.5, 8.0)];
            let _: () = msg_send![&*self.fill, setFrame: rect(w * 0.25, h * 0.45, w * 0.5 * fraction.clamp(0.0, 1.0), 8.0)];
            let _: () = msg_send![&*self.text, setFrame: rect(0.0, h * 0.45 + 24.0, w, 40.0)];
            let _: () = msg_send![&*self.text, setString: &*NSString::from_str(text)];
            let _: () = msg_send![class!(CATransaction), commit];
        }
    }

    unsafe fn remove(self) {
        for l in [&self.track, &self.fill, &self.text] {
            // SAFETY: a layer we added.
            let _: () = unsafe { msg_send![&**l, removeFromSuperlayer] };
        }
    }
}

const PREFERENCE_POLL: Duration = Duration::from_millis(100);

struct SavedPreference<T> {
    path: Option<PathBuf>,
    saved: T,
    next_poll: Instant,
    parse: fn(&str) -> T,
}

impl<T: Copy + PartialEq> SavedPreference<T> {
    fn new(path: Option<PathBuf>, now: Instant, parse: fn(&str) -> T) -> Self {
        let saved = Self::read(path.as_deref(), parse);
        Self { path, saved, next_poll: now + PREFERENCE_POLL, parse }
    }

    fn read(path: Option<&Path>, parse: fn(&str) -> T) -> T {
        let value = path.and_then(|path| std::fs::read_to_string(path).ok());
        parse(value.as_deref().unwrap_or("").trim())
    }

    fn change(&mut self, now: Instant, in_app: Option<T>) -> Option<T> {
        if let Some(value) = in_app {
            self.saved = value;
            return Some(value);
        }
        let path = self.path.as_deref()?;
        if now < self.next_poll {
            return None;
        }
        self.next_poll = now + PREFERENCE_POLL;
        let saved = Self::read(Some(path), self.parse);
        (std::mem::replace(&mut self.saved, saved) != saved).then_some(saved)
    }
}

fn enabled(value: &str) -> bool {
    value == "1"
}

// Match LauncherSettings.preferencePath so both sides use the same settings directory.
fn settings_hud_path(hud_path: Option<PathBuf>, icon_path: Option<PathBuf>) -> Option<PathBuf> {
    hud_path.filter(|path| !path.as_os_str().is_empty()).or_else(|| {
        icon_path
            .filter(|path| !path.as_os_str().is_empty())
            .map(|path| path.with_file_name("StatsHUD"))
    })
}

#[derive(Clone, Copy, PartialEq)]
#[repr(i32)]
// Keep the ordering in sync with the positions accepted by bm_stats_set_position.
enum HudCorner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl HudCorner {
    fn from_preference(value: &str) -> Self {
        match value {
            "top-right" => Self::TopRight,
            "bottom-left" => Self::BottomLeft,
            "bottom-right" => Self::BottomRight,
            _ => Self::TopLeft,
        }
    }
}

unsafe extern "C" {
    fn bm_settings_take_hud_change() -> std::ffi::c_int;
    fn bm_settings_take_hud_minimal_change() -> std::ffi::c_int;
    fn bm_settings_set_hud_state(visible: std::ffi::c_int);
    fn bm_settings_take_frame_time_change() -> std::ffi::c_int;
    fn bm_settings_set_frame_time_state(visible: std::ffi::c_int);
    fn bm_settings_take_silent_mode_change() -> std::ffi::c_int;
    fn bm_settings_set_silent_mode_state(enabled: std::ffi::c_int, can_change: std::ffi::c_int);
    fn bm_stats_attach(window: *const AnyObject) -> *mut AnyObject;
    fn bm_stats_sample_host(layer: *mut AnyObject, stats: *mut HostStats);
    fn bm_stats_update(view: *mut AnyObject, fps: f64, host: *const HostStats);
    fn bm_stats_set_minimal(view: *mut AnyObject, minimal: std::ffi::c_int);
    fn bm_stats_set_position(view: *mut AnyObject, corner: std::ffi::c_int);
    fn bm_frame_time_attach(window: *const AnyObject) -> *mut AnyObject;
    fn bm_frame_time_update(view: *mut AnyObject, average_ms: f64, worst_ms: f64);
    fn bm_startup_loading_attach(window: *const AnyObject) -> *mut AnyObject;
    fn bm_startup_loading_set_hidden(view: *mut AnyObject, hidden: std::ffi::c_int);
}

fn hud_setting_change(value: std::ffi::c_int) -> Option<bool> {
    match value {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// The content view owns the panel. Keep it when hidden to preserve its display mode.
unsafe fn set_hud_visible(
    window: &AnyObject,
    hud: &mut Option<NonNull<AnyObject>>,
    visible: bool,
    minimal: bool,
    corner: HudCorner,
) {
    // SAFETY: the caller is on AppKit's main thread and owns the live window.
    unsafe {
        if visible && hud.is_none() {
            *hud = NonNull::new(bm_stats_attach(window));
        }
        if let Some(view) = hud {
            bm_stats_set_minimal(view.as_ptr(), i32::from(minimal));
            bm_stats_set_position(view.as_ptr(), corner as i32);
            let _: () = msg_send![view.as_ptr(), setHidden: Bool::new(!visible)];
        }
        bm_settings_set_hud_state(i32::from(visible));
    }
}

unsafe fn set_frame_time_visible(
    window: &AnyObject,
    overlay: &mut Option<NonNull<AnyObject>>,
    visible: bool,
) {
    // SAFETY: AppKit calls on the main thread with the live window and its retained overlay.
    unsafe {
        if visible && overlay.is_none() {
            *overlay = NonNull::new(bm_frame_time_attach(window));
        }
        if let Some(view) = overlay {
            let _: () = msg_send![view.as_ptr(), setHidden: Bool::new(!visible)];
        }
        bm_settings_set_frame_time_state(i32::from(visible));
    }
}

/// Runs the loop until `finished`, or the window is gone.
unsafe fn event_loop(
    window: &AnyObject,
    mut engagement_menu: Option<(usize, baremetal_game::EngagementMenu)>,
    mut frame_preference: SavedPreference<bool>,
    hud_path: Option<PathBuf>,
    mut silent_preference: SavedPreference<bool>,
    mute_override: Option<bool>,
    finished: impl Fn() -> bool,
) {
    let mode = NSString::from_str("kCFRunLoopDefaultMode"); // NSDefaultRunLoopMode
    let mut stats = FrameStats::default();
    // SAFETY: the window's content view hosts our layer (`open`).
    let (view, layer): (*mut AnyObject, *mut AnyObject) = unsafe {
        let view: *mut AnyObject = msg_send![window, contentView];
        (view, msg_send![view, layer])
    };
    let now = Instant::now();
    let mut host_stats = HostStats::UNAVAILABLE;
    let mut next_host_sample = now;
    let mut next_menu_check = now;
    let mut minimal_preference = SavedPreference::new(
        hud_path.as_ref().map(|path| path.with_file_name("StatsHUDMinimal")),
        now,
        enabled,
    );
    let mut corner_preference = SavedPreference::new(
        hud_path.as_ref().map(|path| path.with_file_name("StatsHUDCorner")),
        now,
        HudCorner::from_preference,
    );
    let mut frame_time_preference = SavedPreference::new(
        hud_path.as_ref().map(|path| path.with_file_name("FrameTimeHUD")),
        now,
        enabled,
    );
    let mut hud_preference = SavedPreference::new(hud_path, now, enabled);
    let mut hud_visible =
        baremetal_core::env_flag(baremetal_core::switches::STATS_HUD.name, hud_preference.saved);
    let mut hud_minimal = minimal_preference.saved;
    let mut hud_corner = corner_preference.saved;
    let mut hud = None;
    let mut frame_time_overlay = None;
    let mut frame_time_visible = frame_time_preference.saved;
    // SAFETY: the live window and its retained content view own the HUD throughout this loop.
    unsafe { set_hud_visible(window, &mut hud, hud_visible, hud_minimal, hud_corner) };
    // SAFETY: the window owns the overlay for the same lifetime as the stats HUD.
    unsafe { set_frame_time_visible(window, &mut frame_time_overlay, frame_time_visible) };
    let mut silent_mode = mute_override.unwrap_or(silent_preference.saved);
    let can_change_mute = mute_override.is_none();
    // SAFETY: the menu receives its initial checkmark on the AppKit thread.
    unsafe { bm_settings_set_silent_mode_state(i32::from(silent_mode), i32::from(can_change_mute)) };
    // SAFETY: AppKit owns the indicator as a subview of the game's window.
    let mut startup_loading = NonNull::new(unsafe { bm_startup_loading_attach(window) });
    let mut bar: Option<(Bar, std::time::Instant)> = None;
    loop {
        let go_on = autoreleasepool(|_| {
            // SAFETY: AppKit calls on the main thread.
            unsafe {
                let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
                let until: *mut AnyObject =
                    msg_send![class!(NSDate), dateWithTimeIntervalSinceNow: 0.01f64];
                let event: *mut AnyObject = msg_send![
                    app,
                    nextEventMatchingMask: u64::MAX,
                    untilDate: until,
                    inMode: &*mode,
                    dequeue: Bool::YES
                ];
                let game_is_key: Bool = msg_send![window, isKeyWindow];
                let app_is_active: Bool = msg_send![app, isActive];
                if !event.is_null()
                    && (!game_is_key.as_bool() || !app_is_active.as_bool()
                        || !(key_event(event, |on| set_capture(window, on))
                            || mouse_event(window, event)))
                {
                    let _: () = msg_send![app, sendEvent: event];
                }
                let now = Instant::now();
                if let Some(remember) = frame_preference.change(now, None) {
                    set_frame_autosave(window, remember);
                }
                let local_change = hud_setting_change(bm_settings_take_hud_change());
                let minimal_change = hud_setting_change(bm_settings_take_hud_minimal_change());
                let visible = hud_preference.change(now, local_change).unwrap_or(hud_visible);
                let minimal = minimal_preference.change(now, minimal_change).unwrap_or(hud_minimal);
                let corner = corner_preference.change(now, None).unwrap_or(hud_corner);
                if visible != hud_visible || minimal != hud_minimal || corner != hud_corner {
                    hud_visible = visible;
                    hud_minimal = minimal;
                    hud_corner = corner;
                    set_hud_visible(window, &mut hud, visible, minimal, corner);
                }
                let frame_time_change = hud_setting_change(bm_settings_take_frame_time_change());
                if let Some(visible) = frame_time_preference.change(now, frame_time_change)
                    && visible != frame_time_visible
                {
                    frame_time_visible = visible;
                    set_frame_time_visible(window, &mut frame_time_overlay, visible);
                }
                let silent_change = hud_setting_change(bm_settings_take_silent_mode_change());
                if can_change_mute
                    && let Some(enabled) = silent_preference.change(now, silent_change)
                    && enabled != silent_mode
                {
                    silent_mode = enabled;
                    baremetal_hle::posix::set_windowed_mute(enabled);
                    bm_settings_set_silent_mode_state(i32::from(enabled), 1);
                }
                let prewarm = crate::warm::PROGRESS.shown();
                if let Some(sample) = stats.sample(now, frame_and_generated_stats) {
                    let host_update = if now >= next_host_sample {
                        bm_stats_sample_host(layer, &mut host_stats);
                        next_host_sample = now + HOST_STATS_REFRESH;
                        &raw const host_stats
                    } else {
                        std::ptr::null()
                    };
                    if let (true, Some(view)) = (hud_visible, hud) {
                        bm_stats_update(view.as_ptr(), sample.fps.unwrap_or(-1.0), host_update);
                    }
                    if let (true, Some(view)) = (frame_time_visible, frame_time_overlay) {
                        let avg = sample.average_ms();
                        let worst = sample.reported_worst_ms();
                        // Overlay formats missing values as dashes; hide until both are real readings.
                        let ready = avg.is_finite() && worst.is_finite();
                        let _: () = msg_send![view.as_ptr(), setHidden: Bool::new(!ready)];
                        if ready {
                            bm_frame_time_update(view.as_ptr(), avg, worst);
                        }
                    }
                    let title = live_title(Some(&sample), &host_stats, prewarm.as_ref().map(|(text, _)| text.as_str()));
                    let _: () = msg_send![window, setTitle: &*NSString::from_str(&title)];
                }
                let key: Bool = msg_send![window, isKeyWindow];
                let active: Bool = msg_send![app, isActive];
                if !key.as_bool() || !active.as_bool() {
                    // A key-up or release sent to another window never reaches us.
                    baremetal_hle::modules::gameinput::release_live_keys();
                    baremetal_hle::modules::gameinput::release_live_pad();
                    set_capture(window, false);
                } else {
                    poll_controller();
                }
                let _: () = msg_send![app, updateWindows];
                let shown: Bool = msg_send![window, isVisible];
                let minimized: Bool = msg_send![window, isMiniaturized];
                // NSWindowOcclusionStateVisible (1 << 1): some of the window can be seen.
                let occlusion: usize = msg_send![window, occlusionState];
                baremetal_gpu::set_window_hidden(minimized.as_bool() || occlusion & 2 == 0);
                if let Some(indicator) = startup_loading {
                    if now >= next_menu_check
                        && prewarm.is_none()
                        && let Some((base, menu)) = engagement_menu
                    {
                        next_menu_check = now + Duration::from_millis(100);
                        if menu.is_engaged(base, |address| {
                            let mut bytes = [0; size_of::<usize>()];
                            baremetal_gpu::native::safe_read(address as *const u8, &mut bytes)
                                .then(|| usize::from_le_bytes(bytes))
                        }) {
                            engagement_menu = None;
                            baremetal_gpu::watch_first_window_drawable();
                            tracing::debug!("startup: engagement menu is interactive");
                        }
                    }
                    let presented = engagement_menu.is_none()
                        && baremetal_gpu::first_window_drawable_presented();
                    let preparing_shaders = prewarm.is_some() && !layer.is_null();
                    bm_startup_loading_set_hidden(indicator.as_ptr(), i32::from(presented || preparing_shaders));
                    if presented {
                        let _: () = msg_send![indicator.as_ptr(), removeFromSuperview];
                        startup_loading = None;
                        tracing::debug!("startup: first Metal drawable displayed, hiding loading indicator");
                    }
                }
                match (prewarm, layer.as_ref()) {
                    // Ten times a second: the counts change thousands of times.
                    (Some((text, fraction)), Some(layer)) => {
                        if bar.as_ref().is_none_or(|b| b.1.elapsed().as_millis() >= 100) {
                            let b = bar.take().map_or_else(|| Bar::new(layer), |b| b.0);
                            let appearance: Retained<AnyObject> = msg_send![view, effectiveAppearance];
                            b.show(layer, &appearance, &text, fraction);
                            bar = Some((b, std::time::Instant::now()));
                        }
                    }
                    _ => {
                        if let Some((b, _)) = bar.take() {
                            b.remove();
                        }
                    }
                }
                (shown.as_bool() || minimized.as_bool()) && !finished()
            }
        });
        if !go_on {
            // SAFETY: AppKit calls on the main thread.
            unsafe { set_capture(window, false) };
            baremetal_hle::modules::gameinput::release_live_keys();
            baremetal_hle::modules::gameinput::release_live_pad();
            // SAFETY: as above.
            let shown: Bool = unsafe { msg_send![window, isVisible] };
            if shown.as_bool() {
                // The title ended with the window still up: close it.
                // SAFETY: as above.
                unsafe {
                    let _: () = msg_send![window, close];
                }
            }
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    /// The bar's layers go on a layer, take a text and a fraction, and come off again.
    #[test]
    fn the_prewarm_bar_draws_over_a_layer_and_comes_off() {
        use objc2::rc::Retained;
        use objc2::runtime::AnyObject;
        use objc2::{class, msg_send};
        use objc2_foundation::NSString;
        #[link(name = "CoreGraphics", kind = "framework")]
        unsafe extern "C" {
            fn CGColorGetComponents(color: *const super::CGColor) -> *const f64;
        }
        // SAFETY: Core Animation calls on a layer of our own.
        unsafe {
            let layer: Retained<AnyObject> = msg_send![class!(CALayer), layer];
            let rect = objc2_foundation::NSRect::new(objc2_foundation::NSPoint::new(0.0, 0.0), objc2_foundation::NSSize::new(1920.0, 1080.0));
            let _: () = msg_send![&*layer, setFrame: rect];
            let bar = super::Bar::new(&layer);
            let appearance = |name| -> Retained<AnyObject> {
                msg_send![class!(NSAppearance), appearanceNamed: &*NSString::from_str(name)]
            };
            let foreground = || {
                let color: *const super::CGColor = msg_send![&*bar.text, foregroundColor];
                assert!(!color.is_null());
                *CGColorGetComponents(color)
            };
            let aqua = appearance("NSAppearanceNameAqua");
            let dark = appearance("NSAppearanceNameDarkAqua");
            bar.show(&layer, &aqua, "Preparing shaders: 1 / 4", 0.25);
            assert!(foreground() < 0.25, "dark text on the light background");
            bar.show(&layer, &dark, "Preparing shaders: 1 / 4", 0.25);
            assert!(foreground() > 0.75, "light text on the dark background");
            let fill: objc2_foundation::NSRect = msg_send![&*bar.fill, frame];
            assert_eq!((fill.origin.x, fill.size.width), (480.0, 240.0));
            let count = |l: &AnyObject| -> usize {
                let subs: *mut AnyObject = msg_send![l, sublayers];
                if subs.is_null() { 0 } else { msg_send![subs, count] }
            };
            assert_eq!(count(&layer), 3);
            bar.remove();
            assert_eq!(count(&layer), 0);
        }
    }

    #[test]
    fn title_shows_build_console_and_live_stats() {
        use baremetal_hle::console::Console;
        let frame = FrameSample { fps: Some(30.0), worst_ms: 50.0, shown_fps: None };
        let host = HostStats { footprint_gb: 12.3, gpu_memory_gb: 4.6, cpu_percent: 31.0, gpu_percent: 72.0 };
        let title = title_text_for("baremetal", "41d6563", "main", Console::SeriesS, Some(&frame), &host, None);
        assert_eq!(title.split(" | ").nth(1), Some("41d6563"));
        assert_eq!(
            title_text_for("baremetal", "41d6563", "feat/hud", Console::SeriesS, Some(&frame), &host, None),
            "baremetal | 41d6563 (feat/hud) | Series S | 30.0 fps | 33.3 ms avg / 50.0 ms worst | Mem 12.3 GB (GPU 4.6) | CPU 31% / GPU 72%"
        );
        // No counters yet: omit fields rather than dash placeholders that look like readings.
        assert_eq!(
            title_text_for("baremetal", "unknown", "detached", Console::SeriesX, None, &HostStats::UNAVAILABLE, None),
            "baremetal | unknown (detached) | Series X"
        );
        let missing_gpu = HostStats { footprint_gb: 12.3, ..HostStats::UNAVAILABLE };
        let title = title_text_for("baremetal", "41d6563", "main", Console::SeriesS, None, &missing_gpu, None);
        assert_eq!(title, "baremetal | 41d6563 | Series S | Mem 12.3 GB");
        let stalled = FrameSample { fps: Some(0.0), worst_ms: 0.0, shown_fps: None };
        assert_eq!(
            title_text_for("baremetal", "41d6563", "feat/hud", Console::SeriesS, Some(&stalled), &host, None),
            "baremetal | 41d6563 (feat/hud) | Series S | 0.0 fps | Mem 12.3 GB (GPU 4.6) | CPU 31% / GPU 72%"
        );
    }

    #[test]
    fn title_omits_each_field_without_a_counter_and_formats_known_ones() {
        use baremetal_hle::console::Console;
        assert_eq!(metric(f64::NAN, 1, " ms"), None);
        assert_eq!(metric(100.6, 1, " ms").as_deref(), Some("100.6 ms"));
        assert_eq!(metric(42.0, 0, "%").as_deref(), Some("42%"));
        let host = HostStats { footprint_gb: 27.5, gpu_memory_gb: 21.5, cpu_percent: 42.0, gpu_percent: 78.0 };
        // Avg uses the full-precision rate; the title rounds fps to one decimal for display.
        let playing = FrameSample { fps: Some(1000.0 / 100.6), worst_ms: 129.0, shown_fps: None };
        assert_eq!(
            title_text_for("BareMetalVI", "f6fabf6", "parity/integrate", Console::SeriesS, Some(&playing), &host, None),
            "BareMetalVI | f6fabf6 (parity/integrate) | Series S | 9.9 fps | 100.6 ms avg / 129.0 ms worst | Mem 27.5 GB (GPU 21.5) | CPU 42% / GPU 78%"
        );
        let avg_only = FrameSample { fps: Some(10.0), worst_ms: 0.0, shown_fps: None };
        assert_eq!(
            title_text_for("baremetal", "abc1234", "main", Console::SeriesS, Some(&avg_only), &host, None),
            "baremetal | abc1234 | Series S | 10.0 fps | 100.0 ms avg | Mem 27.5 GB (GPU 21.5) | CPU 42% / GPU 78%"
        );
        let worst_only = FrameSample { fps: None, worst_ms: 80.0, shown_fps: None };
        assert_eq!(
            title_text_for("baremetal", "abc1234", "main", Console::SeriesX, Some(&worst_only), &HostStats::UNAVAILABLE, None),
            "baremetal | abc1234 | Series X | 80.0 ms worst"
        );
        let cpu_only = HostStats { cpu_percent: 55.0, ..HostStats::UNAVAILABLE };
        assert_eq!(
            title_text_for("baremetal", "abc1234", "main", Console::SeriesS, None, &cpu_only, None),
            "baremetal | abc1234 | Series S | CPU 55%"
        );
    }

    /// With interpolation on the title says the presented total after the real fps; off and
    /// check (no count) leave it as it was.
    #[test]
    fn title_adds_the_shown_fps_when_interpolation_is_on() {
        use baremetal_hle::console::Console;
        let host = HostStats { footprint_gb: 18.9, gpu_memory_gb: 19.3, cpu_percent: 24.0, gpu_percent: 42.0 };
        let on = FrameSample { fps: Some(8.0), worst_ms: 144.3, shown_fps: Some(16.0) };
        let title = title_text_for("baremetal", "4826b16", "local/combo", Console::SeriesX, Some(&on), &host, None);
        assert_eq!(
            title,
            "baremetal | 4826b16 (local/combo) | Series X | 8.0 fps (16.0 shown) | 125.0 ms avg / 144.3 ms worst | Mem 18.9 GB (GPU 19.3) | CPU 24% / GPU 42%"
        );
        let off = FrameSample { shown_fps: None, ..on };
        let title = title_text_for("baremetal", "4826b16", "local/combo", Console::SeriesX, Some(&off), &host, None);
        assert_eq!(title.split(" | ").nth(3), Some("8.0 fps"));
    }

    #[test]
    fn the_shown_fps_count_real_and_generated_pictures_over_the_same_window() {
        use std::time::{Duration, Instant};
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut stats = FrameStats::default();
        assert!(stats.sample(start, || (0, 0.0, Some(0))).is_none());
        let s = stats.sample(at(1000), || (8, 125.0, Some(7))).unwrap();
        assert_eq!((s.fps, s.shown_fps), (Some(8.0), Some(15.0)));
        let s = stats.sample(at(1500), || (12, 125.0, Some(11))).unwrap();
        assert_eq!((s.fps, s.shown_fps), (Some(8.0), Some(16.0)));
        let mut off = FrameStats::default();
        assert!(off.sample(start, || (0, 0.0, None)).is_none());
        assert_eq!(off.sample(at(1000), || (8, 125.0, None)).unwrap().shown_fps, None);
    }

    #[test]
    fn title_replaces_fps_with_prewarm_progress() {
        use baremetal_hle::console::Console;
        let frame = FrameSample { fps: Some(30.0), worst_ms: 50.0, shown_fps: None };
        let host = HostStats { footprint_gb: 12.3, gpu_memory_gb: 4.6, ..HostStats::UNAVAILABLE };
        for progress in ["Preparing shaders: 1 / 4", "Compiling compute pipelines: 1 / 2"] {
            let title = title_text_for(
                "baremetal", "41d6563", "feat/hud", Console::SeriesS, Some(&frame),
                &host, Some(progress),
            );
            assert_eq!(title.split(" | ").nth(3), Some(progress));
            assert!(title.contains("33.3 ms avg / 50.0 ms worst"));
            assert_eq!(title.split(" | ").nth(5), Some("Mem 12.3 GB"));
        }
    }

    use super::*;

    #[test]
    fn hud_and_title_sample_game_presents_through_startup_playback_and_stalls() {
        use std::time::{Duration, Instant};
        let start = Instant::now();
        let mut stats = FrameStats::default();
        let at = |ms| start + Duration::from_millis(ms);
        assert!(stats.sample(start, || (0, 0.0, None)).is_none());
        assert!(stats.sample(at(499), || panic!("early read resets worst frame time")).is_none());
        assert_eq!(stats.sample(at(500), || (0, 0.0, None)).unwrap().fps, None);
        let playing = stats.sample(at(1000), || (15, 38.0, None)).unwrap();
        assert_eq!(playing.fps, Some(30.0));
        assert_eq!(playing.worst_ms, 38.0);
        assert_eq!(stats.sample(at(1500), || (15, 0.0, None)).unwrap().fps, Some(0.0));
        assert_eq!(stats.sample(at(2500), || (37, 50.0, None)).unwrap().fps, Some(22.0));
    }

    #[test]
    fn hud_settings_prefer_the_explicit_path_and_fall_back_to_the_icon_directory() {
        let icon = PathBuf::from("settings/AppIcon.icns");
        let explicit = PathBuf::from("other/CustomHUD");
        assert_eq!(settings_hud_path(Some(explicit.clone()), Some(icon.clone())), Some(explicit));
        assert_eq!(settings_hud_path(None, Some(icon.clone())), Some(PathBuf::from("settings/StatsHUD")));
        assert_eq!(settings_hud_path(Some(PathBuf::new()), Some(icon)), Some(PathBuf::from("settings/StatsHUD")));
        assert_eq!(settings_hud_path(None, None), None);
    }

    #[test]
    fn hud_preference_applies_in_app_changes_and_reads_launcher_updates() {
        let path = std::env::temp_dir().join(format!("baremetal-hud-preference-{}", std::process::id()));
        std::fs::write(&path, "0").unwrap();
        let start = Instant::now();
        let mut preference = SavedPreference::new(Some(path.clone()), start, enabled);
        let initially_on = preference.saved;
        std::fs::write(&path, "1").unwrap();
        let before_poll = preference.change(start, None);
        let external_on = preference.change(start + PREFERENCE_POLL, None);
        std::fs::write(&path, "0").unwrap();
        let local_off = preference.change(start + PREFERENCE_POLL, Some(false));
        let duplicate = preference.change(start + 2 * PREFERENCE_POLL, None);
        std::fs::remove_file(path).unwrap();
        assert!(!initially_on);
        assert_eq!(before_poll, None);
        assert_eq!(external_on, Some(true));
        assert_eq!(local_off, Some(false));
        assert_eq!(duplicate, None);
    }

    #[test]
    fn keys_map_to_the_pad_keys() {
        // Return, Space, Esc, Delete, Tab, Left; W (13), A (0), D (2), Q (12), E (14), Z (6), C (8).
        let got = [36, 49, 53, 51, 48, 123, 13, 0, 2, 12, 14, 6, 8].map(virtual_key);
        let want = [0x0D, 0x20, 0x1B, 0x08, 0x09, 0x25, b'W', b'A', b'D', b'Q', b'E', b'Z', b'C'];
        assert_eq!(got, want.map(Some));
        assert_eq!(virtual_key(10), None); // section sign: not mapped
        assert_eq!(virtual_key(50), None);
        // Full keyboard additions: digits, function keys, navigation, modifiers.
        assert_eq!(virtual_key(18), Some(b'1'));
        assert_eq!(virtual_key(122), Some(0x70)); // F1
        assert_eq!(virtual_key(117), Some(0x2E)); // Forward Delete
        assert_eq!(modifier_key(0x38), Some((0xA0, 1 << 17)));
    }

    /// Exercises `key_event` with real AppKit `NSEvent` objects: key-down,
    /// key-up, Cmd+Q forwarding, `FlagsChanged` modifiers, and non-key events
    /// (verifying `keyCode` is never called on non-key events).
    #[test]
    fn real_nsevents_update_live_keys_and_ignore_non_key_events() {
        autoreleasepool(|_| {
            baremetal_hle::modules::gameinput::release_live_keys();
            let make_key = |kind: usize, flags: usize, code: u16| -> *mut AnyObject {
                let empty = NSString::from_str("");
                let null: *mut AnyObject = std::ptr::null_mut();
                // SAFETY: documented AppKit factory for synthetic key NSEvents.
                unsafe {
                    msg_send![
                        class!(NSEvent),
                        keyEventWithType: kind,
                        location: NSPoint::new(0.0, 0.0),
                        modifierFlags: flags,
                        timestamp: 0.0f64,
                        windowNumber: 0isize,
                        context: null,
                        characters: &*empty,
                        charactersIgnoringModifiers: &*empty,
                        isARepeat: Bool::NO,
                        keyCode: code
                    ]
                }
            };

            let capture = std::cell::Cell::new(None);
            // SAFETY: this test only passes events constructed by AppKit.
            let handle_key = |event| unsafe { key_event(event, |on| capture.set(Some(on))) };

            // Gameplay key-down (Return = 36 -> 0x0D) is consumed (returns true).
            let ret_down = make_key(10, 0, 36);
            assert!(!ret_down.is_null());
            assert!(handle_key(ret_down));
            assert!(baremetal_hle::modules::gameinput::is_live_key_down(0x0D));

            // Key-up releases it.
            let ret_up = make_key(11, 0, 36);
            assert!(handle_key(ret_up));
            assert!(!baremetal_hle::modules::gameinput::is_live_key_down(0x0D));

            // Cmd+Q (code 12, Command = 1 << 20) is left to AppKit (returns false).
            let cmd_q = make_key(10, 1 << 20, 12);
            assert!(!handle_key(cmd_q));
            assert!(!baremetal_hle::modules::gameinput::is_live_key_down(b'Q'));
            assert_eq!(capture.get(), None);

            // Escape releases capture and stays a gameplay key.
            assert!(handle_key(make_key(10, 0, 53)));
            assert_eq!(capture.replace(None), Some(false));
            assert!(baremetal_hle::modules::gameinput::is_live_key_down(0x1B));

            // Cmd+Tab releases capture and goes on to AppKit.
            assert!(!handle_key(make_key(10, 1 << 20, 48)));
            assert_eq!(capture.replace(None), Some(false));

            // FlagsChanged for Left Shift (0x38 -> 0xA0) down then up.
            let shift_down = make_key(12, 1 << 17, 0x38);
            assert!(!handle_key(shift_down));
            assert!(baremetal_hle::modules::gameinput::is_live_key_down(0xA0));
            let shift_up = make_key(12, 0, 0x38);
            assert!(!handle_key(shift_up));
            assert!(!baremetal_hle::modules::gameinput::is_live_key_down(0xA0));

            // Non-key event (NSApplicationDefined = 15) must not raise on keyCode.
            // SAFETY: documented AppKit factory for synthetic other NSEvents.
            let other: *mut AnyObject = unsafe {
                msg_send![
                    class!(NSEvent),
                    otherEventWithType: 15usize,
                    location: NSPoint::new(0.0, 0.0),
                    modifierFlags: 0usize,
                    timestamp: 0.0f64,
                    windowNumber: 0isize,
                    context: std::ptr::null_mut::<AnyObject>(),
                    subtype: 0i16,
                    data1: 0isize,
                    data2: 0isize
                ]
            };
            assert!(!other.is_null());
            assert!(!handle_key(other));
            assert_eq!(capture.get(), None);

            baremetal_hle::modules::gameinput::release_live_keys();
        });
    }

    /// Sets a button of a software gamepad (`controllerWithExtendedGamepad`).
    unsafe fn press(button: *mut AnyObject, value: f32) {
        assert!(!button.is_null());
        // SAFETY: `setValue:` is documented for snapshot controllers' elements.
        unsafe {
            let _: () = msg_send![button, setValue: value];
        }
    }

    /// Sets a stick or D-pad of a software gamepad.
    unsafe fn push(pad: *mut AnyObject, x: f32, y: f32) {
        assert!(!pad.is_null());
        // SAFETY: as in `press`.
        unsafe {
            let _: () = msg_send![pad, setValueForXAxis: x, yAxis: y];
        }
    }

    /// Reads a software extended gamepad, made without any hardware, through
    /// the same path a real Xbox pad or DualShock 4 takes. It has no
    /// touchpad, so `touchpad` stays up.
    #[test]
    fn snapshot_reads_a_software_extended_gamepad() {
        super::autoreleasepool(|_| {
            // SAFETY: documented GameController factory and getters; the
            // controller lives until the pool drains.
            unsafe {
                let ctrl: *mut AnyObject =
                    msg_send![class!(GCController), controllerWithExtendedGamepad];
                assert!(!ctrl.is_null());
                let gp: *mut AnyObject = msg_send![ctrl, extendedGamepad];
                assert!(!gp.is_null());
                assert!(!has_touchpad(gp));

                let idle = snapshot_of(gp);
                assert_eq!(idle, Default::default());

                press(msg_send![gp, buttonA], 1.0);
                press(msg_send![gp, buttonY], 1.0);
                press(msg_send![gp, rightShoulder], 1.0);
                press(msg_send![gp, buttonMenu], 1.0);
                press(msg_send![gp, leftTrigger], 0.5);
                push(msg_send![gp, leftThumbstick], -0.25, 0.75);
                push(msg_send![gp, rightThumbstick], 1.0, -1.0);
                push(msg_send![gp, dpad], 0.0, 1.0); // up

                let s = snapshot_of(gp);
                assert!(s.a && s.y && s.right_shoulder && s.menu && s.up);
                assert!(!s.b && !s.x && !s.left_shoulder && !s.down && !s.left && !s.right);
                assert!(!s.view && !s.touchpad);
                assert_eq!(s.left_trigger, 0.5);
                assert_eq!(s.right_trigger, 0.0);
                assert_eq!((s.left_x, s.left_y), (-0.25, 0.75));
                assert_eq!((s.right_x, s.right_y), (1.0, -1.0));
            }
        });
    }

    /// Smoke-tests linking `GameController.framework` and querying
    /// `[GCController controllers]` via `poll_controller` without panicking.
    #[test]
    fn poll_controller_queries_game_controller_framework_cleanly() {
        super::autoreleasepool(|_| {
            // SAFETY: plain GameController query.
            unsafe { super::poll_controller() };
            baremetal_hle::modules::gameinput::release_live_pad();
        });
    }

    #[test]
    fn staged_bundle_exposes_game_mode_info_dictionary_to_nsbundle() {
        let dir = std::env::temp_dir().join(format!("baremetal-bundle-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("baremetal");
        std::fs::write(&bin, b"#!/bin/sh\nexit 0\n").unwrap();
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/macos/native-binary.sh");
        let out = std::process::Command::new("/bin/bash")
            .args([
                "-c",
                "chmod +x \"$1\" && source \"$2\" && stage_native_bundle \"$1\"",
                "bash",
                bin.to_str().unwrap(),
                script.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let bundle_path = dir.join("baremetal.app");
        super::autoreleasepool(|_| {
            // SAFETY: documented Foundation NSBundle queries on a real bundle folder on disk.
            unsafe {
                let ns_path = NSString::from_str(bundle_path.to_str().unwrap());
                let bundle: *mut AnyObject = msg_send![class!(NSBundle), bundleWithPath: &*ns_path];
                assert!(!bundle.is_null());
                let id: *mut NSString = msg_send![bundle, bundleIdentifier];
                assert_eq!((&*id).to_string(), "dev.baremetal.native");
                let cat_key = NSString::from_str("LSApplicationCategoryType");
                let cat: *mut NSString =
                    msg_send![bundle, objectForInfoDictionaryKey: &*cat_key];
                assert_eq!((&*cat).to_string(), "public.app-category.games");
                let gm_key = NSString::from_str("LSSupportsGameMode");
                let gm: *mut AnyObject = msg_send![bundle, objectForInfoDictionaryKey: &*gm_key];
                assert!(!gm.is_null());
                let gm_bool: Bool = msg_send![gm, boolValue];
                assert!(gm_bool.as_bool());
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
    }
}
