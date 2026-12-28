//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

// Switches for play at a few frames a second (`BAREMETAL_INPUT_LATCH`,
// `BAREMETAL_STICK_DEADZONE`), off by default.
#[path = "gameinput_slow.rs"]
mod slow;
#[path = "gameinput_mouse_look.rs"]
mod mouse_look;
#[path = "gameinput_prompts.rs"]
mod prompts;

pub use prompts::{
    MouseButton, PadControl, bound_prompt_keys, key_label, pc_control_hint_line, prompt_labels,
};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const MOUSE_KIND: u32 = 0x20;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
/// Present only with `BAREMETAL_MOUSE`.
const MOUSE: usize = PADS + 2;
const DEVICES: usize = PADS + 3;

// Mouse buttons (`GameInputMouseButtons`) and position flags; the host window that feeds them
// is macOS only.
const MOUSE_LEFT: u32 = 0x1;
const MOUSE_RIGHT: u32 = 0x2;
const MOUSE_MIDDLE: u32 = 0x4;
const MOUSE_BUTTON4: u32 = 0x8;
const MOUSE_BUTTON5: u32 = 0x10;
const RELATIVE_POSITION: u32 = 0x2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 32;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 16] = [
    (0x09, MENU), // Tab
    (b'V', VIEW),
    (0x0D, A),    // Enter
    (0x20, A),    // Space
    (0x1B, B),    // Esc
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// WinMac PC defaults (`BAREMETAL_KEYMAP=pc`): Space/Enter=A, B=X, Shift=L3, C/MMB=R3, M=View.
const PC_FALLBACK_BUTTONS: [(u8, u32); 24] = [
    (0x1B, MENU),                     // Esc
    (b'P', MENU),                     // P
    (b'M', VIEW),                     // M
    (0x20, A),                        // Space (sprint)
    (0x0D, A),                        // Enter (confirm)
    (0xA2, B),                        // Left Ctrl (reload)
    (0xA3, B),                        // Right Ctrl (reload)
    (0x08, B),                        // Backspace (cancel)
    (b'B', X),                        // B (jump)
    (b'F', Y),                        // F (enter vehicle)
    (0x26, UP),                       // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'E', RIGHT),                    // E (interact)
    (0x09, LEFT_SHOULDER),            // Tab (weapon wheel)
    (b'Q', RIGHT_SHOULDER),           // Q (cover)
    (0x06, RIGHT_SHOULDER),           // M5 (cover)
    (0xA0, LEFT_STICK),               // Left Shift (crouch)
    (0xA1, LEFT_STICK),               // Right Shift (crouch)
    (b'X', LEFT_STICK | RIGHT_STICK), // X (focus)
    (0x14, LEFT_STICK | RIGHT_STICK), // CapsLock (focus)
    (b'C', RIGHT_STICK),              // C (look behind)
    (0x04, RIGHT_STICK),              // MMB (look behind)
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keymap {
    Classic,
    Pc,
}

fn keymap_from_env(value: Option<&str>) -> Keymap {
    if value.is_some_and(|v| v.trim().eq_ignore_ascii_case("classic")) {
        Keymap::Classic
    } else {
        Keymap::Pc
    }
}

pub(super) fn pc_keymap_on() -> bool {
    static MODE: std::sync::OnceLock<Keymap> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| keymap_from_env(std::env::var("BAREMETAL_KEYMAP").ok().as_deref()))
        == Keymap::Pc
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

/// A mouse reading (`GameInputMouseState`). Motion and wheel are running totals since the
/// host started counting; the title subtracts two readings. Only the relative position is known
/// (the cursor is captured while the title plays), so the absolute fields stay 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MouseState {
    buttons: u32,
    positions: u32,
    x: i64,
    y: i64,
    absolute_x: i64,
    absolute_y: i64,
    wheel_x: i64,
    wheel_y: i64,
}

const _: () = assert!(
    size_of::<KeyState>() == 12 && size_of::<PadState>() == 28 && size_of::<MouseState>() == 56
);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// The mouse, `None` when there is none (the default).
    fn mouse(&mut self) -> Option<MouseState> {
        None
    }
    /// Scripted diagnostic keys (`BAREMETAL_KEYS`), independent of focus.
    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        Vec::new()
    }
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
}

fn fallback(keys: &[KeyState]) -> PadState {
    fallback_with(keys, pc_keymap_on())
}

fn fallback_with(keys: &[KeyState], pc: bool) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let table: &[(u8, u32)] = if pc {
        &PC_FALLBACK_BUTTONS
    } else {
        &FALLBACK_BUTTONS
    };
    PadState {
        buttons: table
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        // PC: LMB/RMB are the triggers (WinMac shoot_key/aim_key); classic keeps Z/C.
        left_trigger: if pc { on(0x02) } else { on(b'Z') },
        right_trigger: if pc { on(0x01) } else { on(b'C') },
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Combines `extra` (from keyboard or `BAREMETAL_KEYS`) onto `base` (a physical host pad).
fn merge_pad(base: PadState, extra: PadState) -> PadState {
    PadState {
        buttons: base.buttons | extra.buttons,
        left_trigger: base.left_trigger.max(extra.left_trigger),
        right_trigger: base.right_trigger.max(extra.right_trigger),
        left_x: (base.left_x + extra.left_x).clamp(-1.0, 1.0),
        left_y: (base.left_y + extra.left_y).clamp(-1.0, 1.0),
        right_x: (base.right_x + extra.right_x).clamp(-1.0, 1.0),
        right_y: (base.right_y + extra.right_y).clamp(-1.0, 1.0),
    }
}

/// Applies `scripted` keys to the first connected host pad, so `BAREMETAL_KEYS`
/// works even when an XInput or virtual controller disables `FALLBACK`.
#[cfg(any(test, feature = "diagnostics"))]
fn merge_scripted(pads: &mut [Option<PadState>; PADS], scripted: &[KeyState]) {
    if scripted.is_empty() {
        return;
    }
    let extra = fallback_with(scripted, false);
    if let Some(pad) = pads.iter_mut().flatten().next() {
        *pad = merge_pad(*pad, extra);
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    /// The first slot of its method table. Atomic: `title::expose` swaps it in place for a copy
    /// the title can call while other threads read it.
    functions: AtomicPtr<*const ()>,
    hub: *const Hub,
}

// The title reads the table pointer as an object's first word, the bridge stores it there.
const _: () = assert!(std::mem::offset_of!(Object, functions) == 0);
const _: () = assert!(size_of::<Object>() == 16);

impl Object {
    /// The first slot of its method table now: ours, or the bridged copy that replaced it.
    pub fn functions(&self) -> *const *const () {
        self.functions.load(Ordering::Acquire).cast_const()
    }
}

#[repr(C)]
pub struct Device {
    /// The first slot of its method table. Atomic: `title::expose` swaps it in place for a copy
    /// the title can call while other threads read it.
    functions: AtomicPtr<*const ()>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

// The title reads the table pointer as a device's first word, the bridge stores it there.
const _: () = assert!(std::mem::offset_of!(Device, functions) == 0);
const _: () = assert!(std::mem::offset_of!(Device, hub) == 8);
const _: () = assert!(size_of::<Device>() == 24 + size_of::<DeviceInfo>());

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else if index == MOUSE {
        MOUSE_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory"); // the device id the game sees, kept from before the rename;
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index < PADS { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            functions: AtomicPtr::new(DEVICE.0.as_ptr().cast_mut()),
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    /// The first slot of its method table now: ours, or the bridged copy that replaced it.
    pub fn functions(&self) -> *const *const () {
        self.functions.load(Ordering::Acquire).cast_const()
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
    Mouse(MouseState),
}

#[repr(C)]
pub struct Reading {
    /// The first slot of its method table. Atomic: `title::expose` swaps it in place for a copy
    /// the title can call while other threads read it.
    functions: AtomicPtr<*const ()>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

// The title reads the table pointer as a reading's first word, the bridge stores it there.
const _: () = assert!(std::mem::offset_of!(Reading, functions) == 0);
const _: () = assert!(std::mem::offset_of!(Reading, refs) == 8);
const _: () = assert!(size_of::<AtomicPtr<*const ()>>() == size_of::<*const ()>());

impl Reading {
    /// The first slot of its method table now: ours, or the bridged copy that replaced it.
    pub fn functions(&self) -> *const *const () {
        self.functions.load(Ordering::Acquire).cast_const()
    }

    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
            Value::Mouse(_) => MOUSE_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        let reading = Box::leak(Box::new(reading));
        // SAFETY: a live heap object whose first word is an `AtomicPtr` table pointer.
        unsafe { crate::title::expose(&raw const *reading, 25, "game input reading") };
        Ref(NonNull::from(reading))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// The input latch and stick dead zone.
    slow: slow::Slow,
    mouse_sensitivity: Option<f64>,
    stand_in_base: Option<PadState>,
    /// Whether the keyboard drives a stand-in pad while no real one is connected
    /// (`BAREMETAL_MOUSE=only` drops it).
    stand_in: bool,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

/// Microseconds, the clock of every timestamp we hand out.
pub(crate) fn now() -> u64 {
    baremetal_gpu::clock::ticks(1_000_000)
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                functions: AtomicPtr::new(INPUT.0.as_ptr().cast_mut()),
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                slow: slow::Slow::default(),
                mouse_sensitivity: None,
                stand_in_base: None,
                stand_in: true,
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet. Each device's first
        // word is an `AtomicPtr` table pointer.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
                crate::title::expose(&raw const *device, 21, "game input device");
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        {
            let mut state = hub.state();
            state.slow = slow::Slow::from_env();
            state.stand_in = baremetal_core::switches::MOUSE.var().as_deref() != Ok("only");
            if mouse_look_on() {
                state.mouse_sensitivity = Some(mouse_sensitivity());
            }
        }
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys, mouse) = {
            let mut source = lock(&self.source);
            let mut pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            #[cfg(any(test, feature = "diagnostics"))]
            {
                let scripted = source.scripted_keys();
                merge_scripted(&mut pads, &scripted);
            }
            #[cfg(not(any(test, feature = "diagnostics")))]
            let _ = &mut pads;
            (pads, source.keys(), source.mouse())
        };
        let mut state = self.state();
        let mut events = state.poll(&self.devices, pads, keys);
        state.update(&self.devices, MOUSE, mouse.map(Value::Mouse), now(), &mut events);
        drop(state);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            // SAFETY: the title's `DeviceCallback`.
            unsafe {
                crate::title::call(
                    r.callback as usize,
                    &[
                        r.token,
                        r.context as u64,
                        &raw const self.devices[e.device] as u64,
                        e.timestamp,
                        e.current.into(),
                        e.previous.into(),
                    ],
                )
            };
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        mut pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
    ) -> Vec<Event> {
        let now = now();
        self.slow.dead_zones(&mut pads);
        let mut events = std::mem::take(&mut self.pending);
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            let pad = self.slow.latch(slot, pad, now);
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad && self.stand_in).then(|| stand_in_pad(&keys, &self.slow));
        let fallback = self.slow.latch(FALLBACK, fallback, now);
        let update_fallback = if self.mouse_sensitivity.is_some() {
            if fallback.is_none() || live_pad_active() {
                lock(&LIVE_MOUSE).look.clear();
            }
            // Leave a mouse sample in history until the next title read or a host pad change.
            std::mem::replace(&mut self.stand_in_base, fallback) != fallback
        } else {
            true
        };
        if update_fallback {
            self.update(devices, FALLBACK, fallback.map(Value::Pad), now, &mut events);
        }
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    fn sample_mouse_look(&mut self, devices: &[Device; DEVICES]) {
        let (Some(sensitivity), Some(base)) = (self.mouse_sensitivity, self.stand_in_base) else {
            return;
        };
        let physical_active = live_pad_active();
        let mut mouse = lock(&LIVE_MOUSE);
        let pad = if physical_active {
            mouse.look.clear();
            base
        } else {
            let held = mouse.raw.buttons;
            let sample = mouse.look.sample(held, sensitivity);
            let pad = merge_pad(base, sample);
            if sample.right_x != 0.0 || sample.right_y != 0.0 {
                tracing::trace!(right_x = pad.right_x, right_y = pad.right_y, "stand-in mouse look");
            }
            pad
        };
        self.update(devices, FALLBACK, Some(Value::Pad(pad)), now(), &mut Vec::new());
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                functions: AtomicPtr::new(READING.0.as_ptr().cast_mut()),
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

/// The virtual key of a scripted key name: a letter, a digit, or `Enter`,
/// `Esc`, `Tab`, `Back`, `Up`, `Down`, `Left`, `Right`.
fn key_named(key: &str) -> Option<u8> {
    Some(match key.trim() {
        "Enter" => 0x0D,
        "Esc" => 0x1B,
        "Tab" => 0x09,
        "Back" => 0x08,
        "Up" => 0x26,
        "Down" => 0x28,
        "Left" => 0x25,
        "Right" => 0x27,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => k.as_bytes()[0].to_ascii_uppercase(),
        _ => return None,
    })
}

/// How long a scripted key is held.
const HELD: Duration = Duration::from_millis(200);

/// Debugging aid: `BAREMETAL_KEYS=<seconds>:<key>,...` holds each key for
/// 0.2 s that long after input starts, with or without focus. A key is a
/// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
/// `Left`, `Right` (the stand-in pad's table maps them to buttons).
/// `BAREMETAL_KEYS_FILE=<path>` adds live keys for a headless run: each line
/// appended to that file while the game runs (one key name) is held 0.2 s from
/// when the host reads it ([`LiveKeys`]).
fn scripted() -> Vec<u8> {
    static SCRIPT: LazyLock<(Instant, Vec<(Duration, u8)>)> = LazyLock::new(|| {
        let list = baremetal_core::switches::KEYS.var().unwrap_or_default();
        let keys = list.split(',').filter_map(|entry| {
            let (at, key) = entry.split_once(':')?;
            Some((Duration::try_from_secs_f64(at.trim().parse().ok()?).ok()?, key_named(key)?))
        });
        (Instant::now(), keys.collect())
    });
    static LIVE: LazyLock<Option<std::sync::Mutex<LiveKeys>>> = LazyLock::new(|| {
        baremetal_core::switches::KEYS_FILE.var_os().map(|p| std::sync::Mutex::new(LiveKeys::new(p.into())))
    });
    let (start, keys) = &*SCRIPT;
    let now = start.elapsed();
    let mut held: Vec<u8> = keys.iter().filter(|&&(at, _)| (at..at + HELD).contains(&now)).map(|&(_, vk)| vk).collect();
    if let Some(live) = &*LIVE {
        held.extend(live.lock().unwrap_or_else(|e| e.into_inner()).held(Instant::now()));
    }
    held
}

/// `BAREMETAL_KEYS_FILE`: keys appended to a file while the game runs. The file
/// is read from where the last read stopped, at most every 100 ms; each new
/// complete line naming a key ([`key_named`]) is held for [`HELD`] from then.
/// Lines already in the file when the run starts are skipped, so one file can
/// serve several runs.
struct LiveKeys {
    path: std::path::PathBuf,
    read: u64,
    checked: Option<Instant>,
    pressed: Vec<(Instant, u8)>,
}

impl LiveKeys {
    fn new(path: std::path::PathBuf) -> Self {
        let read = std::fs::metadata(&path).map_or(0, |m| m.len());
        LiveKeys { path, read, checked: None, pressed: Vec::new() }
    }

    /// The keys held at `now`, after reading lines appended since the last read.
    fn held(&mut self, now: Instant) -> Vec<u8> {
        if self.checked.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(100)) {
            self.checked = Some(now);
            self.poll(now);
        }
        self.pressed.retain(|&(until, _)| until > now);
        self.pressed.iter().map(|&(_, vk)| vk).collect()
    }

    fn poll(&mut self, now: Instant) {
        use std::io::{Read, Seek, SeekFrom};
        let Ok(mut file) = std::fs::File::open(&self.path) else { return };
        let len = file.metadata().map_or(0, |m| m.len());
        if len < self.read {
            // Truncated or replaced: start over from its start.
            self.read = 0;
        }
        if len == self.read || file.seek(SeekFrom::Start(self.read)).is_err() {
            return;
        }
        let mut text = String::new();
        if file.take(len - self.read).read_to_string(&mut text).is_err() {
            return;
        }
        // Only complete lines; a line still being written is read next time.
        let Some(end) = text.rfind('\n') else { return };
        self.read += end as u64 + 1;
        for line in text[..end].lines() {
            match key_named(line) {
                Some(vk) => {
                    tracing::info!(key = line.trim(), "live key (BAREMETAL_KEYS_FILE)");
                    self.pressed.push((now + HELD, vk));
                }
                None if !line.trim().is_empty() => tracing::warn!(line, "BAREMETAL_KEYS_FILE: not a key name"),
                None => {}
            }
        }
    }
}

/// Snapshot of a connected macOS `GCExtendedGamepad` (Xbox, DualSense, or MFi),
/// mapped into `GameInput`'s Xbox button layout and analog axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ControllerSnapshot {
    pub a: bool,
    pub b: bool,
    pub x: bool,
    pub y: bool,
    pub up: bool,
    pub down: bool,
    pub left: bool,
    pub right: bool,
    pub left_shoulder: bool,
    pub right_shoulder: bool,
    pub left_stick: bool,
    pub right_stick: bool,
    pub menu: bool,
    pub view: bool,
    /// The touchpad click of a PlayStation pad (DualShock 4, DualSense).
    /// It drives View too, next to Share (`view`): on PlayStation titles the
    /// touchpad is the usual back or map button, and Share is awkward to reach.
    pub touchpad: bool,
    /// Analog triggers, 0.0 to 1.0.
    pub left_trigger: f32,
    pub right_trigger: f32,
    /// Analog sticks, -1.0 to 1.0 (up positive).
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

fn pad_from_snapshot(s: ControllerSnapshot) -> PadState {
    let mut buttons = 0u32;
    for (on, bit) in [
        (s.menu, MENU),
        (s.view || s.touchpad, VIEW),
        (s.a, A),
        (s.b, B),
        (s.x, X),
        (s.y, Y),
        (s.up, UP),
        (s.down, DOWN),
        (s.left, LEFT),
        (s.right, RIGHT),
        (s.left_shoulder, LEFT_SHOULDER),
        (s.right_shoulder, RIGHT_SHOULDER),
        (s.left_stick, LEFT_STICK),
        (s.right_stick, RIGHT_STICK),
    ] {
        if on {
            buttons |= bit;
        }
    }
    let finite = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
    PadState {
        buttons,
        left_trigger: finite(s.left_trigger, 0.0, 1.0),
        right_trigger: finite(s.right_trigger, 0.0, 1.0),
        left_x: finite(s.left_x, -1.0, 1.0),
        left_y: finite(s.left_y, -1.0, 1.0),
        right_x: finite(s.right_x, -1.0, 1.0),
        right_y: finite(s.right_y, -1.0, 1.0),
    }
}

/// Live physical controller state on macOS, updated by the window's event loop.
static LIVE_PAD: Mutex<PadState> = Mutex::new(PadState {
    buttons: 0,
    left_trigger: 0.0,
    right_trigger: 0.0,
    left_x: 0.0,
    left_y: 0.0,
    right_x: 0.0,
    right_y: 0.0,
});

/// Updates the live macOS controller state from a `GCExtendedGamepad` snapshot.
pub fn set_live_pad(snapshot: ControllerSnapshot) {
    *lock(&LIVE_PAD) = pad_from_snapshot(snapshot);
}

/// Clears the live macOS controller state (on disconnect or window focus loss).
pub fn release_live_pad() {
    *lock(&LIVE_PAD) = PadState::default();
}

/// A real controller takes priority above idle stick and trigger noise.
fn live_pad_active() -> bool {
    let pad = lock(&LIVE_PAD);
    pad.buttons != 0
        || pad.left_trigger.max(pad.right_trigger) > 0.02
        || pad.left_x.hypot(pad.left_y).max(pad.right_x.hypot(pad.right_y)) > 0.1
}

/// Stand-in pad state: on macOS, merges any live physical `GCController` pad
/// with the keyboard and `BAREMETAL_KEYS`; on Windows, keyboard fallback only.
/// The controller's sticks go through the dead zone first (`BAREMETAL_STICK_DEADZONE`).
fn stand_in_pad(keys: &[KeyState], slow: &slow::Slow) -> PadState {
    let kb = fallback(keys);
    {
        merge_pad(slow.dead_zone_pad(*lock(&LIVE_PAD)), kb)
    }
}

/// Keys held down in the host window (macOS), kept by its event loop.
static LIVE: Mutex<std::collections::BTreeSet<u8>> = Mutex::new(std::collections::BTreeSet::new());

/// A key went down or up in the host window; `vk` is a Windows virtual key.
pub fn set_live_key(vk: u8, down: bool) {
    let mut live = lock(&LIVE);
    if down {
        live.insert(vk);
    } else {
        live.remove(&vk);
    }
}

/// The window lost focus: no key is held any more.
pub fn release_live_keys() {
    lock(&LIVE).clear();
}

/// Whether virtual key `vk` is currently held in the live macOS key set.
pub fn is_live_key_down(vk: u8) -> bool {
    lock(&LIVE).contains(&vk)
}

/// The mouse in the host window (macOS), kept by its event loop.
struct LiveMouse {
    raw: MouseState,
    look: mouse_look::MouseLook,
}
static LIVE_MOUSE: Mutex<LiveMouse> = Mutex::new(LiveMouse {
    raw: MouseState {
        buttons: 0,
        positions: RELATIVE_POSITION,
        x: 0,
        y: 0,
        absolute_x: 0,
        absolute_y: 0,
        wheel_x: 0,
        wheel_y: 0,
    },
    look: mouse_look::MouseLook::new(),
});

/// A mouse button went down or up in the host window. `button` is AppKit's number: 0 left,
/// 1 right, 2 middle, 3 and 4 the side buttons; others are ignored.
pub fn set_live_mouse_button(button: i64, down: bool) {
    let bit = match button {
        0 => MOUSE_LEFT,
        1 => MOUSE_RIGHT,
        2 => MOUSE_MIDDLE,
        3 => MOUSE_BUTTON4,
        4 => MOUSE_BUTTON5,
        _ => return,
    };
    let mut mouse = lock(&LIVE_MOUSE);
    if down {
        mouse.raw.buttons |= bit;
        if mouse_look_on() {
            mouse.look.press(bit);
        }
    } else {
        mouse.raw.buttons &= !bit;
    }
}

/// The mouse moved by (`dx`, `dy`) in the host window; down is positive, as in Windows.
pub fn add_live_mouse_motion(dx: f64, dy: f64) {
    let mut mouse = lock(&LIVE_MOUSE);
    mouse.raw.x = mouse.raw.x.saturating_add(dx.round() as i64);
    mouse.raw.y = mouse.raw.y.saturating_add(dy.round() as i64);
    if mouse_look_on() {
        mouse.look.motion(dx, dy);
    }
}

/// The wheel turned by (`dx`, `dy`) notches in the host window. A notch counts 120, the
/// Windows wheel step.
pub fn add_live_mouse_wheel(dx: f64, dy: f64, momentum: bool) {
    let mut mouse = lock(&LIVE_MOUSE);
    mouse.raw.wheel_x = mouse.raw.wheel_x.saturating_add((dx * 120.0).round() as i64);
    mouse.raw.wheel_y = mouse.raw.wheel_y.saturating_add((dy * 120.0).round() as i64);
    if !momentum && mouse_look_on() {
        mouse.look.scroll(dy);
    }
}

/// The window lost focus or let go of the mouse: no button is held. The totals stay.
pub fn release_live_mouse() {
    let mut mouse = lock(&LIVE_MOUSE);
    mouse.raw.buttons = 0;
    mouse.look.clear();
}

/// The mouse readings are on (`BAREMETAL_MOUSE`), read once.
pub fn mouse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        baremetal_core::switches::MOUSE
            .var()
            .is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Mouse input mapped to the stand-in pad, if its device is enabled.
pub fn mouse_look_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        baremetal_core::switches::MOUSE_LOOK.on()
            && baremetal_core::switches::MOUSE.var().as_deref() != Ok("only")
    })
}

fn mouse_sensitivity() -> f64 {
    let switch = baremetal_core::switches::MOUSE_LOOK_SENSITIVITY;
    switch
        .var()
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or_else(|| switch.default.parse().expect("default mouse sensitivity"))
}

/// PS/2 Set-1 scan code (with `0xE000` extended prefix, matching Windows
/// `MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX)`) for standard virtual keys.
fn vk_to_scan_code(vk: u8) -> u32 {
    match vk {
        0x1B => 0x01, // Esc
        b'1' => 0x02,
        b'2' => 0x03,
        b'3' => 0x04,
        b'4' => 0x05,
        b'5' => 0x06,
        b'6' => 0x07,
        b'7' => 0x08,
        b'8' => 0x09,
        b'9' => 0x0A,
        b'0' => 0x0B,
        0xBD => 0x0C, // -
        0xBB => 0x0D, // =
        0x08 => 0x0E, // Backspace
        0x09 => 0x0F, // Tab
        b'Q' => 0x10,
        b'W' => 0x11,
        b'E' => 0x12,
        b'R' => 0x13,
        b'T' => 0x14,
        b'Y' => 0x15,
        b'U' => 0x16,
        b'I' => 0x17,
        b'O' => 0x18,
        b'P' => 0x19,
        0xDB => 0x1A, // [
        0xDD => 0x1B, // ]
        0x0D => 0x1C, // Enter
        0xA2 => 0x1D, // Left Ctrl
        b'A' => 0x1E,
        b'S' => 0x1F,
        b'D' => 0x20,
        b'F' => 0x21,
        b'G' => 0x22,
        b'H' => 0x23,
        b'J' => 0x24,
        b'K' => 0x25,
        b'L' => 0x26,
        0xBA => 0x27, // ;
        0xDE => 0x28, // '
        0xC0 => 0x29, // `
        0xA0 => 0x2A, // Left Shift
        0xDC => 0x2B, // \
        b'Z' => 0x2C,
        b'X' => 0x2D,
        b'C' => 0x2E,
        b'V' => 0x2F,
        b'B' => 0x30,
        b'N' => 0x31,
        b'M' => 0x32,
        0xBC => 0x33, // ,
        0xBE => 0x34, // .
        0xBF => 0x35, // /
        0xA1 => 0x36, // Right Shift
        0xA4 => 0x38, // Left Alt
        0x20 => 0x39, // Space
        0x70 => 0x3B, // F1
        0x71 => 0x3C, // F2
        0x72 => 0x3D, // F3
        0x73 => 0x3E, // F4
        0x74 => 0x3F, // F5
        0x75 => 0x40, // F6
        0x76 => 0x41, // F7
        0x77 => 0x42, // F8
        0x78 => 0x43, // F9
        0x79 => 0x44, // F10
        0x7A => 0x57, // F11
        0x7B => 0x58, // F12
        0xA3 => 0xE01D, // Right Ctrl
        0xA5 => 0xE038, // Right Alt
        0x24 => 0xE047, // Home
        0x26 => 0xE048, // Up
        0x21 => 0xE049, // Page Up
        0x25 => 0xE04B, // Left
        0x27 => 0xE04D, // Right
        0x23 => 0xE04F, // End
        0x28 => 0xE050, // Down
        0x22 => 0xE051, // Page Down
        0x2E => 0xE053, // Delete
        _ => 0,
    }
}

/// `scripted` (`BAREMETAL_KEYS`) and the live keys, OR-ed: each key once.
fn held(mut vks: Vec<u8>) -> Vec<KeyState> {
    vks.extend(lock(&LIVE).iter());
    vks.sort_unstable();
    vks.dedup();
    vks.into_iter()
        .map(|vk| KeyState {
            scan_code: vk_to_scan_code(vk),
            virtual_key: vk,
            ..Default::default()
        })
        .collect()
}

fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        /// The window's live keys and the scripted ones, together.
        fn keys(&mut self) -> Vec<KeyState> {
            held(scripted())
        }
        /// The window's mouse, with `BAREMETAL_MOUSE`.
        fn mouse(&mut self) -> Option<MouseState> {
            mouse_on().then(|| lock(&LIVE_MOUSE).raw)
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    let pc = pc_keymap_on();
    tracing::info!(
        keymap = if pc { "pc" } else { "classic" },
        mouse_look = mouse_look_on(),
        controls = if pc {
            prompts::pc_control_hint_line()
        } else {
            "classic stand-in pad (see README)"
        },
        "GameInputCreate"
    );
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the hub's object is heap allocated and its first word is an
    // `AtomicPtr` table pointer.
    unsafe { out.write(crate::title::expose(&HUB.object, 22, "game input")) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let handed = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(|i| newest(i).map(|r| (i, r.timestamp)))
            .max_by_key(|&(_, timestamp)| timestamp)
            .map(|(i, _)| i)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i).map(|_| i),
        }
    };
    if handed == Some(FALLBACK) && !out.is_null() {
        state.sample_mouse_look(&hub.devices);
    }
    let found = handed.and_then(|i| state.slots[i].history.back());
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    let hr = hand(out, found);
    if hr == S_OK
        && let Some(index) = handed
    {
        state.slow.handed(index, now());
    }
    hr
}

/// The reading after (`forward`) or before `reference`: on `device`, or with
/// none given on any device, in time order (ties by device, then sequence).
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    if state.slots[index]
        .history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    // On one device this order is its sequence order.
    let at = (reference.timestamp, index, reference.sequence);
    let devices = if device.is_null() {
        0..DEVICES
    } else {
        index..index + 1
    };
    let candidates = devices
        .flat_map(|i| {
            let history = &state.slots[i].history;
            history
                .iter()
                .map(move |r| ((r.timestamp, i, r.sequence), r))
        })
        .filter(|(_, r)| r.kind() & kind != 0);
    let found = if forward {
        candidates
            .filter(|(key, _)| *key > at)
            .min_by_key(|(key, _)| *key)
    } else {
        candidates
            .filter(|(key, _)| *key < at)
            .max_by_key(|(key, _)| *key)
    };
    hand(out, found.map(|(_, r)| r))
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let mut state = hub.state();
    let history = &state.slots[index].history;
    let hr = hand(out, history.iter().rev().find(|r| r.timestamp <= time));
    if hr == S_OK {
        state.slow.handed(index, now());
    }
    hr
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// `register_reading` takes a float by value (its slot's signature is not the arm64 host's default).
#[cfg(target_os = "macos")]
pub(crate) fn note_methods() {
    let _ = crate::fn_addr!(register_reading);
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    lock(&device.hub().source).rumble(device.index, speed(low), speed(high));
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) | Value::Mouse(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
extern "system" fn mouse_state(this: *const Reading, out: *mut MouseState) -> bool {
    match &reading(this).value {
        Value::Mouse(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    mouse_state as *const (),       // 0x80
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: crate::fn_addr!(GameInputCreate),
        }],
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use baremetal_loader::Provenance;

    /// `BAREMETAL_KEYS_FILE`: lines in the file before the run are skipped; each
    /// complete line appended later is held 0.2 s from the read that sees it; a
    /// half-written line waits; reads are at most every 100 ms.
    #[test]
    fn live_keys_hold_lines_appended_while_running() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys");
        std::fs::write(&path, "Enter\n").unwrap();
        let mut live = LiveKeys::new(path.clone());
        let t0 = Instant::now();
        assert!(live.held(t0).is_empty(), "a line from before the run");
        let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(b"Down\nnonsense\nEnt").unwrap();
        assert!(live.held(t0 + Duration::from_millis(50)).is_empty(), "read again only after 100 ms");
        let t1 = t0 + Duration::from_millis(100);
        assert_eq!(live.held(t1), [0x28]);
        f.write_all(b"er\n").unwrap();
        let t2 = t1 + Duration::from_millis(150);
        assert_eq!(live.held(t2), [0x28, 0x0D]);
        assert_eq!(live.held(t2 + Duration::from_millis(60)), [0x0D], "Down let go after 0.2 s");
        assert!(live.held(t2 + Duration::from_millis(400)).is_empty());
        assert_eq!(key_named(" q "), Some(b'Q'));
        assert_eq!(key_named("Escape"), None);
    }
    use baremetal_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: Option<MouseState>,
        scripted: Vec<KeyState>,
        rumble: Vec<(usize, u16, u16)>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn mouse(&mut self) -> Option<MouseState> {
            self.0.lock().unwrap().mouse
        }
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().scripted.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))));
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    trait Exposed {
        fn functions(&self) -> *const *const ();
    }
    impl Exposed for Object {
        fn functions(&self) -> *const *const () {
            Object::functions(self)
        }
    }
    impl Exposed for Device {
        fn functions(&self) -> *const *const () {
            Device::functions(self)
        }
    }
    impl Exposed for Reading {
        fn functions(&self) -> *const *const () {
            Reading::functions(self)
        }
    }

    fn slot<F: Copy, T: Exposed>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects are live and their table has the slot.
        let f = unsafe { *(*object).functions().add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    /// `BAREMETAL_INPUT_LATCH`, end to end: a tap between two readings is seen
    /// once, and a held button in every reading while it is held (after
    /// halfwave50/VIctory-macOS-halfwave50 52e0325).
    #[test]
    fn latch_shows_a_tap_between_readings_once_and_held_buttons_while_held() {
        let (hub, host) = fake();
        let set = |buttons| {
            host.lock().unwrap().pads[1] = Some(PadState {
                buttons,
                left_x: 0.1,
                ..Default::default()
            })
        };
        let read = || {
            let r = current(hub, GAMEPAD_KIND, 1).unwrap();
            let buttons = pad(r).buttons;
            release(r);
            buttons
        };
        let tap = || {
            set(A);
            hub.poll();
            set(0);
            hub.poll();
        };
        set(0);
        hub.poll();
        // Off (the default): the title never sees a tap between two readings.
        tap();
        assert_eq!(read(), 0);

        hub.state().slow = slow::latch_for_tests(0);
        hub.poll();
        assert_eq!(read(), 0);
        tap();
        assert_eq!(read(), A, "the tap");
        hub.poll();
        assert_eq!(read(), 0, "once");
        hub.poll();
        assert_eq!(read(), 0);

        // Held across readings: down in each, up in the first after release.
        set(B);
        for _ in 0..3 {
            hub.poll();
            assert_eq!(read(), B);
        }
        set(0);
        hub.poll();
        assert_eq!(read(), 0);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn with_no_device_readings_are_walked_across_devices_in_time_order() {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let any = |hub: &Hub, offset, from, kind| {
            let mut out = std::ptr::null();
            let walk = slot::<Walk, _>(&hub.object, offset);
            result(
                walk(&hub.object, from, kind, std::ptr::null(), &mut out),
                out,
            )
        };
        let both = GAMEPAD_KIND | KEYBOARD_KIND;
        let tick = || std::thread::sleep(Duration::from_millis(2));
        let (hub, host) = fake();
        // The first poll: the stand-in pad and the keyboard, at one time.
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let no_keys = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1] = Some(PadState::default());
        hub.poll();
        let pad_a = current(hub, GAMEPAD_KIND, 1).unwrap();
        tick();
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll();
        let w = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let pad_b = current(hub, GAMEPAD_KIND, 1).unwrap();

        let order = [stand_in, no_keys, pad_a, w, pad_b];
        for pair in order.windows(2) {
            assert_eq!(any(hub, 0x28, pair[0], both), Ok(pair[1]));
            assert_eq!(any(hub, 0x30, pair[1], both), Ok(pair[0]));
        }
        assert_eq!(any(hub, 0x30, stand_in, both), Err(READING_NOT_FOUND));
        assert_eq!(any(hub, 0x28, pad_b, both), Err(READING_NOT_FOUND));
        // Only gamepads: the keyboard's readings are skipped.
        assert_eq!(any(hub, 0x28, stand_in, GAMEPAD_KIND), Ok(pad_a));
        assert_eq!(any(hub, 0x28, pad_a, GAMEPAD_KIND), Ok(pad_b));
        assert_eq!(any(hub, 0x30, pad_a, GAMEPAD_KIND), Ok(stand_in));
        // Naming the device keeps the walk on it.
        assert_eq!(walk(hub, 0x30, pad_a), Err(READING_NOT_FOUND));
        for r in order {
            release(r);
        }
    }

    static LIVE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn mouse_look_waits_for_a_stand_in_read_and_yields_to_a_live_controller() {
        let _guard = lock(&LIVE_TEST_LOCK);
        release_live_pad();
        release_live_mouse();
        let (hub, host) = fake();
        hub.state().mouse_sensitivity = Some(0.125);
        lock(&host).keys = vec![key(b'W')];
        hub.poll();
        lock(&LIVE_MOUSE).look.motion(1.0, -2.0);
        hub.poll();
        let keyboard = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        release(keyboard);
        assert_eq!(
            current_reading(&hub.object, GAMEPAD_KIND, &hub.devices[FALLBACK], std::ptr::null_mut()),
            E_INVALIDARG
        );
        lock(&LIVE_MOUSE).look.motion(3.0, 0.0);
        hub.poll();

        let read = || {
            let reading = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
            let pad = pad(reading);
            release(reading);
            pad
        };
        let moved = read();
        assert_eq!((moved.left_y, moved.right_x, moved.right_y), (1.0, 0.5, 0.25));
        let centered = read();
        assert_eq!((centered.left_y, centered.right_x, centered.right_y), (1.0, 0.0, 0.0));

        lock(&LIVE_MOUSE).look.motion(40.0, 0.0);
        set_live_pad(ControllerSnapshot { right_x: -0.4, ..Default::default() });
        hub.poll();
        assert_eq!(read().right_x, -0.4);
        release_live_pad();
        hub.poll();
        assert_eq!(read().right_x, 0.0);

        lock(&LIVE_MOUSE).look.motion(10.0, 0.0);
        release_live_mouse();
        assert_eq!(read().right_x, 0.0);
    }

    #[test]
    fn live_keys_drive_the_pad_while_held_and_merge_with_scripted() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        release_live_keys();
        release_live_pad();
        // WinMac PC: Shift=L3, Space=A, F=Y, Ctrl=B, Tab=LB, Q=RB, Esc=Menu.
        let pad = fallback_with(&held(vec![0xA0, 0x20, b'F', 0xA2, 0x09, b'Q', 0x1B]), true);
        assert_eq!(
            pad.buttons,
            A | Y | B | LEFT_SHOULDER | RIGHT_SHOULDER | LEFT_STICK | MENU
        );
        assert_eq!(keymap_from_env(Some("pc")), Keymap::Pc);
        assert_eq!(keymap_from_env(Some("PC")), Keymap::Pc);
        assert_eq!(keymap_from_env(None), Keymap::Pc);
        assert_eq!(keymap_from_env(Some("classic")), Keymap::Classic);
        assert_eq!(keymap_from_env(Some("CLASSIC")), Keymap::Classic);
        let pad_of = |scripted: Vec<u8>| fallback(&held(scripted));
        set_live_key(b'W', true);
        set_live_key(0x20, true); // Space -> A
        set_live_key(0x1B, true); // Esc -> MENU
        set_live_key(0x09, true); // Tab -> LEFT_SHOULDER
        set_live_key(0x27, true); // Right -> RIGHT
        set_live_key(0x01, true); // LMB -> RT
        // Enter from the script is also A; live Space (A), Esc (Menu), Tab (LB), Right, LMB (RT).
        let pad = pad_of(vec![0x0D]);
        assert_eq!(pad.buttons, A | MENU | LEFT_SHOULDER | RIGHT);
        assert_eq!((pad.left_y, pad.right_trigger, pad.left_trigger), (1.0, 1.0, 0.0));
        set_live_key(b'S', true); // W and S cancel
        assert_eq!(pad_of(vec![]).left_y, 0.0);
        set_live_key(0x20, false);
        set_live_key(b'S', false);
        assert_eq!(pad_of(vec![]).buttons, MENU | LEFT_SHOULDER | RIGHT);
        release_live_keys();
        assert_eq!(
            pad_of(vec![b'X']),
            PadState {
                buttons: LEFT_STICK | RIGHT_STICK,
                ..Default::default()
            }
        );
    }

    #[test]
    fn live_keys_report_ps2_scan_codes_through_hub_readings() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        release_live_keys();
        release_live_pad();
        let hub = Hub::new(host());
        hub.poll();

        set_live_key(0x0D, true); // Enter -> A
        set_live_key(b'W', true); // Left stick up
        set_live_key(0x26, true); // Up arrow (extended)
        set_live_key(0xA0, true); // Left Shift -> L3
        hub.poll();

        let kr = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let Value::Keys(ref ks) = reading(kr).value else {
            panic!("expected keyboard reading");
        };
        assert!(ks.iter().any(|k| k.virtual_key == 0x0D && k.scan_code == 0x1C));
        assert!(ks.iter().any(|k| k.virtual_key == b'W' && k.scan_code == 0x11));
        assert!(ks.iter().any(|k| k.virtual_key == 0x26 && k.scan_code == 0xE048));
        assert!(ks.iter().any(|k| k.virtual_key == 0xA0 && k.scan_code == 0x2A));
        release(kr);

        let pr = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let ps = pad(pr);
        assert_eq!(ps.buttons, A | UP | LEFT_STICK);
        assert_eq!(ps.left_y, 1.0);
        release(pr);

        release_live_keys();
        hub.poll();
        let pr2 = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(pr2), PadState::default());
        release(pr2);
    }

    #[test]
    fn controller_snapshot_maps_all_buttons_and_analog_axes() {
        let snap = ControllerSnapshot {
            a: true,
            b: true,
            x: true,
            y: true,
            up: true,
            down: false,
            left: true,
            right: false,
            left_shoulder: true,
            right_shoulder: true,
            left_stick: true,
            right_stick: true,
            menu: true,
            view: true,
            touchpad: false,
            left_trigger: 0.35,
            right_trigger: 1.5, // clamped to 1.0
            left_x: -0.6,
            left_y: 0.75,
            right_x: 2.0,     // clamped to 1.0
            right_y: f32::NAN, // sanitized to 0.0
        };
        assert_eq!(
            pad_from_snapshot(snap),
            PadState {
                buttons: MENU
                    | VIEW
                    | A
                    | B
                    | X
                    | Y
                    | UP
                    | LEFT
                    | LEFT_SHOULDER
                    | RIGHT_SHOULDER
                    | LEFT_STICK
                    | RIGHT_STICK,
                left_trigger: 0.35,
                right_trigger: 1.0,
                left_x: -0.6,
                left_y: 0.75,
                right_x: 1.0,
                right_y: 0.0,
            }
        );
    }

    /// A DualShock 4 (or DualSense) touchpad click is View, as Share is; with
    /// neither pressed, View stays up.
    #[test]
    fn playstation_touchpad_click_is_view() {
        let touch = ControllerSnapshot {
            touchpad: true,
            ..Default::default()
        };
        assert_eq!(pad_from_snapshot(touch).buttons, VIEW);
        let share = ControllerSnapshot {
            view: true,
            ..Default::default()
        };
        assert_eq!(pad_from_snapshot(share).buttons, VIEW);
        let both = ControllerSnapshot {
            view: true,
            touchpad: true,
            a: true,
            ..Default::default()
        };
        assert_eq!(pad_from_snapshot(both).buttons, VIEW | A);
        assert_eq!(pad_from_snapshot(ControllerSnapshot::default()).buttons, 0);
    }

    /// `BAREMETAL_STICK_DEADZONE` reaches the macOS controller, the one host pad this port has.
    #[test]
    fn live_controller_stick_inside_the_dead_zone_reads_centred() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        release_live_keys();
        release_live_pad();
        let hub = Hub::new(host());
        hub.state().slow = slow::dead_zone_for_tests(0.25);
        set_live_pad(ControllerSnapshot {
            left_x: 0.2,
            right_y: -1.0,
            ..Default::default()
        });
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let p = pad(r);
        release(r);
        release_live_pad();
        assert_eq!((p.left_x, p.left_y), (0.0, 0.0));
        assert_eq!(p.right_y, -1.0);
    }

    #[test]
    fn live_controller_merges_with_keyboard_and_clears_on_release() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        release_live_keys();
        release_live_pad();
        let hub = Hub::new(host());
        hub.poll();

        // Analog DualSense/Xbox input combined with a keyboard key (Enter -> A).
        set_live_pad(ControllerSnapshot {
            x: true,
            left_trigger: 0.4,
            left_x: -0.5,
            right_y: 0.8,
            ..Default::default()
        });
        set_live_key(0x0D, true);
        hub.poll();

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A | X,
                left_trigger: 0.4,
                right_trigger: 0.0,
                left_x: -0.5,
                left_y: 0.0,
                right_x: 0.0,
                right_y: 0.8,
            }
        );
        release(r);

        // Disconnect / focus loss clears controller state cleanly while keeping keyboard separate.
        release_live_pad();
        hub.poll();
        let r2 = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r2),
            PadState {
                buttons: A,
                ..Default::default()
            }
        );
        release(r2);

        release_live_keys();
        hub.poll();
        let r3 = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r3), PadState::default());
        release(r3);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        // On macOS the stand-in pad also carries the live controller, which
        // `live_controller_merges_with_keyboard_and_clears_on_release` sets.
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(0x01)];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister =
                slot::<extern "system" fn(This, u64, u64) -> bool, _>(context.cast::<Object>(), 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(
                &hub.object,
                std::ptr::null(),
                GAMEPAD_KIND,
                1,
                0,
                context,
                Some(slow),
                &mut token
            ),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(
            !unregister(&hub.object, token, 5000),
            "times out while it runs"
        );
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    #[test]
    fn scripted_keys_merge_into_connected_host_pad() {
        let (hub, host) = fake();
        let physical = PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        };
        {
            let mut h = host.lock().unwrap();
            h.pads[1] = Some(physical);
            h.scripted = vec![key(0x0D), key(b'W'), key(b'C')];
        }
        hub.poll();

        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: B | A,
                left_x: -0.5,
                left_y: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(r), physical);
        release(r);
    }

    fn mouse(reading: *const Reading) -> Option<MouseState> {
        let mut state = MouseState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut MouseState) -> bool, _>(reading, 0x80);
        get(reading, &mut state).then_some(state)
    }

    fn moved(x: i64, y: i64) -> MouseState {
        MouseState {
            positions: RELATIVE_POSITION,
            x,
            y,
            ..Default::default()
        }
    }

    #[test]
    fn there_is_no_mouse_unless_the_host_has_one() {
        let (hub, _host) = fake();
        let log = Log::default();
        register(hub, MOUSE_KIND, 2, &log);
        assert!(log.lock().unwrap().is_empty());
        assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));
        assert_eq!(current(hub, MOUSE_KIND, FALLBACK), Err(READING_NOT_FOUND));
    }

    #[test]
    fn a_mouse_is_a_device_with_readings_of_its_own() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, MOUSE_KIND, 2, &log);
        host.lock().unwrap().mouse = Some(moved(0, 0));
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(MOUSE, STATUS_CONNECTED, 0)]);
        let first = current(hub, MOUSE_KIND, MOUSE).unwrap();
        assert_eq!(reading(first).kind(), MOUSE_KIND);
        assert_eq!(mouse(first), Some(moved(0, 0)));
        // Totals and buttons come through as the host gives them.
        let state = MouseState {
            buttons: MOUSE_LEFT | MOUSE_BUTTON5,
            wheel_y: 120,
            ..moved(-7, 12)
        };
        host.lock().unwrap().mouse = Some(state);
        hub.poll();
        let second = current(hub, MOUSE_KIND, MOUSE).unwrap();
        assert_eq!(mouse(second), Some(state));
        assert_eq!(reading(second).sequence, reading(first).sequence + 1);
        // The same state again is no new reading.
        hub.poll();
        let third = current(hub, MOUSE_KIND, MOUSE).unwrap();
        assert_eq!(reading(third).sequence, reading(second).sequence);
        // Other kinds and other devices do not give mouse state.
        assert_eq!(mouse(current(hub, KEYBOARD_KIND, KEYBOARD).unwrap()), None);
        assert_eq!(mouse(current(hub, GAMEPAD_KIND, FALLBACK).unwrap()), None);
        assert_eq!(current(hub, GAMEPAD_KIND, MOUSE), Err(READING_NOT_FOUND));
        for r in [first, second, third] {
            release(r);
        }
    }

    #[test]
    fn a_mouse_that_goes_away_disconnects() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, MOUSE_KIND, 2, &log);
        host.lock().unwrap().mouse = Some(moved(1, 1));
        hub.poll();
        host.lock().unwrap().mouse = None;
        hub.poll();
        assert_eq!(
            *log.lock().unwrap(),
            [(MOUSE, STATUS_CONNECTED, 0), (MOUSE, 0, STATUS_CONNECTED)]
        );
        assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));
    }

    #[test]
    fn a_registration_for_keyboards_does_not_see_the_mouse() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        host.lock().unwrap().mouse = Some(moved(0, 0));
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);
    }

    #[test]
    fn without_the_stand_in_pad_the_title_has_only_the_keyboard() {
        let (hub, host) = fake();
        hub.state().stand_in = false;
        host.lock().unwrap().keys = vec![KeyState {
            virtual_key: b'W',
            ..Default::default()
        }];
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, FALLBACK), Err(DEVICE_DISCONNECTED));
        let keys = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        assert_eq!(reading(keys).kind(), KEYBOARD_KIND);
        release(keys);
        // A real pad still works.
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        let real = current(hub, GAMEPAD_KIND, 0).unwrap();
        release(real);
    }

    /// `expose_object` swaps each object's table in place, on another thread, by storing through
    /// its first word cast to an `AtomicPtr`: `Object`, `Device` and `Reading` each read the new
    /// table from their field.
    #[test]
    fn a_table_the_bridge_stores_in_the_first_word_is_the_objects() {
        static BRIDGED_OBJECT: Table<22> = Table([std::ptr::null(); 22]);
        static BRIDGED_DEVICE: Table<21> = Table([std::ptr::null(); 21]);
        static BRIDGED_READING: Table<25> = Table([std::ptr::null(); 25]);

        let object = Object {
            functions: AtomicPtr::new(INPUT.0.as_ptr().cast_mut()),
            hub: std::ptr::null(),
        };
        let device = Device::new(0);
        let reading = Reading {
            functions: AtomicPtr::new(READING.0.as_ptr().cast_mut()),
            refs: AtomicU32::new(1),
            device: &raw const device,
            sequence: 1,
            timestamp: 0,
            value: Value::Pad(PadState::default()),
        };

        assert_eq!(object.functions(), INPUT.0.as_ptr());
        assert_eq!(device.functions(), DEVICE.0.as_ptr());
        assert_eq!(reading.functions(), READING.0.as_ptr());

        let object_addr = &raw const object as usize;
        let device_addr = &raw const device as usize;
        let reading_addr = &raw const reading as usize;
        std::thread::spawn(move || {
            // SAFETY: as `expose_object` does: each object's first word is its table pointer,
            // and the spawning thread joins before dropping them.
            unsafe {
                let word = &*(object_addr as *const AtomicPtr<*const ()>);
                assert_eq!(word.load(Ordering::Acquire).cast_const(), INPUT.0.as_ptr());
                word.store(BRIDGED_OBJECT.0.as_ptr().cast_mut(), Ordering::Release);

                let word = &*(device_addr as *const AtomicPtr<*const ()>);
                assert_eq!(word.load(Ordering::Acquire).cast_const(), DEVICE.0.as_ptr());
                word.store(BRIDGED_DEVICE.0.as_ptr().cast_mut(), Ordering::Release);

                let word = &*(reading_addr as *const AtomicPtr<*const ()>);
                assert_eq!(
                    word.load(Ordering::Acquire).cast_const(),
                    READING.0.as_ptr()
                );
                word.store(BRIDGED_READING.0.as_ptr().cast_mut(), Ordering::Release);
            }
        })
        .join()
        .unwrap();

        assert_eq!(object.functions(), BRIDGED_OBJECT.0.as_ptr());
        assert_eq!(device.functions(), BRIDGED_DEVICE.0.as_ptr());
        assert_eq!(reading.functions(), BRIDGED_READING.0.as_ptr());
    }
}
