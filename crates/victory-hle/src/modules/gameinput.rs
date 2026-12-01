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

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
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
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 32;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C. On the macOS host
/// the mouse is the right stick and its buttons the triggers, and a few more
/// keys sit where a PC player looks for them: left Shift A (sprint), R B,
/// G Y (get in), left Control the left stick's click (crouch).
const FALLBACK_BUTTONS: [(u8, u32); 20] = [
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
    (0xA0, A),          // left Shift
    (b'R', B),
    (b'G', Y),
    (0xA2, LEFT_STICK), // left Control
];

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

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Scripted diagnostic keys (`VICTORY_KEYS`), independent of focus.
    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        Vec::new()
    }
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// The mouse as a pad: the right stick from its motion, the triggers
    /// from its buttons (macOS host); none without one.
    fn mouse(&mut self) -> Option<PadState> {
        None
    }
    /// Whether the keyboard (and the mouse) also drive the first host pad,
    /// so both work at once (macOS host); else they drive the stand-in pad
    /// only while no host pad is connected.
    fn keyboard_onto_pads(&self) -> bool {
        false
    }
}

fn fallback(keys: &[KeyState]) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    PadState {
        buttons: FALLBACK_BUTTONS
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: on(b'Z'),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Combines `extra` (from `VICTORY_KEYS`, the keyboard or the mouse) onto
/// `base` (a physical host pad).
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

/// Applies `scripted` keys to the first connected host pad, so `VICTORY_KEYS`
/// works even when an XInput or virtual controller disables `FALLBACK`.
#[cfg(any(test, feature = "diagnostics"))]
fn merge_scripted(pads: &mut [Option<PadState>; PADS], scripted: &[KeyState]) {
    if scripted.is_empty() {
        return;
    }
    let extra = fallback(scripted);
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
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory");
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
    victory_gpu::clock::ticks(1_000_000)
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
            let keys = source.keys();
            let mouse = source.mouse();
            // Keyboard and mouse onto the first host pad too (macOS).
            if source.keyboard_onto_pads()
                && let Some(pad) = pads.iter_mut().flatten().next()
            {
                let mut extra = fallback(&keys);
                if let Some(m) = mouse {
                    extra = merge_pad(extra, m);
                }
                *pad = merge_pad(*pad, extra);
            }
            (pads, keys, mouse)
        };
        let events = self.state().poll(&self.devices, pads, keys, mouse);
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
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: Option<PadState>,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then(|| {
            let mut pad = stand_in_pad(&keys);
            if let Some(m) = mouse {
                pad = merge_pad(pad, m);
            }
            Value::Pad(pad)
        });
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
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

/// Debugging aid: `VICTORY_KEYS=<seconds>:<key>,...` holds each key for
/// 0.2 s that long after input starts, with or without focus. A key is a
/// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
/// `Left`, `Right` (the stand-in pad's table maps them to buttons).
#[cfg(any(not(windows), feature = "diagnostics"))]
fn scripted() -> Vec<u8> {
    static SCRIPT: LazyLock<(Instant, Vec<(Duration, u8)>)> = LazyLock::new(|| {
        let list = std::env::var("VICTORY_KEYS").unwrap_or_default();
        let keys = list.split(',').filter_map(|entry| {
            let (at, key) = entry.split_once(':')?;
            let vk = match key.trim() {
                "Enter" => 0x0D,
                "Esc" => 0x1B,
                "Tab" => 0x09,
                "Back" => 0x08,
                "Up" => 0x26,
                "Down" => 0x28,
                "Left" => 0x25,
                "Right" => 0x27,
                k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                    k.as_bytes()[0].to_ascii_uppercase()
                }
                _ => return None,
            };
            Some((
                Duration::try_from_secs_f64(at.trim().parse().ok()?).ok()?,
                vk,
            ))
        });
        (Instant::now(), keys.collect())
    });
    let (start, keys) = &*SCRIPT;
    let now = start.elapsed();
    keys.iter()
        // Soft: 200ms pulses often missed engagement accept; hold ~0.9s.
        .filter(|&&(at, _)| (at..at + Duration::from_millis(900)).contains(&now))
        .map(|&(_, vk)| vk)
        .collect()
}

/// Snapshot of a connected macOS `GCExtendedGamepad` (Xbox, DualSense, or MFi),
/// mapped into `GameInput`'s Xbox button layout and analog axes.
#[cfg(not(windows))]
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

#[cfg(not(windows))]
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
#[cfg(not(windows))]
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
#[cfg(not(windows))]
pub fn set_live_pad(snapshot: ControllerSnapshot) {
    *lock(&LIVE_PAD) = pad_from_snapshot(snapshot);
}

/// Clears the live macOS controller state (on disconnect or window focus loss).
#[cfg(not(windows))]
pub fn release_live_pad() {
    *lock(&LIVE_PAD) = PadState::default();
}

/// Stand-in pad state: on macOS, merges any live physical `GCController` pad
/// with the keyboard and `VICTORY_KEYS`; on Windows, keyboard fallback only.
fn stand_in_pad(keys: &[KeyState]) -> PadState {
    let kb = fallback(keys);
    #[cfg(not(windows))]
    {
        merge_pad(*lock(&LIVE_PAD), kb)
    }
    #[cfg(windows)]
    {
        kb
    }
}

/// Keys held down in the host window (macOS), kept by its event loop.
#[cfg(not(windows))]
static LIVE: Mutex<std::collections::BTreeSet<u8>> = Mutex::new(std::collections::BTreeSet::new());

/// A key went down or up in the host window; `vk` is a Windows virtual key.
#[cfg(not(windows))]
pub fn set_live_key(vk: u8, down: bool) {
    let mut live = lock(&LIVE);
    if down {
        live.insert(vk);
    } else {
        live.remove(&vk);
    }
}

/// The window lost focus: no key is held any more.
#[cfg(not(windows))]
pub fn release_live_keys() {
    lock(&LIVE).clear();
}

/// Whether virtual key `vk` is currently held in the live macOS key set.
#[cfg(not(windows))]
pub fn is_live_key_down(vk: u8) -> bool {
    lock(&LIVE).contains(&vk)
}

/// PS/2 Set-1 scan code (with `0xE000` extended prefix, matching Windows
/// `MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX)`) for standard virtual keys.
#[cfg(not(windows))]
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

/// `scripted` (`VICTORY_KEYS`) and the live keys, OR-ed: each key once.
#[cfg(not(windows))]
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

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Mac {
        /// The mouse stick, smoothed between polls.
        stick: (f32, f32),
        last: Instant,
    }
    impl Source for Mac {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            mac::PADS.lock().unwrap_or_else(PoisonError::into_inner)[slot].map(|p| PadState {
                buttons: p.buttons,
                left_trigger: p.left_trigger,
                right_trigger: p.right_trigger,
                left_x: p.left_x,
                left_y: p.left_y,
                right_x: p.right_x,
                right_y: p.right_y,
            })
        }
        /// Keys held in our window (with scan codes and characters), and
        /// the scripted and other live ones (`set_live_key`).
        fn keys(&mut self) -> Vec<KeyState> {
            let mut keys: Vec<KeyState> = mac::KEYS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .map(|k| KeyState {
                    scan_code: k.scan_code,
                    code_point: k.code_point,
                    virtual_key: k.virtual_key,
                    dead_key: false,
                })
                .collect();
            for k in held(scripted()) {
                if !keys.iter().any(|h| h.virtual_key == k.virtual_key) {
                    keys.push(k);
                }
            }
            keys
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            if let Some(r) = mac::RUMBLE.lock().unwrap_or_else(PoisonError::into_inner).get_mut(slot) {
                *r = (low, high);
            }
        }
        fn mouse(&mut self) -> Option<PadState> {
            let (dx, dy, buttons, captured) = mac::take_mouse();
            let dt = self.last.elapsed().as_secs_f32().max(0.001);
            self.last = Instant::now();
            if !captured {
                self.stick = (0.0, 0.0);
                return (buttons != 0).then(|| mac::mouse_pad(0.0, 0.0, buttons));
            }
            // Points a second for a full turn of the stick.
            let full = mac::sensitivity();
            let want = ((dx / dt / full).clamp(-1.0, 1.0), (-dy / dt / full).clamp(-1.0, 1.0));
            // Half of the way each poll: motion reads as a steady stick.
            self.stick = (
                self.stick.0 + (want.0 - self.stick.0) * 0.5,
                self.stick.1 + (want.1 - self.stick.1) * 0.5,
            );
            if self.stick.0.abs() < 0.01 && self.stick.1.abs() < 0.01 {
                self.stick = (0.0, 0.0);
            }
            Some(mac::mouse_pad(self.stick.0, self.stick.1, buttons))
        }
        fn keyboard_onto_pads(&self) -> bool {
            true
        }
    }
    Box::new(Mac {
        stick: (0.0, 0.0),
        last: Instant::now(),
    })
}

/// Input of the macOS host, written by the app's main thread (the window's
/// key and mouse events, the Game Controller framework's pads) and read by
/// the poll thread.
#[cfg(not(windows))]
pub mod mac {
    use std::sync::{Mutex, PoisonError};

    use super::{PADS as SLOTS, PadState};

    /// Gamepad buttons (the bits of `Pad::buttons`), as in `GameInput`.
    pub const MENU: u32 = super::MENU;
    pub const VIEW: u32 = super::VIEW;
    pub const A: u32 = super::A;
    pub const B: u32 = super::B;
    pub const X: u32 = super::X;
    pub const Y: u32 = super::Y;
    pub const UP: u32 = super::UP;
    pub const DOWN: u32 = super::DOWN;
    pub const LEFT: u32 = super::LEFT;
    pub const RIGHT: u32 = super::RIGHT;
    pub const LEFT_SHOULDER: u32 = super::LEFT_SHOULDER;
    pub const RIGHT_SHOULDER: u32 = super::RIGHT_SHOULDER;
    pub const LEFT_STICK: u32 = super::LEFT_STICK;
    pub const RIGHT_STICK: u32 = super::RIGHT_STICK;

    /// A pad as the app reads it: buttons (the bits above), triggers 0 to
    /// 1, sticks -1 to 1 (up positive).
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Pad {
        pub buttons: u32,
        pub left_trigger: f32,
        pub right_trigger: f32,
        pub left_x: f32,
        pub left_y: f32,
        pub right_x: f32,
        pub right_y: f32,
    }

    /// A key held down: Windows virtual key, set-1 scan code (0xE0xx when
    /// extended), character.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Key {
        pub virtual_key: u8,
        pub scan_code: u32,
        pub code_point: u32,
    }

    pub(super) static PADS: Mutex<[Option<Pad>; SLOTS]> = Mutex::new([None; SLOTS]);
    pub(super) static KEYS: Mutex<Vec<Key>> = Mutex::new(Vec::new());
    /// Wanted motor speeds per slot (low, high), for the app to play.
    pub(super) static RUMBLE: Mutex<[(u16, u16); SLOTS]> = Mutex::new([(0, 0); SLOTS]);
    /// Motion since the last poll (points, down positive), buttons held
    /// (bit 0 left, 1 right, 2 middle), whether the mouse is captured.
    static MOUSE: Mutex<(f32, f32, u8, bool)> = Mutex::new((0.0, 0.0, 0, false));

    /// Pad `slot` (0 to 3) is `pad`, or gone.
    pub fn set_pad(slot: usize, pad: Option<Pad>) {
        if let Some(p) = PADS.lock().unwrap_or_else(PoisonError::into_inner).get_mut(slot) {
            *p = pad;
        }
    }

    /// The motor speeds the title asked of pad `slot`.
    pub fn rumble(slot: usize) -> (u16, u16) {
        RUMBLE.lock().unwrap_or_else(PoisonError::into_inner).get(slot).copied().unwrap_or_default()
    }

    /// A key went down or up.
    pub fn key(key: Key, down: bool) {
        let mut keys = KEYS.lock().unwrap_or_else(PoisonError::into_inner);
        keys.retain(|k| k.virtual_key != key.virtual_key);
        if down {
            keys.push(key);
        }
    }

    /// Every key up (the window lost focus).
    pub fn release_all() {
        KEYS.lock().unwrap_or_else(PoisonError::into_inner).clear();
        let mut m = MOUSE.lock().unwrap_or_else(PoisonError::into_inner);
        *m = (0.0, 0.0, 0, false);
    }

    /// The mouse moved by (dx, dy) points (down positive).
    pub fn mouse_moved(dx: f64, dy: f64) {
        let mut m = MOUSE.lock().unwrap_or_else(PoisonError::into_inner);
        m.0 += dx as f32;
        m.1 += dy as f32;
    }

    /// Mouse button `button` (0 left, 1 right, 2 middle) went down or up.
    pub fn mouse_button(button: u8, down: bool) {
        let mut m = MOUSE.lock().unwrap_or_else(PoisonError::into_inner);
        if down {
            m.2 |= 1 << button;
        } else {
            m.2 &= !(1 << button);
        }
    }

    /// Whether mouse motion turns the right stick (the app hides and holds
    /// the pointer then).
    pub fn set_captured(captured: bool) {
        MOUSE.lock().unwrap_or_else(PoisonError::into_inner).3 = captured;
    }

    pub(super) fn take_mouse() -> (f32, f32, u8, bool) {
        let mut m = MOUSE.lock().unwrap_or_else(PoisonError::into_inner);
        let out = *m;
        m.0 = 0.0;
        m.1 = 0.0;
        out
    }

    /// Mouse speed (points a second) for a full stick (`VICTORY_MOUSE_SPEED`, 1500).
    pub(super) fn sensitivity() -> f32 {
        static S: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
            std::env::var("VICTORY_MOUSE_SPEED").ok().and_then(|v| v.parse().ok()).filter(|&v: &f32| v > 0.0).unwrap_or(1500.0)
        });
        *S
    }

    /// The mouse as a pad: right stick, right button aims (left trigger),
    /// left button fires (right trigger), middle clicks the right stick.
    pub(super) fn mouse_pad(x: f32, y: f32, buttons: u8) -> PadState {
        PadState {
            buttons: if buttons & 4 != 0 { RIGHT_STICK } else { 0 },
            left_trigger: if buttons & 2 != 0 { 1.0 } else { 0.0 },
            right_trigger: if buttons & 1 != 0 { 1.0 } else { 0.0 },
            right_x: x,
            right_y: y,
            ..Default::default()
        }
    }
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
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
    let state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    hand(out, found)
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
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; Grand Theft Auto VI registers none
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
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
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
// diagnostics builds; Grand Theft Auto VI sends trigger levels in slot 0x50.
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
        Value::Pad(_) => 0,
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
    nothing as *const (),           // 0x80 mouse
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

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
    }

    fn key_state(vk: u8) -> KeyState {
        KeyState {
            // SAFETY: plain query.
            scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
            virtual_key: vk,
            // shortcut: no characters (code point 0); Grand Theft
            // Auto VI reads scan codes and virtual keys only.
            ..Default::default()
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            Some(convert(&state.Gamepad))
        }

        fn keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            let mut down = scripted();
            #[cfg(not(feature = "diagnostics"))]
            let mut down = Vec::new();
            if focused() {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            down.into_iter().map(key_state).collect()
        }

        #[cfg(any(test, feature = "diagnostics"))]
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            {
                scripted().into_iter().map(key_state).collect()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                Vec::new()
            }
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use victory_loader::Provenance;
    use victory_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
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

    #[cfg(not(windows))]
    static LIVE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(not(windows))]
    #[test]
    fn live_keys_drive_the_pad_while_held_and_merge_with_scripted() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        release_live_keys();
        release_live_pad();
        let pad_of = |scripted: Vec<u8>| fallback(&held(scripted));
        set_live_key(b'W', true);
        set_live_key(0x20, true); // Space
        set_live_key(0x1B, true); // Esc
        set_live_key(0x09, true); // Tab
        set_live_key(0x27, true); // Right
        set_live_key(b'C', true);
        // Enter from the script is A too, together with the live Space.
        let pad = pad_of(vec![0x0D]);
        assert_eq!(pad.buttons, A | B | MENU | RIGHT);
        assert_eq!((pad.left_y, pad.right_trigger, pad.left_trigger), (1.0, 1.0, 0.0));
        set_live_key(b'S', true); // W and S cancel
        assert_eq!(pad_of(vec![]).left_y, 0.0);
        set_live_key(0x20, false);
        set_live_key(b'S', false);
        assert_eq!(pad_of(vec![]).buttons, B | MENU | RIGHT);
        release_live_keys();
        assert_eq!(pad_of(vec![b'X']), PadState { buttons: X, ..Default::default() });
    }

    #[cfg(not(windows))]
    #[test]
    fn live_keys_report_ps2_scan_codes_through_hub_readings() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        release_live_keys();
        release_live_pad();
        let hub = Hub::new(host());
        hub.poll();

        set_live_key(0x0D, true); // Enter
        set_live_key(b'W', true); // Left stick up
        set_live_key(0x26, true); // Up arrow (extended)
        set_live_key(0xA0, true); // Left Shift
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
        assert_eq!(ps.buttons, A | UP);
        assert_eq!(ps.left_y, 1.0);
        release(pr);

        release_live_keys();
        hub.poll();
        let pr2 = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(pr2), PadState::default());
        release(pr2);
    }

    #[cfg(not(windows))]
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
    #[cfg(not(windows))]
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

    #[cfg(not(windows))]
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
        #[cfg(not(windows))]
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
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

    /// `expose_object` swaps each object's table in place via AtomicPtr first word.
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
            unsafe {
                let word = &*(object_addr as *const AtomicPtr<*const ()>);
                assert_eq!(word.load(Ordering::Acquire).cast_const(), INPUT.0.as_ptr());
                word.store(BRIDGED_OBJECT.0.as_ptr().cast_mut(), Ordering::Release);

                let word = &*(device_addr as *const AtomicPtr<*const ()>);
                assert_eq!(word.load(Ordering::Acquire).cast_const(), DEVICE.0.as_ptr());
                word.store(BRIDGED_DEVICE.0.as_ptr().cast_mut(), Ordering::Release);

                let word = &*(reading_addr as *const AtomicPtr<*const ()>);
                assert_eq!(word.load(Ordering::Acquire).cast_const(), READING.0.as_ptr());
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
