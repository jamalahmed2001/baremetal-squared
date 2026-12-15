//! What every console graphics object starts with: a function table
//! pointer, bookkeeping bits and a reference count. Tables begin with
//! IUnknown's three slots. Our objects are static and never destroyed.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub(crate) const S_FALSE: HRESULT = 1;
pub(crate) const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub(crate) const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub(crate) const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub(crate) const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub(crate) const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// What D3D and DXGI return for a missing item (adapter, output, private
/// data).
pub(crate) const NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;
pub(crate) const MORE_DATA: HRESULT = 0x887A_0003_u32 as i32;

pub type Iid = [u8; 16];

/// An interface id from its text form's fields, in memory order.
pub const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Iid {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

pub fn guid_text(g: &Iid) -> String {
    let a = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let b = u16::from_le_bytes([g[4], g[5]]);
    let c = u16::from_le_bytes([g[6], g[7]]);
    let d: String = g[8..].iter().map(|x| format!("{x:02x}")).collect();
    format!("{a:08x}-{b:04x}-{c:04x}-{}-{}", &d[..4], &d[4..])
}

#[repr(C)]
pub struct Object {
    /// The first slot of its method table. Atomic: the bridge swaps it in place for a copy the
    /// title can call ([`Bridge::expose`], through a cast of this word) while other threads read it.
    functions: AtomicPtr<*const ()>,
    /// Device index (bits 0-2) and bookkeeping bits; all zero.
    bits: u32,
    refs: AtomicU32,
}

// The title reads the table pointer as an object's first word, the bridge stores it there.
const _: () = assert!(std::mem::offset_of!(Object, functions) == 0);
const _: () = assert!(size_of::<Object>() == 16);

impl Object {
    pub(crate) const fn new<const N: usize>(table: &'static Table<N>) -> Self {
        Object {
            functions: AtomicPtr::new(table.f.as_ptr().cast_mut()),
            bits: 0,
            refs: AtomicU32::new(0),
        }
    }

    /// The first slot of its method table now: ours, or the bridged copy that replaced it.
    pub(crate) fn functions(&self) -> *const *const () {
        self.functions.load(Ordering::Acquire).cast_const()
    }
}

pub(crate) type This = *const Object;

/// A method table, with its interface's name and its length just before the
/// first slot, where [`expose`] finds them from an object.
#[repr(C)]
pub(crate) struct Table<const N: usize> {
    /// What the bridge calls the interface (`list`, `queue`): its log
    /// lines print `list!0x230`.
    area: &'static str,
    len: usize,
    pub f: [*const (); N],
}

impl<const N: usize> Table<N> {
    pub(crate) const fn new(area: &'static str, f: [*const (); N]) -> Self {
        Table { area, len: N, f }
    }
}
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

pub(crate) extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

/// An object's reference count.
#[cfg(test)]
pub(crate) fn refs(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    unsafe { &*this }.refs.load(Ordering::Acquire)
}

pub(crate) extern "system" fn release(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    let refs = &unsafe { &*this }.refs;
    let _ = refs.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    refs.load(Ordering::Relaxed)
}

/// Answers an interface query (or any call handing out an object): a new
/// reference to `found`, or null and `E_NOINTERFACE`.
pub(crate) fn answer(kind: usize, iid: *const Iid, found: Option<This>, out: *mut This) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let hr = match found {
        Some(object) => {
            expose(object);
            add_ref(object);
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(object) };
            return S_OK;
        }
        None => E_NOINTERFACE,
    };
    // SAFETY: the title passes an interface id (null is tolerated).
    let iid = unsafe { iid.as_ref() }.map(guid_text).unwrap_or_default();
    tracing::warn!(object = KINDS[kind], %iid, "unknown interface");
    // SAFETY: checked non-null.
    unsafe { out.write(std::ptr::null()) };
    hr
}

/// How objects reach title code that is not the host's own code (the native macOS path: title code
/// is recompiled Windows x64 code). Set once by the app; without it objects are called as they are.
pub struct Bridge {
    /// Whether a method table is already a bridged copy.
    pub is_bridged: fn(table: *const *const ()) -> bool,
    /// The bridged copy of a method table, if it has one.
    pub copy_of: fn(raw: *const *const ()) -> Option<*const *const ()>,
    /// Gives the object at `this` (first word: its method table of `len` slots) a table the
    /// title can call, in place.
    pub expose: unsafe fn(this: *const (), len: usize, area: &'static str),
}

static BRIDGE: std::sync::OnceLock<Bridge> = std::sync::OnceLock::new();

/// Installs the bridge. Before the title runs; the first call wins.
pub fn set_bridge(bridge: Bridge) {
    let _ = BRIDGE.set(bridge);
}

/// Signatures (in `baremetal-rt`'s notation: `i` integer, `d` double, `f` float, `>`, result) of the methods
/// that take a float by value, for hosts that cannot read them from where the Windows ABI puts them
/// (the arm64 host); every other method is called with its integer arguments.
pub fn method_sigs() -> Vec<(usize, &'static str)> {
    let mut sigs = crate::list::method_sigs();
    // `ignore() -> HRESULT`, a slot of the device and list tables. Its body (`mov w0, #0; ret`) is
    // identical to other functions', so the linker can fold it into one of them and the symbol at its
    // address is then another function's: record it by address, not by name.
    sigs.push((ignore as *const () as usize, ">w"));
    sigs
}

/// The command list's methods as `(slot, address)`, in the older titles' layout: for a host that checks
/// what it calls them with.
pub fn list_slots() -> Vec<(usize, usize)> {
    crate::list::list_slots()
}

/// Whether `word`, the first word of something in title memory, is `table` or its bridged copy:
/// the test for "one of our objects".
pub(crate) fn is_table(word: usize, table: *const *const ()) -> bool {
    word == table as usize
        || BRIDGE
            .get()
            .and_then(|b| (b.copy_of)(table))
            .is_some_and(|copy| word == copy as usize)
}

/// An object leaves for the title: its table becomes one the title can call. Idempotent.
fn expose(object: This) {
    let Some(bridge) = BRIDGE.get() else { return };
    // SAFETY: `object` is one of ours; its first word points at the slots of a `Table` unless it
    // was bridged already.
    unsafe {
        let functions = (*object).functions();
        if (bridge.is_bridged)(functions) {
            return;
        }
        let (len, area) = table_header(functions);
        (bridge.expose)(object.cast(), len, area);
    }
}

/// The length and interface name of the [`Table`] whose slots start at `functions`.
///
/// # Safety
/// `functions` is a `Table`'s `f`.
pub(crate) unsafe fn table_header(functions: *const *const ()) -> (usize, &'static str) {
    // SAFETY: the caller's table; every `Table`'s header is laid out as `Table<0>`'s.
    let table = unsafe { &*functions.byte_sub(std::mem::offset_of!(Table<0>, f)).cast::<Table<0>>() };
    (table.len, table.area)
}

/// `IUnknown`, which every COM object answers for.
pub(crate) const IUNKNOWN: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// Whether `iid` is one of `known`, or `IUnknown`.
pub(crate) fn is(iid: *const Iid, known: &[Iid]) -> bool {
    // SAFETY: the title passes an interface id (null is tolerated).
    unsafe { iid.as_ref() }.is_some_and(|i| *i == IUNKNOWN || known.contains(i))
}

/// Hands a new object to the title as one of `known`, or drops it. `T`
/// starts with its `Object`; its table's release slot is
/// [`release_boxed::<T>`].
pub(crate) fn hand_out<T>(
    kind: usize,
    object: Box<T>,
    iid: *const Iid,
    known: &[Iid],
    out: *mut This,
) -> HRESULT {
    if !is(iid, known) {
        return answer(kind, iid, None, out);
    }
    if out.is_null() {
        // Asked only whether creation would succeed.
        return S_FALSE;
    }
    answer(kind, iid, Some(Box::into_raw(object).cast()), out)
}

/// Release for objects made by [`hand_out`]: the last reference frees it.
pub(crate) fn release_boxed<T>(this: This) -> u32 {
    release_boxed_with::<T>(this, |_| {})
}

/// Release for objects made by [`hand_out`]: runs `on_last` on the `1 -> 0`
/// transition before clearing private data and freeing the box.
pub(crate) fn release_boxed_with<T>(this: This, on_last: impl FnOnce(&T)) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` is the header of a boxed `T`.
    let refs = &unsafe { &*this }.refs;
    match refs.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) {
        Ok(1) => {
            // SAFETY: that was the last reference to a `Box<T>`.
            on_last(unsafe { &*this.cast::<T>() });
            let address = this as usize;
            let keys = (address, [u8::MIN; 16])..=(address, [u8::MAX; 16]);
            {
                let mut data = private_data();
                // An object's IDs are contiguous in key order. Seek directly to
                // them so releases don't visit private data held by other objects.
                while let Some((&key, _)) = data.range(keys.clone()).next() {
                    data.remove(&key);
                }
            }
            // SAFETY: that was the last reference to a `Box<T>`, and `on_last` has returned.
            drop(unsafe { Box::from_raw(this.cast_mut().cast::<T>()) });
            0
        }
        Ok(n) => n - 1,
        Err(_) => 0,
    }
}

/// Private data of every object, by object address and id.
static PRIVATE: Mutex<BTreeMap<(usize, Iid), Vec<u8>>> = Mutex::new(BTreeMap::new());

fn private_data() -> std::sync::MutexGuard<'static, BTreeMap<(usize, Iid), Vec<u8>>> {
    PRIVATE.lock().unwrap_or_else(|e| e.into_inner())
}

extern "system" fn get_private_data(
    this: This,
    id: *const Iid,
    size: *mut u32,
    data: *mut u8,
) -> HRESULT {
    // SAFETY: the title passes an id and its buffer size (null is tolerated).
    let (Some(id), Some(size)) = (unsafe { (id.as_ref(), size.as_mut()) }) else {
        return E_INVALIDARG;
    };
    let map = private_data();
    let Some(value) = map.get(&(this as usize, *id)) else {
        *size = 0;
        return NOT_FOUND;
    };
    let len = value.len() as u32;
    let room = std::mem::replace(size, len);
    if data.is_null() {
        return S_OK;
    }
    if room < len {
        return MORE_DATA;
    }
    // SAFETY: the buffer holds `room` >= `len` bytes.
    unsafe { data.copy_from_nonoverlapping(value.as_ptr(), value.len()) };
    S_OK
}

/// Null data removes the entry.
extern "system" fn set_private_data(
    this: This,
    id: *const Iid,
    size: u32,
    data: *const u8,
) -> HRESULT {
    // SAFETY: the title passes an id (null is tolerated).
    let Some(&id) = (unsafe { id.as_ref() }) else {
        return E_INVALIDARG;
    };
    let mut map = private_data();
    if data.is_null() {
        map.remove(&(this as usize, id));
    } else {
        // SAFETY: the title passes `size` bytes.
        let value = unsafe { std::slice::from_raw_parts(data, size as usize) };
        map.insert((this as usize, id), value.to_vec());
    }
    S_OK
}

/// Fills a D3D12 table's object methods: private data and name (setting
/// an interface as private data stays unwritten).
pub(crate) const fn d3d12_object<const N: usize>(mut f: [*const (); N]) -> [*const (); N] {
    f[3] = get_private_data as *const (); // 0x18
    f[4] = set_private_data as *const (); // 0x20
    f[6] = set_name as *const (); // 0x30
    f
}

/// The object methods' name setter: names only reach our log.
pub(crate) extern "system" fn set_name(this: This, name: *const u16) -> HRESULT {
    let name = if name.is_null() {
        String::new()
    } else {
        // SAFETY: a non-null name is NUL-terminated UTF-16.
        let len = (0..).take_while(|&i| unsafe { *name.add(i) } != 0).count();
        // SAFETY: `len` units were just read.
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, len) })
    };
    tracing::debug!(object = ?this, %name, "named");
    S_OK
}

/// The device-child method: the device that made the object, as any of
/// the interfaces the device itself answers to.
pub(crate) extern "system" fn parent_device(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let device = crate::device::device();
    answer(
        DEVICE,
        iid,
        crate::device::is_device(iid).then_some(device),
        out,
    )
}

pub(crate) const DEVICE: usize = 0;
pub(crate) const DXGI_DEVICE: usize = 1;
pub(crate) const ADAPTER: usize = 2;
pub(crate) const FACTORY: usize = 3;
pub(crate) const OUTPUT: usize = 4;
pub(crate) const HEAP: usize = 5;
pub(crate) const RESOURCE: usize = 6;
pub(crate) const FENCE: usize = 7;
pub(crate) const QUEUE: usize = 8;
pub(crate) const ALLOCATOR: usize = 9;
pub(crate) const LIST: usize = 10;
pub(crate) const DESCRIPTOR_HEAP: usize = 11;
pub(crate) const ROOT_SIGNATURE: usize = 12;
pub(crate) const QUERY_HEAP: usize = 13;
pub(crate) const COMMAND_SIGNATURE: usize = 14;
pub(crate) const PIPELINE: usize = 15;
const KINDS: [&str; 16] = [
    "device",
    "DXGI device",
    "adapter",
    "factory",
    "output",
    "heap",
    "resource",
    "fence",
    "command queue",
    "command allocator",
    "command list",
    "descriptor heap",
    "root signature",
    "query heap",
    "command signature",
    "pipeline state",
];

const MAX_SLOTS: usize = 160;

/// Which unwritten slots have been reported; each is logged once.
static REPORTED: [[AtomicBool; MAX_SLOTS]; KINDS.len()] =
    [const { [const { AtomicBool::new(false) }; MAX_SLOTS] }; KINDS.len()];

/// Logged once per slot, with the caller's offset in its module (the title
/// image for title calls). Wrong for a slot that returns a value instead of
/// an `HRESULT`.
extern "system" fn missing<const KIND: usize, const SLOT: usize>(
    this: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> HRESULT {
    trace_missing(KIND, SLOT, [this, a1, a2, a3, a4, a5]);
    if !REPORTED[KIND][SLOT].swap(true, Ordering::Relaxed) {
        tracing::warn!(
            object = KINDS[KIND],
            slot = format_args!("{:#x}", SLOT * 8),
            caller = caller(),
            "method not implemented"
        );
    }
    E_NOTIMPL
}

/// Debugging (`BAREMETAL_TRACE_MISSING=1`): the first calls of each unwritten slot, with their
/// arguments and the first 0x40 bytes behind each argument that looks like a pointer.
fn trace_missing(kind: usize, slot: usize, args: [usize; 6]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static COUNTS: [[AtomicU32; MAX_SLOTS]; KINDS.len()] =
        [const { [const { AtomicU32::new(0) }; MAX_SLOTS] }; KINDS.len()];
    if !*ON.get_or_init(|| std::env::var_os("BAREMETAL_TRACE_MISSING").is_some()) {
        return;
    }
    if COUNTS[kind][slot].fetch_add(1, Ordering::Relaxed) >= std::env::var("BAREMETAL_TRACE_MISSING_CALLS").ok().and_then(|v| v.parse().ok()).unwrap_or(12) {
        return;
    }
    let len = std::env::var("BAREMETAL_TRACE_MISSING").ok().and_then(|v| v.parse().ok()).unwrap_or(0x40);
    let mut text = String::new();
    for (i, a) in args.iter().enumerate().skip(1) {
        text += &format!(" a{i}={a:#x}");
        if (0x1_0000_0000..0x7fff_ffff_ffff).contains(a) {
            // SAFETY: a debugging read of what the title passed; may fault on a stale pointer.
            let bytes = unsafe { std::slice::from_raw_parts(*a as *const u8, if i == 3 { len } else { 0x10 }) };
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            text += &format!(" [{hex}]");
        }
    }
    tracing::info!("MISSING {} slot {:#x}{text}", KINDS[kind], slot * 8);
}

/// The return address of whoever called our caller, as `+offset` into its
/// module.
#[inline(never)]
fn caller() -> String {
    String::new()
}

/// Accepts and ignores (debug-only settings).
pub(crate) extern "system" fn ignore() -> HRESULT {
    S_OK
}

macro_rules! missing {
    ($kind:ident; $($slot:literal)*) => { [$(missing::<$kind, $slot> as *const ()),*] };
}

/// A table of `N` slots that log and fail; callers fill in what they have.
/// Tables are made longer than the interfaces we know, so that a method a
/// newer title adds logs instead of jumping into whatever follows the table.
pub(crate) const fn missing_table<const KIND: usize, const N: usize>() -> [*const (); N] {
    let all = missing!(KIND;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    );
    assert!(N <= all.len());
    let mut table = [std::ptr::null(); N];
    let mut i = 0;
    while i < N {
        table[i] = all[i];
        i += 1;
    }
    table[1] = add_ref as *const ();
    table[2] = release as *const ();
    table
}

#[cfg(test)]
pub(crate) fn slot<F: Copy>(object: This, offset: usize) -> F {
    // SAFETY: `object` is ours and its table has the slot.
    let f = unsafe { *(*object).functions().add(offset / 8) };
    // SAFETY: the caller names the slot's signature.
    unsafe { std::mem::transmute_copy(&f) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bridge reads each table's length and interface name from its header, whatever its
    /// size, so its log lines say `device!0x230`, not `d3d12!0x230`.
    #[test]
    fn tables_name_their_interface() {
        static SMALL: Table<7> = Table::new("small", [std::ptr::null(); 7]);
        static LARGE: Table<160> = Table::new("large", [std::ptr::null(); 160]);
        // SAFETY: the slots of `Table`s, the device's among them.
        unsafe {
            assert_eq!(table_header(SMALL.f.as_ptr()), (7, "small"));
            assert_eq!(table_header(LARGE.f.as_ptr()), (160, "large"));
            assert_eq!(
                table_header((*crate::device::device()).functions()),
                (160, "device")
            );
        }
    }

    /// `expose_object` swaps an object's table in place, on another thread, by storing through
    /// its first word cast to an `AtomicPtr`: the object reads the new table from its field.
    #[test]
    fn a_table_the_bridge_stores_in_the_first_word_is_the_objects() {
        static OURS: Table<7> = Table::new("ours", [std::ptr::null(); 7]);
        static BRIDGED: Table<9> = Table::new("bridged", [std::ptr::null(); 9]);
        static OBJECT: Object = Object::new(&OURS);
        std::thread::spawn(|| {
            let this: This = &OBJECT;
            // SAFETY: as `expose_object` does: the first word is the table pointer.
            let word = unsafe { &*this.cast::<AtomicPtr<*const ()>>() };
            word.store(BRIDGED.f.as_ptr().cast_mut(), Ordering::Release);
        })
        .join()
        .unwrap();
        // SAFETY: the slots of a `Table`.
        assert_eq!(unsafe { table_header(OBJECT.functions()) }, (9, "bridged"));
    }

    const TAG: Iid = [1; 16];
    const OTHER_TAG: Iid = [2; 16];

    extern "system" fn release_test_object(this: This) -> u32 {
        release_boxed::<Object>(this)
    }

    fn new_test_object() -> This {
        static TABLE: Table<7> = {
            let mut functions = d3d12_object(missing_table::<DEVICE, 7>());
            functions[2] = release_test_object as *const ();
            Table::new("test", functions)
        };
        let mut this = std::ptr::null();
        assert_eq!(
            hand_out(
                DEVICE,
                Box::new(Object::new(&TABLE)),
                &TAG,
                &[TAG],
                &mut this
            ),
            S_OK
        );
        this
    }

    #[test]
    fn private_data_is_scoped_to_object_and_id() {
        let first = new_test_object();
        let second = new_test_object();
        let set =
            slot::<extern "system" fn(This, *const Iid, u32, *const u8) -> HRESULT>(first, 0x20);
        let get =
            slot::<extern "system" fn(This, *const Iid, *mut u32, *mut u8) -> HRESULT>(first, 0x18);
        let release = slot::<extern "system" fn(This) -> u32>(first, 0x10);

        assert_eq!(set(first, &TAG, 1, b"a".as_ptr()), S_OK);
        assert_eq!(set(first, &OTHER_TAG, 0, b"".as_ptr()), S_OK);
        assert_eq!(set(second, &TAG, 2, b"bc".as_ptr()), S_OK);
        assert_eq!(set(first, &TAG, 3, b"def".as_ptr()), S_OK);
        assert_eq!(add_ref(first), 2);
        assert_eq!(release(first), 1);

        let mut size = 0;
        let mut data = [0; 3];
        assert_eq!(get(first, &TAG, &mut size, std::ptr::null_mut()), S_OK);
        assert_eq!(size, 3);
        size = 1;
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), MORE_DATA);
        assert_eq!(size, 3);
        assert_eq!(data, [0; 3]);
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(&data, b"def");

        assert_eq!(set(first, &TAG, 99, std::ptr::null()), S_OK);
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), NOT_FOUND);
        assert_eq!(size, 0);
        assert_eq!(get(first, &OTHER_TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(size, 0);
        assert_eq!(release(first), 0);
        size = 3;
        assert_eq!(get(second, &TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(&data[..size as usize], b"bc");
        assert_eq!(release(second), 0);
    }

    #[test]
    #[ignore = "synthetic release benchmark; run with --release --ignored --nocapture"]
    fn benchmark_private_data_release() {
        use std::hint::black_box;
        use std::time::Instant;

        const RELEASES: usize = 50_000;
        for count in [128, 512, 1024] {
            let live: Vec<_> = (0..count).map(|_| new_test_object()).collect();
            let set = slot::<extern "system" fn(This, *const Iid, u32, *const u8) -> HRESULT>(
                live[0], 0x20,
            );
            let release = slot::<extern "system" fn(This) -> u32>(live[0], 0x10);
            for &object in &live {
                assert_eq!(set(object, &TAG, 1, b"a".as_ptr()), S_OK);
            }
            let mut samples = [0.0; 5];
            for sample in &mut samples {
                let mut retiring: Vec<_> = (0..256).map(|_| new_test_object()).collect();
                let retiring_count = retiring.len();
                let start = Instant::now();
                for index in 0..RELEASES {
                    let object = new_test_object();
                    if index % 4 == 0 {
                        assert_eq!(set(object, &TAG, 1, b"b".as_ptr()), S_OK);
                    }
                    let old = std::mem::replace(&mut retiring[index % retiring_count], object);
                    black_box(release(black_box(old)));
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / RELEASES as f64;
                for object in retiring {
                    assert_eq!(release(object), 0);
                }
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "{count:4} live entries: {:8.1} ns/object (median)",
                samples[2]
            );
            for object in live {
                assert_eq!(release(object), 0);
            }
        }
    }

    #[test]
    fn final_release_clears_private_data_before_drop() {
        #[repr(C)]
        struct OwnedObject(Object);

        impl Drop for OwnedObject {
            fn drop(&mut self) {
                let address = std::ptr::from_ref(&self.0) as usize;
                let data = private_data();
                assert!(!data.contains_key(&(address, [u8::MIN; 16])));
                assert!(!data.contains_key(&(address, TAG)));
                assert!(!data.contains_key(&(address, [u8::MAX; 16])));
            }
        }

        static TABLE: Table<0> = Table::new("test", []);
        let this: This = Box::into_raw(Box::new(OwnedObject(Object::new(&TABLE)))).cast();
        assert_eq!(add_ref(this), 1);
        for id in [[u8::MIN; 16], TAG, [u8::MAX; 16]] {
            assert_eq!(set_private_data(this, &id, 1, b"a".as_ptr()), S_OK);
        }
        assert_eq!(release_boxed::<OwnedObject>(this), 0);
    }

    #[test]
    fn release_boxed_with_runs_teardown_once_after_decrement_and_before_drop() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        #[repr(C)]
        struct Tracked {
            object: Object,
            stage: Arc<AtomicUsize>,
        }

        impl Drop for Tracked {
            fn drop(&mut self) {
                assert_eq!(
                    self.stage.fetch_add(1, Ordering::SeqCst),
                    1,
                    "on_last must run before Drop"
                );
            }
        }

        // Null pointer is a no-op and never invokes `on_last`.
        let mut called = false;
        assert_eq!(
            release_boxed_with::<Tracked>(std::ptr::null(), |_| called = true),
            0
        );
        assert!(!called);

        static TABLE: Table<0> = Table::new("test", []);
        let stage = Arc::new(AtomicUsize::new(0));
        let this: This = Box::into_raw(Box::new(Tracked {
            object: Object::new(&TABLE),
            stage: stage.clone(),
        }))
        .cast();
        assert_eq!(add_ref(this), 1);
        assert_eq!(add_ref(this), 2);

        // Non-final release decrements without running `on_last` or dropping.
        let mut on_last_calls = 0usize;
        assert_eq!(
            release_boxed_with::<Tracked>(this, |_| on_last_calls += 1),
            1
        );
        assert_eq!(on_last_calls, 0);
        assert_eq!(stage.load(Ordering::SeqCst), 0);

        // Final release transitions 1 -> 0 first, runs `on_last`, then drops.
        assert_eq!(
            release_boxed_with::<Tracked>(this, |tracked| {
                assert_eq!(refs(this), 0);
                assert_eq!(tracked.stage.fetch_add(1, Ordering::SeqCst), 0);
                on_last_calls += 1;
            }),
            0
        );
        assert_eq!(on_last_calls, 1);
        assert_eq!(stage.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn release_boxed_with_concurrent_releases_run_teardown_exactly_once() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Arc, Barrier};

        #[repr(C)]
        struct Shared {
            object: Object,
            teardowns: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for Shared {
            fn drop(&mut self) {
                assert_eq!(self.teardowns.load(Ordering::SeqCst), 1);
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        static TABLE: Table<0> = Table::new("test", []);
        const THREADS: usize = 4;
        const ROUNDS: usize = 500;
        let start = Barrier::new(THREADS);
        let done = Barrier::new(THREADS);
        let target = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..THREADS - 1 {
                s.spawn(|| loop {
                    start.wait();
                    let ptr = target.load(Ordering::Acquire);
                    if ptr == 0 {
                        break;
                    }
                    release_boxed_with::<Shared>(ptr as This, |shared| {
                        shared.teardowns.fetch_add(1, Ordering::SeqCst);
                    });
                    done.wait();
                });
            }

            for _ in 0..ROUNDS {
                let teardowns = Arc::new(AtomicUsize::new(0));
                let drops = Arc::new(AtomicUsize::new(0));
                let this: This = Box::into_raw(Box::new(Shared {
                    object: Object::new(&TABLE),
                    teardowns: teardowns.clone(),
                    drops: drops.clone(),
                }))
                .cast();
                for _ in 0..THREADS {
                    add_ref(this);
                }
                target.store(this as usize, Ordering::Release);
                start.wait();
                release_boxed_with::<Shared>(this, |shared| {
                    shared.teardowns.fetch_add(1, Ordering::SeqCst);
                });
                done.wait();
                assert_eq!(teardowns.load(Ordering::SeqCst), 1);
                assert_eq!(drops.load(Ordering::SeqCst), 1);
            }

            target.store(0, Ordering::Release);
            start.wait();
        });
    }

    #[test]
    fn guids_round_trip_through_text() {
        let g = guid(
            0x189819f1,
            0x1db6,
            0x4b57,
            [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
        );
        assert_eq!(g[..4], [0xf1, 0x19, 0x98, 0x18]);
        assert_eq!(guid_text(&g), "189819f1-1db6-4b57-be54-1821339b85f7");
    }

    /// Every COM object answers for `IUnknown`, and with one pointer
    /// whichever of its interfaces is asked: the object's identity.
    #[test]
    fn every_object_answers_for_iunknown() {
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        let unknown = |object: This| {
            let mut found = std::ptr::null();
            let hr = slot::<Query>(object, 0)(object, &IUNKNOWN, &mut found);
            (hr, found)
        };
        let device = crate::device::device();
        let mut fence = std::ptr::null();
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, fence_iid, &mut fence),
            S_OK
        );
        assert_eq!(unknown(device), (S_OK, device));
        assert_eq!(unknown(fence), (S_OK, fence));
        // The DXGI device is the same object as the device it answers for.
        assert_eq!(unknown(crate::dxgi::device()), (S_OK, device));
        // An id nobody has is still nobody's.
        let mut found = fence;
        let nobodys = guid(0x189819f1, 0x1db6, 0x4b57, [0xbe; 8]);
        assert_eq!(
            slot::<Query>(fence, 0)(fence, &nobodys, &mut found),
            E_NOINTERFACE
        );
        assert!(found.is_null());
        slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence);
    }
}
