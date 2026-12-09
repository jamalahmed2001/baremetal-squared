# Native host platform and loader

Frozen notes from the [native host diary](native-host.md) and its [continuation](native-host-2.md).

## macOS setup and launcher paths

Open **baremetal → Settings…** (⌘,) from the macOS menu bar during a windowed
run. Before starting a game, open the same panel with
`tools/macos/run-native.sh --settings`. In **Icon**, import a local PNG or ICNS file,
preview it, then click **Apply**. The launcher centers and clips the image to a
rounded square with transparent padding for the Dock and Finder.
**Restore Default** returns to the standard macOS application icon. The
saved icon is stored in
`~/Library/Application Support/BareMetalVI/AppIcon.icns` and is reapplied when
the launcher prepares the signed app bundle. If the host has already been
built, Apply also updates its Finder icon without starting the game. The
pre-launch panel updates the standard arm64 build, and each other build
picks up the saved icon on its next launch. Scripted runs can set
`BAREMETAL_APP_ICON` to an ICNS path, or to an empty value to use the default
for that run.

The game window shows shader preparation progress when available and
**Starting game…** until the **Account Picker / Player** screen is presented.
For Series 1.0.2.1, the host checks whether the account-picker handler appears
in the engagement event's listener list and then waits for a Metal drawable to
reach the window. Other builds use their first presented drawable. Both
windowed and headless launches press Enter (the pad's A) every two seconds from
4 to 80 seconds after input starts, so the picker can accept a press after its
transition. An explicit `BAREMETAL_KEYS` value takes precedence in either mode.

**Launch** saves the game path, an Automatic, Series S, or Series X console
profile, and the initial window mode. **Open game in** defaults to **Windowed**
and can switch the next launch to native macOS **Full Screen**.
Enable **Remember window size and position** to restore the last windowed
geometry on the next launch.
Run `tools/macos/run-native.sh` without a
game argument to use the saved path. An explicit valid path is remembered,
and `--console` overrides the profile for that launch. **Diagnostics** opens
the latest local session log or copies the build, console profile, and exit
status for an issue. **Controller** shows the active extended gamepad and
its live buttons, stick positions, and triggers. The key mapping underneath
lists the keyboard equivalents and highlights them as gamepad inputs arrive.

**Version** shows copyable version and revision details. **Credits** links to
the project contributors and license. **HUD** shows or hides the performance
overlay during play and saves the preference for future runs. **Minimal HUD**
shows only the FPS, CPU, and memory values on a transparent background.
**Position** selects one of the four corners and updates the HUD during play. The
overlay defaults to off. `BAREMETAL_STATS_HUD` can set the initial state for a
single launch.

`native-setup.sh` and `run-native.sh` use Cargo's resolved `target_directory`
from `cargo metadata --format-version 1 --no-deps --offline`. This honors
`CARGO_TARGET_DIR` and local/global `build.target-dir` configuration, including
paths with spaces (the setup finding in [#13](https://github.com/LakshanSivakumar/Native-Baremetal-macOS/issues/13)).
Both select `release/baremetal` within that directory. Use the
same Cargo configuration when building and launching; a one-off build with
`--target-dir` must be matched by configuration or an environment override when
launching. The launcher needs Cargo available and reports configuration errors
rather than falling back to a possibly stale default binary.

Both scripts also find rustup when it is installed but not on PATH yet: in
`$CARGO_HOME/bin` (default `~/.cargo/bin`), where the rustup.rs installer puts
it before a new terminal opens, and in `$HOMEBREW_PREFIX/opt/rustup/bin`, since
Homebrew's rustup formula is keg-only. Setup warns and uses it. The launcher
uses it only when no `cargo` is on PATH, and says so plainly when there is
neither.

Game-free regressions use real Cargo resolution and fixture executables under
stock macOS Bash 3.2: `/bin/bash tools/macos/tests/target-directory.sh`.
Setup prerequisites and its build are stubbed; no game or SDK files are needed.

For macOS GPU tests, set `BAREMETAL_REQUIRE_GPU=1` to fail a test that would otherwise
skip because its Metal device or Metal Shader Converter is unavailable. An unset, empty or
`0` value allows the skip. Tests that use only a Metal device can run without the converter.

## Status

| Piece | State |
|-------|-------|
| `baremetal-platform`: memory (reserve, commit, protect, query, page pools), threads, events, semaphores, wait-on-address | Done, with a Win32 and a macOS backend and the same conformance tests on both |
| Loader and thunks on the Wine path call `baremetal-platform` for memory | Done (`windows.rs`, `thunks.rs`, `tls.rs`) |
| `baremetal-loader::native`: map, relocate, protect, bind, TLS, TEB, run | Done; runs the lifted title on the arm64 host (the x86-64 Rosetta host and its calling-convention bridge were removed in #196) |
| `baremetal-hle::host_posix`: first kernel32 calls on POSIX | 24 functions; `VirtualAlloc` is 64 KiB granular |
| Probe PE: map and protect (its end-to-end run under Rosetta was removed in #196) | Done |
| Exceptions: signal handler, vectored handlers, SEH over `.pdata`, `RaiseException` | Done (`native::seh`), probe-tested |
| Threads: `DLL_THREAD_ATTACH/DETACH`, `CREATE_SUSPENDED`, `SuspendThread`/`ResumeThread`/`GetThreadContext` (Mach), `WaitForMultipleObjects`, critical sections, SRW locks, condition variables | Done (`host_posix`, `host_posix/sync.rs`) |
| `xmem` physical pages (`XMemAllocatePhysicalPages`, map, scatter, `map_alias`, DirectStorage writes) on `PagePool`, `modules::xmem_physical` | Done on both hosts: one pool per allocation, one Mach memory entry on macOS; Wine keeps one view per run of consecutive pages. |
| The rest of `xmem` (`XMemVirtualAlloc`, `XMemVirtualQuery`, `XMemAlloc` and the hooks, working-set statistics, transfers), `modules::xmem_posix` | Done on macOS, on `mem::reserve_in` / `next_region` / `footprint`; served from the registry. Hooks are found by reading the mapped title's export table |
| DirectStorage (`modules::dstorage`) | Done on macOS: the scheduler and completion rules are unchanged; file reads are `pread` on its worker threads, destinations go through `write_physical` and `page_window`. Paths go through `host_posix::files::translate`, so virtual drives (`G:`, `T:`) work |
| Files: `CreateFile`, `ReadFile`, `WriteFile`, `SetFilePointer(Ex)`, `GetFileSize(Ex)`, `FindFirstFile`, attributes, virtual drives | Done (`host_posix/files.rs`) |
| Game-save recovery (`modules::xgamesave`) | Recovery selects the newest version with a readable manifest and a regular file for every listed blob. Older versions are removed only after that check. |
| Title-shipped DLLs (`native::dll`): msvcp140, vcruntime140, Bink, libHttpClient, ... | Done: mapped beside the exe in dependency order (a DLL is wanted unless our runtime serves its name, so the C++ runtime comes from the title's folder), relocated, own static TLS, bound through the same resolver (hle, then `host_posix`, then the other title DLLs' exports), `.pdata` added to the exception dispatcher, `DllMain` and TLS callbacks run in dependency order on the main title thread before the exe's own, `DLL_THREAD_ATTACH/DETACH` delivered (`DisableThreadLibraryCalls` honoured), `LoadLibrary`/`GetModuleHandle`/`GetProcAddress`/`GetModuleFileName` see them. Static imports and `GetProcAddress` follow the same export forwarders. Title targets keep their mapped addresses, host and HLE functions use title-callable bridges, and cycles or missing targets fail lookup. Late `LoadLibrary` maps, binds and starts a DLL on the calling thread. `--list-imports` binds them too and runs none of their code. A title DLL that stubbed imports come from but that is not in the folder is named on a `missing dll` line, with a warning to point baremetal at the whole game folder; `MicrosoftGame.config` is found whatever its case, and a warning says when it is absent (the title ID is then 00000000). Both explained tester report #104 |
| kernel32 and friends beyond the first slice (`host_posix/system.rs`) | Time and time zones, strings and locales, system information, mutexes, waitable timers, the thread pool, FLS, SLists, `InitOnce`, registry/ETW/COM/crypt32/bcrypt/user32 message stubs, `Get`/`SetEnvironmentVariable` over the process environment (names ignore case; the C runtime's `getenv` reads the same one, where Windows' CRT keeps a copy). The C runtime (`api-ms-win-crt-*`) is separate |
| `GetModuleHandle`/`LoadLibrary`/`GetProcAddress` on system DLLs (`kernel32.dll`, `api-ms-win-core-*`, `ucrtbase.dll`, ...) | Done (`host_posix/fake_dll.rs`): one stable handle per normalised name, a 64 KiB read-only region holding a minimal PE header (no sections, no exports) so header reads do not crash; `GetProcAddress` (name or ordinal) resolves through the binder's resolver and returns a cached bridge stub (`bridge::stub_for`), NULL with `ERROR_PROC_NOT_FOUND` otherwise; `GetModuleFileName` gives `C:\Windows\System32\<name>`; `FreeLibrary` succeeds |
| Universal C runtime (`api-ms-win-crt-*`, `ucrtbase.dll`) | Done (`host_posix/ucrt.rs`): about 700 exports, see below |
| Winsock (`host_posix/winsock.rs`) | Done: reference-counted startup/cleanup (final cleanup invalidates all handles and releases sockets once in-flight calls finish), sockets (a `SOCKET` is a handle of ours), connect/bind/listen/accept, send/recv/sendto/recvfrom (a truncated UDP receive copies the prefix, fills the requested sender address and reports `WSAEMSGSIZE`), `select`, `WSAPoll`, `ioctlsocket` (`FIONBIO`, `FIONREAD`), socket options with Windows constants mapped (`SO_LINGER`, timeouts, `TCP_KEEPALIVE`, ...), `getaddrinfo`/`getnameinfo`/`gethostbyname` with Windows layouts, `inet_*`, byte order, `WSAGetLastError` is `GetLastError` with `WSAE*` codes from `errno`. Imports by name and by ordinal (`#n`, Wine's `ws2_32.spec`). Same policy as `modules::net`: loopback only, `localhost` and IP literals only, wildcard binds narrowed. No overlapped I/O |
| WinHTTP (`host_posix/winhttp.rs`) | Done, offline: handles, options, timeouts, headers, status callbacks (`HANDLE_CLOSING` is delivered on close), `WinHttpCrackUrl`; `WinHttpSendRequest` fails with `ERROR_WINHTTP_CANNOT_CONNECT` and the calls that need a sent request fail with `ERROR_WINHTTP_INCORRECT_HANDLE_STATE`. Nothing leaves the machine |
| Media Foundation (`host_posix/mf.rs`) | `MFStartup`/`MFShutdown`/`MFGetSystemTime` work; `MFCreateAttributes`, `MFCreateMediaType`, `MFCreateSourceResolver` and the source readers fail with `MF_E_UNSUPPORTED_BYTESTREAM_TYPE` and a null object, so a title skips its video paths. No COM objects; AVFoundation is the way to a real reader |
| Audio decoder (`xapu.dll`, `modules::apu`) | Done on macOS: the same module as on Windows, its result event is a `host_posix` event handle |
| Spatial audio (`host_posix/wasapi/spatial.rs`, over `wasapi.rs`) | `ISpatialAudioClient` on the default render device: the title's objects are mixed to stereo in 10 ms passes into the queue the CoreAudio `AudioQueue` plays. The title's event is set by a clock of the stream's own (`Shared::tick`): a period apart, half a period apart while fewer than three periods are queued, and not at all while five are. The device does not set it: CoreAudio takes frames in cycles of its own (512 frames at 48 kHz on the Mac measured), so it asks for 10 ms buffers 10.7 ms apart with two back to back every 160 ms, and one event for those two left a period of silence. Panning is by azimuth only. |
| XAudio2 (`host_posix/xaudio2.rs`, `mixer.rs`, `coreaudio.rs`) | `XAudio2Create` (ordinal 1) returns a bridged `extern "win64"` `IXAudio2`. The bridge follows the Windows SDK’s one-byte packing. On x64, a 44-byte source buffer carries its callback context at byte 36, and a 20-byte voice state returns the sample count at byte 12. PCM and float source voices support buffer queues, loops, volume, channel volumes, output matrices and frequency ratios. All `CoreAudio` streams of the same `(rate, channels)` (XAudio2, WASAPI and Spatial Audio all open 48 kHz stereo float) share one hardware `AudioQueue` and mix in userspace (`#336`), so mid-run spatial or engine stream re-activations under world-load pressure attach without calling `AudioQueueNewOutput` / `AudioQueueStart` again or stranding the new stream on the silent clock; when opening the hardware queue itself, `AudioQueueStart` retries three times 250 ms apart, disposing and recreating the queue handle on each retry (`#140`, `#288`, `#336`), and reopens if `AudioQueueEnqueueBuffer` fails at runtime. Each pass calls registered engine start callbacks in order, source voice start callbacks with the byte shortfall, then voice and engine end callbacks after mixing. `StopEngine` pauses passes and `StartEngine` resumes them. Buffer, loop and stream notices still use the callback worker. A runtime queue enqueue failure raises `OnCriticalError`. `OnVoiceError` awaits a decoder that can fail during mixing. Effects, filters, full submix mixing and ADPCM/XMA/xWMA sources remain future work. |
| Graphics objects and window on macOS | Done (`baremetal-gpu` native host on Metal, see `docs/metal-backend.md`): every object `D3D12XboxCreateDevice` and its methods hand out passes `object::answer`, which gives it a bridged method table (`object::set_bridge`, set by `apps/baremetal/src/native_run.rs` from `baremetal_loader::native`; the table's length sits just before its first slot, `ClearDepthStencilView` is `extern "win64"` for its float). Slots nobody wrote log once and answer `E_NOTIMPL`. The runtime's physical-memory observer forwards to `native::pool_observer()`, fence events to `posix::set_event`. `baremetal run --execute` opens an `NSWindow` (1920x1080, "baremetal") over the host's `CAMetalLayer` on the main thread (`apps/baremetal/src/window.rs`, AppKit through `objc2::msg_send!`, a hand-driven event loop) while the title runs on its own threads; closing it exits the process. `--headless` presents into an offscreen layer instead |
| Remaining Win32 call sites in `baremetal-hle` and `baremetal-gpu` moved to the seam | Not started |

Run the tests with:

```sh
cargo test -p baremetal-platform                        # arm64 host: memory, threads, sync
cargo test -p baremetal-loader -p baremetal-hle -- --test-threads=1   # adds the probe PE's mapping tests
WINE=... tools/macos/test-wine.sh -p baremetal-platform # the same conformance tests on the Win32 backend
```

`crates/baremetal-hle/tests/native_probe.rs` builds `tests/fixtures/native-probe/probe.c` with `tools/macos/build-native-probe.sh` (the gnullvm clang and lld, no CRT), maps it and binds it. On the old Rosetta host it also ran it and checked 16 things the probe reports in its exit code. The probe also imports a second fixture, `probe_dll.c` (built beside it as `baremetal-probe-dll.dll`): the test maps it with `native::dll`, and `probe_dll` checks its `DllMain` and TLS callback order, per-thread static TLS, thread notices, an exception raised in the DLL unwinding through its `__finally` to a handler in the exe (and from the exe to a handler in the DLL), and `GetModuleHandle`/`GetProcAddress` by name. The C++ runtime is not ours to build, so the throw is a Windows exception through `__C_specific_handler`, not `_CxxThrowException` through `__CxxFrameHandler`.

`baremetal-gpu`'s `memory` module and its tests are `#[cfg(windows)]` (`src/lib.rs`), so on macOS `cargo test -p baremetal-gpu memory::` runs 0 tests and passes; only CI's Windows job (`cargo test --workspace` on WARP) checks them. The two that compile pipelines and submit through the registered copies (`lists_share_a_table_and_copies_keep_their_views`, `a_submission_that_missed_leaves_the_copies_at_once`) hold one test lock, since together they once failed in `CreateRootSignature` and they share the copies' registry and frame counter.

The probe's run checks above and below ran under Rosetta and were removed with it (#196);
the arm64 test binary runs only its two image-mapping tests. The lifted path has its own probes in `baremetal-rt`'s tests.
The rest of this paragraph is history: its critical-section try check holds the lock on the calling thread until the
competing thread finishes, rather than assuming it runs within an 80 ms sleep,
then requires a successful try after release.
Under contention, an SRW acquisition CAS can fail and then observe the previous
owner's release. The POSIX host retries acquisition if that observed state is
available to the caller; sleeping on an unlocked word can strand a waiter with
no owner left to wake it. `srw_does_not_sleep_on_an_available_lock_after_a_failed_try`
exercises those states directly, with a bounded failure guard and worker cleanup.
This preserves Windows' [shared-reader/exclusive-writer ownership semantics](https://learn.microsoft.com/en-us/windows/win32/sync/slim-reader-writer--srw--locks);
it does not add a fairness guarantee.

Thread-pool timer workers wake when a deadline is replaced, disarmed, or closed.
`WaitForThreadpoolTimerCallbacks` waits for queued and running callbacks. Its
cancel flag drops queued callbacks and leaves future deadlines armed.

## Function pointers we hand to title code, and title pointers we call

Title code runs with GS = its TEB, ours with GS = the host's TSD, and the two ABIs differ, so every pointer crossing needs a bridge.

* **Objects and method tables.** When an HLE object (first word = method table) is first handed to the title, `baremetal-hle::title::expose` calls `native::expose_object`, which replaces the table word, in place, with a bridged copy: each slot is a bridge stub for the host function in it (`extern "win64"` ones keep their ABI), null slots stay null, and 64 extra slots answer `E_NOTIMPL` and log the area and slot. A title that calls a slot past the end of one of our tables would otherwise read whatever follows the static (often zero: a jump to address 0). Copies are cached per table address. `this` is unchanged: the title gets the object's own address, so methods find their state as before. The price is that Rust must not call an exposed object through its table word (nothing does outside tests, and `expose` does nothing until an image is mapped, so unit tests are unaffected). Applied to `xgameruntime::Object` (`QueryApiImpl`, DirectStorage objects), GameInput hub, devices and readings, XG texture computers and the ACP. `baremetal-gpu`'s D3D12 objects exist only on the Windows host path today; the Metal backend must expose its objects the same way. `expose_object` stores the word through an `AtomicPtr` cast of a shared pointer, so every object it may rewrite must keep its first word in an `AtomicPtr` (else the store is undefined behaviour, read or not): `baremetal_gpu::object::Object` and `xgameruntime::Object` do; GameInput's objects, XG's computer and the ACP don't yet (#505).
* **Title callbacks.** `baremetal-hle::title::call(f, args)` calls a callback pointer: through `call_win64` (GS = TEB) when `f` is in a mapped title image, directly when it is one of ours (tests and internal completions pass Rust functions). Used for XTaskQueue and XAsync callbacks, providers and completion routines, monitors, GameInput device callbacks, game-save enumeration callbacks, `XMemAlloc` hooks and the unhandled-exception filter. Thread-pool, `InitOnce`, atexit, qsort, thread procs, TLS callbacks, SEH handlers already used `call_win64`.

## Which Win32 APIs the loader and HLE depend on

Counts are call sites (a call site can be a test). The macOS column is what the native host uses or will use.

### Memory

| Win32 | Where | macOS |
|-------|-------|-------|
| `VirtualAlloc`, `VirtualFree`, `VirtualProtect`, `VirtualQuery(Ex)` | `baremetal-loader` (`crash.rs` 18, `masked.rs` 12, `tls.rs`), `baremetal-hle` `xmem.rs` (31), `dstorage.rs`; `baremetal-gpu` (`watch.rs` 59, `texture.rs` 14, `host.rs` 13, `shadow.rs` 7, `memory.rs`, `list.rs`, `copystat.rs`, `draw.rs`) | `mach_vm_allocate` (reserve), `mach_vm_protect` (commit and protect), `mach_vm_deallocate`, `mach_vm_region` (query) |
| `VirtualAlloc2` with `MEM_RESERVE_PLACEHOLDER`, `MapViewOfFile3`, `UnmapViewOfFile2`, `CreateFileMappingW` (`SEC_RESERVE`) | `xmem.rs`: `XMemAllocatePhysicalPages`, `XMemMapPhysicalPages` and scatter, `XMemVirtualAlloc` | One Mach memory entry per physical-page pool (`mach_make_memory_entry_64`), mapped with `mach_vm_map` at fixed addresses (`VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`) |
| `MEM_WRITE_WATCH`, `GetWriteWatch`, guard-page tracking with a vectored handler | `baremetal-gpu/src/watch.rs` | Not needed once the GPU reads title memory directly (zero-copy). Dirty tracking, if wanted, is `mach_vm_protect` plus a Mach exception handler |
| `FlushInstructionCache` | loader patches | no-op on x86-64; `sys_icache_invalidate` on arm64 |
| `LoadLibraryExW(path)` of the prepared image | `windows.rs` | not used: `native::image` maps the PE itself |

Why the Wine path is slow here: one 64 KiB view per page (`MapViewOfFile3`) makes every `VirtualProtect` cost a wineserver round trip. The platform page pool avoids it, since one pool is one VM object and a protect over a range of mappings is one call (tested in `one_protect_call_covers_many_mappings_of_a_pool`).

Host pages (malloc, stacks, Metal) are never unmapped or mapped over: [native-host-2.md](native-host-platform.md#host-pages-are-never-unmapped-or-mapped-over).

### Threads and synchronisation

| Win32 | Where | macOS |
|-------|-------|-------|
| `CreateThread`, `GetCurrentThreadId`, `SuspendThread`, `ResumeThread`, `GetThreadContext`, `SetThreadPriority`, `NtQueryInformationThread`, `Sleep`, `SwitchToThread` | loader (`threads.rs`, `stacks.rs`, `crash.rs`), HLE (`kernel.rs`, `apu.rs`, `audio`, `lifecycle.rs`), GPU (`queue.rs`) | pthreads (through `std::thread` for stack size and name), `pthread_threadid_np`, `thread_suspend` and `thread_get_state` on the Mach thread port for suspend and context, `pthread_setschedparam` |
| `CreateEventW`, `SetEvent`, `ResetEvent`, `CreateSemaphoreW`, `WaitForSingleObject`, `WaitForMultipleObjects`, `CloseHandle`, `DuplicateHandle` | HLE (`lifecycle.rs`, `dstorage.rs`), GPU (`fence.rs`, `host.rs`) | `baremetal_platform::sync::{Event, Semaphore}` behind a handle table (`host_posix.rs`). `WaitForMultipleObjects` across mixed kinds needs one waiter structure: events and semaphores register on it, files and sockets use `kqueue`, timers use `EVFILT_TIMER` |
| `WaitOnAddress`, `WakeByAddress*` | std and title code | `os_sync_wait_on_address` (macOS 14.4 and later) |
| Critical sections and SRW locks | inline in the title's CRT, over `ntdll` | `RtlEnterCriticalSection` and `RtlAcquireSRWLock*` on `os_unfair_lock` or the wait-on-address primitive; not yet reached |
| DLL thread notices (`DLL_THREAD_ATTACH` through a TLS callback registered in `.CRT$XLY`) | `baremetal-loader/src/threads.rs` | The Windows loader calls each thread's callbacks for us today. Natively `spawn_title_thread` is the one place threads start in title code, so it must send the notices. Not yet done |

On macOS, `run-native.sh` and `native-setup.sh` stage `baremetal` inside `baremetal.app`, `window.rs` shows `<console> (<commit>)` in the HUD (`build.rs` watches `HEAD` and `commondir` refs), and `BAREMETAL_TITLE_QOS` (below) optionally promotes title threads: [native-host-2.md](native-host-platform.md#game-mode-bundle-hud-commit-and-opt-in-title-qos-29).

### Files

| Win32 | Where | macOS |
|-------|-------|-------|
| 27 path-taking calls (`CreateFileW/A`, `CreateFile2`, `DeleteFile*`, `FindFirstFile*`, `GetFileAttributes*`, `MoveFileExW`, `CreateDirectoryW`, `GetDiskFreeSpace*` and the C runtime's `fopen`, `_wopen`, `_stat64i32`, ...) | `baremetal-hle/src/modules/files.rs` rewrites drive paths, then calls the host | `open`, `stat`, `opendir`/`readdir` (or `getattrlistbulk`), `rename`, `statfs`. Paths go through the same drive rewrite; wide to UTF-8 conversion is the new part |
| `ReadFile`, `WriteFile`, `SetFilePointerEx`, `GetFileSizeEx`, `FlushFileBuffers`, overlapped I/O with events or completion ports | `files.rs`, `dstorage.rs`, `storage.rs` | `pread`, `pwrite`, `fcntl(F_NOCACHE)`; overlapped I/O on a worker pool, or `kqueue`/`dispatch_io` for DirectStorage's queues |
| `CreateFileMappingW` on files, `NtQueryVolumeInformationFile` | `dstorage.rs`, `files.rs` | `mmap`, `fstatfs` |
| `CreateHardLink` | blob cache (`baremetal-gpu`) | `link` (APFS has no 1024-link limit; see `docs/macos.md`) |

The CRT's `rename` and `_wrename` use Darwin's `renamex_np` with `RENAME_EXCL`. If the filesystem returns `ENOTSUP`, the shim checks the destination without following symlinks, then renames. This fallback can overwrite a destination created between the check and the rename. Both paths report `EEXIST` when they detect an existing destination, including a dangling symlink. [MSVC documents `EACCES`.](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/rename-wrename?view=msvc-170)

### Exceptions: SEH and vectored handlers

| Win32 | Where | macOS |
|-------|-------|-------|
| `AddVectoredExceptionHandler` | `crash.rs` (reporter), `watch.rs` (write-guard faults: `EXCEPTION_ACCESS_VIOLATION`, `EXCEPTION_CONTINUE_EXECUTION`), `masked.rs` (resumes patched stores) | `sigaction(SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP)` with `SA_SIGINFO | SA_ONSTACK`, translating `ucontext` into a Windows `CONTEXT` and `EXCEPTION_RECORD`. Where signals are too coarse (a fault inside `os_sync`, debugger interplay), a Mach exception port with `EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES` and `thread_get_state` |
| `SetUnhandledExceptionFilter`, `RaiseException` | `kernel.rs`, `crash.rs`, title CRT | Last in the handler chain; `RaiseException` becomes a `longjmp`-free walk of the same chain on the calling thread |
| `RtlLookupFunctionEntry`, `RtlVirtualUnwind`, `RtlCaptureContext`, `RtlAddFunctionTable`, `RtlCaptureStackBackTrace` | `crash.rs` (stack walks), title SEH and C++ exceptions | Pure computation over the image's `.pdata` and `UNWIND_INFO`; the walker in `crash.rs` already does it from bytes and moves over. Windows' dispatch (`RtlDispatchException`, `RtlUnwindEx`, `__C_specific_handler`) must be ours, since the OS no longer does it |

Known Rosetta constraint of the Wine route, from `docs/macos.md`: a fault inside a masked or `vcvtps2ph` store cannot be resumed, so `masked.rs` patches those stores. The arm64 host does not need it: the lifted code does masked stores itself.

### TLS

| Win32 | Where | macOS |
|-------|-------|-------|
| Static TLS (`gs:[0x58]` array, `_tls_index`, TLS directory, TLS callbacks) | `baremetal-loader/src/tls.rs` redirects exe loads; `baremetal-pe` reads the directory | `native::teb` builds the array and per-thread blocks from each image's TLS directory and assigns each image its own index, so the redirect is not needed |
| `TlsAlloc`, `TlsGetValue`, `TlsSetValue`, `TlsFree`, `FlsAlloc`... | title and C runtime | `host_posix.rs`: 64 slots at `TEB+0x1480`; `TlsFree` zeroes the slot in every live TEB (`teb::clear_tls_slot`), so a slot handed out again reads 0. `Fls*` (`host_posix/system.rs`) tracks up to 4,096 slots per thread with a generation per slot and runs `PFLS_CALLBACK_FUNCTION` destructors on `FlsFree` and at thread exit (#559); TLS expansion slots beyond 64 are not done |
| `GetLastError`, `SetLastError` | everywhere | `TEB+0x68` |

### Time

| Win32 | Where | macOS |
|-------|-------|-------|
| `QueryPerformanceCounter` and `Frequency`, `GetTickCount(64)` | HLE `runtime.rs`, `xgameruntime.rs`, `kernel.rs`, GPU `queue.rs` | `mach_absolute_time` with `mach_timebase_info` (or `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`); `host_posix.rs` uses `Instant` with a 1 GHz counter |
| `GetSystemTimePreciseAsFileTime`, `GetLocalTime` | HLE | `clock_gettime(CLOCK_REALTIME)` and the 1601 epoch offset |
| `Sleep`, waitable timers | HLE | `nanosleep`; `EVFILT_TIMER` for waitable timers |

### Not in these groups, still needed

Window and input (`CreateWindowExW`, message loop, XInput; `lifecycle.rs`, `gameinput.rs`) go to AppKit and `GameController`. Media Foundation video (`media.rs`) would go to AVFoundation. (Sockets, audio and the audio decoder are done: see the table above.) Crypto (`bcrypt`, `crypt32`) goes to CommonCrypto and Security. These are each separate pieces of work, after the core is up.

## The platform seam

`crates/baremetal-platform` has one API and two backends, chosen by `cfg`. It is plain functions and types, not a trait: nothing needs to be generic over the OS at run time, and the title-facing code calls the same names either way.

```rust
// mem: all unsafe, all return io::Result
page_size() / granularity()               // macOS: the page size; Windows: 64 KiB
reserve(at: Option<usize>, len)           // no access; `at` exactly or fail
alloc(at, len, Protect)                   // reserve and commit in one step
commit(addr, len, Protect)                // inside a reservation
protect(addr, len, Protect) -> Protect    // returns the previous protection
decommit(addr, len)   release(addr, len)  // Windows: the whole reservation
query(addr) -> Option<Region>             // VirtualQuery / mach_vm_region
PagePool::new(len)                        // one OS memory object
pool.map(offset, len, at, Protect)        // map any part of it, anywhere or at `at`
unmap(addr, len)   flush_icache(addr, len)
// thread
spawn(name, stack_size, FnOnce() -> u32) -> Thread    Thread::{id, join}    current_id()    sleep()
// sync
Event::{new(manual, initial), set, reset, wait(timeout)}    Semaphore::{new, release, wait}
wait_on_address(&AtomicU32, expected, timeout)    wake_one    wake_all
```

`Protect` wraps the raw OS value (`PAGE_*` or `VM_PROT_*`) so that a value `VirtualProtect` returned can be passed back as it came; use the constants (`READ`, `READ_WRITE`, `READ_EXECUTE`, ...).

Two documented differences between backends. On Windows `PagePool::map` at an address needs that range free (it makes a placeholder to map over), where on macOS it replaces what is there, as `MAP_FIXED` does. And Windows addresses are 64 KiB granular where macOS ones are page granular (16 KiB); `host_posix::VirtualAlloc` makes up for it by reserving a granule more and giving the ends back.

What moved so far: `windows.rs` (IAT slot writes), `thunks.rs` (import stub block) and `tls.rs` (thunk page, code patching) use `mem`, and so does the physical-page half of `xmem`. The Wine tests of `baremetal-loader` and `baremetal-hle` pass unchanged. The rest follows the order of the tables above: `crash.rs` and `masked.rs` (protect and query), then threads and events in HLE and GPU, then `watch.rs`, which the native host drops.

`PagePool` also has: `base()` (the pool's permanent whole mapping; lazy on Windows, where it can fail for a huge pool), `window(offset, len)` (bytes through `base`, or a view of their own when `base` failed), `map_over(offset, len, at, prot)` (map over part of the caller's reservation, a placeholder on Windows), `mem::unmap_over` (back to no access, or a placeholder), `new_lazy` (Windows: reserve only, commit with `mem::commit`) and, on macOS, `memory_entry()`.

Under Wine `xmem` still maps one view per run of consecutive pages the title passes in one call, so a title that maps page by page (scatter, `CopyPageMappings`) still pays one view per 64 KiB. Merging those needs a mapping model that is not page granular, which the write-guard code (`watch.rs`) assumes; left as it was.

## Interfaces for the recompiler

The recompiler produces arm64 code for the title's functions and runs it in an arm64 host process with the same loader, runtime and HLE. The host as built (`crates/baremetal-rt`, `baremetal_hle::arm64`, `apps/baremetal/src/native_arch.rs`) and how to run it (`tools/macos/run-native.sh --lifted <lift folder>`) are in [recompiler.md](recompiler.md), "Running the lifted title on `dev`". What it can rely on:

1. **Guest addresses are host addresses.** `NativeImage::map` is arch-neutral and maps the image at its preferred base (the arm64 host binary must also stay clear of `0x1_4000_0000` and up; use a linker `-image_base` or a custom segment layout if it does not). Title pointers can be passed to HLE functions as they are, and `PagePool` mappings give the same identity for GPU and physical-page memory. Recompiled code is keyed by guest RVA, so the `.pdata` function table, vtables, jump tables, and the IAT stay valid.
2. **Calling an HLE entry point.** Today the registry holds addresses (`registry()` returns `HleExport { name, address }`) of `extern "system"` Rust functions: System V on x86-64, AAPCS64 on arm64, both the host's C ABI. The recompiled caller reads the Windows x64 argument registers from its virtual register file (`rcx, rdx, r8, r9`, then the stack above the 32-byte shadow space), calls the function with them as native integer arguments (`x0..x7`, then the stack), and writes `rax` from `x0` (and `xmm0` from `d0` for a float return). No GS swap, no register saving beyond what recompiled code does for its own state. To do this for floats the recompiler needs each export's signature class; add `sig: &'static str` to `HleExport` (for example `"pp,i->i"`), filled by `hle_export!` from the Rust signature, with the `extern "win64"` exports marked. Until then only integer and pointer signatures can be called.
3. **Imports.** `bind_imports` and `ImportResolver` are reused as they are; the recompiler gives the resolver its own stub generator instead of `StubBlock` (a native call stub for an arm64 host, or a direct branch).
4. **TLS and the TEB.** Recompiled code lowers `gs:[off]` to `[teb_base + off]`, with `teb_base` in a reserved register or in the thread context struct passed to every recompiled function. The layout is the one in `native::teb` (`OFF_*`): `0x30` self, `0x58` TLS array, `0x60` PEB, `0x68` last error, `0x1480` TLS slots, `0x08` and `0x10` stack bounds. `teb::register_tls` and the per-thread block construction (`ThreadTeb::new`) move to be arch-neutral; they have nothing x86-specific except the `host_tsd_base` search, which an arm64 host does not need (there is no second GS base, so the bridge's swap disappears, and a host call is a plain call).
5. **Threads.** Title threads start through `spawn_title_thread`, which the recompiler replaces with a version that allocates the thread's context, sets the stack, and enters recompiled code at the start routine's address.
6. **Exceptions.** A fault in recompiled code arrives as `SIGSEGV` or `SIGBUS` with a host PC. The recompiler gives the host a side table from host PC ranges to guest RIP and a way to rebuild the guest register file (as `Mach` thread state or from the saved context), so the host can run the vectored-handler chain with a Windows `CONTEXT` and `EXCEPTION_RECORD`, and either resume (`EXCEPTION_CONTINUE_EXECUTION`: re-enter at the recompiled block for the faulting guest instruction) or unwind. C++ and SEH unwinding use `.pdata` and `UNWIND_INFO` over the guest context (the walker in `crash.rs` is portable and moves into `native`), and handler and `__finally` addresses are guest addresses of recompiled functions. `RaiseException` and the HLE's own failures enter the same dispatcher.
7. **Self-modifying and patched code.** `masked.rs` patches (stores Rosetta cannot resume) are unneeded under the recompiler, which lowers them itself.

On arm64, the loader keeps each thread's 16 MiB lifted guest stack with its thread
environment block (TEB). Thread teardown releases the original allocation after
removing the TEB from the live-thread list. The 64 MiB minimum for the separate
host stack accommodates nested lifted calls.

## Exceptions, threads and files on macOS (`native::seh`, `host_posix`)

**Faults in lifted code.** The runtime (`baremetal-rt`, `install_fault_hook`) catches SIGSEGV, SIGBUS, SIGILL, SIGFPE and SIGTRAP in lifted code and runs the host's hook on the faulting thread, below the fault, with the lifted CPU state as of the last spill (`baremetal_rt::Fault`). The host turns that into a Windows `CONTEXT` and `EXCEPTION_RECORD`, and `dispatch` runs the vectored handlers, then walks the frames (`unwind::lookup`/`virtual_unwind`) calling each language handler (`__C_specific_handler` is ours: scope tables, `__except` filters, `__finally` via `RtlUnwindEx`), then the unhandled filter. Continuing or unwinding ends in the runtime's `resume` (`native::guest`). Recompiled code raises its exceptions (`RaiseException`) through the runtime, which calls `raise_record`. Access violations carry the read/write flag and address (`info[0]`, `info[1]`). The Rosetta host's signal entry (`seh::signal`, which told title code from host code by GS) was removed with Rosetta support (#196); see git history before that change.

The probe must be built with `-fasynchronous-unwind-tables -fexceptions -Xclang -fasync-exceptions` (gnullvm clang supports `__try/__except/__finally`; without async EH clang drops the `__except` around plain loads and stores).

Limits: `RtlUnwindEx` unwinds from the exception being dispatched on the thread (a call from title code outside a dispatch returns); C++ handlers (`__CxxFrameHandler`) are not provided; unwinding stops at host frames (a host function that calls back into title code is not crossed); `SetThreadContext` is not done.

**`DebugBreak`** is `RaiseException(EXCEPTION_BREAKPOINT, 0, 0, NULL)` for its caller (`_baremetal_DebugBreak`, a tail call into `_baremetal_RaiseException`), so a vectored handler or `__except` takes it and, with none, it is unhandled as on Windows; it is not a no-op. Guess: Windows runs an `int3` inside `DbgBreakPoint`, so its record names that address and has one parameter (0); here the address is the caller's return address, the record has none, and a handler that continues resumes after the call.

**`MiniDumpWriteDump`** writes a small minidump for the title's crash reporter: see [native-host-2.md](native-host-platform.md#minidumpwritedump-dbghelpdll) (#10).

**`FormatMessageW`** (`host_posix/system.rs`) does the part Microsoft Learn documents that a library uses: `FROM_SYSTEM` (an `HRESULT` of a Win32 error too), `FROM_STRING` with `%1`..`%99` inserts (`!s!`, `!ls!`, `!ws!`, `!d!`, `!i!`, `!u!`, `!x!`, `!X!`) and the escapes `%0`, `%n`, `%t`, `%%`, `%.`, `%!`, `% `, `IGNORE_INSERTS`, `ARGUMENT_ARRAY` or a `va_list`, `ALLOCATE_BUFFER` (leaked, as `FormatMessageA`'s: `LocalFree` keeps nothing to free) and `MAX_WIDTH_MASK`, which drops the system text's closing line break. Other sources (`FROM_HMODULE`), flags, `printf` forms or a null string argument fail with `ERROR_INVALID_PARAMETER`. System texts are Windows' English ones for a few common errors. Guesses: an id with no text gives `Error 0x%08X` where Windows fails with `ERROR_MR_MID_NOT_FOUND`, since a title logging it is better served by the number; a width other than 0 or `0xFF` does not wrap lines. `_ldsign` is `_dsign` (`long double` is `double` on this ABI): nonzero (`0x8000`) when the sign bit is set, as Microsoft Learn's floating-point primitives promise.

**Threads.** `spawn_title_thread_with` sends `DLL_THREAD_ATTACH` before and `DLL_THREAD_DETACH` after the start routine to every image registered with `register_thread_callbacks` (`run_entry` registers the main image). `CREATE_SUSPENDED` holds the thread at a gate (the thread reads its suspension count and marks itself running under one lock, so a `SuspendThread` while it starts either parks it at the gate or finds it running); once running, `SuspendThread` is `thread_suspend` on the Mach port, retried briefly until the thread is in title code (so it holds no host lock), and `GetThreadContext` cannot read the title's registers: they are the lifted code's `Cpu`, not the thread's (the Rosetta host read them with `thread_get_state` until #196). Waits on several objects use one epoch counter that every signal bumps (it wakes sleepers only while a thread is in such a wait, so a signal with none makes no system call); wait-all takes under a lock and gives back what it took if it cannot take all. Critical sections, SRW locks and condition variables live in the title's own structures over `wait_on_address`. Not done: mutexes (`CreateMutexW`), waitable timers, APCs, `SetThreadContext`, thread priorities.

**Loader tests in parallel (#148).** The loader's lib tests run in one process and share its state, so a test must not leave that state pointing at memory it frees. A `teb::register_tls` registration lasts for the process: every thread that makes its TEB later copies the template. A test's template on its own stack made other tests' new threads read a freed stack and crash in `ThreadTeb::new`. Thread notices are process-wide too: every title thread a test starts calls the callbacks of every image another test registered, even after that test unmapped the image. Tests that register images for thread notices, start title threads or set the write watch's image range (`run_entry` does) take turns under `native::title_state_lock`. The hle and gpu suites still run with one test thread in `tools/macos/verify.sh`.

**Files.** `host_posix/files.rs` mirrors the calls `modules/files.rs` hands to the host's kernel32 on Windows, on `std::fs`: drives are mounted folders (`mount`, `mount_at`), a drive path is resolved under its folder (`..` stops at the root), other paths just get `/` for `\`. The Windows path is untouched. Persistent storage (`storage.rs`) mounts its folder through it on macOS. Synchronous reads, writes, seeks and `SetEndOfFile` serialize access to the shared file position on each handle. Overlapped reads and writes complete before returning and leave that position unchanged. `OPEN_ALWAYS` with `GENERIC_READ` can create a file or open an existing read-only file. Read-only handles from `OPEN_ALWAYS`, `CREATE_NEW` and `CREATE_ALWAYS` reject `WriteFile` and `SetEndOfFile` with `ERROR_ACCESS_DENIED`. `TRUNCATE_EXISTING` requires `GENERIC_WRITE` or `GENERIC_ALL`. A request with neither bit returns `ERROR_INVALID_PARAMETER` and preserves the file contents. A handle opened with `FILE_APPEND_DATA` and no other write access writes at the end of the file whatever the offset, as Windows does. The C runtime's `fopen`/`_wopen`/`_stat64` are in `host_posix/ucrt` (below). Not done: `GetDiskFreeSpace`, `CreateFile2`, file mappings, share modes. A nonzero-length overlapped read starting at or past EOF completes with zero bytes, records `STATUS_END_OF_FILE`, and signals its event if present. Both `ReadFile` and `GetOverlappedResult` report `ERROR_HANDLE_EOF`. Partial reads succeed with the bytes available, and synchronous EOF reads and zero-length requests succeed with zero bytes. `MoveFileExW` and `CopyFile2` (`host_posix/system.rs`) honour the caller's collision flags, as Win32's documentation gives them: without `MOVEFILE_REPLACE_EXISTING` (1) an existing destination fails the move with `ERROR_ALREADY_EXISTS` (183), by an exclusive rename (`renamex_np(RENAME_EXCL)`, or a check on a volume without it such as exFAT; a case-only rename of a file with one name still goes, two hard links of one file collide); `COPY_FILE_FAIL_IF_EXISTS` (1 in `COPYFILE2_EXTENDED_PARAMETERS.dwCopyFlags`, null parameters mean no flags) fails the copy with `HRESULT_FROM_WIN32(ERROR_FILE_EXISTS)` (0x80070050) by creating the destination `O_EXCL`. Both leave the destination alone (#497, #528). Other flags change nothing: `MOVEFILE_COPY_ALLOWED` does not copy across host volumes (`ERROR_NOT_SAME_DEVICE`), and the copy progress routine is never called. `SetFileTime` and `SetFileAttributesW` still succeed and change nothing (shortcut), and say so once each as a warning.

**dstorage on files.** `open_for_reading` calls `host_posix::files::translate`. dstorage signals no Win32 events today (completion is the status array; the fence methods are not implemented), so nothing there needs `sync::signalled`; when fences are added, a host event set by them must be followed by `sync::signalled` so waits on several objects see it. Still open: `FileExt::read_at` on the worker pool, no `kernel_will_write` once the GPU shares memory, `mmap` paths through `baremetal-platform`.

**dstorage read errors.** A file read goes on through short reads and tries `EINTR` again, as `read_exact` does (`fill_at`; this process takes many signals), so a signal no longer fails a request. A failed request's log line (`dstorage: request failed`) gives the host's error with its `errno` and kind. Host errors reach the title as the Win32 codes Windows gives for them, the inverse of the UCRT's `_dosmaperr` table: `EBADF` is `ERROR_INVALID_HANDLE`, `EMFILE` and `ENFILE` `ERROR_TOO_MANY_OPEN_FILES`, `ENOMEM` `ERROR_NOT_ENOUGH_MEMORY`, `EINVAL` `ERROR_INVALID_PARAMETER`, `ENOSPC` `ERROR_DISK_FULL`, `ENOENT` and `EACCES` or `EPERM` as before, and `EIO` and the rest `ERROR_READ_FAULT`. Before, everything but the last two was `ERROR_READ_FAULT` and the log dropped the `errno`, so the 179 `hr=0x8007001e` failures before a crash on #110 could not be told apart.

**dstorage: a request that panics.** A panic while a worker ran a request (a bug of ours) killed that worker and left the read marked running for good, so every status entry behind it stayed pending and the title polled it forever (#446: `running 1`, no failure, 630,000 polls). The worker now catches it: the request fails with `E_FAIL`, which no other failure uses, its status entry completes, and the worker goes on. The panic hook still prints where, and the request's failure line says `panicked`. The pending warning (`a status entry is still pending`) now also lists the reads running longest: for how long, on which worker (`dstorage N`), and the file, offset and options. One that has run for seconds is a read that does not return, such as a stalled `pread`, not a panic.

## Running a title natively (`baremetal run` on macOS)

`baremetal run [--unimplemented trap|zero] [--strict] <exe>` maps the PE with `native::NativeImage`, registers its TLS, sets `runtime::set_main_image`/`set_image_path`, binds imports (unresolved ones get logging stubs that act on `UnimplementedPolicy` when *called*; loading never stops, and a per-DLL summary is printed), and stops. `--list-imports` also prints every import as `native (hle|host|title)` or `STUB`; `--execute` mounts `G:` (the title's folder) and `T:` (temp under the data dir), sets the title and console, and starts the main thread with `native::run_entry`. `--list-imports` and no-flag runs never execute title code. The x86-64 Rosetta host was linked with `-pagezero_size 0x1000` (`apps/baremetal/build.rs`), since its default 4 GiB `__PAGEZERO` was the whole range 32-bit `XMemAlloc` results must come from; that link argument was removed with Rosetta support (#196). Not done: the title's own DLLs (`load_title_dlls` equivalent), the window, GPU and audio.

## Next steps, in order

1. Merging Wine's views for scatter maps. (`xmem` and `dstorage` are ported to macOS; a 32-bit `XMemAlloc` or `XMemVirtualAlloc` finds no address on macOS until the host executable is linked with a small `-pagezero_size`, since the default 4 GiB `__PAGEZERO` is the whole low range; and a committed page without access reports as reserved to `XMemVirtualQuery`.)
2. (done) Exceptions on macOS. Left: C++ exceptions (`__CxxFrameHandler`), a Mach exception port for host-code faults and debuggers.
3. (done) Thread notices, suspension, waits, locks. Left: mutexes, timers, `SetThreadContext`.
4. Files: disk space.
5. Move the remaining `cfg(windows)` HLE modules to compile on macOS with their Win32 calls behind `baremetal-platform`: `lifecycle` (window, `NSWindow`), `net`, `apu`/`audio` (CoreAudio), `media`.
6. Cheaper crossings: inline the TEB-only host calls (`GetLastError`, `TlsGetValue`, `GetCurrentThreadId`) in the stubs; batch crossings for hot calls.
7. Add `sig` to `HleExport`, generate bridge stubs from it (float arguments through the System V bridge, a recompiler-facing description).
8. Boot the real title loader path on macOS: `prepare`/`load_title_dlls` equivalents for the title's own DLLs, `runtime::set_main_image`, the `apps/baremetal` front end on macOS (`baremetal run --native`).
9. Metal backend against `PagePool`, and the recompiler against `NativeImage` and the bridge's register-file calling rule above.

### The C runtime (`host_posix/ucrt`)

`api-ms-win-crt-*.dll` and `ucrtbase.dll` resolve to Rust functions over libSystem, tried before kernel32's table. `msvcp140*` is not served by name: the title's own copy (C++ runtime, `__CxxFrameHandler`) is loaded from its folder. `vcruntime140`'s own copy is loaded the same way when it ships one; when it ships none, the host falls back to `vcruntime140`'s kernel-table functions (`__C_specific_handler`) and, since the ucrt serves it then, its memory and string functions (`memset`, `memcpy`, ...; #104) too. The HLE `exit` runs the `atexit`/`onexit` handlers and flushes streams before ending the process on this path (`abort`/`terminate` do not). A title linked against the dynamic UCRT needs nothing else of it. The rules that matter:

- `wchar_t` is two bytes: wide strings are UTF-16 and the host's `wcs*` is never called. Narrow strings are UTF-8; `mbstowcs` and `wcstombs` convert, and fail with `EILSEQ` on a bad sequence or a lone surrogate.
- The counted copies (`strncpy`, `strncat`, their `wcs` and `_s` forms) read no further than their count: a counted source need not hold a NUL within it, such as a fixed-size field. The `_s` forms also stop at the room left in the destination (that many units without a NUL is already `ERANGE`), and an error empties the whole destination, as the CRT does, so a failed `strcat_s` leaves no old string.
- `printf` and `scanf` are our own engine (`ucrt/format.rs`), not macOS's. `__stdio_common_v{s,sn,f}{w,}printf[_s]` and `...v{s,f}{w,}scanf` read the Windows `va_list` (a pointer to 8-byte slots, floats as doubles), honour the MSVC option bits (standard `snprintf` behaviour, legacy NUL termination, ISO wide specifiers) and the `_s` buffer rules, and format `%ls %hs %S %C %I64d %I32d %zu %p %a`, `inf`, `-nan(ind)` as the CRT does. A buffer too small is handled per mode, as the CRT's headers pick it: legacy NUL termination (`_vsnprintf`, `_vsnwprintf`) returns a text that fills the buffer whole without a NUL and cuts a longer one without a NUL (-1); no option (ISO `vswprintf`, `_vswprintf_c_l`) always ends a cut text in a NUL (-1). No buffer with a count of 0 returns the length in every mode, the sizing idiom.
- `long double` is a 64-bit `double` in the Windows x64 ABI, so the `l` math forms and `nexttoward`'s target are doubles (`nexttowardf` steps toward its double target, not one rounded to a float).
- `strtod` and its relatives scale a hexadecimal float with one `scalbn`, so what `%a` writes reads back exactly down to the subnormals (`0x1p-1074`), and a zero mantissa stays 0 whatever its exponent (`0x0p2000` was read as an infinity).
- A function with a `float` or `double` argument is `extern "win64"` and declared to the bridge (`declare_win64`) when looked up; everything else is `extern "system"`. `lldiv` returns through the hidden pointer Windows passes in `rcx`.
- Callbacks (`qsort`, `bsearch`, `_initterm`, `_execute_onexit_table`, `signal`/`raise`, the invalid-parameter handler) are title functions called with `call_win64`. `qsort` is a merge sort over a copy, so an inconsistent comparator cannot panic the host.
- `strtod`, `strtof`, their wide forms and `scanf`'s floats set `ERANGE` for an underflow to zero (nonzero digits read as 0, such as `1e-400`) as for an overflow, as Microsoft documents; zero digits and subnormals do not.
- `FILE*` is a leaked 16-byte block the title never reads; behind it is a stream shared with the descriptor `_fileno` returns, over `files::translate` paths (so `G:\` works). Reads are buffered, writes are not. Text mode drops `\r` before `\n` on reads and writes `\n` unchanged. `_filelength`, `_tell`, `_eof` and their 64-bit forms return -1 with `EBADF` for a descriptor that is not open, as Microsoft documents. `_read` of a descriptor not open for reading returns -1 with `EBADF`, as Microsoft documents, not the 0 of an end of file. A failed seek leaves the position alone and sets `errno` as Microsoft documents for `_lseek`: `EBADF` for a bad descriptor, `EINVAL` for a bad origin or a position before the start of the file (`fseek` too).
- `_findfirst*`, `_findnext*` and `_findclose` set the `errno` Microsoft documents: `EINVAL` for a null file specification or out structure and for a `_findnext` that fails for a reason other than no more files (such as a bad handle), `ENOENT` when nothing (more) matches and for any `_findclose` failure.
- `errno` is per thread (`_errno()`), with the Windows numbers (`EDOM` 33, `ERANGE` 34, `STRUNCATE` 80). The math functions set `EDOM` for a NaN from numbers and `ERANGE` for an infinity from finite ones. `remquo` stores the sign of `x / y` and the low three bits of the quotient's magnitude (taken from `|x| mod 8|y|`, so they hold for huge quotients too). The checked `float` wrappers (the `unary!`/`binary!` forms such as `expf`, `powf` and `fdimf`), `ldexpf`, `scalbnf`, `scalblnf` and `nextafterf` check the result after rounding it to a float, so a float overflow sets `ERANGE`; `fdim`, `ldexp`, `scalbn`, `scalbln`, `_scalb`, `nextafter` and `nexttoward` set it on overflow too. Underflow (a result rounded to zero or a subnormal) leaves `errno` alone, for all of them.
- `rand` is the CRT's linear generator, per thread, seed 1: `srand(1)` gives 41, 18467, 6334 as on Windows.
- `argv`, `argc`, the command line and the environment come from the host process, or from `baremetal_hle::posix::set_command_line` (call it before the title's start-up code runs).

Locale is "C" only (`setlocale` rejects anything else; `localeconv` is the C locale's). `vcruntime140*.dll` is served from the ucrt too when the title ships no DLL of that name, so its `memcpy`, `memset` and friends run (they came back as no-op stubs in a failed load, #104); what the ucrt has not still falls through to the host's kernel table (`__C_specific_handler` and the exception functions). A failed invalid-parameter check calls the title's handler if it set one and returns the error; it does not terminate. `_endthread(ex)` is not served (it needs an exit primitive in the loader's thread spawn); `_get_osfhandle`/`_open_osfhandle`, `_ecvt`/`_fcvt`/`_gcvt`, positional `%1$d` formats and the `_mbs*` multibyte-string family are not either. `ucrt::tests::every_ucrt_import_of_a_dry_run_is_served` checks a `--list-imports` output when `BAREMETAL_UCRT_IMPORTS` names it. The probe (`probe_ucrt` in `tests/fixtures/native-probe/probe.c`) links `ucrtbase.dll` and `api-ms-win-crt-math-l1-1-0.dll` and ran 17 checks under Rosetta until #196 removed that run.

## Known limits of this slice

- Only x86-64 hosts run title code; `native::image` also builds and tests on arm64.
- `host_posix` (kernel32 side) is a few dozen functions, enough for the probe, not a title; the C runtime is complete enough for a title that links it dynamically.
- `VirtualQuery` reports as `AllocationBase` the image or the region of ours (`VirtualAlloc`, `XMemVirtualAlloc`) holding the address, as `XMemVirtualQuery` does; only other memory gets the Mach region's base, which is where a run of one protection starts.
- `VirtualAlloc` reserves 64 KiB granules at 64 KiB boundaries (also for `MEM_COMMIT` alone with no address, as Windows does); `VirtualFree(MEM_RELEASE)` takes a base from `VirtualAlloc` only.
- `VirtualFree(MEM_DECOMMIT)` decommits the pages holding any byte of the range, and with size 0 the rest of the region (all of it from the base), as Windows does. A range that is not inside one region `VirtualAlloc` or `XMemVirtualAlloc` made fails with `ERROR_INVALID_ADDRESS`: it used to decommit whatever the host had there, and size 0 decommitted nothing.
- `VirtualFree(MEM_RELEASE)` of `XMemVirtualAlloc` memory, or of a range `XMemMapPhysicalPages` mapped into, gives its physical-page views back too (`xmem_posix::forget_physical`, as `XMemFreeDefault` does). It used to give back only the address space, so the freed pool stayed in the GPU's pool table and the aliases at an address the next allocation was given: two memories at one title address (issue #15).
- `VirtualFree(MEM_DECOMMIT)` over physical-page views (`XMemVirtualAlloc`'s pool backing, `XMemMapPhysicalPages`) keeps the views and makes them no access, instead of decommitting them (`xmem_physical::decommit`); the rest of the range is decommitted as before. Decommitting put anonymous pages in place of the pool's while the views and the GPU's pool table still showed the pool, so after a recommit the title wrote one memory and the GPU and aliases read another (issue #15). Windows only promises that a recommitted page reads zeros, so a page is zeroed when it is `XMemVirtualAlloc`'s pool backing and no other address shows it: no one else can read it. Other pages keep their bytes, since a page shown at other addresses (aliases, `map_alias`) is still read there, and pages `XMemAllocatePhysicalPages` made outlive their mappings (the title may map them again). Guess: the console keeps those pages' contents too; what it does is unknown, and `BAREMETAL_TRACE_OWNERS` names such a decommit. Zeroing touches every page it zeroes, also those never written.
- File calls (`CreateFileW` and the rest, `host_posix::files::win32_error`) report host errors as Windows does, from one table shared with other callers (`win32_errors::code`, the UCRT's `_dosmaperr` read backwards): `EMFILE` and `ENFILE` are `ERROR_TOO_MANY_OPEN_FILES`, `EBADF` `ERROR_INVALID_HANDLE`, `ENOMEM` `ERROR_NOT_ENOUGH_MEMORY`, `EXDEV` `ERROR_NOT_SAME_DEVICE`, `EINVAL` `ERROR_INVALID_PARAMETER`, `ENOSPC` `ERROR_DISK_FULL`, and as before `ENOENT` (`ERROR_PATH_NOT_FOUND` when the parent folder is missing too), `EACCES`, `EEXIST` and `ENOTEMPTY`. Any other host error is still `ERROR_ACCESS_DENIED`; those above used to be too.
- `FindFirstFile*` and `_findfirst*` match a pattern as Windows matches long names: it is first rewritten as kernel32 does (trailing dots and spaces dropped; a `.` before `*` or `?` may match the end of the name; every `?` matches one character, or none at a `.` or the end; a `*` before dropped dots stops at the name's last `.`), so `*.*` lists every file, `name.*` finds `name` too, and `*.` lists names without an extension. `<`, `>` and `"` in a pattern are those DOS wildcards. Checked against the long-name results of Wine's `test_FindFirstFile_wildcards` table, which runs on Windows too: the only differences are names Windows also matches by their 8.3 short names, which the host has none of.
- TLS images must be registered before the threads that use them; thread notices go to every registered image on every title thread.
- A `PagePool::map` over an existing mapping replaces it silently on macOS.
- `XMemMapPhysicalPages`, its scatter form and the GPU's `map_alias` map only over a region `VirtualAlloc` or `XMemVirtualAlloc` made, over views of ours, or over free address space (`xmem_physical::may_map`). Anything else there (the host's heap, a library, a stack) was replaced silently by the `VM_FLAGS_OVERWRITE` mapping; now the call fails, with one warning per run.
- The relocated-image test picks a free address and maps there a moment later; another thread could take it in between (it has not).
- The probe's `.tls` handling is hand-written (`_tls_used`, `_tls_start`, `_tls_end`), since it links no CRT. A real MinGW or MSVC title brings its own.

## Wine-route fixes ported to the native host (2026-11-26)

The native `run` path applies title patches immediately after mapping, while the
image is writable, before import finalization, TLS, DLL entry points or title
code. The watchdog sites are selected by the original BLAKE3 build identity;
all patches compare the original bytes and image bounds before writing. Output
size and its back-buffer pool check are an atomic group: a mismatch leaves both
unchanged. `NativeImage::finalize` supplies executable protections and flushes the
instruction cache afterwards. These are the Wine build's known 1.0.2.1 sites,
not a claim that the observed `+0x55e56f8` crash is conclusively diagnosed.

| Variable | Native behavior |
|---|---|
| `BAREMETAL_NO_HANG_WATCHDOG` | Defaults to `1` in both native `run` and the launcher. `0` preserves the watchdog. Each patched RVA is logged; unknown builds and byte mismatches are left alone. |
| `BAREMETAL_OUTPUT=WxH` | Optional: `1280x720`, `1664x936`, `1920x1080`, `2560x1440`, `3840x2160`. Changes title output, not window size. |
| `BAREMETAL_RENDER_SCALE` | Optional `0.5` through `1.0`, for the title's own upscaler; FidelityFX's scale is unchanged. |
| `BAREMETAL_UPSCALER` | Optional `6` (title's own) or `7` (FidelityFX). |
| `BAREMETAL_REPORT_HDR=1` | Default off. Report enabled (`1`) only when the window's screen shows HDR (#951); for non-null info, write the screen's luminance (or the Wine-route `[0.0,1600.0,1000.0]` headless). |
| `BAREMETAL_MESH_OVER_LIMIT=1` | Default guard refuses mesh outputs above 32,768 bytes before conversion, warning and counting the refusal, by Metal's own count ("Mesh programs over Metal's output limit" below). `1` bypasses only this first guard: the pipeline builder and Metal itself still refuse such a pipeline. |
| `BAREMETAL_MESH_FIT=0` | Default on: a linked mesh program over the limit is made to fit (outputs reordered, then drawn in four passes). `0` leaves it as linked, so it is refused as before; for comparing pictures. |
| `BAREMETAL_RECT_STAGE_IN=0` | Default on: a described pipeline's rectangle list whose vertex shader takes stage-in attributes is drawn as strip instances ("Described rectangle lists with stage-in attributes" below). `0` refuses such a pipeline as before (`rectangle output expansion of stage-in vertex attributes is not supported (BAREMETAL_RECT_STAGE_IN=0)`); for comparing pictures. |
| `BAREMETAL_GFX_PAGE_TABLE=0` | Default on: a described graphics pipeline whose vertex or pixel shader reads title memory at computed addresses is given the page table, as compute, mesh and guessed pipelines are. `0` refuses it as before (`reads title memory through the page table in a graphics pipeline`); for comparing pictures. |

The pool-trap step-over was removed with Rosetta support (#196); see git history before that change.

HDR presentation recognizes an `R10G10B10A2_UNORM` source only with the HDR switch
on. The drawable worker selects `BGR10A2Unorm`, `itur_2100_PQ` and
`wantsExtendedDynamicRangeContent`, preserving PQ values through the copy shader,
as in [Apple's direct color-space presentation guidance](https://developer.apple.com/documentation/metal/using-color-spaces-to-display-hdr-content).
Layer changes are serialized with drawable acquisition; stale SDR/HDR drawables
are discarded if the source changes while acquisition is pending. SDR restores
the layer's original settings. Other formats keep SDR behavior. There is no
custom tone mapper or display-capability negotiation; the existing BGRA8 frame
capture returns no image for HDR rather than treating packed 10-bit data as BGRA8.

Native mesh-stage creation and mesh dispatch are still absent (`gfx.rs` uses a
vertex/fragment pipeline descriptor; native glue requires a vertex stage). The
new guard measures and rejects oversized translated mesh stages, but bypassing
it does not make those pre-existing unsupported mesh pipelines render.

`run-native.sh` inherits exported `BAREMETAL_*` variables directly. No game was run
for this port; build and synthetic regressions cannot establish visual correctness
or whether it prevents the three-minute crash.


## Reverb and convolution DSP (`chad.dll`), a CPU fallback (`BAREMETAL_GUESS_DSP=1`)

The title's audio DSP coprocessor convolves blocks of float samples with an impulse response
(`crates/baremetal-hle/src/modules/dsp.rs`). `XDspActivate`'s `StreamDesc::ir` holds that response,
but in the hardware's own partitioned frequency-domain layout, which is not documented anywhere
we have found, so it is not read. Issue #17: outputs were always zeroed, so reverb and
convolution effects played back silent (dry sound, which does not go through this path, was
unaffected).

Guess, marked in code (`synthetic_ir`, `convolve_merged`), off by default behind
`BAREMETAL_GUESS_DSP=1` since it is unverified against a real run (without the variable, behaviour
is unchanged: silence, as before): a convolution stream (`StreamDesc::kind == CONVOLUTION`) gets a
fixed, deterministic ~100 ms (4,800 tap at 48 kHz) synthetic decaying-noise impulse, unrelated to
the title's own response, convolved with the input per channel and scaled by the command's
`gains`. `gains` is itself a second guess: it is read as one gain per output channel, as likely to
actually be `[dry, wet]`, in which case a mono stream's second element is never read.

The tail is carried across blocks (`Stream::history`, the last `ir.len() - 1` frames of input,
fed back in as the start of the next block) rather than reset at every boundary, so a continuous
input does not click at the block rate. This is still a CPU-fallback coloration, not the title's
actual reverb: a real room's decay is 300 ms or more, well past what a per-sample scalar
convolution can do without an FFT-based engine. `Stream::scratch` is reused every call instead of
allocating, and the title's input is always copied into it before any write to the output buffer,
in case the two happen to alias.

`BAREMETAL_TRACE_DSP=1` logs the leading floats of a convolution stream's own `StreamDesc::ir` at
activation (`trace_ir`). It exists to let a future run with the real game settle what format that
data is actually in (time-domain samples, in which case `ir_floats` for a given `ir_seconds` would
land near `ir_seconds * 48000`, or something else) and replace this guess with the real thing.

`BAREMETAL_DUMP_DSP=<dir>` goes further: at activation it writes a convolution stream's whole own
`StreamDesc::ir` to `<dir>/stream<n>_ir.f32` (the title's bytes, not the synthetic tail; capped at
16 Mi floats, logged as truncated if longer), and each `XDspSubmitCommand` appends the command's
gains and input block to `<dir>/stream<n>_blocks.f32` and the block the stream wrote - silence, or
the `BAREMETAL_GUESS_DSP` result - to `<dir>/stream<n>_out.f32`. A run with both set captures what
the title sends and hears, to validate the guess against the real effect once the hardware's
partitioned IR layout is known.
gains and input block to `<dir>/stream<n>_blocks.f32` and the block the stream wrote — silence, or
the `BAREMETAL_GUESS_DSP` result — to `<dir>/stream<n>_out.f32`, until each stream's block and
output capture reaches 64 MiB (about a few minutes at 48 kHz; one line when it stops). A run with
both set captures what the title sends and hears, to validate the guess against the real effect
once the hardware's partitioned IR layout is known. The capture files are the title's own audio
data: never commit, attach or post them, as for the shader dumps.

Tests (`modules::dsp::tests`): `convolve_merged_is_a_causal_fir_per_channel_scaled_by_gain` and
`convolve_merged_reads_history_as_the_frames_before_the_block` (the convolution math against
hand-computed values), `a_block_split_matches_one_convolution_over_the_whole_signal` (splitting one
signal into two blocks and carrying history gives the same result as convolving it in one go - the
property that stops the tail from clicking at block boundaries), and
`convolution_stream_as_the_title_drives_it` (the exported `XDspSubmitCommand` path, with
`BAREMETAL_GUESS_DSP` set, no longer returns digital silence for a convolution stream with real
input), and `dump_captures_the_titles_ir_blocks_and_output` (`BAREMETAL_DUMP_DSP` writes the title's
own IR, and every command's gains, input and output blocks, in order).

## Upstream integrations

What each merge of upstream `main` had to reconcile with this branch, the follow-ups to those
merges and "Replaying descriptor content" are in [upstream-integrations.md](upstream-integrations.md)
(moved there to keep this file under the asset policy's size limit).

## `MiniDumpWriteDump` (dbghelp.dll)

`host.rs` and `minidump.rs` write a small minidump to the caller's file and returns TRUE. It does not write the full dump Windows does: no thread list, module list or memory. The dump has:

- the header (`dump_type` as its flags);
- a system-information stream (AMD64, Windows 10.0 build 26100, the host's CPU count);
- the exception stream, with the faulting thread's `CONTEXT`, when `MINIDUMP_EXCEPTION_INFORMATION` is given;
- the caller's `MINIDUMP_USER_STREAM_INFORMATION` streams as given (Breakpad passes its own there).

Everything the caller points at is read fault-free (`safe_read`). Unreadable exception information leaves the stream out, and an unreadable context leaves the context out. At most 256 caller streams of at most 64 MiB each are copied; those limits are ours. `process`, `pid` and `callback` are not used: the dump is always of this process.

Why (#10): after the title's watchdog stops it (`image+0x23cf683`), its Breakpad reporter faults again at `image+0x55e56f8`, in the report path. Those runs logged `GetProcAddress: not implemented dll="dbghelp.dll" symbol=MiniDumpWriteDump`. Later builds resolved it to a stub that failed with `ERROR_NOT_SUPPORTED`. Not verified: whether a dump that succeeds lets the reporter finish without the second fault. That needs a windowed crash run on this build.

Guesses: the console's system reports itself as Windows 10.0, and the build is the GDK's (26100). Tests:

- `minidump::tests` (header, system information, exception stream and context, unreadable pointers, the caller's streams)
- `kernel::tests::native_module_paths_main_exports_dbghelp_and_callers`, step 3, which writes a dump through the bridge into a real file

## The recompiled (arm64) path: CPU features and diagnostics (#166)

**CPU features.** `IsProcessorFeaturePresent` (`host_posix/system.rs`) reports SSE through SSE4.2, RDTSC, NX, CX16, XSAVE and RDRAND on every host, and AVX and AVX2, which the recompiled code lifts. The runtime's CPUID (`rt_host.c`, `rt_cpuid`) answers as a retail Zen 2 with the console's core count ([recompiler.md](recompiler.md), "Runtime"). The GDK reference settles the instruction sets: the Series X|S CPU supports AVX2, BMI and FMA, and not AVX-512 (#40). Guesses, marked in the code: the console's own `IsProcessorFeaturePresent` answers yes for AVX and AVX2 (the reference gives the instruction sets, not that function's answers), and the CPUID family, model and brand string match a retail part rather than values read from a console (the title's feature checks are the only consumer).

**Diagnostics** (off unless set):

- `BAREMETAL_TRACE_IMPORTS=1`: the runtime prints one `imp` line per import call, with the thread, the first four integer arguments and the result.
- `BAREMETAL_TRAP_TLS=1`: when lifted code traps (`rt_trap`), also logs the thread's TLS array (its first two slots and the first one's epoch).
- `BAREMETAL_TRACE_RESUME=1`: logs each resume at an unwound context (`resume rip .. ret .. rsp ..`), the landing pads an exception reaches.


## Game Mode bundle, HUD commit and opt-in title QoS (#29)

- **Game Mode bundle (`tools/macos/native-binary.sh`, `run-native.sh`, `native-setup.sh`, `apps/baremetal/src/window.rs`):** stages the built `baremetal` executable inside `baremetal.app` (`LSApplicationCategoryType = public.app-category.games`, `LSSupportsGameMode = true`, `NSHighResolutionCapable = true`), tracking the source binary via `baremetal.app.sha256` beside the bundle (kept outside `Contents/` so strict bundle signing stays clean across rebuilds, and written only once `codesign --force --sign -` succeeds so unchanged Mach-O builds are not re-copied or re-signed and failed signings retry), and sets `NSWindowCollectionBehaviorFullScreenPrimary` (`1 << 7`) on the window. `run-native.sh` execs `Contents/MacOS/baremetal` directly to preserve `baremetal.log` redirection and signal handling; full-screen Game Mode engagement can be checked via the menu bar icon or `log stream --predicate 'subsystem == "com.apple.gamepolicy"'`. On the first launch from a newly staged bundle identity, Metal may recompile pipelines once despite a warm `pipelines-<gpu>.metalarchive` before subsequent launches hit the archive again.
- **Opt-in title QoS (`BAREMETAL_TITLE_QOS`):** off by default (`0`, `off`, or unset), leaving title threads at default QoS (promoting `title-main` slowed or stalled world loading on an M5 Pro); `=frame` promotes `title-main` (`run_entry_with`) and `queue::present` to `QOS_CLASS_USER_INTERACTIVE` via `pthread_set_qos_class_self_np` (logging a non-zero return once to stderr/`baremetal.log`), and `=all` (`=1`) promotes `CreateThread` workers too.
- **HUD commit (`apps/baremetal/build.rs`, `build_git.rs`, `window.rs`):** watches the worktree `HEAD`, `logs/HEAD`, and shared `commondir` branch ref / `packed-refs` so `BAREMETAL_GIT_COMMIT` in `baremetal  |  <Series S|Series X> (<commit>)  |  <fps>  |  <avg>  |  <worst>` updates across commits.
- Tests: `tools/macos/tests/target-directory.sh` (`game_mode_bundle`), `window::tests::staged_bundle_exposes_game_mode_info_dictionary_to_nsbundle`, `window::tests::title_shows_console_commit_fps_and_frame_times`, `build_git_tests`, `conformance::title_qos_modes_parse_and_scope_promotion`, `run::tests::run_entry_and_spawn_title_thread_apply_each_qos_mode`.

## The native loader

### Mapping (`native::image`, any macOS host)

`NativeImage::map` parses the PE (`baremetal-pe`), reserves `SizeOfImage` at the preferred base (`0x1_4000_0000` for the probe, as for a console title) or anywhere if that is taken, copies the headers and sections, and applies base relocations (`DIR64`, `HIGHLOW`). `finalize` sets page protections from section flags once imports are bound, taking the union where a host page holds two sections. The preferred base only works if it is free; the host binary sits at `0x1_0000_0000` and must stay below about 1 GiB. Nothing here runs title code or depends on the CPU, so the recompiler's arm64 host maps images the same way.

For ordinary and delay-loaded imports, the PE parser follows the RVA of each DLL name, lookup table and hint/name entry independently. A linker can place them in different sections from the import descriptor.

The TEB and GS handling of the Rosetta host (`native::teb`) was removed with Rosetta support (#196); see git history before that change. Each thread still gets its TEB block; lifted code reads it with no GS.

### Static TLS

`register_tls` gives each image with a TLS directory the next index, writes it to the image's `_tls_index` (the TLS directory's `AddressOfIndex`), and records the template. Each thread's TEB gets an array `[block_for_image_0, block_for_image_1, ...]`, each block a copy of the template plus zero fill, so `mov rax, gs:[0x58]; mov rax, [rax + _tls_index*8]; add rax, SECREL(var)` works for an exe as for a DLL (the Wine path needs `tls.rs` to redirect exe loads because Windows gives an exe index 0 by rule; here there is no such rule). Images must be registered before threads that use them start; a thread made earlier has no block for a later image. The probe checks that a thread gets a fresh copy (`100`, not the main thread's `101`), through `CreateThread`.

The calling-convention bridge of the Rosetta host (`native::bridge`, `native::bind`, `declare_win64`) was removed with Rosetta support (#196); see git history before that change.

### Imports and the HLE

`native::bind_imports` takes an `ImportResolver` (the same trait the Wine path uses, so `baremetal_hle::HleResolver` works unchanged), writes a stub address into each IAT slot (title exports are bound directly), and reports counts. `HostPolicy` on macOS resolves allowed DLLs (`kernel32`, `kernelbase`, `api-ms-win-core-*`) to `baremetal-hle::host_posix`, which is the first slice of "the host's own Win32, reimplemented on POSIX": `GetLastError`, `SetLastError`, ids, time (`QueryPerformanceCounter`, `GetTickCount(64)`, `Sleep`), `VirtualAlloc/Free/Protect`, `TlsAlloc/Free/GetValue/SetValue`, events, semaphores, `WaitForSingleObject`, `CloseHandle` and `CreateThread` (title threads), over a handle table. Everything else lands in the unimplemented-import stub, named. The Rosetta host reached the TEB through GS; that went with Rosetta support (#196), and the arm64 host keeps each thread's TEB in `native::teb`.

The HLE functions are `extern "system"`, which is System V on macOS (x86-64 and arm64 alike), so no change to the 100+ existing HLE modules is needed to bridge them. The ones that compile on macOS today (the portable modules: `kernel`, `xgameruntime`, `gameinput`, `d3d12x`, `audio`, `dsp`, `xg`, `rpcrt4`) are in the registry; `files`, `xmem`, `lifecycle`, `net`, `media`, `dstorage`, `apu`, `xsystem` and `fidelityfx` are `cfg(windows)` and are the porting backlog.

The load-time patching of Rosetta cache-line loops (#110) was removed with Rosetta support (#196); see git history before that change.

## A lookup that never ends: a job holds a freed object (#9)

About 2 to 4 minutes into the world, or at world entry when a save loads, a title job thread spins
for good in the title's object lookup (image+0x50eb80f..0x50eb9d8), the job that empties the table
waits for it, and the main thread waits behind that job. The lookup probes an open-addressing
table in groups and has no exit for a handle that is in no group. It rebuilds the handle from the
object pointer: pool slot, pool id (bits 17 to 21) and the generation the pool's array holds now
(bits 22 up). The objects the spinners hold are pool-4 objects freed after they went into the table,
so the rebuilt handle (generation + 1) is never found. Since the hang watchdog is patched off
(`hang_watchdog`), the run no longer ends with the watchdog's fault: the picture stops.

- The diagnostics of #9 (a spin sampler, a pool probe, a write watch on a pool's generation words) and the
  host patch that gave the lookup a "not there" exit were removed with Rosetta support (#196); see git
  history before that change.
- **The pool layout they found** (read from runs, not documented anywhere): a handle held its slot in bits
  0 to 16, the pool id in 17 to 21 and the generation from bit 22. A pool descriptor held its slots at +0,
  the slot stride at +8 and a pointer to 32-bit generation words at +0x28, one a slot. A generation word
  held the generation from bit 17; its low 17 bits were all set for a live slot and held a free-list link
  for a freed one.
- **Guess** behind the removed lookup exit: a group with an empty control byte (0x80) ends a probe (the
  insert takes the first byte with bit 7 set on the same probe sequence, and the job that empties the
  table sets every byte to 0x80; nothing was seen removing single entries).
- **Seen on an M5 Max (64 GB, macOS 26.5, Series X, warm cache), 28 November.** Without changes, a
  new game and two save loads that reached the world ran to their limits (900 and 840 s, 1,000 to
  2,500 world frames at 0.8 to 3.8 fps) with no spinner. With `BAREMETAL_SKIP_PIPELINES=6a04b371a8e26853,7de0f9db96ddd295`
  (derz92's lead on #456: two compute programs that run as long chains in the world), 2 of 4 new
  games froze, at 276 and 300 s, frames ~3,116 and ~4,056, with the chain of #456 (spinner image+
  [50eb82c, 31962, 317fd, 25d801b, 221c29c, 2215eca]; the job that empties the table at 55bfc39;
  the main thread at 509898d). One spinner's `rcx` was a pool-4 handle, slot 0x5cf, generation 6;
  neither its registers and stack nor the image led to the pool descriptor (it is further away; the
  memory search was added after). So the order of a free and a job is what differs, and dropping
  GPU work makes it worse here too. **Not known**: which host behaviour lets the free run ahead
  (suspects in #456: priority and affinity calls the host ignores, the XAsync and thread-pool
  order, early GPU completion such as `GetFrameStatistics` answering "flipped now"). No import of
  the title is unimplemented (`--list-imports`: 0 stubbed), so a stub returning 0 is ruled out.

## How full a pool is: the "Building" pool (#28)

The title's pool allocator reaches an `int3` (`image+0x5149aec`) when a pool's free list is empty.
#28 has the "Building" pool (224-byte slots, 22,500 of them) run out after a few hundred world
frames. Which of slow frames, a leak, or slots that come back only after GPU work has finished
explains it needs the pool's use over time; the trap's address alone does not name the pool.
The diagnostics that measured it (`native::pool_trace`) were removed with Rosetta support (#196); see git history before that change. What they found:

- **Found on 1.0.2.1 (M1 Max, Series S, four prologue runs):** a search at the first pool trap for 224 and 22,500 found one
  structure, the allocator's `rcx` at the trap, pointed at by `image+0xa9ec938` and `image+0xabbe7c8`. Its
  32-bit words: +0x8 slot size (`0xe0`), +0xc capacity (`0x57e4`), +0x10 the slots in use (guess: 0 when the
  pool is made, 22,500 at every trap seen). The Building pool was not a descriptor of #9's shape (one run: the
  only match had a 52-byte stride). Read every 2 s, one run's +0x10:
  about 8,400 at world entry, in bursts to 12,700 at about 4 minutes, 19,962 at about 6 minutes, then about
  15,000 given back within 4 s (an area unloaded) and refilled to about 8,000. No trap in that run; three others
  trapped at frames 1,767 to 1,799, before that release. So the pool is not leaking: the next area streams in
  before the previous one is released, and at a few frames a second the release can come too late. It did not
  rise when Metal began ignoring the title's work (flat for 40 s after it).
- **Two runs stayed under half full (M1 Max, Series S), one each:** guest clock at half speed after world entry
  (`BAREMETAL_CLOCK_SLOW=0.5 BAREMETAL_CLOCK_SLOW_AFTER=55`): 9,621 (43%). `BAREMETAL_ATOMIC_LOCKS=0`, about 1.7 fps:
  10,235 (45%), with 18 programs' draws dropped as well. The five runs before them trapped (0.69-0.82 fps) or peaked at
  89-99% (1.04-1.08 fps). This fits an overlap that grows with title time per frame; it is not proven.
- **Guess** (from #9's runs): a live slot's generation word has its low 17 bits all set; a free one
  holds a free-list link there. A pool whose words are all live has an empty free list.

## Method tables checked against the GDK reference (#40)

Every command list, queue and device slot we bind was compared, by a script over the 2026.10
reference's function tables (each interface's whole table, nested parent tables included), with
the method the reference has there. All match:

* **List and queue layouts.** The reference's tables are the title's *newer* layouts. The two
  methods the newer layouts have in front of the rest are InsertGpuMarker and InsertTimingMarker:
  after EndEvent, so just before ExecuteIndirect in a list and just before Signal in a queue. That
  is the "every slot from 0x1d8 (list) / 0x70 (queue) on is two later" rule (`list::newer_slot`).
  Every list and queue slot of the older layout names the right method once those two are
  taken out. For example, 0x408/0x410 are SyncTopOfPipeX/SyncBottomOfPipeX, 0x448 is ResetX, 0xe8 is
  CopyPageMappingsBatchX and 0x108 is ExecuteCommandLists2X.
* **Newer-only list slots.** 0x470, `(u64)` from the state flush, is OMSetSampleMaskX (a quad
  sample mask, ignored). The title calls the enhanced barrier at 0x490 and the upload allocator at
  0x4a0. The reference has Barrier at 0x488 and AllocateFromCommandAllocatorX at 0x498, so the
  title's layout has one method more somewhere between 0x478 and 0x488. Guess: its
  OMSetFrontAndBackStencilRef is then 0x498, which is not bound (a call logs as a missing method).
* **Device.** Every bound slot matches. 0x1b8 is CreateDerivedGraphicsPipelineStateX, 0x428 is
  CreatePlacedResourceX1, and the two console pipeline methods are DeserializeGraphicsPipelineStateX
  (0x1c8) and DeserializeComputePipelineStateX (0x218).
* **The deserialized pipeline descriptions** (`pipeline::create_unread_1c8`, `create_compute_pieces`).
  Both start with the root signature, then (pointer, size) pairs: the packet (the register image),
  its metadata, then code and metadata per hardware stage.
  * Compute has CS only (0x48 bytes in all).
  * Graphics has seven stages in this order: PS (pairs 2/3), VS (4/5), GS (6/7), ES (8/9), HS (10/11),
    LS (12/13), FS (14/15), 0x108 bytes in all. The guessed path's "vertex shader is pair 4/5, or 6/7
    when that is empty" is VS or GS: GFX10 runs vertex work in the GS stage as an NGG primitive
    shader.
  * Not read yet: ES, HS, LS and FS. A pipeline with HS or LS pieces is tessellated and is drawn
    without its hull and domain work. `BAREMETAL_TRACE_KIT=1` names them (`graphics stages not
    read:`), so a run counts such pipelines before we decide to refuse them.
* **Derived pipelines (device 0x1b8).** The records are the reference's derived state descriptions:
  tags 0 depth-stencil, 1 rasterizer, 2 blend, 3 sample mask, 4 pixel shader options, 5
  depth-stencil options, 6 shader limits, 7 tessellation parameters. Only 0 to 2 are applied; the
  title's tag 5 (seen with depth records) is ignored (shortcut), so back-face stencil masks and the
  pipeline's stencil reference values are not used. What a call leaves out stays the base
  pipeline's state, which is what `variant::create_variant` does.
* **Shader metadata.** The GDK's precompiled sample shaders come with the compiler's listing of
  their metadata. Its used-resource entries have the fields our 0x41 records are read as, in the
  same order (resource type, root type, table offset, descriptor dwords, lower bound, user-data
  dword, root slot), then a stride and a dynamic-index flag. In it, a 16-dword root constant
  starts at user-data dword 8 and the vertex program reads it from s8 to s23: a constant's dwords
  are consecutive user SGPRs from its record's dword (until now a guess, "Compute root
  constants"). The pixel program there has 25 user SGPRs (`SPI_SHADER_PGM_RSRC2_PS` 50, the
  field in bits 1-5) and moves s25 into M0: the primitive mask is the SGPR after the user SGPRs,
  as the guessed path assumes ("Pixel user SGPRs"). Its descriptor table is one user SGPR (s24)
  that the code pairs with a zero high half. Where these sit in the title's register image is
  still from observed values, not the reference.

## Host pages are never unmapped or mapped over

The title and the host share one address space, and macOS's malloc puts large blocks wherever the kernel finds room, among the title's reservations and pool bases. A run once crashed in a translator hash table on a shader-prewarm thread: its malloc block at `0x1d3f71ee0` sat in a 4 MiB hole that belonged to no region, so something had deallocated those pages. The audit found no path that plainly does this, because every release looks up its own bookkeeping first (`REGIONS`, `RESERVATIONS`, the view table). So `baremetal-platform`'s `release`, `decommit` (and through it `unmap_over`) and `PagePool::map` at a fixed address now check the range first with `mach_vm_region_recurse`. They refuse it if any region in it carries a VM tag or is a submap. Malloc, thread stacks, Metal and libraries tag their memory. What this module maps with `mach_vm_allocate` and `mach_vm_map` has tag 0. A refusal fails the call and prints `mem: refused <call> of <range>: <region> (VM tag N) ...` on stderr, with the `baremetal` frames of the caller for the first eight. That line names the path if it happens again. Tested in `host_heap_pages_are_never_unmapped_or_mapped_over`. Cost: one region lookup per region in the range. That is one or a few per view map, more for a release of a reservation covered by many views.

## Delayed guest clock scaling: `BAREMETAL_CLOCK_SLOW_AFTER` (#13)

`BAREMETAL_CLOCK_SLOW=<rate>` (`docs/native-host.md`) scales the guest QPC and projected UTC clock from launch, which also stretches boot and menu waits. `BAREMETAL_CLOCK_SLOW_AFTER=<seconds>` (off by default) keeps real guest time for that many wall seconds first and applies `BAREMETAL_CLOCK_SLOW` afterwards (`crates/baremetal-gpu/src/clock.rs`), so a run can reach the world at normal speed before slowing guest time to separate low-frame-rate temporal effects from rendering bugs. Test: `clock::the_slow_clock_starts_after_its_delay`.

## macOS stats overlay

`BAREMETAL_STATS_HUD=1` shows the optional Ocean Drive statistics panel at the top left of the macOS game window. Click its coral corner to switch between details and FPS, CPU and used RAM. Only the corner receives clicks. The window title and HUD share a half-second sample of the game’s present calls. Metal can return zero presentation timestamps while the picture is moving (#348). About once per second it samples process CPU time as a fraction of active logical CPU capacity and reads the process memory footprint in decimal GB. The HUD shows a dash until the first measured game present and zero when the game issues no further presents over a sample. CPU and the footprint share of physical RAM change colour at 75% and 90%. FPS changes colour below 30 and 15. These colours indicate utilization and frame rate, not macOS memory pressure. The architecture it shows is always `arm64`.

## Unit tests never bridge our objects (#148)

History: this section describes the Rosetta host's x86_64 lib tests, removed in #196. The kernel test it names went with them.

`baremetal-hle`'s unit tests call our methods straight through an object's table. `title::expose` gives an object a bridged table only once an image is mapped (`seh::unwind::any_image`), and one test maps one: `kernel::tests::native_module_paths_main_exports_dbghelp_and_callers`. While it was mapped, the readings and devices that `gameinput` tests made beside it got bridged tables. Those stubs expect to be called from title code, so the tests' direct calls jumped to garbage. That was the x86_64 lib binary's SIGSEGV in parallel runs: all six saved crash reports faulted in `gameinput::tests::pad` or `release`, none in environment code. Now `title::expose` does nothing in unit-test builds. The integration tests (`native_probe`) build the library without `cfg(test)`, so they still bridge. Test: `title::tests::objects_keep_their_table_while_a_test_maps_an_image`.

The dsp tests set `BAREMETAL_DUMP_DSP` and `BAREMETAL_GUESS_DSP` in the process environment, so streams of other tests running at the same time were dumped and numbered too. `dump_captures_the_titles_ir_blocks_and_output` then read another stream's `stream0_ir.f32`. Both switches now have a per-thread override for tests (`dsp::tests::DUMP_DIR`, `GUESS`), and the dump test reads its own stream's number. On an M5 Pro, the x86_64 lib tests with `--test-threads=8` went from 9 failed runs of 10 (dsp) and 5 crashed runs of 20 (`gameinput` with the kernel test) to 0 of 10 and 0 of 40.
