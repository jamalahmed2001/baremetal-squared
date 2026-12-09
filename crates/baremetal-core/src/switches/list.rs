//! The table of every `BAREMETAL_*` switch (see the parent module for the columns).
//!
//! Keep it sorted by scope, then by name. After an edit, run `cargo xtask switches` to
//! regenerate `docs/switches.md`.

super::switches! {
    // Host
    CACHE_DIR: String = "config, else user cache", Host, Stable, Value,
        "Root folder for derived data (shader caches, images); must be outside the repository";
    CONFIG: String = "baremetal.toml", Host, Stable, Value,
        "Path of the config file to read instead of ./baremetal.toml; it must exist";
    DATA_DIR: String = "config, else user cache", Host, Stable, Value,
        "Folder for what titles save and must keep (persistent storage); must be outside the repository";
    FIDELITYFX_DIR: String = "unset", Host, Deprecated, Value,
        "Folder of the user's FidelityFX for PC, used instead of the title's console upscaler (Windows host only)";
    GAME_DIR: String = "unset", Host, Stable, Value,
        "Folder of the user's dump of the title";
    LOG: String = "default level", Host, Stable, Value,
        "Tracing filter (EnvFilter syntax, e.g. baremetal_loader=trace,info); falls back to RUST_LOG";
    TEST_TITLES: List = "config, else none", Host, Stable, Value,
        "Other title folders scanned beside the game folder when a command gets no paths (OS path-list separator)";
    TITLE_QOS: Enum = "off", Host, Experimental, Value,
        "Promotes title threads to user-interactive QoS: frame = main and present threads; all or 1 = also workers";

    // App
    ALLOW_SERIES_X_LOW_MEMORY: Bool = "off", App, Stable, OnlyOne,
        "Allows an explicit Series X request on Macs with less than 24 GB of physical memory when set to 1 (#8)";
    APP_ICON: String = "saved launcher icon", App, Stable, Value,
        "Scripts: ICNS file the staged app bundle uses; empty uses the default icon for that run";
    EMIT_DUMP: String = "unset", App, Deprecated, Value,
        "Directory for every emitted DXIL (with --list) and validator failure dumps from translate (Windows host only)";
    FRAME_CAPTURE: String = "unset", Gpu, Diagnostic, Value,
        "<dir>,<skip>,<count> or <dir>,<first>-<last>: capture world-frame GPU submissions for offline replay (outside the repo)";
    FRAME_DUMP: String = "unset", App, Diagnostic, Value,
        "<seconds>,<file.ppm>: after that many seconds, logs frame and shader counts and saves the last frame as PPM";
    GPU_DETILE: Enum = "off", Gpu, Experimental, Value,
        "1: plan Layout::runs and GPU-blit gather into the host texture (DXGI 115 stays on CPU); check compares to CPU detile";
    GPU_FLOOR: Bool = "off", Gpu, Diagnostic, OnlyOne,
        "1: frame-replay runs sync-floor modes a-e (baseline, no barriers, pass-alone sum, top programs, dual queue)";
    LIFT_ABI_SPILL: Bool = "off", App, Experimental, OnlyOne,
        "Lift input: 1 spills only ABI-visible registers at calls; full spill where unsafe (#745, expires 2026-12-30)";
    LIFT_DIR: String = "unset", App, Experimental, Value,
        "Folder of the recompiled title units (<name>/lib<name>.dylib, rt/librt.dylib) for the arm64 host";
    LIFT_JOBS: Int = "all cores", App, Stable, Value,
        "Lift input: most worker threads baremetal-recomp uses; lift-all.sh sets it from its jobs argument";
    LIFT_NEON_HELPERS: Bool = "on", App, KillSwitch, UnlessZero,
        "Lift input: bit-exact NEON fast paths for hot vector helpers; 0 uses scalar (#894, #912, expires 7 days after merge)";
    LIFT_TSO: Enum = "default", App, Diagnostic, Value,
        "Lift input: strict orders every access for the TSO check; relaxed fences 128-bit ones less (#745, expires 2027-01-31)";
    LIFT_WRITE_SPILL: Enum = "off", App, Experimental, Value,
        "Lift input: 1 spills only the registers a function writes; check also logs misses (#745, expires 2026-12-30)";
    LIST_DXIL: Bool = "off", App, Diagnostic, Set,
        "Tool input: translate --list also prints a hash of each translation's DXIL, to compare two builds";
    MESH_PAIRS_OUT: String = "unset", App, Diagnostic, Value,
        "Tool input: directory where translate --mesh-pairs also writes the DXIL of every pass and the pixel program";
    NATIVE_NO_APPNAP: Bool = "off", App, Experimental, Number,
        "Holds a latency-critical activity for the windowed process, including while macOS would apply App Nap (#627)";
    NO_HANG_WATCHDOG: Bool = "on", App, KillSwitch, UnlessZero,
        "Patches out the title's hang watchdog in the known build; 0 keeps the watchdog";
    PREWARM_COMPUTE_REUSE: Bool = "off", App, Experimental, OnlyOne,
        "Reuses prepared group-count compute pipelines by source digest, without loading shader translations (#808)", requires PREWARM_FIRST;
    PREWARM_FIRST: Bool = "on", App, KillSwitch, UnlessZero,
        "Translates last runs' shaders and builds their compute pipelines before the title starts; 0 skips it";
    SETTINGS_BINARY: String = "unset", App, Stable, Value,
        "Set by run-native.sh: the binary the in-game Settings window applies a new name or icon to";
    SETTINGS_HUD_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: file holding the saved statistics overlay setting; unset uses StatsHUD beside the icon";
    SETTINGS_ICON_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: the saved app icon (ICNS) the game window and its Settings window use";
    SETTINGS_RESTART_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: file the Settings window writes to ask run-native.sh to start the game again";
    SETTINGS_SCRIPT: String = "unset", App, Stable, Value,
        "Set by run-native.sh: launcher-settings.sh, which the in-game Settings window runs to apply changes";
    SETTINGS_WINDOW_FRAME_PATH: String = "unset", App, Stable, Value,
        "Set by run-native.sh: file holding the saved remember-window-frame setting";
    SETTINGS_WINDOW_MODE: Enum = "windowed", App, Stable, Value,
        "Set by run-native.sh: fullscreen opens the game window in full screen; anything else is windowed";
    STATS_HUD: Bool = "off", App, Stable, Number,
        "Shows the statistics overlay (FPS, CPU, RAM) at the top left of the macOS game window";
    TRAP_TLS: Bool = "off", App, Diagnostic, Set,
        "Lifted runtime: on a trap (rt_trap), also logs the thread's TLS array, its first two slots and first epoch";

    // Loader
    FAULT_STACK: Bool = "off", Loader, Diagnostic, SetNotZero,
        "Logs a fault stack line of unwound return addresses after each first-chance exception's fault line";
    OUTPUT: Enum = "unset", Loader, Stable, Value,
        "Title output size: 1280x720, 1664x936, 1920x1080, 2560x1440 or 3840x2160; other values warn";
    PEEK: List = "unset", Loader, Diagnostic, Value,
        "Comma list of hex RVAs: at a first-chance exception, logs those qwords of the faulting image and a call chain";
    RENDER_SCALE: Float = "unset", Loader, Stable, Value,
        "Render scale 0.5 to 1.0 for the title's own upscaler (2/3 without it); out of range warns, ignored";
    TRACE_IMPORTS: Bool = "off", Loader, Diagnostic, SetNotZero,
        "Logs every call of every import bound to a host function, with its DLL and name";
    UPSCALER: Enum = "unset", Loader, Stable, Value,
        "Upscaler the title picks: 6 its own, 7 FidelityFX, 9 7 upscaled by MetalFX, 9-check MetalFX compared (#745)";

    // Hle
    DSTORAGE_LOG: Bool = "off", Hle, Diagnostic, Set,
        "Logs DirectStorage staging bytes and per-lane queue counts every 3 s";
    DSTORAGE_REUSE_FILE_INPUT: Bool = "off", Hle, Experimental, OnlyOne,
        "Reuse up to 64 KiB of compressed file input per DirectStorage worker (#627; expires 2026-12-15)";
    DUMP_BCPACK: String = "unset", Hle, Diagnostic, Value,
        "Directory: writes the first 400 BC1/3/4/5 BCPack chunks, packed and as decoded";
    DUMP_DSP: String = "unset", Hle, Diagnostic, Value,
        "Directory: dumps each convolution DSP stream's impulse response and leading audio blocks as f32 files";
    GUESS_DSP: Bool = "off", Hle, Experimental, Set,
        "Turns on the unverified synthetic convolution reverb tail; off leaves the title's reverb silent";
    HANDLES_RWLOCK: Bool = "on", Hle, KillSwitch, UnlessZero,
        "Handle lookups take a shared lock so the title's threads read in parallel; 0 uses the exclusive lock (#824)";
    INPUT_LATCH: Bool = "off", Hle, Experimental, Value,
        "Holds pad presses and releases between two readings into the next; empty, 0 or off (trimmed) is off";
    KEYS: List = "unset", Hle, Stable, Value,
        "Scripted input: <seconds>:<key>,... holds each key 0.2 s at that time after input starts";
    KEYS_FILE: String = "unset", Hle, Stable, Value,
        "File path: each key name appended while the title runs is held 0.2 s (live input for headless runs)";
    MOUSE: String = "unset", Hle, Experimental, Value,
        "#611, ends 14 days after merge: 1 gives the title a mouse; only also drops the stand-in pad; empty or 0 is off";
    MOUSE_LOOK: Bool = "on", Hle, Stable, Number,
        "#611: captured mouse drives the stand-in pad while the physical controller is idle";
    MOUSE_LOOK_SENSITIVITY: Float = "0.025", Hle, Stable, Value,
        "#611: positive stick deflection per mouse delta unit", requires MOUSE_LOOK;
    MUTE: Bool = "off", Hle, Stable, Number,
        "Plays no sound: the title's audio is mixed at the device clock and dropped, as with no audio device";
    READ_CACHE: String = "unset", Hle, Experimental, Value,
        "<dir>:<prefix>: keeps 64 KiB DirectStorage read blocks of files under <prefix> in <dir> across runs";
    REPORT_HDR: Bool = "off", Hle, Experimental, OnlyOne,
        "Reports HDR to the title when the window's screen shows HDR (#951); presents 10-bit output as PQ/BT.2020";
    STICK_DEADZONE: Float = "unset", Hle, Experimental, Value,
        "Stick dead zone share from 0 to below 0.9; empty, 0 or off disables it; other values warn";
    TRACE_DSP: Bool = "off", Hle, Diagnostic, Set,
        "Logs the first 8 floats of each convolution DSP stream's own impulse response at activation";
    TRACE_DSTORAGE_FILES: Bool = "off", Hle, Diagnostic, Set,
        "Logs per source file the DirectStorage request count and bytes, at the first and each power of two";
    TRACE_FILES: Bool = "off", Hle, Diagnostic, Set,
        "Logs each CreateFile path and access mask, and each ReadFile, on the macOS file host";
    TRACE_HANDLES: Bool = "off", Hle, Diagnostic, Set,
        "Logs handle creation, semaphores and title thread exit, and turns on handle wait/release tracking";
    TRACE_OWNERS: Bool = "off", Hle, Diagnostic, Set,
        "Keeps the owners of physical-page views and logs when two owners come to share pages";
    TRACE_RESUME: Bool = "off", Hle, Diagnostic, Set,
        "Prints rip, return address and rsp each time an exception resumes at an unwound context";
    WASAPI_WAV: String = "unset", Hle, Diagnostic, Value,
        "Path of a float WAV file that records all audio the title sends to the audio device";
    WATCH_HANDLE: Int = "unset", Hle, Diagnostic, Value,
        "Hex handle (0x optional) whose waits and releases are logged with the caller chain; 0 or junk is none", requires TRACE_HANDLES;
    XMA_DUMP: String = "unset", Hle, Diagnostic, Value,
        "Directory where the context words and input buffer of the first 32 enabled XMA voices are saved";

    // Gpu
    AMBIENT: Enum = "1, 0 with BVH_BUILDER", Gpu, Stable, Value,
        "Stand-in indirect light while the ray-tracing builder is off: 1, estimate (radiance cache), 0 off (#54)";
    AMBIENT_AIR: Float = "1.5", Gpu, Stable, Value,
        "Estimate mode: cap on atmospheric scattering, as a multiple of ambient light; 0 skips the scattering pass (#54)", requires AMBIENT;
    AMBIENT_AIR_PASS: String = "unset", Gpu, Stable, Value,
        "Estimate mode: <hash>:<sgpr>.<entry> of the pass that writes the scattering volume; unset matches by name (#54)", requires AMBIENT;
    AMBIENT_FAST: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Ambient passes ride the lock-free list-local recording; 0 records them under the title lock (#824)";
    AMBIENT_FLOOR: Float = "0.1", Gpu, Stable, Value,
        "Estimate mode: least light, as a fraction of ambient light, when few bright surfaces are visible (#54)", requires AMBIENT;
    AMBIENT_KEEP: Bool = "off", Gpu, Stable, OnlyOne,
        "1 keeps the existing indirect light and puts the stand-in under it as a floor (constant mode) (#54)", requires AMBIENT;
    AMBIENT_KEEP_CAP: Float = "0", Gpu, Stable, Value,
        "Keep mode: luminance cap on the kept indirect light, as a multiple of ambient light; 0 leaves it uncapped (#54)", requires AMBIENT_KEEP;
    AMBIENT_LEVEL: Float = "0.6", Gpu, Stable, Value,
        "Intensity of the stand-in light when the sky is not followed; scales the floor in estimate mode (#54)", requires AMBIENT;
    AMBIENT_PASS: String = "per pipeline profile", Gpu, Stable, Value,
        "<hash>:<sgpr>.<entry> or <hash>:r<slot>.<entry> of the pass that writes indirect diffuse light (#54)", requires AMBIENT;
    AMBIENT_RADIANCE_PASS: String = "unset", Gpu, Stable, Value,
        "Estimate mode: <hash>:<sgpr>.<entry> of the pass that updates the radiance cache; unset matches by name (#54)", requires AMBIENT;
    AMBIENT_REFLECT: Float = "0.5", Gpu, Stable, Value,
        "Bound on the reflection history, as a multiple of ambient light; 0 turns both reflection bounds off (#54)", requires AMBIENT;
    AMBIENT_REFLECT_FLOOR: Float = "0.15", Gpu, Stable, Value,
        "Least reflection, as a multiple of ambient light, capped at BAREMETAL_AMBIENT_REFLECT (#54)", requires AMBIENT;
    AMBIENT_REFLECT_PASS: String = "per pipeline profile", Gpu, Stable, Value,
        "<hash>:<sgpr>.<entry> of the pass that last writes the reflection history; unset in estimate mode (#54)", requires AMBIENT;
    AMBIENT_SHADE: List = "1,0.6,0.1,0.45", Gpu, Stable, Value,
        "strength,radius,near,tan_half_fov of the depth shading in creases; strength 0 turns it off (#54)", requires AMBIENT;
    AMBIENT_SKY: List = "0.36,0.05,0.4", Gpu, Stable, Value,
        "gain,minimum,power of the light sampled from the sky reflection image; off uses the fixed level (#54)", requires AMBIENT;
    AMBIENT_SKY_PASS: String = "per pipeline profile", Gpu, Stable, Value,
        "16-digit pixel shader hash of the draw that writes the sky reflection image; unset in estimate mode (#54)", requires AMBIENT;
    ARGS_MEMO: Bool = "1", Gpu, Experimental, SetNotZero,
        "A root view's buffer, GPU address and pool view pair are kept until the pool table changes, not looked up per command";
    ALPHA_LIGHT: Float = "unset", Gpu, Experimental, Value,
        "Scales the alpha-light volume with the ray-tracing builder off: 0 clears it, 1 leaves it alone (#627)";
    ALPHA_TO_COVERAGE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Pipelines take the blend's AlphaToCoverageEnable into Metal; 0 turns it off (#397, expires 7 days after merge)";
    ATOMIC_LOCKS: Enum = "auto", Gpu, Experimental, Value,
        "0 or 1 forces 64-bit image atomics under lock words; unset or other: on when the GPU lacks them";
    BAKE_SOURCES: Bool = "on", Gpu, KillSwitch, Number,
        "Before draws that index heap textures from constants, makes, shows and reads those textures; 0 turns off";
    BAKE_RESCAN_AGE: String = "off", Gpu, Experimental, Value,
        "N (1-63): the bake scan skips held segments scanned in the last N submissions; verify: scans all, counts misses";
    BAKE_HELD_ONCE: String = "1", Gpu, Experimental, Value,
        "1: the bake scan reads a held segment once and reuses what it found for 64 submissions; verify: scans all, counts misses";
    BAKE_HELD_WIDE_HASH: Enum = "off", Gpu, Experimental, Value,
        "1 widens held record and buffer hashes. verify compares legacy hashes (#681, expires 14 days after merge)", requires BAKE_HELD_ONCE;
    BAKE_ONCE_A_FRAME: Enum = "off", Gpu, Experimental, Value,
        "1 scans held segments once a frame; 2 runs the full bake scan once a frame or on texture give-ups";
    BAKE_SCAN_FAST: Enum = "off", Gpu, Experimental, Value,
        "1 speeds up bindless bake scans and per-frame name checks. verify compares legacy (#1, expires 2026-12-17)";
    ENCODE_DEDUP: Bool = "off", Gpu, Experimental, SetNotZero,
        "Metal encoders skip root-argument bytes, vertex buffers, index-type words and resource uses an encoder already holds";
    ENTRY_CACHE: String = "off", Gpu, Experimental, Value,
        "1: a buffer view's pool lookup and entry words are kept per ticket and pool generation; verify: counts misses";
    ENSURE_FAST: Enum = "off", Gpu, Experimental, Value,
        "1 uses a dense per-heap ensure memo with hoisted borrows. verify compares legacy (#1, expires 2026-12-17)";
    ENSURE_MEMO: String = "1", Gpu, Experimental, Value,
        "1: the bake skips a heap entry its last pass left shown and unchanged, for 16 submissions; verify: counts misses";
    BARRIER_FENCE: Enum = "unset", Gpu, Experimental, Value,
        "Form of LDS+UAV group barriers: combined, lds or split; unset or empty keeps the translator's own";
    ENHANCED_BARRIER_FILTER: Bool = "off", Gpu, Experimental, OnlyOne,
        "1 drops Enhanced Barrier markers whose sync is NONE, access is NO_ACCESS, or both accesses are read-only";
    BARRIER_LEGACY_READ_ONLY: Bool = "off", Gpu, Experimental, OnlyOne,
        "Elides legacy barriers between read-only resource states on the native Metal path (#627)";
    BARRIER_OWNERSHIP: Bool = "off", Gpu, Experimental, Number,
        "Enhanced texture barriers from UNDEFINED or with DISCARD mark the texture GPU-owned, so no stale upload";
    BIAS_AS_GRADIENTS: Enum = "auto", Gpu, Deprecated, Value,
        "0 or 1 forces biased compute samples as gradient samples; unset or other: on under Wine (Windows host only)";
    BVH_METAL_AS: Enum = "off", Metal, Experimental, Value,
        "1: rebuild supported BVH snapshots in Metal; check: also validate bounds (#745; review by 2026-12-16)", requires BVH_BUILDER;
    BUFFER_FAST: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Fast buffer path in the host-lock pass and the Metal heap; 0 restores the old path";
    BVH_BUILDER: Bool = "off", Gpu, Experimental, Number,
        "Runs the title's ray-tracing structure builder, its atomics fenced (#920); off, ray tests use the empty scene fallback";
    HW_RT: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: lower GPURT image_bvh loops with DXIL RayQuery and bind a Metal TLAS (default off; part of the shader cache key)";
    BUILDER_FENCED: Bool = "off", Gpu, Experimental, Number,
        "1: the ray-tracing structure builder's atomics and coherent (glc/dlc) loads run between global memory fences (#920; review by 2026-12-17); part of the shader cache key", requires BVH_BUILDER;
    BUILDER_COHERENT: Bool = "off", Gpu, Experimental, Number,
        "1: the BVH builder's programs read and write title memory through globally coherent UAVs, with fenced atomics and coherent loads (#227 / #422; review by 2026-12-17); part of the shader cache key", requires BVH_BUILDER;
    CLOCK_SLOW: Float = "1.0", Gpu, Diagnostic, Value,
        "Guest clock rate, for example 0.25 for quarter speed; a non-number or a value <= 0 keeps 1.0";
    CLOCK_SLOW_AFTER: Float = "0", Gpu, Diagnostic, Value,
        "Seconds of real guest time before CLOCK_SLOW scaling starts", requires CLOCK_SLOW;
    COLD_HEAP_EVICT: Bool = "off", Gpu, Experimental, OnlyOne,
        "Over the texture budget, also evicts textures heap entries still name once idle and retired on the GPU";
    CONSOLE_COMPUTE: Bool = "off", Gpu, Experimental, Number,
        "Answers the console compute pipeline method 0x218 even when CONSOLE_PIPELINES=0";
    CONSOLE_PIPELINES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Answers the console pipeline methods; 0 returns E_NOTIMPL so the title uses stream pipelines";
    COVERED_CLEAR: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Clears heap entries of a copy a newer placed view covers; 0 keeps them";
    DEBUG_DEPTH_ALWAYS: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hash suffixes, `+w` also writes depth: their pipelines draw with depth test ALWAYS";
    DEBUG_FILL_INPUT: String = "unset", Gpu, Diagnostic, Value,
        "`<hash>:<slot>.<entry>:<byte>`: fills that compute shader's input texture with the byte before each dispatch";
    DEBUG_NO_DEPTH: Bool = "off", Gpu, Diagnostic, Set,
        "Disables the depth test of pipelines with guessed state";
    DEBUG_NO_DEPTH_ATTACH: Bool = "off", Gpu, Diagnostic, Set,
        "Binds render targets without their depth attachment";
    DEBUG_ONLY_INDEXED: Bool = "off", Gpu, Diagnostic, Set,
        "Drops every non-indexed draw, so targets hold only the indexed (content) draws";
    DENSE_ENTRIES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 restores the old sparse per-entry heap state, quick buffer mirrors and Metal ownership slab";
    DESCRIPTOR_BATCH_SYNC: Enum = "off", Gpu, Experimental, Value,
        "1 batches raw descriptor writes per submission. check compares ordered sync (#537, expires 2026-12-15)";
    DESC_SITES: Enum = "off", Gpu, Experimental, Value,
        "1: descriptor writes announce themselves from instrumented title store sites; check also rescans and counts (#536)";
    DEPTH_TWIN_VIEWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: limits writable depth twins to mip 0 and identity shader mappings (#528, expires 7 days after merge)";
    DEPTH_TWINS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 disables colour twins of depth planes for unordered views and later colour reads";
    DRAIN_DEFERRED_FAST: Enum = "off", Gpu, Experimental, Value,
        "1 batches deferred view_records lookups and skips superseded slot mirrors (#1, expires 2026-12-17)";
    DSV_SUBRESOURCES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: draws use base depth and clears reject non-base views (#528, expires 7 days after merge)";
    DUMP_ALL_SHADERS: Bool = "off", Gpu, Diagnostic, Set,
        "Writes every translated shader container to the DUMP_REFUSED folder, not only refused ones", requires DUMP_REFUSED;
    DUMP_DESC: Bool = "off", Gpu, Diagnostic, Set,
        "Dumps the first shaderless pipeline descriptions and the bytes behind their pointers to stderr";
    DUMP_DESC_DIR: String = "unset", Gpu, Diagnostic, Value,
        "Folder: writes guessed pipelines' register images and dumped description blobs as .bin files";
    DUMP_PRESENTS: List = "unset", Gpu, Diagnostic, Value,
        "`<dir>,<frame>[,<frame>...]`: writes each listed present as present_<frame>.ppm after GPU completion (#59)";
    DUMP_REFUSED: String = "unset", Gpu, Diagnostic, Value,
        "Folder: writes each shader container the native host cannot translate as <stage>_<hash>.bin";
    DUMP_STATE: Bool = "off", Gpu, Diagnostic, Set,
        "Also dumps the bytes behind the host pointers at the end of each stage slot", requires DUMP_DESC;
    DUMP_TARGETS: List = "unset", Gpu, Diagnostic, Value,
        "`<dir>,<seconds>[,<every>]`: writes drawn colour targets as images once (or every N s) after that time", requires TRACE_TARGETS;
    DUMP_TITLE: List = "unset", Gpu, Diagnostic, Value,
        "`<dir>,<seconds>,...`: at each time, writes the title memory behind drawn 8-bit colour targets as images", requires TRACE_TARGETS;
    ENTRIES_PAGE_LIVE: Enum = "1", Gpu, Experimental, Value,
        "1 skips empty pages in descriptor entry walks. verify compares ordered visits (#537, expires 2026-12-16)";
    FAST_HASH: Enum = "1", Gpu, Experimental, Value,
        "1 uses multiply hashing for hot GPU cache and residency lookup keys (#537, expires 2026-12-16)";
    FOLLOW_CHANGED: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 re-tests every heap view over title memory, not only views over ranges the pool table changed";
    FOLLOW_POOL_VIEWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 stops following heap buffer views of a pool run when the title maps other pool pages under them";
    GFX_PAGE_TABLE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 refuses described graphics pipelines whose shaders read title memory at computed addresses";
    // Expires 14 days after merge (#46).
    GUEST_DESCRIPTORS: Enum = "0", Gpu, Experimental, Value,
        "1: buffer views carry their console descriptor in the heap slot for a GPU pass; verify: check with the CPU mirror (#46)";
    GPU_DESC_TRANSLATE: Enum = "0", Gpu, Experimental, Value,
        "1: GPU remirror of inline-CBV/null/foreign title heap slots; verify: compare with CPU remirror (default off)";
    GUESS_BLEND_ONLY: Bool = "off", Gpu, Diagnostic, Set,
        "Guessed pipeline state takes only the blend from the register image; the rest stays guessed", requires GUESS_GRAPHICS;
    EXPOSURE_REALTIME: Bool = "off", Gpu, Experimental, OnlyOne,
        "Steps the auto-exposure shader by the recent present interval (#627)";
    GRAPHICS_BUDGET_MS: Int = "unset", Gpu, Experimental, Value,
        "Limits non-screen Metal graphics pipeline waits per frame after frame 300 (milliseconds, #627)";
    GUESS_GRAPHICS: Bool = "off", Gpu, Experimental, Set,
        "Builds slot 0x1c8 pipelines from their shader pieces with guessed state instead of no shaders";
    HOLD_LIMIT: Int = "unset", Gpu, Experimental, Value,
        "Seconds a held queue head waits before its wait is broken; unset, 0 or not a number: never";
    HOLD_UNTIL_FENCE: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: keep retired pool blocks until submitted GPU work finishes (#533, review by 2026-12-16)";
    INPLACE_ENTRIES: Enum = "off", Gpu, Experimental, Value,
        "1 writes finished 24-byte Metal entries into title 32-byte slots at create/mirror; remirror uses a lookup-free strided 32→24 copy for kept slots. check compares against classic remirror and fails closed on a word mismatch (default off)";
    IMAGE_FORMATS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: disables the additional integer, SNORM and signed BC image formats (#528, expires 7 days after merge)";
    LIST_BINDS_LOCAL: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 records binds under the title lock again instead of in the list-local path";
    LIST_LOCAL: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 restores list recording under the title lock instead of the list-local path";
    LOAD_BEFORE_WRITE: Bool = "on", Gpu, KillSwitch, Number,
        "A GPU-writable texture made after a submission's sync takes its first upload before that submission's work";
    MAGENTA: Bool = "off", Gpu, Diagnostic, Set,
        "Fills new render targets with magenta, so a target never drawn into stays magenta";
    MERGE_DRAWS: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: runs of indirect mesh draws of one pipeline (user data only changing) run as one draw of a merged pipeline (ForjaVI #14 Phase 2)";
    MERGE_SAME_TARGETS: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: adjacent draws on one texture level through two view objects (or a root and its view) share a pass (#745 C1.2, review by 2026-12-16)";
    MEMORY_TABLE_FAST: Enum = "off", Gpu, Experimental, Value,
        "1 builds page tables per mapping run without per-page lookups. verify compares legacy (#1, expires 2026-12-17)";
    MESH_FIT: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 leaves an over-limit linked mesh program as linked, so it is refused as before";
    MESH_OVER_LIMIT: Bool = "off", Gpu, Diagnostic, OnlyOne,
        "1 bypasses the guard that refuses mesh outputs above 32,768 bytes before conversion";
    METAL_TEXTURE_BUDGET_MB: Int = "unset", Gpu, Experimental, Value,
        "MiB of host texture copies to keep before evicting the least recently used; unset, 0 or not a number: no limit";
    MIRROR_BATCH: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 mirrors each descriptor of a range one at a time instead of as a batch";
    MIRROR_CACHE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 disables the bounded descriptor-content cache, so each changed slot is decoded again";
    MIRROR_CACHE_LIMIT: Int = "8192", Gpu, Experimental, Value,
        "Entries in the descriptor-content cache; unset, 0 or not a number gives 8192";
    MIRROR_DEFER: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 takes the title lock at each device descriptor creation and copy instead of deferring it";
    NAMES_ONCE_A_FRAME: Enum = "1", Gpu, Experimental, Value,
        "1: scan texture names once a frame, reuse them after; verify: also full scan (#912, expires 2026-12-17)";
    NAMES_SKIP_PROTECTED: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0 restores the old names-path test that counts every covered copy, heap-read or not";
    NARROW_WAVES: Enum = "auto", Gpu, Deprecated, Value,
        "`0` or `1` turns 32-lane runs of wave64 programs off or on; else on only under Wine (Windows host only)";
    NATIVE_F16: Bool = "off", Gpu, Experimental, Number,
        "1: 16-bit float multiply-adds as one native half operation (#708, expires 14 days after merge); in the shader cache key";
    NO_COMM_WAVES: Bool = "off", Gpu, KillSwitch, Number,
        "Turns off the communicating multi-wave fallback of the translator; part of the shader cache key";
    NO_CPU_WARN: Bool = "off", Gpu, Stable, SetNotEmptyNotZero,
        "Turns off the background monitor that warns when other processes compete for the CPU";
    NO_IF_CONVERT: Bool = "off", Gpu, KillSwitch, Number,
        "Turns off the translator's acyclic if-conversion fallback; part of the shader cache key";
    NO_SHADER_CACHE: Bool = "off", Gpu, KillSwitch, SetNotEmptyNotZero,
        "Turns off the on-disk cache of native shader translations and Metal libraries";
    NO_SHADER_PREWARM: Bool = "off", Gpu, KillSwitch, SetNotEmptyNotZero,
        "Turns off translating registered shaders ahead of use on the prewarm threads";
    NO_SYNC_LOOPS: Bool = "off", Gpu, KillSwitch, Number,
        "Turns off the translator's synchronized-loop fallback; part of the shader cache key";
    NOTE_WRITTEN_FAST: Enum = "1", Gpu, Experimental, Value,
        "1 skips duplicate unordered key writes per submission. verify compares legacy (#1, expires 2026-12-17)";
    NOTE_WRITTEN_MEMO: Enum = "1", Gpu, Experimental, Value,
        "1 decodes unordered-access keys in place, cached for clean tables; verify compares ordered keys (#537, exp. 2026-12-16)";
    PACKET_PREP: Enum = "off", Gpu, Experimental, Value,
        "1 prepares list payloads off the title lock. Check mode compares with the ordered path (#745, expires 2026-12-16)";
    PAGE_MAP_INCREMENTAL: Bool = "off", Gpu, Experimental, OnlyOne,
        "Updates changed ranges of the GPU page map from the pool change history (#745, expires 2026-12-16)";
    PAIRED_WAVES: Bool = "on", Gpu, KillSwitch, Value,
        "0 (spaces trimmed) turns off the paired lockstep retry for compute groups of several waves";
    PASS_TIMING_BY_PROGRAM: Bool = "off", Gpu, Diagnostic, Set,
        "Ends a compute pass where the program changes, so pass timing ranks programs, not passes";
    PLACED_AGAIN: Bool = "off", Gpu, Experimental, OnlyOne,
        "Reads a placed texture description again at the next submission when its memory differs from the host copy";
    PLACED_SHARE: Bool = "off", Gpu, Experimental, Number,
        "A placed view over GPU-written texture memory shows that texture when one host texture can show both";
    PLAIN_READS: Bool = "off", Gpu, Experimental, Number,
        "Read small ranges through the pool's own mapping when possible (#704, review by 2026-12-15)";
    POOL_MAP_SIGNATURE: Enum = "off", Gpu, Experimental, Value,
        "1 hashes the resolved mapping without a second lookup. verify compares (#537, expires 2026-12-16)";
    PRESENT_DELAY_MS: Int = "unset", Gpu, Diagnostic, Value,
        "Milliseconds to sleep at every present, to tell frame-driven from time-driven triggers; non-number means 0";
    PRESENT_PLANE: Int = "unset", Gpu, Diagnostic, Value,
        "Index (from 0) of the only display plane to show, which disables plane compositing";
    PREWARM_WORKERS: Int = "auto", Gpu, Experimental, Value,
        "Number of shader prewarm threads; 0 or non-number uses performance cores minus 2, at least 2";
    PROBES_ASYNC: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Runs the off-lock texture probe reads on a worker thread so the submitting thread does not wait", requires SYNC_PROBES_OFFLOCK;
    PROBE_ONCE_A_FRAME: Bool = "on", Gpu, KillSwitch, Number,
        "Texture probes run in the first submission of each frame only; later ones sync known-dirty textures (Halfwave fork)";
    PROBE_PER_FRAME: Bool = "off", Gpu, Experimental, Number,
        "Hot and blank texture probes share one time budget per presented frame instead of per submission";
    QUICK_BUFFER_CLEANUP: Enum = "off", Gpu, Experimental, Value,
        "1 skips empty metadata cleanup on quick buffer overwrites. verify compares (#537, expires 2026-12-16)";
    QUICK_RUN: Enum = "1", Gpu, Experimental, Value,
        "1 mirrors classified descriptor entries in runs. verify compares against ordered mirrors (#537, expires 2026-12-16)";
    RECORD_LOADS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: reads descriptor table records through kernel calls again instead of plain loads";
    RECT_STAGE_IN: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: refuses rectangle-list pipelines whose vertex shader takes stage-in attributes, as before";
    REMIRROR: Bool = "on", Gpu, KillSwitch, Number,
        "0: a texture made again is no longer shown again by every heap entry that showed it";
    COMPUTE_COMPILE_OFFLOCK: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: a cold compute pipeline's Metal compile wait (the BVH builder's too) runs with the title and list locks released (#1)";
    RENDER_COMPILE_OFFLOCK: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: a cold vertex/pixel pipeline's shader translation and Metal compile wait run under the title lock again";
    RESOURCE_REGISTRY: Enum = "off", Gpu, Experimental, Value,
        "1 checks live resources in a sharded registry instead of safe_read; verify compares (#1, expires 2026-12-17)";
    RTV_VIEWS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: disables layered and same-family color attachment views (#528, expires 7 days after merge)";
    SAMPLER_REDUCTION: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: Apple10+ min/max reduction for fully linear dynamic samplers (#528, expires 14 days after merge)";
    RECORD_ROOT_ARGS: Enum = "off", Gpu, Experimental, Value,
        "1 replays recorded fixed shader arguments. check compares with submit-time packing (#536, review by 2026-12-15)";
    SAMPLE_MASK: Bool = "off", Gpu, Experimental, Number,
        "Applies the console's quad sample mask to Metal fragment shaders (audit tracker #528; review by 2026-12-15)";
    SHADER_PARTICLE_LOCAL_WAVES: Bool = "off", Gpu, Experimental, Number,
        "Uses each Metal SIMD group to reduce its own lights for the particle light atlas (#12; review by 2026-12-15)";
    SHADER_SHADOW_OCCLUSION: Bool = "off", Gpu, Experimental, Number,
        "Uses a synthetic occluder for shadow rays when the BVH builder is off (#54; review by 2026-12-15)";
    SCAN_TARGETS: Bool = "off", Gpu, Experimental, SetNotEmptyNotZero,
        "The texture scanner also reads render targets, as it did before";
    SKIP_DRAWS: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of 16-digit shader hashes; drops every draw whose pipeline uses one; other entries are ignored";
    SKIP_DRAWS_ALTERNATE: Bool = "off", Gpu, Diagnostic, Set,
        "Drops the SKIP_DRAWS draws only in frames after an even number of presents", requires SKIP_DRAWS;
    SKIP_PIPELINES: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of 16-digit shader hashes; drops every draw and dispatch of a pipeline that uses one";
    SUBMIT_THREAD: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "Runs submissions, queue signals and waits, and presents on a \"baremetal submit\" thread behind a bounded queue (macOS)";
    SPAN_PRUNE: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: retires idle unreferenced span buffers beyond 64 (#8, expires 2026-12-16)";
    SUBMIT_TIMING: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each submission's CPU time, split into prep and encode+commit";
    SYNC_PROBES_OFFLOCK: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: texture probe reads run under the title lock again instead of off the lock";
    TABLE_TEXTURE_INDICES: Bool = "on", Gpu, KillSwitch, Number,
        "Before draws, prepare texture indices proven to come from raw table SRVs at a draw-constant offset", requires BAKE_SOURCES;
    TABLE_TEXTURE_INDICES_FROM_VIEWS: Bool = "off", Gpu, Experimental, Number,
        "1 also prepares texture indices at raw table SRV offsets read from another raw table view (#230, expires 2026-12-16)", requires TABLE_TEXTURE_INDICES;
    TABLE_CLEAN: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: disables the check that skips re-reading descriptor tables found clean within one submission";
    TABLE_CLEAN_RANGES: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: a descriptor table that overlaps entries already found clean in a submission is read whole again";
    TEXTURE_ALIAS_OWNER_INDEX: Bool = "off", Gpu, Experimental, OnlyOne,
        "Use a reverse index for placed texture aliases (Refs #627, expires 2026-12-15)";
    TEXTURE_BACK: Enum = "water", Gpu, Experimental, Value,
        "Copies GPU-written UAV textures back to title memory: 1 or water: four water map shapes; all: every one";
    TEXTURE_BAKE_RECORD: Enum = "off", Gpu, Experimental, Value,
        "1 prepares bake reads off-lock. check compares ordered candidates (#745, expires 14 days after merge)", requires BAKE_SOURCES;
    TEXTURE_BACK_WATER_ALIGNED: Bool = "off", Gpu, Experimental, Number,
        "Needs 64 KiB alignment for water height copy-back in render XOR layout (from foxhound, #22, expires 2026-12-16)";
    TEXTURE_CENSUS_CACHE: Bool = "off", Gpu, Experimental, OnlyOne,
        "Caches placed view identities in the live texture census (#745, expires 2026-12-16)";
    TEXTURE_DROP_TOP_MIP: Enum = "unset", Gpu, Experimental, Value,
        "Host drops top mips of large sampled textures: 1 drops level 0 (side >= 1024), 2 also level 1 (>= 4096)";
    TEXTURE_HELPERS: Bool = "off", Gpu, Experimental, Number,
        "Reuse texture read workers for upload batches and large probe rounds (#705, review by 2026-12-15)";
    TEXTURE_KEEP_PLACED_SRV: Bool = "off", Gpu, Experimental, OnlyOne,
        "Keeps a compatible placed texture SRV until its evicted replacement is ready (#627)";
    TEXTURE_SCAN_MBPS: Int = "300", Gpu, Experimental, Value,
        "MiB per second the texture scanner may read; empty means 300; 0 or a non-number means no limit";
    TEXTURE_SWEEP_PER_FRAME: Bool = "off", Gpu, Experimental, OnlyOne,
        "Run periodic texture lifetime sweeps once per presented frame (#745, expires 14 days after merge)";
    TEXTURE_SUBRESOURCE_SYNC: Bool = "off", Gpu, Experimental, OnlyOne,
        "1 hashes, uploads and copies back texture memory by mip and array slice, only the changed ones (#14, expires 2026-12-17)";
    TEXTURE_TRIMMED_LOD: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: keeps the original LOD clamp after trimming mips from a sampled texture (#528, expires 7 days after merge)";
    TEXTURE_UPLOAD_RING: String = "off", Gpu, Experimental, Value,
        "1 prefixes queued sampled texture uploads. check compares bytes with replaceRegion (#745, expires 14 days after merge)";
    TEXTURE_UPLOAD_RING_MIN_BYTES: Int = "131072", Gpu, Experimental, Value,
        "Minimum bytes per staged upload. 0 accepts every size (#745)", requires TEXTURE_UPLOAD_RING;
    TEXTURE_WRITE_WATCH: String = "off", Gpu, Experimental, Value,
        "1 tracks completed writes and uploads dirty rows. check reports event and probe overlap (#128, expires 2026-12-15)";
    TIMER_COALESCE_PUMP: Bool = "off", Gpu, Experimental, OnlyOne,
        "Coalesces empty pumps and defers one periodic refresh to a submit (#23, expires 14 days after merge)";
    TIMER_COMPLETION_WAKE: Bool = "off", Gpu, Experimental, OnlyOne,
        "Wakes the host progress thread on Metal completion and polls less often for fences alone (#627)";
    TIMER_IDLE: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: the 1 ms host timer refreshes on every tick even when nothing is pending";
    TIMER_NONBLOCK: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: the 1 ms timer tick blocks on the title lock again instead of leaving the refresh to the lock holder";
    TRACE_BIND: Bool = "off", Gpu, Diagnostic, Set,
        "Logs pipeline binds: each pipeline's first bind, bind counts, and console pipeline state at its draw";
    TRACE_BVH_COPIES: Bool = "off", Gpu, Diagnostic, Number,
        "Logs each ray-tracing structure copy and reported size of the BVH builder, and copies that overlap a structure", requires BVH_BUILDER;
    TRACE_CONTENT: String = "unset", Gpu, Diagnostic, Value,
        "<dir>[,<seconds>[,<format>]]: dumps content draws' tables and textures, from that second, one format only";
    TRACE_DESCRIPTORS: Enum = "unset", Gpu, Diagnostic, Value,
        "Logs the descriptor table entries the host mirrors again; sites also logs the title's store sites";
    TRACE_DISPATCH_FLAGS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs the first dispatch with each flags value and its unknown bits, and the first type-105 indirect one";
    TRACE_FLOW: List = "unset", Gpu, Diagnostic, Value,
        "<seconds>[,<frames>]: after that many seconds, captures the draw flow for that many presents (2)";
    TRACE_FLOW_DRAWS: Bool = "off", Gpu, Diagnostic, Set,
        "Adds a \"flow: draw\" line for every draw into HDR targets during the flow capture", requires TRACE_FLOW;
    TRACE_FLOW_DUMP: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hash suffixes; logs the words of the small buffers those shaders name", requires TRACE_FLOW;
    TRACE_FLOW_IMAGES: String = "unset", Gpu, Diagnostic, Value,
        "Existing folder: writes slice 0 of each texture the late flow statistics read, as a PPM image", requires TRACE_FLOW;
    TRACE_FLOW_SNAP: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hash suffixes; GPU-copies targets after chosen draws and UAVs around dispatches", requires TRACE_FLOW;
    TRACE_FLOW_SNAP_AT: List = "1,30,60,90,120", Gpu, Diagnostic, Value,
        "Comma list of draw numbers to snapshot (at most 16, above 0); empty or invalid uses 1,30,60,90,120", requires TRACE_FLOW_SNAP;
    TRACE_FLOW_TEXTURES: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of compute shader hash suffixes; adds the textures they name to the late flow texture lines", requires TRACE_FLOW;
    TRACE_FLOW_WHEN: String = "unset", Gpu, Diagnostic, Value,
        "File path: the flow capture also waits until that file exists, then removes it", requires TRACE_FLOW;
    TRACE_FORMATS: Bool = "off", Gpu, Diagnostic, SetNotZero,
        "Logs each DXGI format the title uses that the native host does not map, once, with use counts";
    TRACE_FREED: Bool = "off", Gpu, Diagnostic, SetNotZero,
        "Logs host and GPU uses of title memory that the title's allocator has freed";
    TRACE_HEAP_DRAWS: List = "unset", Gpu, Diagnostic, Value,
        "Comma list of shader hashes, plus all, +all or 1 for a 15-frame scan summary; logs bindless heap state";
    TRACE_HEAP_SET: Int = "unset", Gpu, Diagnostic, Value,
        "Frames: every 64 frames reports heap residency, including entries no bound table named for that long";
    TRACE_HOLD: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each queue head when it is first found held and when it goes on";
    TRACE_IC: Int = "unset", Gpu, Diagnostic, Value,
        "Traces the irradiance cache verify pass one frame in N; empty or 0 is off; a non-number means 16";
    TRACE_KIT: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each console kit feature the title uses that the host does not handle";
    TRACE_MEMORY: Int = "unset", Gpu, Diagnostic, Value,
        "Seconds between memory-by-kind log lines; 0 or a non-number means 10";
    TRACE_MESH_COUNTS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs mesh dispatch group counts and count-buffer values read from title memory, with a tally";
    TRACE_MISSING: Int = "unset", Gpu, Diagnostic, Value,
        "Logs the first calls of unimplemented object methods; value: bytes shown behind argument 3 (0x40)";
    TRACE_MISSING_CALLS: Int = "12", Gpu, Diagnostic, Value,
        "Calls logged per unimplemented method slot; a non-number means 12", requires TRACE_MISSING;
    TRACE_PASSES: List = "unset", Gpu, Diagnostic, Value,
        "<dir>,<skip>,<presents>: after skip world presents (100), traces N presents' passes (4) into dir (.)";
    TRACE_PASSES_DUMP_EACH: Bool = "off", Gpu, Diagnostic, Set,
        "Dumps the pass trace's named textures at every present of the window, not only at its last", requires TRACE_PASSES;
    TRACE_PASSES_EVERY: Int = "unset", Gpu, Diagnostic, Value,
        "Seconds between pass-trace windows, the first after <skip>; a non-number means no timer", requires TRACE_PASSES;
    TRACE_PASSES_KEY: Bool = "off", Gpu, Diagnostic, Number,
        "F9 in the game window opens the pass trace window; trace entries mark stale GPU mirrors", requires TRACE_PASSES;
    TRACE_PASSES_WHEN: String = "unset", Gpu, Diagnostic, Value,
        "Trigger file path: a pass-trace window opens when the file exists; each window deletes it", requires TRACE_PASSES;
    TRACE_PIPELINE_SKIPS: List = "unset", Gpu, Diagnostic, Value,
        "<first present>,<count>: logs pipeline skips per present in that window; bad values warn and stay off";
    TRACE_PIPES: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each guessed render pipeline's depth, stencil and blend state, rect_strip and page_table";
    TRACE_PRESENT: Int = "unset", Gpu, Diagnostic, Value,
        "Logs draws into presented textures: the first, then every <n>th (0 acts as 1), at most 12";
    TRACE_RECORDS: List = "unset", Gpu, Diagnostic, Value,
        "Logs indirect dispatch records as the GPU reads them: 1 for every compute program, or a list of hashes";
    TRACE_RECORD_WRITERS: List = "unset", Gpu, Diagnostic, Value,
        "Logs zero mesh records and their candidate writers; a value of 16+ chars names compute hashes instead";
    TRACE_RECTS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs the first 3 rect-list draws per pipeline with vertices, and the first 16 dropped indexed rect lists";
    TRACE_ROOT_MEMORY: List = "unset", Gpu, Diagnostic, Value,
        "16-hex shader hashes: logs root memory and arguments of the first 400 matching draws and direct dispatches (#745)";
    TRACE_ROOT_SIGNATURES: Bool = "off", Gpu, Diagnostic, SetNotEmptyNotZero,
        "Logs each distinct root signature the title creates, once, with every parameter and table range";
    TRACE_ROOT_SPAN: Int = "unset", Gpu, Diagnostic, Value,
        "Bytes: logs root views whose title range stops being linear in its pool within that span (default 1 MiB)";
    TRACE_SHADER_CACHE: Bool = "off", Gpu, Diagnostic, SetNotEmptyNotZero,
        "Adds a shader and Metal library cache hit and miss line to each 64-frame log";
    TRACE_SILENT: Bool = "off", Gpu, Diagnostic, Number,
        "Counts the places the host gives the GPU zeros instead of what the title asked, logged every 2 s";
    TRACE_STALE: Int = "unset", Gpu, Diagnostic, Value,
        "Every <seconds> (5 if not a positive number) checks that heap entries match title memory";
    TRACE_STREAM: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each distinct pipeline state stream subobject sequence, with the first full stream";
    TRACE_TARGETS: Bool = "off", Gpu, Diagnostic, Set,
        "Logs per present the textures drawn, cleared and presented, dropped work, and first draws' root data";
    TRACE_TEXTURE_SYNC: Bool = "off", Gpu, Diagnostic, Set,
        "Logs texture sync cost (probes, uploads, hot textures) once a second, and address takeovers";
    TRACE_TITLE_LOCK: Bool = "off", Gpu, Diagnostic, Set,
        "Logs once a second how long the title lock was held and waited for, by call site";
    TRACE_TWIN: Bool = "off", Gpu, Diagnostic, Set,
        "Logs each twin copy and the kind of command it precedes";
    TRACE_UNMAPPED_LEVELS: Bool = "off", Gpu, Diagnostic, Set,
        "Every 64 submissions logs the bytes of texture mip levels whose title pages are all unmapped";
    TRACE_WARM_FAILS: Bool = "off", Gpu, Diagnostic, Number,
        "Logs the name and Metal error of each compute pipeline that fails in the warm-up before the title";
    TRACE_WATCH: Bool = "off", Gpu, Diagnostic, Set,
        "Logs watch-dirty uploads of 853x480 format-26 textures and a periodic upload count summary";
    TRACE_WRITES: Bool = "off", Gpu, Diagnostic, Set,
        "Warns on every list value write, memory-value wait and ExecuteCommandLists submission";
    TRACE_XMEM_PROTECT: Bool = "off", Gpu, Diagnostic, SetNotEmptyNotZero,
        "Logs XMemVirtualAlloc protections and, every 10 s, range counts by protection";
    TWIN_FAST: Enum = "off", Gpu, Experimental, Value,
        "1 caches depth-twin texture lookups and sparse heap twin tables; verify compares (#1, expires 2026-12-17)";
    UAV_CLEAR_REGIONS: Bool = "on", Gpu, KillSwitch, UnlessZero,
        "0: restore whole-level slice-zero UAV clears for render targets only (#528, expires 7 days after merge)";
    UAV_DECLARED_ONLY: Bool = "off", Gpu, Experimental, Number,
        "A dispatch marks GPU-written only the table entries its shader declares, not at least 16";
    UNORDERED_NOW_KB: Int = "1024", Gpu, Experimental, Value,
        "KiB of UAV-only textures made from view-heap records at heap creation, 1024 = 1 MiB (from foxhound, #230, exp. 12-16)";
    VIEWS_RECLAIM: Bool = "off", Gpu, Experimental, SetNotZero,
        "Frees view-table entries of memory views and constant buffers that no view heap names (#53, expires 14 days after merge)";
    VOLUME_UAV_RANGE: Bool = "off", Gpu, Experimental, OnlyOne,
        "1: bounds Texture3D UAV access to the descriptor W range (#528, expires 14 days after merge)";
    WRITTEN_BEFORE_SYNC: Bool = "off", Gpu, Experimental, Number,
        "Textures earlier dispatches wrote stop taking title memory before the next sync, not after it";

    // Metal
    AB_SCHEDULE: String = "unset", Metal, Diagnostic, Value,
        "Alternates live performance switches at presents and traces each phase: SWITCH=0;60s or @file";
    AMBIENT_SKY_ONCE: Bool = "off", Metal, Experimental, OnlyOne,
        "Computes constant ambient sky lighting once per pass (#627, expires 2026-12-15)";
    AUX_RESIDENCY_SET: Bool = "off", Metal, Experimental, Number,
        "1 puts stable non-pool host buffers in a second queue residency set (no requestResidency) to cut useResource";
    COMPUTE_BATCH_GATES: Bool = "on", Metal, KillSwitch, UnlessZero,
        "0 gates indirect compute dispatches one by one instead of one batched gate dispatch per wave";
    COMPUTE_BUFFER_BARRIERS: Bool = "on", Metal, Stable, UnlessZero,
        "0 disables synthetic compute boundaries for overlapping buffer accesses (#526)", requires CONCURRENT_COMPUTE;
    COMPUTE_GATE_OUTPUT_BARRIER: Bool = "off", Metal, Experimental, OnlyOne,
        "Restricts each compute gate's output barrier to its indirect arguments buffer", requires CONCURRENT_COMPUTE;
    COMPUTE_DEP_BARRIERS: Enum = "off", Metal, Experimental, Value,
        "1 elides independent compute barriers. verify counts candidates (#681, expires 14 days after merge)";
    COMPUTE_EXACT_HAZARDS: Enum = "off", Metal, Experimental, Value,
        "1 skips proven redundant synthetic barriers. verify counts skips (#681, expires 14 days after merge)", requires COMPUTE_BUFFER_BARRIERS;
    COMPUTE_NARROW_BARRIERS: Enum = "off", Metal, Experimental, Value,
        "1 narrows barriers in buffer-only compute passes. verify counts candidates (#681, expires 14 days after merge)";
    LIST_BOUNDARY_FREE: Bool = "off", Metal, Experimental, OnlyOne,
        "1: no implicit full barrier between command lists of one submit; the title's own barriers still order (#681)";
    COMPUTE_HAZARD_SAME_PIPE_FREE: Bool = "on", Metal, KillSwitch, UnlessZero,
        "1: no buffer-hazard barrier between back-to-back dispatches of one pipeline; picture bisection aid for #329 (#681)";
    CONCURRENT_COMPUTE: Bool = "on", Metal, KillSwitch, UnlessZero,
        "0 opens Metal compute encoders as serial instead of concurrent";
    DIRECT_INDIRECT_COMPUTE: Bool = "off", Metal, Experimental, OnlyOne,
        "1 dispatches uncounted indirect compute directly from title buffers without the gate kernel/barrier";
    COUNT_GREEN: Bool = "off", Metal, Diagnostic, Set,
        "Probes nine pixels per presented frame, counts blank-movie green frames, logs present pacing each second";
    DEBUG_MESH_DEPTH_ONLY: Bool = "off", Metal, Diagnostic, Set,
        "Refuses mesh pipelines that have a pixel stage, so only depth-only mesh passes draw";
    DEPTH_CLEAR_SKIP_UNUSED_PLANE: Bool = "off", Metal, Experimental, OnlyOne,
        "Omits the untouched plane in standalone depth/stencil clears (#745, expires 2026-12-16)";
    DUMP_MESH_PAIRS: String = "unset", Metal, Diagnostic, Value,
        "Directory for converted libraries and descriptors of mesh pipelines with a pixel stage, by outcome";
    FENCE_CLEAR_BLIT_WAVES: Bool = "off", Metal, Experimental, OnlyOne,
        "Isolates clear and blit passes in fence wave mode (#712, expires 2026-12-16)", requires FENCE_ON_BARRIER;
    FENCE_ON_BARRIER: Bool = "off", Metal, Experimental, OnlyOne,
        "Chains passes with two-wave fence lists so compute and render passes with no barrier between them overlap";
    FRAME_OVERLAP: Bool = "off", Metal, Experimental, OnlyOne,
        "Commit half of a 16+ pass submission before encoding the rest (#23, expires 2026-12-16)";
    HAZARD_UNTRACKED: Bool = "off", Metal, Experimental, OnlyOne,
        "1 creates Metal buffers/textures Untracked with barrier-only fence waves";
    METAL_FOLD_RENDER_CLEARS: Bool = "off", Metal, Experimental, OnlyOne,
        "Folds full clears into the next draw pass when attachments and order match; works with PASSES_PER_BUFFER when clear and draw share a piece (#23, review by 2026-12-15)";
    METAL_ENCODE_WORKER: Enum = "off", Metal, Experimental, Value,
        "1 admits ready Metal packets; check compares ordered arguments and leases (#745, expires 2026-12-16)";
    RAW_HEAP_GENERATIONS: Enum = "off", Gpu, Experimental, Value,
        "1 publishes sealed Tier 2 buffer slots. check compares ordered words and allocations (#745, expires 2026-12-15)";
    RAW_HEAP_PUBLISH: Enum = "off", Gpu, Experimental, Value,
        "1 publishes idle raw descriptors. check compares ordered Metal bindings (#537, expires 2026-12-15)";
    DESCRIPTOR_STRIPED_TWIN: Enum = "off", Gpu, Experimental, Value,
        "1 stripes raw descriptor conversion. check compares words and allocations (#745, expires 2026-12-16)";
    METAL_REQUEST_RESIDENCY: Bool = "off", Metal, Experimental, Number,
        "Each heap's residency set calls requestResidency after each commit instead of being made resident again";
    METAL_RESIDENCY_SETS: Enum = "auto", Metal, Experimental, Value,
        "0: per encoder; heap: heap sets; other: +pool >16 GiB. Unset: heap 32 GiB+, pool 48 GiB+ (#530, review by 2026-12-15)";
    METAL_STORE_ELIDE: Bool = "off", Metal, Experimental, OnlyOne,
        "Store DontCare on a render attachment when the next pass clears that same attachment (#290, review by 2026-12-17)";
    METALFX_FRAME_INTERPOLATION: Bool = "off", Metal, Experimental, OnlyOne,
        "Enables MetalFX frame interpolation scaffolding at 25 real FPS or more (#745; review by 2026-12-16)";
    MINIMAL_TEX_USAGE: Bool = "off", Metal, Experimental, Number,
        "1 omits PixelFormatView on private non-UAV float/depth render targets so Apple7-9 lossless TBDR compression stays on";
    MSC_APPLE10_VARIANTS: List = "unset", Metal, Experimental, Value,
        "Set Apple-10 for listed DXIL BLAKE3 hashes when MSC_TARGET is off (#745, expires 2026-12-15)";
    MSC_DYLIB: String = "/usr/local/lib/libmetalirconverter.dylib", Metal, Stable, Value,
        "Path to the Metal Shader Converter library; unset or empty uses the installed default";
    MSC_TARGET: Enum = "off", Metal, Experimental, Value,
        "1: shader converter targets this macOS and GPU family. check compares each conversion (#745, expires 2026-12-15)";
    MSC_UNALIGNED_TYPED: Bool = "on", Metal, KillSwitch, UnlessZero,
        "0 converts typed-buffer modules without the unaligned-typed-buffer converter option (pre-27-November path)";
    NO_PIPELINE_ARCHIVE: Bool = "off", Metal, KillSwitch, Number,
        "Turns off the on-disk Metal binary pipeline archive; the plain library cache still works";
    PASSES_PER_BUFFER: Int = "0", Metal, Experimental, Value,
        "Most passes of a submission per command buffer; 0 puts the whole submission in one; bad values give 0";
    PASS_TIMING: Bool = "off", Metal, Diagnostic, SetNotEmptyNotZero,
        "Samples GPU timestamps per pass and logs the slowest passes and programs about every 10 seconds";
    PRESENT_PACING: Enum = "off", Metal, Experimental, Value,
        "gpu paces to GPU cadence; complete waits for the prior blit; overlap allows two blits in flight (#812, expires 14 days after merge)";
    PRIVATE_TARGETS: Int = "0", Metal, Experimental, Value,
        "N: colour render targets N+ pixels wide use private GPU-only storage (#745 C4.1)";
    SIDE_QUEUE: List = "unset", Metal, Experimental, Value,
        "Compute passes of these hex-hash programs run on a second queue until the next barrier (#745 C5.1)";
    REQUIRE_GPU: Bool = "off", Metal, Diagnostic, SetNotEmptyNotZero,
        "Tests only: a GPU or Metal test that would skip (no Metal device or converter) fails instead";
    TEXBUF_WINDOW: Bool = "off", Metal, Experimental, Number,
        "Read-only typed views of a 256-element window share a texture (#23; expires 14 days after merge, bench verdict in #23)";
    ROOT_REPLAY_CACHE: Bool = "off", Metal, Experimental, Number,
        "Skips repeated inline root argument uploads within a Metal encoder (#23, expires 14 days after merge)";
    TRACE_ARCHIVE: Bool = "off", Metal, Diagnostic, Number,
        "Logs one line per pipeline archive writer round with what was added and what is left";
    TRACE_COMMITS: Bool = "off", Metal, Diagnostic, Number,
        "Logs each command buffer when committed (encoders, pipelines, counts) and when it completes";
    TRACE_FRAME_TIME: Bool = "off", Metal, Diagnostic, Number,
        "Logs a per-frame host time breakdown, plus load, DirectStorage and peak footprint totals once; 2 also splits GPU idle";
    TRACE_GATE: Bool = "off", Metal, Diagnostic, Number,
        "Records the largest dispatch record each gate let run or stopped and logs it once a second";
    TRACE_GPU_FAILS: Enum = "unset", Metal, Diagnostic, Value,
        "Any value labels command buffers and reports GPU failures; names keeps labels without encoder execution status";
    TRACE_INDIRECT_GPU: List = "unset", Metal, Diagnostic, Value,
        "Logs indirect dispatch group counts as the GPU left them; comma/space list of 8-16 hex hashes, 1 means all";
    TRACE_RESIDENCY: Bool = "off", Metal, Diagnostic, Number,
        "Times residency-set calls and commits; logs calls over 50 ms and a summary once a second";

    // Shader
    DEBUG_MISSING: Bool = "off", Shader, Diagnostic, Set,
        "Prints each instruction that reads a missing value while translating";
    DEBUG_PS: Enum = "unset", Shader, Diagnostic, Value,
        "Pixel float exports write a debug colour: white, id (program hash colour), alpha, or in<N> (raw input N)";
    DEBUG_PS_RED: Bool = "off", Shader, Diagnostic, Set,
        "Every translated pixel shader writes red";
    DEBUG_VS_PARAM: List = "unset", Shader, Diagnostic, Value,
        "Vertex shaders write 1.0 to every channel of the listed parameter rows; comma list of row numbers";
    DEBUG_VS_POS: Bool = "off", Shader, Diagnostic, Set,
        "Vertex positions come from the raw vertex xy scaled by 1/32768";
    DEBUG_VS_TRI: Bool = "off", Shader, Diagnostic, Set,
        "Every vertex shader draws a full-target triangle from the vertex id";
    DXIL: String = "unset", Shader, Deprecated, Value,
        "Path to dxil.dll for the DXIL validator; default is the newest Windows Kits copy (Windows host only)";
    EXPORT_INTERLEAVED: Bool = "off", Shader, Diagnostic, Set,
        "Emits each pixel export store right after its value (the old order) to compare pictures";
    GUESS_VERTEX_CONSTANT_TAIL: Bool = "on", Shader, KillSwitch, Number,
        "Extends a guessed vertex shader's trailing root constants through consecutive scalar inputs";
    LDS_BOUNDS: Bool = "off", Shader, Experimental, Number,
        "Bounds-checks shader LDS accesses (audit tracker #528; review by 2026-12-15)";
    LDS_FIRST_INIT: Bool = "on", Shader, KillSwitch, UnlessZero,
        "Lets thread zero initialize LDS even when EXEC masks it out (ported from foxhound, #22, expires 2026-12-16)";
    SHADER_WIDE_LOOP_EXITS: Bool = "on", Shader, KillSwitch, UnlessZero,
        "Retries split-wave compute loops with host-wave-uniform exits (ported from foxhound, #22, expires 2026-12-16)";
    SHADER_WATER_TILE_LIGHTING: Bool = "on", Shader, KillSwitch, UnlessZero,
        "Rewrites water tile allocation and lighting writers on wave32 hosts (ported from foxhound, #22, expires 2026-12-16)";
    NO_CONSOLE_FLOW: Bool = "off", Shader, KillSwitch, Number,
        "Uses the upstream lowering alone, never the console-flow lowering; part of the shader cache key";
    NO_ORDERED_ATOMICS: Bool = "off", Shader, KillSwitch, Number,
        "Pixel 64-bit image atomics at the own texel use the lock path instead of rasterizer-ordered views";
    PROVE_DESCRIPTOR_RELAYS: Bool = "on", Shader, KillSwitch, Number,
        "Carries a lockstep branch's mask proof through single-entry jumps when a descriptor dword has no host value";
    PROVE_MESH_SPILL_COPIES: Bool = "on", Shader, KillSwitch, Number,
        "Retries an unmade Wave64 mesh mask join after proving its spill arms copied one scalar dword (#11, remove 2026-12-08)";
    SHADER_LOOP_LIMIT: Int = "16384", Shader, Diagnostic, Value,
        "Iterations per entry before a translated loop stops and kills the lane; decimal or 0x hex; 0 or bad = 16384";
    SHADER_OPT: Int = "1024", Shader, Experimental, Value,
        "64/128/256/512/1024/2048/4096/16384/32768/65536/131072/262144 exact translator bits (#745, #870, #885, #901, #907, #1009)";
    SHADER_CLEAN: Bool = "off", Shader, Experimental, OnlyOne,
        "1 runs exact DXIL bitcode optimizer passes (DEAD|FOLD|REUSE|FACTS|LOADS) before Metal conversion";
    FAST_FLOAT: Bool = "off", Shader, Experimental, OnlyOne,
        "1 lowers legacy_mul, max_min, and med3 to native single-op FMul/FMin/FMax (ForjaVI #13 + MacBox #81)";
    STALE_JOINS: Bool = "off", Shader, Experimental, Number,
        "Treats a join of an unknown descriptor dword with data or a mask as two variables sharing a register";
    TRACE_CONSOLE_FLOW: Bool = "off", Shader, Diagnostic, Set,
        "Prints one stderr line per program lowered with console flow and why, plus flow details";
    WARP: Bool = "off", Shader, Deprecated, Number,
        "Uses the D3D12 WARP software adapter instead of hardware (Windows host only)";

    // Diag
    BCPACK_CASES: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of packed BCn chunks with reference outputs for the ignored bcpack reference test";
    BCPACK_TABLES: String = "unset", Diag, Diagnostic, Value,
        "Test input: the format table file for the ignored bcpack reference test";
    CODE: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped code piece for the guess example";
    CONSOLE_DXC: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to the console dxc; differential translation tests skip without it";
    CONTAINER: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a shader container for the disasm and guess examples";
    DIFF_ONLY: String = "unset", Diag, Diagnostic, Value,
        "Test input: name of the one differential test case to run; unset runs all";
    DUMP_DXIL: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder where wave32 tests write their DXIL containers for the Metal converter";
    DXC_DYLIB: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path to libdxcompiler.dylib for the Metal demo and the --dxc tool; panics if unset";
    EXIT_CHILD: Bool = "off", Diag, Diagnostic, Set,
        "Test input: marks the child process of the thread-exit test, which then ends the other threads";
    IMPORTS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path of a --list-imports dry run; checks that every served import has a signature";
    META: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped metadata piece for the guess example";
    PC_DXC: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to the PC dxc.exe; default is dxc.exe next to dxil.dll";
    PIECE: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped code piece for the disasm example";
    PS: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a pixel shader container for the pair example";
    REAL_VCRT: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to the title's vcruntime140.dll for the real C++ exception test; skipped if unset";
    RECT: Bool = "off", Diag, Diagnostic, Set,
        "Tool input: the guess example translates with rectangle lists on";
    REF_PS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path of a reference pixel shader DXIL that replaces the test's own";
    REF_VS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path of a reference vertex shader DXIL; default is a stub vertex shader";
    SAVE_CHILD: String = "unset", Diag, Diagnostic, Value,
        "Test input: save root folder for the save crash-test child process";
    SAVE_OP: Enum = "unset", Diag, Diagnostic, Value,
        "Test input: crash-test child operation; update runs an update, any other value a delete";
    SAVE_STOP: Int = "unset", Diag, Diagnostic, Value,
        "Test input: step number at which the save crash-test child stops for good";
    SEMANTICS_REPORT: String = "unset", Diag, Diagnostic, Value,
        "Test input: file path where the semantics test writes its report";
    SHADER: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a dumped shader whose first DXIL-part program the disasm example decodes";
    STAGE: Enum = "vs", Diag, Diagnostic, Value,
        "Tool input: stage for the guess example; ps = pixel, anything else = vertex";
    TEST_CLOCK_RATE: Float = "unset", Diag, Diagnostic, Value,
        "Test input: marks the clock test's child process and gives the clock rate it must see";
    TITLE_MESH_PAIRS: String = "unset", Diag, Diagnostic, Value,
        "Test input: file of mesh and pixel shader hash pairs to link-check; unset checks four built-in pairs", requires TITLE_SHADERS;
    TITLE_SHADERS: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of the title's shader containers (<stage>_<hash>.bin); unset skips the mesh link tests";
    UCRT_IMPORTS: String = "unset", Diag, Diagnostic, Value,
        "Test input: path to a dry-run import list; the test checks that every ucrt import in it is served";
    VS: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path of a vertex shader container for the pair example";
    WAVE32: Bool = "off", Diag, Diagnostic, Set,
        "Tool input: the disasm example decodes the code piece as wave32";
    WRITE_DXIL: String = "unset", Diag, Diagnostic, Value,
        "Tool input: path where the baremetal-metal --demo binary writes the compiled DXIL test fixture";
    XMA_REFERENCE: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of mono/stereo XMA data with reference PCM decodes for the ignored decoder test";
    XMA_STREAMS: String = "unset", Diag, Diagnostic, Value,
        "Test input: folder of saved *.xma streams with *.ctx words for the ignored stream-walk test";
}
