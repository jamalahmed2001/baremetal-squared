import Foundation

/// The main screen's simple settings, like a game's options menu. Each one maps to command-line
/// flags or `BAREMETAL_*` switches; `switches(for:)` is the whole mapping.
struct QuickSettings: Codable, Equatable {
    enum Quality: String, Codable, CaseIterable, Identifiable {
        case buildDefault = "default", performance, balanced, quality
        var id: String { rawValue }
        var title: String {
            switch self {
            case .buildDefault: "Build default"
            case .performance: "Performance"
            case .balanced: "Balanced"
            case .quality: "Quality"
            }
        }
        /// Output size; the render scale stays 1.0, because the title's own upscale costs more on
        /// Metal than the pixels it saves (issue #680).
        var output: String? {
            switch self {
            case .buildDefault: nil
            case .performance: "1280x720"
            case .balanced: "1664x936"
            case .quality: "1920x1080"
            }
        }
    }
    enum Warmup: String, Codable, CaseIterable, Identifiable {
        case smooth, fast
        var id: String { rawValue }
        var title: String { self == .smooth ? "Smooth play" : "Fast start" }
    }
    enum Memory: String, Codable, CaseIterable, Identifiable {
        case standard, lean
        var id: String { rawValue }
        var title: String { self == .standard ? "Standard" : "Lean (16 GB)" }
    }
    enum WindowMode: String, Codable, CaseIterable, Identifiable {
        case windowed, fullscreen
        var id: String { rawValue }
        var title: String { self == .windowed ? "Window" : "Full screen" }
    }

    var quality = Quality.buildDefault
    var rayTracing = false
    var warmup = Warmup.smooth
    var mute = false
    var hud = false
    var memory = Memory.standard
    var windowMode = WindowMode.windowed

    /// The switches these settings set (the console is a flag, set elsewhere).
    func switches() -> [String: String] {
        var result: [String: String] = [:]
        if let output = quality.output {
            result["BAREMETAL_OUTPUT"] = output
            result["BAREMETAL_RENDER_SCALE"] = "1.0"
        }
        if rayTracing { result["BAREMETAL_BVH_BUILDER"] = "1" }
        if warmup == .fast { result["BAREMETAL_PREWARM_FIRST"] = "0" }
        if mute { result["BAREMETAL_MUTE"] = "1" }
        if hud { result["BAREMETAL_STATS_HUD"] = "1" }
        if memory == .lean {
            result["BAREMETAL_METAL_TEXTURE_BUDGET_MB"] = "3072"
            result["BAREMETAL_COLD_HEAP_EVICT"] = "1"
        }
        return result
    }

    /// Partial settings from a preset file: keys it leaves out take the defaults.
    init() {}
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = QuickSettings()
        quality = try c.decodeIfPresent(Quality.self, forKey: .quality) ?? d.quality
        rayTracing = try c.decodeIfPresent(Bool.self, forKey: .rayTracing) ?? d.rayTracing
        warmup = try c.decodeIfPresent(Warmup.self, forKey: .warmup) ?? d.warmup
        mute = try c.decodeIfPresent(Bool.self, forKey: .mute) ?? d.mute
        hud = try c.decodeIfPresent(Bool.self, forKey: .hud) ?? d.hud
        memory = try c.decodeIfPresent(Memory.self, forKey: .memory) ?? d.memory
        windowMode = try c.decodeIfPresent(WindowMode.self, forKey: .windowMode) ?? d.windowMode
    }
}

/// One line of the quick settings panel: what it does and which switches each choice sets.
struct QuickRow {
    var title: String
    var symbol: String
    var explanation: String
    var switchNames: [String]
}

enum QuickHelp {
    static let quality = QuickRow(title: "Graphics", symbol: "photo.on.rectangle",
        explanation: "Render at full scale (#680). The lift bakes in the upscaler (tools/macos/lift-all.sh).",
        switchNames: ["BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE"])
    static let rayTracing = QuickRow(title: "Ray tracing", symbol: "rays",
        explanation: "Experimental: runs the title's structure builder. The ambient light turns off and shaders are translated again.",
        switchNames: ["BAREMETAL_BVH_BUILDER"])
    static let warmup = QuickRow(title: "Shader warm-up", symbol: "flame",
        explanation: "Smooth play translates last runs' shaders before the title starts; fast start skips that wait.",
        switchNames: ["BAREMETAL_PREWARM_FIRST"])
    static let audio = QuickRow(title: "Audio", symbol: "speaker.wave.2",
        explanation: "Muted mixes the title's sound and drops it.", switchNames: ["BAREMETAL_MUTE"])
    static let hud = QuickRow(title: "Statistics overlay", symbol: "chart.bar.xaxis",
        explanation: "FPS, CPU and RAM at the top left of the game window.", switchNames: ["BAREMETAL_STATS_HUD"])
    static let memory = QuickRow(title: "Memory", symbol: "memorychip",
        explanation: "Lean caps host texture copies at 3 GiB and evicts cold ones (experimental, for 16 GB Macs; #623).",
        switchNames: ["BAREMETAL_METAL_TEXTURE_BUDGET_MB", "BAREMETAL_COLD_HEAP_EVICT"])
    static func console(label: String) -> QuickRow {
        QuickRow(title: "Console profile", symbol: "cpu", explanation: label, switchNames: [])
    }
    static let window = QuickRow(title: "Window", symbol: "macwindow",
        explanation: "Saved in the runtime's own settings (the same as run-native.sh --settings).", switchNames: [])
}

/// A preset: simple settings plus any further switches. The shipped ones are JSON files in
/// apps/macos-launcher/presets/; the tester's own are kept in the launcher's settings.
struct LauncherPreset: Codable, Identifiable, Hashable {
    var id: String
    var name: String
    var symbol: String
    var summary: String
    var order: Int = 100
    var quick: QuickSettings = QuickSettings()
    var switches: [String: String] = [:]
    var captureEvery: Int?
    var warning: String?
    /// The console profile the preset picks; nil leaves the tester's choice.
    var console: ConsoleModel?
    /// Whether selecting this preset opens the Quick settings sidebar by default.
    var showQuickSettings = false
    var builtIn = false

    static func == (a: LauncherPreset, b: LauncherPreset) -> Bool { a.id == b.id }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    init(id: String, name: String, symbol: String, summary: String, quick: QuickSettings, switches: [String: String]) {
        self.id = id; self.name = name; self.symbol = symbol; self.summary = summary
        self.quick = quick; self.switches = switches
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        symbol = try c.decodeIfPresent(String.self, forKey: .symbol) ?? "slider.horizontal.3"
        summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        order = try c.decodeIfPresent(Int.self, forKey: .order) ?? 100
        quick = try c.decodeIfPresent(QuickSettings.self, forKey: .quick) ?? QuickSettings()
        switches = try c.decodeIfPresent([String: String].self, forKey: .switches) ?? [:]
        captureEvery = try c.decodeIfPresent(Int.self, forKey: .captureEvery)
        warning = try c.decodeIfPresent(String.self, forKey: .warning)
        console = try c.decodeIfPresent(ConsoleModel.self, forKey: .console)
        showQuickSettings = try c.decodeIfPresent(Bool.self, forKey: .showQuickSettings) ?? false
        builtIn = try c.decodeIfPresent(Bool.self, forKey: .builtIn) ?? false
    }

    /// Every switch the preset sets, with the simple settings' own.
    func allSwitches() -> [String: String] {
        quick.switches().merging(switches) { _, own in own }
    }

    /// Reads apps/macos-launcher/presets/*.json of the repository (else of the launcher's own source).
    static func shipped(repository: URL) -> [LauncherPreset] {
        for root in [repository, Shell.builtFromRepository] {
            let folder = root.appendingPathComponent("apps/macos-launcher/presets", isDirectory: true)
            guard let files = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) else { continue }
            let presets = files.filter { $0.pathExtension == "json" }.compactMap { url -> LauncherPreset? in
                guard let data = try? Data(contentsOf: url), var preset = try? JSONDecoder().decode(LauncherPreset.self, from: data) else { return nil }
                preset.builtIn = true
                return preset
            }
            if !presets.isEmpty { return presets.sorted { $0.order < $1.order } }
        }
        return [LauncherPreset(id: "play", name: "Play", symbol: "gamecontroller.fill", summary: "The build's defaults.",
                               quick: QuickSettings(), switches: [:])]
    }
}
