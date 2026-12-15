import Foundation
import IOKit
import Metal
import Observation

enum ConsoleModel: String, Codable, CaseIterable, Identifiable {
    case automatic, seriesS = "series-s", seriesX = "series-x"
    static let lowMemoryOverride = "BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY"
    static let seriesXUnavailableReason = "Series X needs at least 24 GB of RAM."

    static func seriesXUnavailable(physicalMemory: UInt64, override: String?) -> Bool {
        physicalMemory < 24 * (1 << 30) && override != "1"
    }

    // Read the same accelerator property as the runtime. An unknown count selects Series S.
    static let appleGPUCores: Int? = {
        guard let device = MTLCreateSystemDefaultDevice(),
              device.name.hasPrefix("Apple "), device.registryID != 0 else { return nil }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(device.registryID))
        guard service != IO_OBJECT_NULL else { return nil }
        defer { IOObjectRelease(service) }
        guard let count = IORegistryEntryCreateCFProperty(service, "gpu-core-count" as CFString,
                                                          kCFAllocatorDefault, 0)?.takeRetainedValue() as? NSNumber,
              count.intValue > 0 else { return nil }
        return count.intValue
    }()

    static func automaticProfile(physicalMemory: UInt64, gpuCores: Int?) -> (console: Self, label: String) {
        guard physicalMemory >= 32 * (1 << 30) else {
            return (.seriesS, "Automatic: Series S (less than 32 GB RAM)")
        }
        guard let gpuCores else {
            return (.seriesS, "Automatic: Series S (GPU core count unknown)")
        }
        guard gpuCores >= 14 else {
            return (.seriesS, "Automatic: Series S (fewer than 14 GPU cores)")
        }
        return (.seriesX, "Automatic: Series X (\(gpuCores) GPU cores, \(physicalMemory >> 30) GB RAM)")
    }

    func launchArgument(automatic: Self, supportsMemoryPolicy: Bool, seriesXUnavailable: Bool) -> String {
        // Pass the displayed profile explicitly so older builds also use the new Automatic rule.
        if self == .automatic { return automatic.rawValue }
        if !supportsMemoryPolicy && seriesXUnavailable { return Self.seriesS.rawValue }
        return rawValue
    }

    var id: String { rawValue }
    var title: String {
        switch self {
        case .automatic: "Automatic"
        case .seriesS: "Series S"
        case .seriesX: "Series X"
        }
    }
}

enum BackdropStyle: String, Codable, CaseIterable, Identifiable {
    case gameSplash = "game-splash"
    case gradient = "gradient"
    case custom = "custom"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .gameSplash: "Game splash"
        case .gradient: "Theme gradient"
        case .custom: "Custom picture"
        }
    }
}

/// What the tester chose; saved as JSON in the launcher's folder.
struct SettingsData: Codable {
    var gameFolder: String?
    var repository: String?
    var worktreeRoot: String?
    var selectedBuild: String?
    var console: ConsoleModel = .automatic
    var protectGameFolder = true
    var captureWindow = false
    var captureEvery = 15
    var buildJobs = 6
    var dataDirectory: String?
    var saveProfiles: [SaveProfile] = []
    var selectedSaveID: UUID?
    var cacheDirectory: String?
    /// The chosen preset's id, or "custom" once a setting or switch is changed by hand.
    var presetID = "play"
    var quick = QuickSettings()
    /// Switches beyond the simple settings: the preset's own and those set on the Switches page.
    var switchValues: [String: String] = [:]
    var pinnedSwitches: [String] = []
    var userPresets: [LauncherPreset] = []
    /// "neonSunset" (the default), "oceanDrive" or "midnightChrome".
    var theme = "neonSunset"
    /// "dark" (the default), "light" or "system".
    var appearance = "dark"
    /// Home backdrop source: game splash (`xbs_splash.png`), theme gradient, or custom picture.
    var backgroundStyle: BackdropStyle = .gameSplash
    /// A custom picture of the tester's choosing when `backgroundStyle == .custom`.
    var backgroundImage: String?

    init() {}

    var launchSwitches: [String: String] {
        var values = quick.switches()
        // An omitted switch lets the runtime use its saved HUD preference.
        values["BAREMETAL_STATS_HUD"] = quick.hud ? "1" : "0"
        return values.merging(switchValues) { _, own in own }
    }

    private enum LegacySaveKeys: String, CodingKey { case saveDirectory }

    // Settings files from older launcher builds lack the newer keys: take the defaults for them.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = SettingsData()
        gameFolder = try c.decodeIfPresent(String.self, forKey: .gameFolder)
        repository = try c.decodeIfPresent(String.self, forKey: .repository)
        worktreeRoot = try c.decodeIfPresent(String.self, forKey: .worktreeRoot)
        selectedBuild = try c.decodeIfPresent(String.self, forKey: .selectedBuild)
        console = try c.decodeIfPresent(ConsoleModel.self, forKey: .console) ?? d.console
        protectGameFolder = try c.decodeIfPresent(Bool.self, forKey: .protectGameFolder) ?? d.protectGameFolder
        captureWindow = try c.decodeIfPresent(Bool.self, forKey: .captureWindow) ?? d.captureWindow
        captureEvery = try c.decodeIfPresent(Int.self, forKey: .captureEvery) ?? d.captureEvery
        buildJobs = try c.decodeIfPresent(Int.self, forKey: .buildJobs) ?? d.buildJobs
        dataDirectory = try c.decodeIfPresent(String.self, forKey: .dataDirectory)
        saveProfiles = try c.decodeIfPresent([SaveProfile].self, forKey: .saveProfiles) ?? []
        selectedSaveID = try c.decodeIfPresent(UUID.self, forKey: .selectedSaveID)
        if !c.contains(.saveProfiles),
           let path = try decoder.container(keyedBy: LegacySaveKeys.self)
               .decodeIfPresent(String.self, forKey: .saveDirectory), !path.isEmpty {
            let folder = URL(fileURLWithPath: path, isDirectory: true)
            let profile = SaveProfile(name: folder.lastPathComponent, path: path)
            saveProfiles = [profile]
            selectedSaveID = profile.id
        }
        cacheDirectory = try c.decodeIfPresent(String.self, forKey: .cacheDirectory)
        presetID = try c.decodeIfPresent(String.self, forKey: .presetID) ?? d.presetID
        switchValues = try c.decodeIfPresent([String: String].self, forKey: .switchValues) ?? [:]
        var seenPins = Set<String>()
        pinnedSwitches = (try c.decodeIfPresent([String].self, forKey: .pinnedSwitches) ?? [])
            .filter { seenPins.insert($0).inserted }
        userPresets = (try? c.decodeIfPresent([LauncherPreset].self, forKey: .userPresets)) ?? []
        quick = (try? c.decodeIfPresent(QuickSettings.self, forKey: .quick)) ?? d.quick
        theme = try c.decodeIfPresent(String.self, forKey: .theme) ?? d.theme
        appearance = try c.decodeIfPresent(String.self, forKey: .appearance) ?? d.appearance
        backgroundImage = try c.decodeIfPresent(String.self, forKey: .backgroundImage)
        if let decodedStyle = try c.decodeIfPresent(BackdropStyle.self, forKey: .backgroundStyle) {
            backgroundStyle = decodedStyle
        } else {
            backgroundStyle = backgroundImage != nil ? .custom : d.backgroundStyle
        }
    }
}

/// One finished or running game session, kept for the Runs page.
struct RunRecord: Codable, Identifiable, Hashable {
    var id: UUID = UUID()
    var buildName: String
    var buildPath: String
    var commit: String
    var preset: String
    var started: Date
    var ended: Date?
    var exitCode: Int32?
    /// The launcher's Stop ended the run (run-native.sh then exits 130).
    var stopped: Bool?
    var logPath: String?
    var shotsPath: String
    var switches: [String: String]

    var endedWell: Bool { exitCode == 0 || (stopped == true && exitCode == 130) }
}

@MainActor @Observable
final class SettingsStore {
    var data: SettingsData { didSet { if persisting { save() } } }
    var history: [RunRecord] { didSet { if persisting { saveHistory() } } }

    private let persisting: Bool
    private let file = Shell.supportDirectory.appendingPathComponent("settings.json")
    private let historyFile = Shell.supportDirectory.appendingPathComponent("runs.json")

    init(persisting: Bool = true) {
        self.persisting = persisting
        if !persisting {
            data = SettingsData()
            history = []
            return
        }
        var loaded = (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode(SettingsData.self, from: $0) } ?? SettingsData()
        if loaded.gameFolder == nil,
           let saved = try? String(contentsOf: Shell.runtimeSettingsDirectory.appendingPathComponent("GamePath"), encoding: .utf8) {
            // run-native.sh remembers the last game path (a folder or the .exe); start from it.
            // No file access here: a folder in Downloads would block the launch on macOS's prompt.
            let path = saved.trimmingCharacters(in: .whitespacesAndNewlines)
            if path.hasPrefix("/") {
                loaded.gameFolder = path.lowercased().hasSuffix(".exe") ? (path as NSString).deletingLastPathComponent : path
            }
        }
        data = loaded
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        history = (try? Data(contentsOf: historyFile)).flatMap { try? decoder.decode([RunRecord].self, from: $0) } ?? []
    }

    var repository: URL {
        data.repository.map { URL(fileURLWithPath: $0) } ?? Shell.builtFromRepository
    }
    var worktreeRoot: URL {
        data.worktreeRoot.map { URL(fileURLWithPath: $0) } ?? Shell.supportDirectory.appendingPathComponent("worktrees")
    }
    var gameFolder: URL? { data.gameFolder.map { URL(fileURLWithPath: $0) } }
    var cacheDirectory: URL { data.cacheDirectory.map { URL(fileURLWithPath: $0) } ?? Shell.defaultCacheDirectory }
    var dataDirectory: URL { data.dataDirectory.map { URL(fileURLWithPath: $0) } ?? Shell.defaultDataDirectory }
    var selectedSaveProfile: SaveProfile? { data.saveProfiles.first { $0.id == data.selectedSaveID } }

    var shippedPresets: [LauncherPreset] = []

    func loadPresets() {
        shippedPresets = LauncherPreset.shipped(repository: repository)
        // A saved built-in selection follows the shipped definition after an update.
        if let preset = activePreset, preset.builtIn,
           data.quick != preset.quick || data.switchValues != preset.switches {
            var updated = data
            updated.quick = preset.quick
            updated.switchValues = preset.switches
            data = updated
        }
    }

    var presets: [LauncherPreset] { shippedPresets + data.userPresets }
    var activePreset: LauncherPreset? { presets.first { $0.id == data.presetID } }

    /// What the run gets: the simple settings' switches, then the further ones on top.
    var effectiveSwitches: [String: String] {
        data.launchSwitches
    }

    func apply(_ preset: LauncherPreset) {
        data.presetID = preset.id
        data.quick = preset.quick
        data.switchValues = preset.switches
        if let console = preset.console { data.console = console }
        data.captureWindow = preset.captureEvery != nil
        if let every = preset.captureEvery { data.captureEvery = every }
    }

    /// A setting or switch changed by hand: the run is no longer a preset's.
    func markCustom() {
        if data.presetID != "custom" { data.presetID = "custom" }
    }

    func updateQuick(_ change: (inout QuickSettings) -> Void) {
        var quick = data.quick
        change(&quick)
        guard quick != data.quick else { return }
        data.quick = quick
        markCustom()
    }

    func saveCurrentAsPreset(named name: String) {
        var preset = LauncherPreset(id: UUID().uuidString, name: name, symbol: "star.fill",
                                    summary: "Saved \(Date().formatted(date: .abbreviated, time: .shortened)).",
                                    quick: data.quick, switches: data.switchValues)
        preset.captureEvery = data.captureWindow ? data.captureEvery : nil
        data.userPresets.append(preset)
        data.presetID = preset.id
    }

    func deletePreset(_ preset: LauncherPreset) {
        guard !preset.builtIn else { return }
        data.userPresets.removeAll { $0.id == preset.id }
        if data.presetID == preset.id { data.presetID = "custom" }
    }

    func setSwitch(_ name: String, _ value: String?) {
        if let value { data.switchValues[name] = value } else { data.switchValues.removeValue(forKey: name) }
        markCustom()
    }

    func isSwitchPinned(_ name: String) -> Bool {
        data.pinnedSwitches.contains(name)
    }

    func pinSwitch(_ name: String) {
        guard !data.pinnedSwitches.contains(name) else { return }
        data.pinnedSwitches.append(name)
    }

    func unpinSwitch(_ name: String) {
        data.pinnedSwitches.removeAll { $0 == name }
    }

    func togglePinSwitch(_ name: String) {
        if isSwitchPinned(name) { unpinSwitch(name) } else { pinSwitch(name) }
    }

    private func save() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? encoder.encode(data).write(to: file, options: .atomic)
    }

    private func saveHistory() {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted]
        try? encoder.encode(Array(history.prefix(200))).write(to: historyFile, options: .atomic)
    }
}
