import AppKit
import XCTest
@testable import BareMetalLauncher

final class QuickTests: XCTestCase {
    func testLaunchExplicitlyDisablesHUDAndHonorsOverrides() {
        var data = SettingsData()
        XCTAssertEqual(data.launchSwitches["BAREMETAL_STATS_HUD"], "0")

        data.quick.hud = true
        XCTAssertEqual(data.launchSwitches["BAREMETAL_STATS_HUD"], "1")

        data.switchValues["BAREMETAL_STATS_HUD"] = "0"
        XCTAssertEqual(data.launchSwitches["BAREMETAL_STATS_HUD"], "0")
    }

    func testPerformanceLeavesTheUpscalerToTheLift() {
        var quick = QuickSettings()
        quick.quality = .performance

        // lift-all.sh bakes the upscaler into the lifted title; a run never selects it.
        XCTAssertEqual(quick.switches(), [
            "BAREMETAL_OUTPUT": "1280x720",
            "BAREMETAL_RENDER_SCALE": "1.0"
        ])
        for quality in QuickSettings.Quality.allCases {
            quick.quality = quality
            XCTAssertNil(quick.switches()["BAREMETAL_UPSCALER"])
        }
    }

    func testSettingsAndRunsFromRosettaLauncherBuildsStillLoad() throws {
        // Launcher builds before #196 saved a runtime choice; it is ignored now.
        let settings = try JSONDecoder().decode(SettingsData.self, from: Data(#"{"runtime":"rosetta","buildJobs":4}"#.utf8))
        XCTAssertEqual(settings.buildJobs, 4)
        let run = try JSONDecoder().decode(RunRecord.self, from: Data(#"""
            {"id":"6F9619FF-8B86-D011-B42D-00C04FC964FF","buildName":"main","buildPath":"/tmp/main","commit":"abc1234",
             "runtime":"rosetta","preset":"Play","started":0,"shotsPath":"/tmp/shots","switches":{}}
            """#.utf8))
        XCTAssertEqual(run.commit, "abc1234")
    }

    @MainActor
    func testPinnedSwitchesPersistAndDoNotChangePreset() throws {
        let older = try JSONDecoder().decode(SettingsData.self, from: Data(#"{"presetID":"play"}"#.utf8))
        XCTAssertEqual(older.pinnedSwitches, [])
        let doubled = try JSONDecoder().decode(SettingsData.self, from: Data(
            #"{"pinnedSwitches":["BAREMETAL_FAST_HASH","BAREMETAL_GD_DIRECT","BAREMETAL_FAST_HASH"]}"#.utf8))
        XCTAssertEqual(doubled.pinnedSwitches, ["BAREMETAL_FAST_HASH", "BAREMETAL_GD_DIRECT"])

        let store = SettingsStore(persisting: false)
        XCTAssertEqual(store.data.presetID, "play")

        store.pinSwitch("BAREMETAL_ARGS_MEMO")
        store.pinSwitch("BAREMETAL_ARGS_MEMO")
        XCTAssertEqual(store.data.pinnedSwitches, ["BAREMETAL_ARGS_MEMO"])
        XCTAssertTrue(store.isSwitchPinned("BAREMETAL_ARGS_MEMO"))
        XCTAssertEqual(store.data.presetID, "play")
        XCTAssertNil(store.data.launchSwitches["BAREMETAL_ARGS_MEMO"])

        let encoded = try JSONEncoder().encode(store.data)
        let decoded = try JSONDecoder().decode(SettingsData.self, from: encoded)
        XCTAssertEqual(decoded.pinnedSwitches, ["BAREMETAL_ARGS_MEMO"])

        store.togglePinSwitch("BAREMETAL_ARGS_MEMO")
        XCTAssertEqual(store.data.pinnedSwitches, [])
        XCTAssertFalse(store.isSwitchPinned("BAREMETAL_ARGS_MEMO"))

        store.pinSwitch("BAREMETAL_ENCODE_DEDUP")
        store.unpinSwitch("BAREMETAL_ENCODE_DEDUP")
        XCTAssertEqual(store.data.pinnedSwitches, [])
    }

    func testShowQuickSettingsDefaultsFalseAndDecodesFromPreset() throws {
        let minimal = try JSONDecoder().decode(
            LauncherPreset.self,
            from: Data(#"{"id":"x","name":"X"}"#.utf8)
        )
        XCTAssertFalse(minimal.showQuickSettings)

        let explicit = try JSONDecoder().decode(
            LauncherPreset.self,
            from: Data(#"{"id":"y","name":"Y","showQuickSettings":true}"#.utf8)
        )
        XCTAssertTrue(explicit.showQuickSettings)

        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let shipped = LauncherPreset.shipped(repository: repoRoot)
        let debugPreset = try XCTUnwrap(shipped.first { $0.id == "debug" })
        let playPreset = try XCTUnwrap(shipped.first { $0.id == "play" })
        XCTAssertTrue(debugPreset.showQuickSettings)
        XCTAssertFalse(playPreset.showQuickSettings)
    }
}

final class ConsoleModelTests: XCTestCase {
    func testSeriesXAvailabilityUsesPhysicalMemoryAndExactOverride() {
        let gib: UInt64 = 1 << 30
        XCTAssertTrue(ConsoleModel.seriesXUnavailable(physicalMemory: 18 * gib, override: nil))
        XCTAssertTrue(ConsoleModel.seriesXUnavailable(physicalMemory: 18 * gib, override: "true"))
        XCTAssertFalse(ConsoleModel.seriesXUnavailable(physicalMemory: 18 * gib, override: "1"))
        XCTAssertFalse(ConsoleModel.seriesXUnavailable(physicalMemory: 24 * gib, override: nil))
    }

    func testAutomaticProfileAndLaunchArgument() {
        let gib: UInt64 = 1 << 30
        let cases: [(UInt64, Int?, ConsoleModel, String)] = [
            (16, 7, .seriesS, "less than 32 GB"),
            (24, 8, .seriesS, "less than 32 GB"),
            (32, 10, .seriesS, "fewer than 14"),
            (64, 10, .seriesS, "fewer than 14"),
            (24, 14, .seriesS, "less than 32 GB"),
            (32, 14, .seriesX, "14 GPU cores, 32 GB"),
            (48, 20, .seriesX, "20 GPU cores, 48 GB"),
            (36, 30, .seriesX, "30 GPU cores, 36 GB"),
            (64, 38, .seriesX, "38 GPU cores, 64 GB"),
            (128, 40, .seriesX, "40 GPU cores, 128 GB"),
            (64, nil, .seriesS, "core count unknown")
        ]
        for (memory, cores, console, reason) in cases {
            let automatic = ConsoleModel.automaticProfile(physicalMemory: memory * gib, gpuCores: cores)
            XCTAssertEqual(automatic.console, console)
            XCTAssertTrue(automatic.label.contains(console.title))
            XCTAssertTrue(automatic.label.contains(reason))
            for supportsMemoryPolicy in [true, false] {
                for override in [nil, "1"] {
                    let unavailable = ConsoleModel.seriesXUnavailable(physicalMemory: memory * gib, override: override)
                    XCTAssertEqual(ConsoleModel.automatic.launchArgument(automatic: automatic.console,
                        supportsMemoryPolicy: supportsMemoryPolicy, seriesXUnavailable: unavailable), console.rawValue)
                }
            }
        }
    }

    func testManualSeriesXProtectsLegacyBuilds() {
        XCTAssertEqual(ConsoleModel.seriesX.launchArgument(automatic: .seriesS,
            supportsMemoryPolicy: true, seriesXUnavailable: true), "series-x")
        XCTAssertEqual(ConsoleModel.seriesX.launchArgument(automatic: .seriesS,
            supportsMemoryPolicy: false, seriesXUnavailable: true), "series-s")
        XCTAssertEqual(ConsoleModel.seriesX.launchArgument(automatic: .seriesS,
            supportsMemoryPolicy: false, seriesXUnavailable: false), "series-x")
    }
}

final class ThemeTests: XCTestCase {
    func testThemeLookupPreservesSavedAndHookIdentifiers() {
        XCTAssertEqual(Theme.named("neonSunset").id, "neonSunset")
        XCTAssertEqual(Theme.named("dusk").id, "neonSunset")
        XCTAssertEqual(Theme.named("oceanDrive").id, "oceanDrive")
        XCTAssertEqual(Theme.named("midnightChrome").id, "midnightChrome")
        XCTAssertEqual(Theme.named("titanium").id, "midnightChrome")
        XCTAssertEqual(Theme.named("unknown").id, Theme.dusk.id)
        XCTAssertEqual(Theme.all.map(\.id), ["neonSunset", "oceanDrive", "midnightChrome"])
    }
}

final class GameArtTests: XCTestCase {
    private func writePNG(color: NSColor, width: Int, height: Int, to url: URL) throws {
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: width,
            pixelsHigh: height,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else {
            XCTFail("Failed to allocate bitmap")
            return
        }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        color.setFill()
        NSRect(x: 0, y: 0, width: width, height: height).fill()
        NSGraphicsContext.restoreGraphicsState()
        guard let data = rep.representation(using: .png, properties: [:]) else {
            XCTFail("Failed to encode PNG")
            return
        }
        try data.write(to: url)
    }

    @MainActor
    func testBackgroundStylesPreferXbsSplashSupportGradientAndCustomImage() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("bm-art-test-\(UUID().uuidString)", isDirectory: true)
        let assetsDir = dir.appendingPathComponent("Assets", isDirectory: true)
        try FileManager.default.createDirectory(at: assetsDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let configSplashURL = dir.appendingPathComponent("other_splash.png")
        let xbsSplashURL = assetsDir.appendingPathComponent("xbs_splash.png")
        let logoURL = dir.appendingPathComponent("logo.png")
        let customURL = dir.appendingPathComponent("custom.png")
        try writePNG(color: .blue, width: 16, height: 9, to: configSplashURL)
        try writePNG(color: .purple, width: 24, height: 14, to: xbsSplashURL)
        try writePNG(color: .green, width: 12, height: 12, to: logoURL)
        try writePNG(color: .red, width: 32, height: 18, to: customURL)

        let config = """
        <Game>
          <ShellVisuals DefaultDisplayName="Test Title" SplashScreenImage="other_splash.png" Square150x150Logo="logo.png" BackgroundColor="#112233" />
        </Game>
        """
        try config.write(to: dir.appendingPathComponent("MicrosoftGame.config"), atomically: true, encoding: .utf8)

        // Default style is gameSplash, which prefers xbs_splash.png from the game folder.
        XCTAssertEqual(SettingsData().backgroundStyle, .gameSplash)
        let gameSplash = await GameArt.load(gameFolder: dir, style: .gameSplash, customImage: customURL)
        XCTAssertFalse(gameSplash.customBackgroundFailed)
        XCTAssertEqual(gameSplash.displayName, "Test Title")
        XCTAssertNotNil(gameSplash.logo)
        XCTAssertEqual(gameSplash.background?.size, NSSize(width: 24, height: 14))

        // Gradient mode returns nil background while keeping title metadata.
        let gradient = await GameArt.load(gameFolder: dir, style: .gradient, customImage: customURL)
        XCTAssertNil(gradient.background)
        XCTAssertFalse(gradient.customBackgroundFailed)
        XCTAssertEqual(gradient.displayName, "Test Title")
        XCTAssertNotNil(gradient.logo)

        // Custom mode loads the custom image.
        let withCustom = await GameArt.load(gameFolder: dir, style: .custom, customImage: customURL)
        XCTAssertFalse(withCustom.customBackgroundFailed)
        XCTAssertEqual(withCustom.displayName, "Test Title")
        XCTAssertEqual(withCustom.background?.size, NSSize(width: 32, height: 18))

        // Missing custom image flags failure and falls back to gradient (nil background).
        let brokenCustom = await GameArt.load(gameFolder: dir, style: .custom, customImage: dir.appendingPathComponent("missing.png"))
        XCTAssertTrue(brokenCustom.customBackgroundFailed)
        XCTAssertNil(brokenCustom.background)

        // Removing xbs_splash.png falls back to SplashScreenImage from MicrosoftGame.config.
        try FileManager.default.removeItem(at: xbsSplashURL)
        let fallbackSplash = await GameArt.load(gameFolder: dir, style: .gameSplash, customImage: nil)
        XCTAssertEqual(fallbackSplash.background?.size, NSSize(width: 16, height: 9))

        // AppModel.loadArt() switches cleanly across all three styles.
        let model = AppModel(settings: SettingsStore(persisting: false))
        model.settings.data.gameFolder = dir.path
        model.settings.data.backgroundImage = customURL.path
        model.settings.data.backgroundStyle = .gameSplash
        await model.loadArt()
        XCTAssertEqual(model.art.background?.size, NSSize(width: 16, height: 9))

        model.settings.data.backgroundStyle = .gradient
        await model.loadArt()
        XCTAssertNil(model.art.background)

        model.settings.data.backgroundStyle = .custom
        await model.loadArt()
        XCTAssertEqual(model.art.background?.size, NSSize(width: 32, height: 18))

        // Legacy settings JSON without backgroundStyle defaults to custom if backgroundImage is set, else gameSplash.
        let legacyWithCustom = try JSONDecoder().decode(SettingsData.self, from: Data(#"{"backgroundImage":"/tmp/a.png"}"#.utf8))
        XCTAssertEqual(legacyWithCustom.backgroundStyle, .custom)
        let legacyDefault = try JSONDecoder().decode(SettingsData.self, from: Data("{}".utf8))
        XCTAssertEqual(legacyDefault.backgroundStyle, .gameSplash)
    }
}
