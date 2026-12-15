import XCTest
@testable import BareMetalLauncher

final class SaveDirectoryTests: XCTestCase {
    @MainActor
    func testSelectSaveAndReturnToUsualDirectory() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game")
        try files.createDirectory(at: game, withIntermediateDirectories: true)
        try Data("<Game><TitleId>1234abcd</TitleId></Game>".utf8)
            .write(to: game.appendingPathComponent("MicrosoftGame.config"))

        let profile = root.appendingPathComponent("Existing Save")
        let saves = profile.appendingPathComponent("1234ABCD/saves")
        let otherTitle = profile.appendingPathComponent("ABCDEF12/saves")
        try files.createDirectory(at: otherTitle, withIntermediateDirectories: true)
        try Data([1]).write(to: otherTitle.appendingPathComponent("save"))

        let settings = SettingsStore(persisting: false)
        let model = AppModel(settings: settings, firstRunDemo: false)
        settings.data.gameFolder = game.path
        let usual = root.appendingPathComponent("Usual")
        settings.data.dataDirectory = usual.path
        XCTAssertNil(settings.selectedSaveProfile)

        XCTAssertFalse(model.addSave(name: "House", folder: profile))
        XCTAssertNotNil(model.saveMessage)
        XCTAssertNil(settings.selectedSaveProfile)

        try files.createDirectory(at: saves, withIntermediateDirectories: true)
        let save = saves.appendingPathComponent("save")
        try Data([2]).write(to: save)
        XCTAssertTrue(model.addSave(name: " House ", folder: profile))
        XCTAssertNil(model.saveMessage)
        XCTAssertEqual(settings.selectedSaveProfile?.name, "House")
        XCTAssertEqual(settings.selectedSaveProfile?.folder.path, profile.resolvingSymlinksInPath().path)
        XCTAssertEqual(settings.dataDirectory.path, usual.path)

        XCTAssertFalse(model.addSave(name: "Wrong Folder", folder: saves))
        XCTAssertNotNil(model.saveMessage)
        XCTAssertEqual(settings.selectedSaveProfile?.folder.path, profile.resolvingSymlinksInPath().path)
        XCTAssertFalse(model.addSave(name: "Duplicate", folder: profile))

        let city = root.appendingPathComponent("Second Save")
        try files.copyItem(at: profile, to: city)
        XCTAssertTrue(model.addSave(name: "City", folder: city))
        XCTAssertEqual(settings.selectedSaveProfile?.name, "City")

        let encoded = try JSONEncoder().encode(settings.data)
        settings.data = try JSONDecoder().decode(SettingsData.self, from: encoded)
        XCTAssertEqual(settings.data.saveProfiles.map(\.name), ["House", "City"])
        XCTAssertEqual(settings.selectedSaveProfile?.name, "City")
        model.selectSave(settings.data.saveProfiles.first)
        XCTAssertEqual(settings.selectedSaveProfile?.folder.path, profile.resolvingSymlinksInPath().path)
        let old = try JSONDecoder().decode(SettingsData.self, from: Data("{}".utf8))
        XCTAssertTrue(old.saveProfiles.isEmpty)
        let legacy = try JSONDecoder().decode(SettingsData.self, from: Data(#"{"saveDirectory":"/tmp/Old House"}"#.utf8))
        XCTAssertEqual(legacy.saveProfiles.first?.name, "Old House")
        XCTAssertEqual(legacy.selectedSaveID, legacy.saveProfiles.first?.id)

        model.runner.state = .running
        model.selectSave(nil)
        XCTAssertNotNil(settings.selectedSaveProfile)
        model.runner.state = .idle

        try files.removeItem(at: save)
        XCTAssertNotNil(SaveDirectory.problem(at: profile, gameFolder: game))
        model.selectSave(nil)
        XCTAssertNil(model.saveMessage)
        XCTAssertNil(settings.selectedSaveProfile)
        XCTAssertEqual(settings.dataDirectory.path, usual.path)
    }

    func testRejectsSavePathInsideGameOrRepository() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game")
        let repository = root.appendingPathComponent("Repository")
        let profile = root.appendingPathComponent("Profile")
        for folder in [game, repository, profile] {
            try files.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        try Data().write(to: repository.appendingPathComponent(".baremetal-root"))
        XCTAssertEqual(SaveDirectory.problem(at: game, gameFolder: game),
                       "Choose a save folder outside the game folder.")
        try files.createSymbolicLink(at: profile.appendingPathComponent("00000000"), withDestinationURL: repository)
        XCTAssertEqual(SaveDirectory.problem(at: profile, gameFolder: game),
                       "Choose a save folder outside the BareMetalVI repository.")
    }

    func testAcceptsGameSavesWithoutPersistentLocalStorage() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game")
        let profile = root.appendingPathComponent("Profile")
        let provider = profile.appendingPathComponent("1234ABCD/saves/provider")
        try files.createDirectory(at: game, withIntermediateDirectories: true)
        try files.createDirectory(at: provider, withIntermediateDirectories: true)
        try Data("<Game xmlns=\"urn:test\"><TitleId>1234ABCD</TitleId></Game>".utf8)
            .write(to: game.appendingPathComponent("microsoftgame.config"))
        XCTAssertNil(SaveDirectory.problem(at: profile, gameFolder: game))
    }

    func testImportSARCAndRouteOnlySavesToTheSelectedProfile() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game")
        let usual = root.appendingPathComponent("Usual")
        let download = root.appendingPathComponent("SARC0000")
        let version = download.appendingPathComponent("v4")
        for folder in [game, usual.appendingPathComponent("1234ABCD/storage"), version, download.appendingPathComponent("v5")] {
            try files.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        try Data("<Game><TitleId>1234ABCD</TitleId></Game>".utf8).write(to: game.appendingPathComponent("MicrosoftGame.config"))
        var manifest = Data()
        for field in ["SARC0000", "Example", "Contents", "Header"] {
            var length = UInt32(field.utf8.count).littleEndian
            withUnsafeBytes(of: &length) { manifest.append(contentsOf: $0) }
            manifest.append(contentsOf: field.utf8)
        }
        try manifest.write(to: version.appendingPathComponent("manifest"))
        for filename in ["0", "1"] {
            try Data([7]).write(to: version.appendingPathComponent(filename))
        }

        let profile = try SaveDirectory.importSlot(download, game: game, library: root.appendingPathComponent("Library"))
        let provider = profile.appendingPathComponent("1234ABCD/saves/0009000000000001/00000000-0000-0000-0000-00001234abcd")
        let slot = try XCTUnwrap(files.contentsOfDirectory(at: provider, includingPropertiesForKeys: nil).first)
        XCTAssertTrue(slot.lastPathComponent.hasPrefix("SARC0000~"))
        XCTAssertEqual(try Data(contentsOf: slot.appendingPathComponent("v1/manifest")), manifest)
        XCTAssertEqual(try Data(contentsOf: slot.appendingPathComponent("v1/0")), Data([7]))

        let run = try SaveDirectory.makeRunDirectory(saves: profile, usual: usual, game: game, temporary: root)
        for name in ["storage", "temp", "saves"] {
            let relativePath = "1234ABCD/\(name)/test"
            try Data([2]).write(to: run.appendingPathComponent(relativePath))
            let expected = (name == "saves" ? profile : usual).appendingPathComponent(relativePath)
            XCTAssertEqual(try Data(contentsOf: expected), Data([2]))
        }
        try files.removeItem(at: run)
        XCTAssertTrue(files.fileExists(atPath: slot.path))
        XCTAssertFalse(files.fileExists(atPath: usual.appendingPathComponent("1234ABCD/saves/test").path))
        XCTAssertEqual(try Data(contentsOf: version.appendingPathComponent("0")), Data([7]))
    }
}
