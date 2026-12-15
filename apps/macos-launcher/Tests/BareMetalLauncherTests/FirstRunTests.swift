import XCTest
@testable import BareMetalLauncher

final class FirstRunTests: XCTestCase {
    @MainActor
    func testFirstRunRequiresACompatibleTopLevelExecutable() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = AppModel(firstRunDemo: true)
        XCTAssertTrue(model.needsGameFolder)
        model.launch()
        XCTAssertFalse(model.demoSetupComplete)

        await model.selectGameFolder(directory)
        XCTAssertTrue(model.needsGameFolder)
        XCTAssertNotNil(model.gameFolderMessage)
        XCTAssertNil(model.settings.data.gameFolder)

        try Data().write(to: directory.appendingPathComponent("Demo.EXE"))
        await model.selectGameFolder(directory)
        XCTAssertTrue(model.needsGameFolder)
        XCTAssertNil(model.settings.data.gameFolder)

        let nested = directory.appendingPathComponent("game_directory_master.exe")
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: false)
        try Data().write(to: nested.appendingPathComponent("game_nested_master.exe"))
        await model.selectGameFolder(directory)
        XCTAssertTrue(model.needsGameFolder)

        try Data().write(to: directory.appendingPathComponent("game_xyz_master.EXE"))
        await model.selectGameFolder(directory)
        XCTAssertFalse(model.needsGameFolder)
        XCTAssertNil(model.gameFolderMessage)
        XCTAssertEqual(model.settings.data.gameFolder, directory.path)
        XCTAssertFalse(model.demoSetupComplete)
        model.launch()
        XCTAssertTrue(model.demoSetupComplete)
        XCTAssertTrue(AppModel(firstRunDemo: true).needsGameFolder)

        let savedFolder = AppModel(settings: model.settings)
        await savedFolder.checkGameFolder()
        XCTAssertFalse(savedFolder.needsGameFolder)

        let invalid = directory.appendingPathComponent("no-executable")
        try FileManager.default.createDirectory(at: invalid, withIntermediateDirectories: false)
        await savedFolder.selectGameFolder(invalid)
        XCTAssertNotNil(savedFolder.gameFolderMessage)
        XCTAssertEqual(savedFolder.settings.data.gameFolder, directory.path)
        XCTAssertFalse(savedFolder.needsGameFolder)
    }
}
