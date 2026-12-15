import Foundation

struct SaveProfile: Codable, Identifiable, Equatable {
    var id = UUID()
    var name: String
    var path: String

    var folder: URL { URL(fileURLWithPath: path, isDirectory: true) }
}

enum SaveDirectory {
    private static let files = FileManager.default

    static func titleID(in game: URL) throws -> String {
        let entries = try files.contentsOfDirectory(atPath: game.path)

        // The runtime uses Game/TitleId from MicrosoftGame.config and falls back to 00000000.
        let manifest = entries.first { $0.lowercased() == "microsoftgame.config" }.flatMap {
            try? String(contentsOf: game.appendingPathComponent($0), encoding: .utf8)
        }
        let document = manifest.flatMap { try? XMLDocument(xmlString: $0, options: .nodeLoadExternalEntitiesNever) }
        let nodes = try? document?.nodes(forXPath: "/*[name()='Game']/*[name()='TitleId']")
        let value = nodes?.first?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return String(format: "%08X", UInt32(value, radix: 16) ?? 0)
    }

    private static func locationProblem(_ directory: URL, game: URL) -> String? {
        var ancestor = directory.resolvingSymlinksInPath().standardizedFileURL
        let path = ancestor.path.lowercased()
        let gamePath = game.resolvingSymlinksInPath().standardizedFileURL.path.lowercased()
        if path == gamePath || path.hasPrefix(gamePath + "/") {
            return "Choose a save folder outside the game folder."
        }
        while ancestor.path != "/" {
            if files.fileExists(atPath: ancestor.appendingPathComponent(".baremetal-root").path) {
                return "Choose a save folder outside the BareMetalVI repository."
            }
            ancestor.deleteLastPathComponent()
        }
        return nil
    }

    static func problem(at folder: URL, gameFolder: URL) -> String? {
        guard let id = try? titleID(in: gameFolder) else {
            return "The game folder is unavailable. Check it in General."
        }
        let saves = folder.appendingPathComponent("\(id)/saves", isDirectory: true)
        for location in [folder, folder.appendingPathComponent(id), saves] {
            if let problem = locationProblem(location, game: gameFolder) { return problem }
        }
        guard let contents = try? files.contentsOfDirectory(at: saves, includingPropertiesForKeys: nil, options: .skipsHiddenFiles),
              !contents.isEmpty else {
            return "Choose a SARC folder or a data folder containing \(id)/saves."
        }
        guard files.isWritableFile(atPath: saves.path) else {
            return "Choose a save folder the game can write to."
        }
        return nil
    }

    static func makeRunDirectory(saves root: URL, usual: URL, game: URL, temporary: URL = FileManager.default.temporaryDirectory) throws -> URL {
        if let problem = problem(at: root, gameFolder: game) { throw SaveError(message: problem) }
        let id = try titleID(in: game)
        let usualTitle = usual.appendingPathComponent(id, isDirectory: true)
        let run = temporary.appendingPathComponent("baremetal-save-\(UUID())", isDirectory: true)
        try files.createDirectory(at: run, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do {
            let title = run.appendingPathComponent(id, isDirectory: true)
            try files.createDirectory(at: title, withIntermediateDirectories: false)
            for name in ["storage", "temp", "saves"] {
                let destination = name == "saves" ? root.appendingPathComponent(id).appendingPathComponent(name) :
                    usualTitle.appendingPathComponent(name)
                if let problem = locationProblem(destination, game: game) { throw SaveError(message: problem) }
                try files.createDirectory(at: destination, withIntermediateDirectories: true)
                try files.createSymbolicLink(at: title.appendingPathComponent(name), withDestinationURL: destination)
            }
            return run
        } catch {
            try? files.removeItem(at: run)
            throw error
        }
    }

    static func isSlot(_ folder: URL) -> Bool {
        folder.lastPathComponent.range(of: #"^SARC[0-9]{4}(~[0-9a-fA-F]{16})?$"#, options: .regularExpression) != nil
    }

    static func importSlot(_ source: URL, game: URL, library: URL) throws -> URL {
        guard isSlot(source) else { throw SaveError(message: "Choose a SARC save slot folder.") }
        let name = String(source.lastPathComponent.prefix(8))
        let source = source.resolvingSymlinksInPath()
        func numericVersion(_ folder: URL) -> UInt64 {
            let filename = folder.lastPathComponent
            let number = UInt64(filename.dropFirst()) ?? 0
            return filename == "v\(number)" ? number : 0
        }
        let folders = try files.contentsOfDirectory(at: source, includingPropertiesForKeys: [.isDirectoryKey])
        let versions = folders.filter {
            numericVersion($0) > 0 && (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        }.sorted { numericVersion($0) > numericVersion($1) }
        let filenames = ["manifest", "0", "1"]
        guard let version = (versions + [source]).first(where: { directory in
            validSlotManifest(directory.appendingPathComponent("manifest"), name: name) && filenames.allSatisfy { filename in
                let values = try? directory.appendingPathComponent(filename).resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
                return values?.isRegularFile == true && (values?.fileSize ?? 0) > 0
            }
        }) else { throw SaveError(message: "This SARC folder needs its manifest and both save files.") }

        let id = try titleID(in: game)
        // The title's VIctory export uses the local XGameSave user and the SCID derived from its title ID (#970).
        let provider = "0009000000000001/00000000-0000-0000-0000-0000\(id.lowercased())"
        let hash = name.utf8.reduce(UInt64(0xcbf2_9ce4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 }
        let root = library.appendingPathComponent(UUID().uuidString, isDirectory: true)
        if let problem = locationProblem(library, game: game) { throw SaveError(message: problem) }
        let destination = root.appendingPathComponent("\(id)/saves/\(provider)/\(name)~\(String(format: "%016llx", hash))/v1", isDirectory: true)
        do {
            try files.createDirectory(at: destination, withIntermediateDirectories: true)
            for filename in filenames {
                try files.copyItem(at: version.appendingPathComponent(filename), to: destination.appendingPathComponent(filename))
            }
            return root
        } catch {
            try? files.removeItem(at: root)
            throw error
        }
    }

    private static func validSlotManifest(_ url: URL, name: String) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              values.isRegularFile == true, (values.fileSize ?? 0) <= 64 * 1024,
              let data = try? Data(contentsOf: url) else { return false }
        var rest = data[...]
        var fields: [String] = []
        for _ in 0..<4 {
            guard rest.count >= 4 else { return false }
            let length = Int(rest.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
            rest = rest.dropFirst(4)
            guard length <= rest.count, let field = String(bytes: rest.prefix(length), encoding: .utf8) else { return false }
            fields.append(field)
            rest = rest.dropFirst(length)
        }
        return rest.isEmpty && fields[0] == name
    }
}

struct SaveError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}
