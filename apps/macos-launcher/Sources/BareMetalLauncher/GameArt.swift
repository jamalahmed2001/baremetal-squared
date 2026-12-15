import AppKit
import Foundation

/// The home screen's title metadata and backdrop artwork, read at run time from the tester's own
/// game folder or custom background picture. Nothing of the game is copied anywhere; the
/// repository holds none of it.
struct GameArt: Equatable {
    var background: NSImage?
    var customBackgroundFailed = false
    var logo: NSImage?
    var displayName: String?
    var backgroundColor: NSColor?

    static let empty = GameArt()

    private struct RawArt {
        var backgroundData: Data?
        var customBackgroundRequested = false
        var logoData: Data?
        var displayName: String?
        var backgroundColorHex: String?
    }

    /// Reads `MicrosoftGame.config` (any case) for display name and logo, and loads the backdrop
    /// selected by `style`:
    /// - `.gameSplash`: `xbs_splash.png` in the game folder (else `SplashScreenImage` from config),
    ///   falling back to the theme gradient when unavailable.
    /// - `.gradient`: `background` stays `nil` so the stage draws the theme's top-to-bottom gradient.
    /// - `.custom`: loads `customImage` (setting `customBackgroundFailed` if unreadable).
    /// All disk I/O runs off the main thread so protected folders never block the UI.
    @MainActor
    static func load(gameFolder: URL?, style: BackdropStyle, customImage: URL?) async -> GameArt {
        let raw = await Task.detached(priority: .userInitiated) { () -> RawArt in
            var result = RawArt()
            var configSplash: String?
            if let gameFolder, let visuals = shellVisuals(in: gameFolder) {
                result.displayName = visuals["DefaultDisplayName"]
                configSplash = visuals["SplashScreenImage"]
                for key in ["Square480x480Logo", "Square150x150Logo", "StoreLogo"] where result.logoData == nil {
                    if let file = visuals[key] {
                        result.logoData = imageData(gameFolder, file)
                    }
                }
                result.backgroundColorHex = visuals["BackgroundColor"]
            }

            switch style {
            case .gameSplash:
                if let gameFolder {
                    result.backgroundData = findGameSplash(in: gameFolder, configSplash: configSplash)
                }
            case .gradient:
                break
            case .custom:
                if let customImage {
                    result.customBackgroundRequested = true
                    result.backgroundData = try? Data(contentsOf: customImage)
                }
            }
            return result
        }.value

        var art = GameArt()
        art.displayName = raw.displayName
        art.logo = raw.logoData.flatMap(decodeImage)
        art.backgroundColor = raw.backgroundColorHex.flatMap(color)

        if let decoded = raw.backgroundData.flatMap(decodeImage) {
            art.background = decoded
        } else if raw.customBackgroundRequested {
            art.customBackgroundFailed = true
        }
        return art
    }

    private static func decodeImage(_ data: Data) -> NSImage? {
        guard let image = NSImage(data: data),
              image.isValid,
              image.size.width > 0,
              image.size.height > 0 else { return nil }
        return image
    }

    /// Finds `xbs_splash.png` (case-insensitive) in the game folder root, immediate subfolders, or
    /// the folder of `SplashScreenImage`; falls back to `SplashScreenImage` from config.
    private static func findGameSplash(in folder: URL, configSplash: String?) -> Data? {
        let rootPath = folder.standardizedFileURL.path
        var candidateDirs = [folder]
        if let configSplash {
            let configDir = folder
                .appendingPathComponent(configSplash.replacingOccurrences(of: "\\", with: "/"))
                .standardizedFileURL
                .deletingLastPathComponent()
            if configDir.path == rootPath || configDir.path.hasPrefix(rootPath + "/") {
                candidateDirs.append(configDir)
            }
        }
        if let topEntries = try? FileManager.default.contentsOfDirectory(
            at: folder,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            for entry in topEntries {
                if entry.lastPathComponent.lowercased() == "xbs_splash.png",
                   let data = try? Data(contentsOf: entry) {
                    return data
                }
                if (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                    candidateDirs.append(entry)
                }
            }
        }
        var seen: Set<String> = []
        for dir in candidateDirs where seen.insert(dir.standardizedFileURL.path).inserted {
            guard let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path),
                  let match = names.first(where: { $0.lowercased() == "xbs_splash.png" }) else { continue }
            let url = dir.appendingPathComponent(match).standardizedFileURL
            if url.path.hasPrefix(rootPath + "/"), let data = try? Data(contentsOf: url) {
                return data
            }
        }
        if let configSplash, let data = imageData(folder, configSplash) {
            return data
        }
        return nil
    }

    private static func shellVisuals(in folder: URL) -> [String: String]? {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: folder.path),
              let name = names.first(where: { $0.lowercased() == "microsoftgame.config" }),
              let text = try? String(contentsOf: folder.appendingPathComponent(name), encoding: .utf8),
              let start = text.range(of: "<ShellVisuals", options: .caseInsensitive),
              let end = text[start.upperBound...].range(of: ">") else { return nil }
        let element = String(text[start.upperBound..<end.lowerBound])
        var attributes: [String: String] = [:]
        let pattern = try? NSRegularExpression(pattern: "([A-Za-z0-9]+)\\s*=\\s*\"([^\"]*)\"")
        for match in pattern?.matches(in: element, range: NSRange(element.startIndex..., in: element)) ?? [] {
            guard let key = Range(match.range(at: 1), in: element), let value = Range(match.range(at: 2), in: element) else { continue }
            attributes[String(element[key])] = String(element[value])
        }
        return attributes
    }

    /// Reads an image named by the config, strictly from inside the game folder.
    private static func imageData(_ folder: URL, _ relative: String) -> Data? {
        let url = folder.appendingPathComponent(relative.replacingOccurrences(of: "\\", with: "/")).standardizedFileURL
        guard url.path.hasPrefix(folder.standardizedFileURL.path + "/") else { return nil }
        return try? Data(contentsOf: url)
    }

    private static func color(_ hex: String) -> NSColor? {
        let digits = hex.trimmingCharacters(in: CharacterSet(charactersIn: "#"))
        guard digits.count == 6, let value = Int(digits, radix: 16) else { return nil }
        return NSColor(srgbRed: CGFloat((value >> 16) & 0xFF) / 255, green: CGFloat((value >> 8) & 0xFF) / 255,
                       blue: CGFloat(value & 0xFF) / 255, alpha: 1)
    }
}
