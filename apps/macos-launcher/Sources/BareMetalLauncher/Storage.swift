import Foundation
import Observation

@MainActor @Observable
final class StorageStore {
    var dataSize: Int64?
    var cacheSize: Int64?
    var archiveSize: Int64?
    var measuring = false
    var warmLog: [String] = []
    var warming = false
    var message: String?
    private var process: StreamingProcess?

    /// macOS keeps its own copy of built Metal pipelines here; it grows by about a gigabyte a run
    /// and macOS rebuilds it when it is gone.
    var archiveDirectory: URL? {
        let result = confstr(_CS_DARWIN_USER_CACHE_DIR, nil, 0)
        guard result > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: result)
        confstr(_CS_DARWIN_USER_CACHE_DIR, &buffer, result)
        return URL(fileURLWithPath: String(cString: buffer)).appendingPathComponent("com.apple.gpuarchiver", isDirectory: true)
    }

    func measure(data: URL, cache: URL) async {
        measuring = true
        async let d = Shell.size(of: data)
        async let c = Shell.size(of: cache)
        let archive = archiveDirectory
        async let a: Int64? = archive == nil ? nil : Shell.size(of: archive!)
        (dataSize, cacheSize, archiveSize) = await (d, c, a)
        measuring = false
    }

    /// `baremetal translate --cache <game folder>`: the warm-up the run does before the title starts,
    /// done ahead of time so the first run shows no "preparing" wait.
    func warm(build: BuildInfo, gameFolder: URL, cache: URL, done: @escaping @MainActor () -> Void) {
        guard !warming else { return }
        let binary = build.binary
        var env = Shell.environment()
        env["BAREMETAL_CACHE_DIR"] = cache.path
        warming = true
        warmLog = ["$ \(binary.path) translate --cache \(gameFolder.path)"]
        let process = StreamingProcess(executable: binary.path, arguments: ["translate", "--cache", gameFolder.path],
                                       directory: build.path, environment: env)
        self.process = process
        do {
            try process.start(onLine: { [weak self] line in
                self?.warmLog.append(line)
                if (self?.warmLog.count ?? 0) > 2000 { self?.warmLog.removeFirst(500) }
            }, onExit: { [weak self] status in
                self?.warmLog.append(status == 0 ? "(done)" : "(exit code \(status))")
                self?.warming = false
                done()
            })
        } catch {
            warmLog.append("Could not start: \(error.localizedDescription)")
            warming = false
        }
    }

    func cancelWarm() { process?.signal(SIGINT) }

    /// Empties a cache folder after checking it is not the game folder, home or a parent of either.
    func clean(_ folder: URL, gameFolder: URL?) -> Bool {
        let path = folder.standardizedFileURL.path
        let forbidden = [Shell.home.path, "/", "/Users", NSHomeDirectory()] + [gameFolder?.standardizedFileURL.path].compactMap { $0 }
        if forbidden.contains(path) || path.count < 12 { message = "Refusing to clean \(path)."; return false }
        if let game = gameFolder?.standardizedFileURL.path, game.hasPrefix(path + "/") || path.hasPrefix(game + "/") {
            message = "Refusing to clean a folder that holds or is inside the game folder."
            return false
        }
        guard let items = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) else { return true }
        for item in items { try? FileManager.default.removeItem(at: item) }
        message = "Emptied \(path)."
        return true
    }
}
