import AppKit
import Foundation
import Observation

struct FPSSample: Identifiable, Hashable {
    var id: Double { seconds }
    var seconds: Double
    var fps: Double
}

/// One game session: tools/macos/run-native.sh of the chosen checkout, its log, and its stop.
@MainActor @Observable
final class GameRunner {
    enum State: Equatable { case idle, starting, running, stopping, finished(Int32) }

    var state: State = .idle
    var logTail: [String] = []
    var output: [String] = []
    var fps: Double?
    var fpsSamples: [FPSSample] = []
    var frame = 0
    var phase = ""
    var started: Date?
    var logURL: URL?
    var summary = ""
    var screenshots: [URL] = []
    var record: RunRecord?
    var reportMessage: String?

    var isActive: Bool { state == .starting || state == .running || state == .stopping }
    /// Stop was pressed: run-native.sh then exits 130 after the game's clean stop, which is no failure.
    var stoppedByLauncher = false

    /// Whether a finished run ended as intended: on its own with 0, or by Stop with 130.
    func endedWell(_ code: Int32) -> Bool { code == 0 || (stoppedByLauncher && code == 130) }

    private var process: StreamingProcess?
    private var tailTimer: Timer?
    private var captureTimer: Timer?
    private var logHandle: FileHandle?
    private var partial = Data()
    private var lastFrame: (time: Double, frame: Int)?
    private var firstTime: Double?
    private var environment: [String: String] = [:]
    private var checkout: URL?
    private var runSaveDirectory: URL?

    struct Launch {
        var build: BuildInfo
        var gameFolder: URL
        var console: String?
        var switches: [String: String]
        var presetName: String
        var protectGameFolder: Bool
        var captureEvery: Int?
        var dataDirectory: URL?
        var cacheDirectory: URL?
        var saveProfile: SaveProfile? = nil
    }

    func launch(_ launch: Launch, store: SettingsStore) {
        guard !isActive else { return }
        let shots = Shell.supportDirectory.appendingPathComponent("shots/\(Self.stamp())", isDirectory: true)
        try? FileManager.default.createDirectory(at: shots, withIntermediateDirectories: true)

        var env = Shell.environment()
        for (key, value) in launch.switches where !value.isEmpty {
            env[key] = value.replacingOccurrences(of: "{shots}", with: shots.path)
        }
        if let directory = launch.dataDirectory { env["BAREMETAL_DATA_DIR"] = directory.path }
        if let directory = launch.cacheDirectory { env["BAREMETAL_CACHE_DIR"] = directory.path }
        if let profile = launch.saveProfile {
            do {
                let usual = env["BAREMETAL_DATA_DIR"].map { URL(fileURLWithPath: $0, relativeTo: launch.build.path).absoluteURL }
                    ?? store.dataDirectory
                let run = try SaveDirectory.makeRunDirectory(saves: profile.folder, usual: usual, game: launch.gameFolder)
                runSaveDirectory = run
                env["BAREMETAL_DATA_DIR"] = run.path
            } catch {
                reset()
                output.append("Could not prepare \(profile.name): \(error.localizedDescription)")
                phase = "Not started"
                state = .finished(-1)
                return
            }
        }
        environment = env
        checkout = launch.build.path

        var arguments = ["tools/macos/run-native.sh"]
        if let console = launch.console { arguments += ["--console", console] }
        arguments += ["--lifted", launch.build.liftDirectory.path]
        arguments.append(launch.gameFolder.path)
        var executable = "/bin/bash"
        if launch.protectGameFolder {
            // The same guard as a plain `sandbox-exec` launch: no process of the run may write into
            // the game folder. exec keeps one process, so the stop signal still reaches run-native.sh.
            let quoted = launch.gameFolder.path.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
            arguments = ["-p", "(version 1) (allow default) (deny file-write* (subpath \"\(quoted)\"))", "/bin/bash"] + arguments
            executable = "/usr/bin/sandbox-exec"
        }

        reset()
        state = .starting
        started = Date()
        record = RunRecord(buildName: launch.build.label, buildPath: launch.build.path.path, commit: launch.build.commit,
                           preset: launch.presetName, started: Date(), logPath: nil,
                           shotsPath: shots.path, switches: launch.switches)
        let process = StreamingProcess(executable: executable, arguments: arguments, directory: launch.build.path, environment: env)
        self.process = process
        output.append("$ " + ([executable] + arguments).joined(separator: " "))
        do {
            try process.start(onLine: { [weak self] line in self?.scriptLine(line) },
                              onExit: { [weak self] status in self?.finished(status, store: store) })
        } catch {
            output.append("Could not start: \(error.localizedDescription)")
            state = .finished(-1)
            clearRunSaveDirectory()
            return
        }
        tailTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.readLog() }
        }
        if let every = launch.captureEvery, every > 0 {
            captureTimer = Timer.scheduledTimer(withTimeInterval: TimeInterval(every), repeats: true) { [weak self] _ in
                Task { @MainActor in self?.captureWindow(into: shots) }
            }
        }
    }

    /// The clean stop: SIGTERM to run-native.sh, whose trap passes it to the game; the game wakes
    /// and drains its GPU work (freeing the GPU memory it holds) and exits. Sent once only.
    func stop() {
        guard state == .running || state == .starting else { return }
        state = .stopping
        stoppedByLauncher = true
        phase = "Stopping: draining the GPU's work"
        process?.signal(SIGTERM)
    }

    private func reset() {
        stoppedByLauncher = false
        logTail = []; output = []; fps = nil; fpsSamples = []; frame = 0; phase = "Starting"
        summary = ""; screenshots = []; logURL = nil; logHandle = nil; partial = Data()
        lastFrame = nil; firstTime = nil; reportMessage = nil
    }

    private func scriptLine(_ line: String) {
        output.append(line)
        if output.count > 400 { output.removeFirst(100) }
        if line.hasPrefix("Log: "), let checkout {
            let path = String(line.dropFirst(5))
            logURL = path.hasPrefix("/") ? URL(fileURLWithPath: path) : checkout.appendingPathComponent(path)
            record?.logPath = logURL?.path
            if state == .starting { state = .running }
            phase = "Loading"
        }
    }

    private func readLog() {
        guard let logURL else { return }
        if logHandle == nil { logHandle = try? FileHandle(forReadingFrom: logURL) }
        guard let handle = logHandle else { return }
        let data = handle.readDataToEndOfFile()
        guard !data.isEmpty else { return }
        partial.append(data)
        while let newline = partial.firstIndex(of: 0x0A) {
            let line = Shell.stripEscapes(String(decoding: partial[partial.startIndex..<newline], as: UTF8.self))
            partial.removeSubrange(partial.startIndex...newline)
            logLine(line)
        }
        if logTail.count > 600 { logTail.removeFirst(logTail.count - 500) }
    }

    private func logLine(_ line: String) {
        logTail.append(line.count > 400 ? String(line.prefix(400)) + "…" : line)
        if line.contains("Preparing shaders") || line.contains("translating last runs") { phase = "Preparing shaders" }
        if line.contains("the world's first frame") { phase = "In the world" }
        // "native draws so far frame=N" comes every 64 presented frames: the fps run-summary.sh reads.
        guard line.contains("native draws so far"), let range = line.range(of: "frame=[0-9]+", options: .regularExpression),
              let value = Int(line[range].dropFirst(6)), let time = Self.seconds(line) else { return }
        frame = value
        if firstTime == nil { firstTime = time }
        if let last = lastFrame, time > last.time, value > last.frame {
            let current = Double(value - last.frame) / (time - last.time)
            fps = current
            fpsSamples.append(FPSSample(seconds: time - (firstTime ?? time), fps: current))
            if fpsSamples.count > 600 { fpsSamples.removeFirst(100) }
        }
        lastFrame = (time, value)
        if phase == "Loading" || phase == "Starting" { phase = "Running" }
    }

    /// Seconds of the day from the log's ISO timestamp (wraps at midnight, like run-summary.sh).
    private static func seconds(_ line: String) -> Double? {
        guard line.count > 26, line.dropFirst(10).first == "T" else { return nil }
        let characters = Array(line.prefix(26))
        let hours = Double(String(characters[11...12])) ?? 0
        let minutes = Double(String(characters[14...15])) ?? 0
        let seconds = Double(String(characters[17...25])) ?? 0
        return hours * 3600 + minutes * 60 + seconds
    }

    private func finished(_ status: Int32, store: SettingsStore) {
        readLog()
        clearRunSaveDirectory()
        tailTimer?.invalidate(); tailTimer = nil
        captureTimer?.invalidate(); captureTimer = nil
        state = .finished(status)
        phase = stoppedByLauncher && status == 130 ? "Stopped" : (status == 0 ? "Ended" : "Ended with exit code \(status)")
        record?.ended = Date()
        record?.exitCode = status
        record?.stopped = stoppedByLauncher
        if let record { store.history.insert(record, at: 0) }
        Task {
            await loadSummary()
            screenshots = Self.images(in: [record?.shotsPath, logURL?.deletingLastPathComponent().path].compactMap { $0 })
        }
    }

    private func clearRunSaveDirectory() {
        if let runSaveDirectory { try? FileManager.default.removeItem(at: runSaveDirectory) }
        runSaveDirectory = nil
    }

    func loadSummary() async {
        guard let logURL, let checkout else { return }
        let result = await Shell.run("/bin/bash", ["tools/macos/run-summary.sh", logURL.path], in: checkout)
        summary = result.output
    }

    /// Images the run wrote (dump switches) or the launcher took, newest last, at most 12.
    static func images(in folders: [String]) -> [URL] {
        let extensions = ["png", "ppm", "jpg", "jpeg"]
        var found: [(URL, Date)] = []
        for folder in folders {
            guard let enumerator = FileManager.default.enumerator(at: URL(fileURLWithPath: folder),
                                                                  includingPropertiesForKeys: [.contentModificationDateKey]) else { continue }
            for case let url as URL in enumerator where extensions.contains(url.pathExtension.lowercased()) {
                let date = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
                found.append((url, date))
            }
        }
        return found.sorted { $0.1 < $1.1 }.suffix(12).map(\.0)
    }

    /// Screenshot of the game window (the window of a child of run-native.sh) with screencapture.
    private func captureWindow(into folder: URL) {
        guard state == .running, let pid = process?.pid else { return }
        Task {
            let children = await Shell.run("/usr/bin/pgrep", ["-P", "\(pid)"]).output
                .split(separator: "\n").compactMap { Int32($0) }
            guard let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]],
                  let window = windows.first(where: { children.contains(($0[kCGWindowOwnerPID as String] as? Int32) ?? -1)
                      && (($0[kCGWindowLayer as String] as? Int) ?? 1) == 0 }),
                  let number = window[kCGWindowNumber as String] as? Int else { return }
            let file = folder.appendingPathComponent("window-\(Self.stamp()).png")
            await Shell.run("/usr/sbin/screencapture", ["-x", "-o", "-l\(number)", file.path])
        }
    }

    /// tools/macos/tester-report.sh on the run's log: copies the issue body and reveals the .gz.
    func copyTesterReport(log: URL, checkout: URL, switches: [String: String]) async {
        reportMessage = "Making the report…"
        var env = Shell.environment()
        for (key, value) in switches where !value.isEmpty { env[key] = value }
        let result = await Shell.run("/bin/bash", ["tools/macos/tester-report.sh", log.path], in: checkout, environment: env)
        guard result.status == 0, let marker = result.output.range(of: "----- issue body -----\n") else {
            reportMessage = "tester-report.sh failed: " + result.output.suffix(300)
            return
        }
        let body = String(result.output[marker.upperBound...])
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(body, forType: .string)
        if let line = result.output.split(separator: "\n").first(where: { $0.hasPrefix("Scrubbed log: ") }) {
            let gz = URL(fileURLWithPath: String(line.dropFirst("Scrubbed log: ".count)))
            NSWorkspace.shared.activateFileViewerSelecting([gz])
            reportMessage = "Issue body copied. Attach \(gz.lastPathComponent) (shown in Finder) to the Tester report issue."
        } else {
            reportMessage = "Issue body copied."
        }
    }

    static func stamp() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: Date())
    }
}
