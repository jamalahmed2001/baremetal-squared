import Foundation
import Observation

/// A checkout of the repository (the clone itself or one of its worktrees) and what is built in it.
struct BuildInfo: Identifiable, Hashable {
    var id: String { path.path }
    var path: URL
    var branch: String?
    var commit: String
    var subject: String
    var commitDate: Date?
    /// Modification time of target/release/baremetal (the native arm64 host).
    var arm64Built: Date?
    /// run-native.sh of this checkout takes --lifted and it has tools/macos/lift-all.sh.
    /// Older checkouts ran only under Rosetta, which the launcher no longer runs.
    var sourceSupportsArm64: Bool
    var managed: Bool

    var name: String { path.lastPathComponent }
    var label: String { branch.map { "\(name) (\($0))" } ?? name }
    var isBuilt: Bool { arm64Built != nil }
    var lastBuilt: Date? { arm64Built }

    var binary: URL { path.appendingPathComponent("target/release/baremetal") }

    /// The checkout has the arm64 path and its host is built.
    var isRunnable: Bool { arm64Built != nil && sourceSupportsArm64 }

    /// The lift folder the launcher keeps for this checkout (game-derived: outside every repository).
    var liftDirectory: URL {
        let key = path.path.replacingOccurrences(of: "/", with: "_")
        return Shell.supportDirectory.appendingPathComponent("lift/\(key)", isDirectory: true)
    }

    var liftReady: Bool {
        FileManager.default.fileExists(atPath: liftDirectory.appendingPathComponent(".inputs").path)
    }
}

struct RemoteBranch: Identifiable, Hashable {
    var id: String { name }
    var name: String
    var date: String
    var subject: String
}

struct PullRequest: Identifiable, Hashable, Decodable {
    struct Author: Hashable, Decodable { var login: String }
    var number: Int
    var title: String
    var headRefName: String
    var author: Author
    var isDraft: Bool
    var updatedAt: String
    var id: Int { number }
}

enum BuildSource: Hashable {
    case branch(String)
    case pullRequest(Int)
    case worktree(URL)

    var slug: String {
        switch self {
        case .branch(let name): "branch-" + name.replacingOccurrences(of: "[^A-Za-z0-9._-]", with: "-", options: .regularExpression)
        case .pullRequest(let number): "pr-\(number)"
        case .worktree(let url): url.lastPathComponent
        }
    }

    var title: String {
        switch self {
        case .branch(let name): "branch \(name)"
        case .pullRequest(let number): "pull request #\(number)"
        case .worktree(let url): url.lastPathComponent
        }
    }
}

@MainActor @Observable
final class BuildStore {
    var builds: [BuildInfo] = []
    var branches: [RemoteBranch] = []
    var pullRequests: [PullRequest] = []
    var loading = false
    var message: String?

    // The running build job.
    var job: String?
    var jobStep = ""
    var jobLog: [String] = []
    var compiled = 0
    var expectedCrates = 0
    var jobFailed = false
    private var process: StreamingProcess?
    private var cancelled = false

    var builtBuilds: [BuildInfo] { builds.filter(\.isBuilt).sorted { ($0.lastBuilt ?? .distantPast) > ($1.lastBuilt ?? .distantPast) } }

    func refresh(repository: URL, worktreeRoot: URL) async {
        loading = true
        defer { loading = false }
        let list = await Shell.git(["worktree", "list", "--porcelain"], in: repository)
        guard list.status == 0 else {
            builds = []
            message = "Not a git repository: \(repository.path)"
            return
        }
        message = nil
        var found: [(URL, String?)] = []
        var current: URL?
        var branch: String?
        for line in list.output.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.hasPrefix("worktree ") {
                if let current { found.append((current, branch)) }
                current = URL(fileURLWithPath: String(line.dropFirst(9)))
                branch = nil
            } else if line.hasPrefix("branch ") {
                branch = String(line.dropFirst(7)).replacingOccurrences(of: "refs/heads/", with: "")
            }
        }
        if let current { found.append((current, branch)) }
        let root = worktreeRoot.standardizedFileURL.path
        var result: [BuildInfo] = []
        await withTaskGroup(of: BuildInfo?.self) { group in
            for (url, branch) in found {
                group.addTask { await Self.inspect(url, branch: branch, managed: url.standardizedFileURL.path.hasPrefix(root + "/")) }
            }
            for await info in group { if let info { result.append(info) } }
        }
        builds = result.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    nonisolated static func inspect(_ url: URL, branch: String?, managed: Bool) async -> BuildInfo? {
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("Cargo.toml").path) else { return nil }
        let log = await Shell.git(["log", "-1", "--format=%h%x09%cI%x09%s"], in: url)
        let parts = log.output.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: "\t", maxSplits: 2).map(String.init)
        let mtime: (String) -> Date? = { relative in
            (try? FileManager.default.attributesOfItem(atPath: url.appendingPathComponent(relative).path))?[.modificationDate] as? Date
        }
        let runNative = (try? String(contentsOf: url.appendingPathComponent("tools/macos/run-native.sh"), encoding: .utf8)) ?? ""
        let arm64Source = runNative.contains("--lifted")
            && FileManager.default.fileExists(atPath: url.appendingPathComponent("tools/macos/lift-all.sh").path)
        return BuildInfo(
            path: url, branch: branch,
            commit: parts.first ?? "?",
            subject: parts.count > 2 ? parts[2] : "",
            commitDate: parts.count > 1 ? ISO8601DateFormatter().date(from: parts[1]) : nil,
            arm64Built: mtime("target/release/baremetal"),
            sourceSupportsArm64: arm64Source, managed: managed)
    }

    func loadBranches(repository: URL) async {
        loading = true
        defer { loading = false }
        let fetch = await Shell.git(Shell.fetchArguments(["--prune", "origin"]),
                                    in: repository, environment: Shell.fetchEnvironment())
        if fetch.status == 0 {
            message = nil
        } else if Shell.fetchHitRefLock(fetch.output) {
            message = Shell.fetchLockMessage
        } else {
            // Only the error lines: a prune lists every deleted branch before them.
            let errors = fetch.output.split(separator: "\n").filter { $0.hasPrefix("error") || $0.hasPrefix("fatal") }
            message = "git fetch: " + (errors.last.map(String.init) ?? "failed (exit \(fetch.status))")
        }
        let refs = await Shell.git(["for-each-ref", "--sort=-committerdate",
                                    "--format=%(refname:short)%09%(committerdate:short)%09%(subject)", "refs/remotes/origin"],
                                   in: repository)
        branches = refs.output.split(separator: "\n").compactMap { line in
            let parts = line.split(separator: "\t", maxSplits: 2).map(String.init)
            // Pull request heads fetched into origin/pull/* are listed under Pull request instead.
            guard parts.count == 3, parts[0] != "origin/HEAD", parts[0] != "origin", !parts[0].hasPrefix("origin/pull/") else { return nil }
            return RemoteBranch(name: String(parts[0].dropFirst("origin/".count)), date: parts[1], subject: parts[2])
        }
    }

    func loadPullRequests(repository: URL) async {
        loading = true
        defer { loading = false }
        let slug = await Self.githubSlug(repository) ?? "BareMetalVI/BareMetalVI"
        let result = await Shell.run("/bin/bash", ["-c", "exec gh pr list -R \"$1\" --state open --limit 100 --json number,title,headRefName,author,isDraft,updatedAt", "bash", slug])
        guard result.status == 0, let data = result.output.data(using: .utf8),
              let list = try? JSONDecoder().decode([PullRequest].self, from: data) else {
            message = "gh pr list failed (is gh installed and signed in?): " + result.output.suffix(300)
            pullRequests = []
            return
        }
        message = nil
        pullRequests = list
    }

    nonisolated static func githubSlug(_ repository: URL) async -> String? {
        let url = await Shell.git(["remote", "get-url", "origin"], in: repository).output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let range = url.range(of: "github.com[:/]", options: .regularExpression) else { return nil }
        var slug = String(url[range.upperBound...])
        if slug.hasSuffix(".git") { slug.removeLast(4) }
        return slug
    }

    /// Fetches the source, creates or moves its worktree, lifts the title, then builds the arm64 host.
    func build(_ source: BuildSource, repository: URL, worktreeRoot: URL,
               gameFolder: URL?, jobs: Int, done: @escaping @MainActor () -> Void) {
        guard job == nil else { return }
        job = "Building \(source.title)"
        jobLog = []
        jobFailed = false
        cancelled = false
        compiled = 0
        Task {
            let ok = await runJob(source, repository: repository, worktreeRoot: worktreeRoot,
                                  gameFolder: gameFolder, jobs: max(1, jobs))
            jobFailed = !ok
            jobStep = ok ? "Finished" : (cancelled ? "Cancelled" : "Failed: see the log")
            job = nil
            process = nil
            await refresh(repository: repository, worktreeRoot: worktreeRoot)
            done()
        }
    }

    func cancel() {
        cancelled = true
        process?.signal(SIGINT)
    }

    private func note(_ line: String) { jobLog.append(line); if jobLog.count > 4000 { jobLog.removeFirst(500) } }

    private func runJob(_ source: BuildSource, repository: URL, worktreeRoot: URL,
                        gameFolder: URL?, jobs: Int) async -> Bool {
        var worktree: URL
        switch source {
        case .worktree(let url):
            worktree = url
        case .branch, .pullRequest:
            jobStep = "Fetching"
            let ref: String
            if case .pullRequest(let number) = source {
                ref = "refs/launcher/pr-\(number)"
                guard await fetch(["origin", "+pull/\(number)/head:\(ref)"], in: repository) else { return false }
            } else if case .branch(let name) = source {
                ref = "origin/\(name)"
                guard await fetch(["origin", "+refs/heads/\(name):refs/remotes/origin/\(name)"], in: repository) else { return false }
            } else { return false }
            worktree = worktreeRoot.appendingPathComponent(source.slug, isDirectory: true)
            jobStep = "Preparing the worktree"
            if FileManager.default.fileExists(atPath: worktree.path) {
                let status = await Shell.git(["status", "--porcelain", "--untracked-files=no"], in: worktree)
                guard status.status == 0, status.output.isEmpty else {
                    note("The worktree \(worktree.path) has local changes; it is left as it is. Commit or discard them first.")
                    return false
                }
                guard await step(["/usr/bin/git", "-C", worktree.path, "checkout", "--detach", ref]) else { return false }
            } else {
                try? FileManager.default.createDirectory(at: worktreeRoot, withIntermediateDirectories: true)
                guard await step(["/usr/bin/git", "-C", repository.path, "worktree", "add", "--detach", worktree.path, ref]) else { return false }
            }
        }
        let bin = await Shell.toolchainBin(for: worktree)
        if bin == nil { note("Could not find the pinned toolchain with rustup; using cargo from PATH (run tools/macos/native-setup.sh once).") }
        let env = Shell.environment(extraPath: bin.map { [$0] } ?? [])
        let lock = (try? String(contentsOf: worktree.appendingPathComponent("Cargo.lock"), encoding: .utf8)) ?? ""
        expectedCrates = lock.components(separatedBy: "\nname = ").count - 1
        guard let gameFolder else { note("A build lifts the title from your game folder: choose it on the Play page first."); return false }
        let info = await Self.inspect(worktree, branch: nil, managed: false)
        guard info?.sourceSupportsArm64 == true, let info else {
            note("This checkout predates the arm64 path (tools/macos/lift-all.sh and run-native.sh --lifted) and ran only under Rosetta, which the launcher no longer runs.")
            return false
        }
        jobStep = "Lifting the title (the first lift takes about 40 minutes)"
        try? FileManager.default.createDirectory(at: info.liftDirectory, withIntermediateDirectories: true)
        guard await step(["/usr/bin/nice", "-n", "15", "/bin/bash", "tools/macos/lift-all.sh", gameFolder.path, info.liftDirectory.path, "3"],
                         in: worktree, env: env) else { return false }
        jobStep = "Compiling (arm64)"
        return await step(["/usr/bin/nice", "-n", "15", "cargo", "build", "--release", "--locked", "-j", "\(jobs)", "-p", "baremetal"],
                          in: worktree, env: env, counting: true)
    }

    private func fetch(_ arguments: [String], in repository: URL) async -> Bool {
        await step(["/usr/bin/git", "-C", repository.path] + Shell.fetchArguments(arguments),
                   env: Shell.fetchEnvironment(), fetching: true)
    }

    /// Streams build output. Holds fetch output until it can replace ref-lock failures.
    private func step(_ command: [String], in directory: URL? = nil, env: [String: String] = Shell.environment(),
                      counting: Bool = false, fetching: Bool = false) async -> Bool {
        if cancelled { return false }
        note("$ " + command.joined(separator: " "))
        let executable = command[0].hasPrefix("/") ? command[0] : "/usr/bin/env"
        let arguments = command[0].hasPrefix("/") ? Array(command.dropFirst()) : command
        let process = StreamingProcess(executable: executable, arguments: arguments, directory: directory, environment: env)
        self.process = process
        var fetchOutput: [String] = []
        return await withCheckedContinuation { continuation in
            do {
                try process.start(onLine: { [weak self] line in
                    guard let self else { return }
                    if fetching { fetchOutput.append(line) } else { self.note(line) }
                    if counting, line.trimmingCharacters(in: .whitespaces).hasPrefix("Compiling ") { self.compiled += 1 }
                }, onExit: { [weak self] status in
                    if status != 0, Shell.fetchHitRefLock(fetchOutput.joined(separator: "\n")) {
                        self?.note(Shell.fetchLockMessage)
                    } else {
                        for line in fetchOutput { self?.note(line) }
                    }
                    self?.note(status == 0 ? "(done)" : "(exit code \(status))")
                    continuation.resume(returning: status == 0)
                })
            } catch {
                note("Could not start: \(error.localizedDescription)")
                continuation.resume(returning: false)
            }
        }
    }
}
