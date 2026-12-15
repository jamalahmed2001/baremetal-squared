import SwiftUI

struct RunsView: View {
    @Environment(AppModel.self) private var model
    @State private var selection: RunRecord.ID?
    @State private var summary = ""
    @State private var images: [URL] = []
    @State private var report: String?

    var body: some View {
        let history = model.settings.history
        HSplitView {
            VStack(spacing: 0) {
                HStack {
                    Text("History")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    if !history.isEmpty {
                        Text("\(history.count)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.tertiary)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)

                Hairline()

                ThemedList(items: history, selection: $selection) { run in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 6) {
                            if run.exitCode != nil {
                                Circle()
                                    .fill(run.endedWell ? Color(hex: 0x45C47A) : Color(hex: 0xE89B42))
                                    .frame(width: 6.5, height: 6.5)
                            }
                            Text(run.started.shortText)
                                .font(.system(size: 12.5, weight: .medium))
                            Spacer()
                            if let ended = run.ended {
                                Text(GeneralView.elapsed(from: run.started, to: ended))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                        HStack(spacing: 6) {
                            Text(run.buildName)
                                .font(.caption)
                                .foregroundStyle(.primary.opacity(0.85))
                                .lineLimit(1)
                            MonoBadge(text: run.commit)
                        }
                        HStack(spacing: 10) {
                            Text(run.preset)
                        }
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 3)
                }
            }
            .frame(minWidth: 260, idealWidth: 296, maxWidth: 360)
            .overlay {
                if history.isEmpty {
                    ContentUnavailableView(
                        "No runs yet",
                        systemImage: "clock",
                        description: Text("Runs started from Play are listed here with their summary.")
                    )
                }
            }

            detail.frame(minWidth: 420, maxWidth: .infinity, maxHeight: .infinity)
        }
        .task(id: selection) { await load() }
        .onAppear { if selection == nil { selection = history.first?.id } }
    }

    private var run: RunRecord? { model.settings.history.first { $0.id == selection } }

    @ViewBuilder
    private var detail: some View {
        if let run {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    SettingsSection("Run details") {
                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
                            GridRow {
                                Text("Build")
                                    .font(.system(size: 12.5))
                                    .foregroundStyle(.secondary)
                                    .gridColumnAlignment(.trailing)
                                HStack(spacing: 7) {
                                    Text(run.buildName).textSelection(.enabled)
                                    MonoBadge(text: run.commit)
                                }
                            }
                            GridRow {
                                Text("Switches")
                                    .font(.system(size: 12.5))
                                    .foregroundStyle(.secondary)
                                    .gridCellAnchor(.topTrailing)
                                Text(run.switches.isEmpty
                                    ? "None (\(run.preset))"
                                    : run.switches.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " "))
                                .font(.system(size: 11.5, design: .monospaced))
                                .textSelection(.enabled)
                                .fixedSize(horizontal: false, vertical: true)
                            }
                            GridRow {
                                Text("Exit")
                                    .font(.system(size: 12.5))
                                    .foregroundStyle(.secondary)
                                Text(run.exitCode.map { run.stopped == true && $0 == 130 ? "130 (stopped from the launcher)" : "\($0)" } ?? "Unknown")
                            }
                        }

                        Hairline()

                        HStack(spacing: 10) {
                            if let log = run.logPath.map({ URL(fileURLWithPath: $0) }) {
                                Button("Show log", systemImage: "doc.text.magnifyingglass") { Panels.reveal(log) }
                                Button("Copy tester report", systemImage: "doc.on.clipboard") {
                                    Task {
                                        await model.runner.copyTesterReport(
                                            log: log,
                                            checkout: URL(fileURLWithPath: run.buildPath),
                                            switches: run.switches
                                        )
                                        report = model.runner.reportMessage
                                    }
                                }
                            }
                            Spacer()
                            Button("Remove from list", systemImage: "minus.circle") {
                                model.settings.history.removeAll { $0.id == run.id }
                                selection = model.settings.history.first?.id
                            }
                        }

                        if let report {
                            Text(report)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .textSelection(.enabled)
                        }
                    }

                    if !images.isEmpty {
                        SettingsSection("Screenshots") {
                            ScreenshotStrip(urls: images)
                        }
                    }

                    SettingsSection("Summary (run-summary.sh)") {
                        if summary.isEmpty {
                            HStack(spacing: 8) {
                                ProgressView().controlSize(.small)
                                Text("Generating summary…").font(.caption).foregroundStyle(.secondary)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.vertical, 8)
                        } else {
                            LogView(lines: summary.components(separatedBy: "\n"), minHeight: 260)
                        }
                    }
                }
                .padding(22)
            }
        } else {
            ContentUnavailableView("Choose a run", systemImage: "list.bullet.rectangle")
        }
    }

    private func load() async {
        summary = ""
        report = nil
        guard let run else { images = []; return }
        images = GameRunner.images(in: [run.shotsPath, run.logPath.map { ($0 as NSString).deletingLastPathComponent }].compactMap { $0 })
        guard let log = run.logPath, FileManager.default.fileExists(atPath: log) else {
            summary = "The log is gone."
            return
        }
        summary = await Shell.run("/bin/bash", ["tools/macos/run-summary.sh", log], in: URL(fileURLWithPath: run.buildPath)).output
    }
}
