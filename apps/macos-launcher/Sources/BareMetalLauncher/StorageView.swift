import SwiftUI

struct StorageView: View {
    @Environment(AppModel.self) private var model
    @State private var confirm: CleanTarget?

    enum CleanTarget: Identifiable {
        case cache, archive
        var id: Int { self == .cache ? 0 : 1 }
    }

    var body: some View {
        @Bindable var settings = model.settings
        let storage = model.storage
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                SettingsSection(
                    "Folders",
                    footer: "Passed to the run as BAREMETAL_DATA_DIR and BAREMETAL_CACHE_DIR. Both must be outside the repository and the game folder."
                ) {
                    folderRow(
                        title: "Saves and game data",
                        symbol: "person.crop.square",
                        url: settings.dataDirectory,
                        custom: settings.data.dataDirectory != nil,
                        size: storage.dataSize,
                        choose: { settings.data.dataDirectory = $0?.path }
                    )
                    Hairline()
                    folderRow(
                        title: "Shader cache",
                        symbol: "square.stack.3d.up",
                        url: settings.cacheDirectory,
                        custom: settings.data.cacheDirectory != nil,
                        size: storage.cacheSize,
                        choose: { settings.data.cacheDirectory = $0?.path }
                    )
                }

                SettingsSection("Shader cache") {
                    HStack(spacing: 10) {
                        Button(storage.warming ? "Warming…" : "Warm the shader cache", systemImage: "flame") { warm() }
                            .disabled(storage.warming || model.runner.isActive || model.selectedBuild == nil || settings.gameFolder == nil)
                            .help("baremetal translate --cache <game folder>: translates every shader into the cache before the first run")
                        if storage.warming {
                            Button("Cancel", role: .cancel) { storage.cancelWarm() }
                        }
                        Button("Clean shader cache", systemImage: "trash", role: .destructive) { confirm = .cache }
                            .disabled(storage.warming || model.runner.isActive)
                        Spacer()
                        Button("Measure", systemImage: "arrow.clockwise") { Task { await measure() } }
                            .disabled(storage.measuring)
                    }
                    Text("A cold cache makes the first run slow and can show black or white frames until the shaders are ready.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if !storage.warmLog.isEmpty {
                        LogView(lines: storage.warmLog, minHeight: 140)
                    }
                }

                SettingsSection("macOS GPU archive") {
                    HStack(alignment: .center, spacing: 12) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(storage.archiveDirectory?.path ?? "Unknown")
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Text("macOS keeps built Metal pipelines here. It grows by about a gigabyte per run and is rebuilt when removed.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 10)
                        Text(storage.archiveSize?.byteText ?? (storage.measuring ? "…" : "–"))
                            .font(.system(size: 12.5, weight: .medium).monospacedDigit())
                            .foregroundStyle(.secondary)
                        Button("Clean", systemImage: "trash", role: .destructive) { confirm = .archive }
                            .disabled(model.runner.isActive || storage.archiveDirectory == nil)
                    }
                }

                if let message = storage.message {
                    Text(message)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 2)
                }
            }
            .padding(22)
        }
        .task { await measure() }
        .confirmationDialog(
            confirm == .archive ? "Empty the macOS GPU archive?" : "Empty the shader cache?",
            isPresented: Binding(get: { confirm != nil }, set: { if !$0 { confirm = nil } }),
            presenting: confirm
        ) { target in
            Button("Empty", role: .destructive) {
                let url = target == .cache ? settings.cacheDirectory : storage.archiveDirectory
                if let url { _ = storage.clean(url, gameFolder: settings.gameFolder) }
                Task { await measure() }
            }
        } message: { target in
            Text(target == .cache ? "The next run translates every shader again." : "macOS rebuilds it during the next runs.")
        }
    }

    private func measure() async {
        await model.storage.measure(data: model.settings.dataDirectory, cache: model.settings.cacheDirectory)
    }

    private func warm() {
        guard let build = model.selectedBuild, let game = model.settings.gameFolder else { return }
        model.storage.warm(
            build: build,
            gameFolder: game,
            cache: model.settings.cacheDirectory
        ) { Task { await measure() } }
    }

    private func folderRow(
        title: String,
        symbol: String,
        url: URL,
        custom: Bool,
        size: Int64?,
        choose: @escaping (URL?) -> Void
    ) -> some View {
        HStack(spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
                .frame(width: 18)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(title).font(.system(size: 13, weight: .medium))
                    if !custom { Tag(text: "default") }
                }
                Text(url.path)
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(url.path)
            }
            Spacer(minLength: 10)
            Text(size?.byteText ?? (model.storage.measuring ? "…" : "Empty"))
                .font(.system(size: 12).monospacedDigit())
                .foregroundStyle(.secondary)
            Button("Show", systemImage: "folder") { Panels.reveal(url) }
                .labelStyle(.iconOnly)
                .help("Show in Finder")
                .disabled(!FileManager.default.fileExists(atPath: url.path))
            if custom {
                Button("Use default") { choose(nil) }
            }
            Button("Choose…") {
                if let picked = Panels.chooseFolder(message: "Choose a folder for \(title.lowercased()).", start: url) {
                    if let game = model.settings.gameFolder?.standardizedFileURL.path,
                       picked.standardizedFileURL.path.hasPrefix(game) {
                        model.storage.message = "That folder is inside the game folder; the launcher never writes there."
                        return
                    }
                    choose(picked)
                    Task { await measure() }
                }
            }
        }
    }
}
