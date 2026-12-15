import AppKit
import SwiftUI

/// Settings → General: game folder, build, run options, and appearance.
struct GeneralView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var settings = model.settings
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                SettingsSection("Game", padding: 12) {
                    PathRow(
                        title: "Game folder",
                        symbol: "shippingbox",
                        path: settings.data.gameFolder,
                        placeholder: "Choose the folder of your own copy of the game",
                        choose: model.chooseGameFolder,
                        reveal: settings.gameFolder.map { url in { Panels.reveal(url) } }
                    )
                    if let problem = model.gameFolderMessage {
                        Label(problem, systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }

                SettingsSection("Build", padding: 12) {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 10) {
                        GridRow {
                            Text("Build")
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                                .gridColumnAlignment(.trailing)
                            buildPicker
                        }
                        GridRow {
                            Text("Console")
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                                .gridCellAnchor(.topTrailing)
                            VStack(alignment: .leading, spacing: 4) {
                                ConsolePicker(selection: $settings.data.console)
                                    .labelsHidden()
                                    .fixedSize()
                                Text(model.automaticConsole.label)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                if model.seriesXUnavailable {
                                    Text(ConsoleModel.seriesXUnavailableReason)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                        GridRow {
                            Text("Switches")
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                            HStack(spacing: 10) {
                                PresetPicker().fixedSize()
                                let count = model.effectiveSwitches.count
                                Text("\(count) \(count == 1 ? "switch" : "switches") set")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .monospacedDigit()
                                Button("Edit…") { model.settingsPage = .switches }
                            }
                        }
                    }
                }

                SettingsSection("Run options", padding: 12) {
                    VStack(alignment: .leading, spacing: 8) {
                        if model.buildHasMute {
                            Toggle("Mute audio", isOn: Binding(
                                get: { settings.data.quick.mute },
                                set: { value in settings.updateQuick { $0.mute = value } }
                            ))
                            .help("Sets BAREMETAL_MUTE=1: the title's sound is mixed and dropped.")
                        }
                        Toggle("Keep the game folder read-only during the run", isOn: $settings.data.protectGameFolder)
                            .help("Runs the script under sandbox-exec with writes to the game folder denied.")
                        HStack(spacing: 8) {
                            Toggle("Screenshot the game window every", isOn: $settings.data.captureWindow)
                            Stepper(value: $settings.data.captureEvery, in: 5...120, step: 5) {
                                Text("\(settings.data.captureEvery) s").monospacedDigit()
                            }
                            .disabled(!settings.data.captureWindow)
                        }
                        .help("Uses screencapture; macOS asks for Screen Recording permission the first time.")
                    }

                    Hairline()

                    HStack {
                        Button("Game window settings…", systemImage: "macwindow") {
                            guard let build = model.selectedBuild else { return }
                            Task { await Shell.run("/bin/bash", ["tools/macos/run-native.sh", "--settings"], in: build.path) }
                        }
                        .help("The runtime's own panel (tools/macos/run-native.sh --settings): HUD size, app name, icon, window mode.")
                        .disabled(model.selectedBuild == nil)
                        Spacer()
                    }
                }

                SettingsSection("Appearance", padding: 12) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Theme")
                            .font(.system(size: 13, weight: .medium))
                        ThemeSwatchPicker(selection: $settings.data.theme)
                    }

                    Hairline()

                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 12) {
                            Text("Background")
                                .font(.system(size: 13, weight: .medium))
                            Picker("Background", selection: $settings.data.backgroundStyle) {
                                ForEach(BackdropStyle.allCases) { style in
                                    Text(style.title).tag(style)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .fixedSize()
                        }

                        switch settings.data.backgroundStyle {
                        case .gameSplash:
                            Text("Uses xbs_splash.png from the game folder, or the theme gradient when unavailable.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        case .gradient:
                            Text("Uses the active theme's vertical gradient.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        case .custom:
                            PathRow(
                                title: "Custom picture",
                                symbol: "photo",
                                path: settings.data.backgroundImage,
                                placeholder: "Choose an image file for the home backdrop",
                                choose: {
                                    let start = settings.data.backgroundImage.map { URL(fileURLWithPath: $0).deletingLastPathComponent() }
                                    if let url = Panels.chooseImage(message: "Choose a custom picture for the home backdrop.", start: start) {
                                        settings.data.backgroundImage = url.path
                                        Task { await model.loadArt() }
                                    }
                                },
                                reveal: settings.data.backgroundImage.map { path in { Panels.reveal(URL(fileURLWithPath: path)) } }
                            )
                            if model.art.customBackgroundFailed {
                                Label("Could not load this image file.", systemImage: "exclamationmark.triangle.fill")
                                    .font(.caption)
                                    .foregroundStyle(.orange)
                            }
                        }
                    }
                }
            }
            .padding(18)
        }
    }

    private var buildPicker: some View {
        @Bindable var settings = model.settings
        let built = model.builds.builtBuilds
        return HStack(spacing: 10) {
            if built.isEmpty {
                Text(model.builds.loading ? "Looking for builds…" : "No build yet.")
                    .foregroundStyle(.secondary)
                Button("Build one…") { model.settingsPage = .builds }
            } else {
                Picker("Build", selection: Binding(
                    get: { model.selectedBuild?.id ?? "" },
                    set: { settings.data.selectedBuild = $0 }
                )) {
                    ForEach(built) { build in
                        Text("\(build.label) (\(build.commit))").tag(build.id)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 380, alignment: .leading)
                .fixedSize(horizontal: true, vertical: false)
                if let build = model.selectedBuild {
                    BuildBadges(build: build)
                }
            }
        }
    }

    static func elapsed(from start: Date?, to end: Date) -> String {
        guard let start else { return "–" }
        let seconds = max(0, Int(end.timeIntervalSince(start)))
        return String(format: "%d:%02d", seconds / 60, seconds % 60)
    }
}

struct ThemeSwatchPicker: View {
    @Binding var selection: String

    var body: some View {
        let currentID = Theme.named(selection).id
        HStack(spacing: 10) {
            ForEach(Theme.all) { option in
                ThemeSwatch(option: option, selected: currentID == option.id) {
                    selection = option.id
                }
            }
        }
    }
}

private struct ThemeSwatch: View {
    @Environment(\.colorScheme) private var colorScheme
    var option: Theme
    var selected: Bool
    var action: () -> Void

    var body: some View {
        let isDark = colorScheme == .dark
        let cardShape = RoundedRectangle(cornerRadius: 9, style: .continuous)
        let cardFill: Color = selected
            ? option.accent.opacity(isDark ? 0.14 : 0.08)
            : (isDark ? Color.white.opacity(0.03) : Color.black.opacity(0.02))
        let borderColor: Color = selected
            ? (isDark ? option.accentSoft.opacity(0.65) : option.accent.opacity(0.65))
            : (isDark ? Color.white.opacity(0.08) : Color.black.opacity(0.08))
        let checkColor: Color = isDark ? option.accentSoft : option.accent

        Button(action: action) {
            VStack(alignment: .leading, spacing: 8) {
                preview
                HStack(spacing: 6) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(option.name)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(.primary)
                        Text(option.subtitle)
                            .font(.system(size: 10.5))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 4)
                    if selected {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 13))
                            .foregroundStyle(checkColor)
                    }
                }
            }
            .padding(9)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(cardFill, in: cardShape)
            .overlay(cardShape.strokeBorder(borderColor, lineWidth: selected ? 1.5 : 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var preview: some View {
        let swatchShape = RoundedRectangle(cornerRadius: 6, style: .continuous)
        let gradient = LinearGradient(colors: option.swatchStops, startPoint: .top, endPoint: .bottom)
        return ZStack(alignment: .bottomLeading) {
            swatchShape
                .fill(gradient)
                .frame(height: 36)
            HStack(spacing: 5) {
                RoundedRectangle(cornerRadius: 2.5, style: .continuous)
                    .fill(option.playTop)
                    .frame(width: 24, height: 8)
                RoundedRectangle(cornerRadius: 2.5, style: .continuous)
                    .fill(Color.white.opacity(0.24))
                    .frame(width: 14, height: 8)
            }
            .padding(8)
        }
        .overlay(swatchShape.strokeBorder(Color.white.opacity(0.10), lineWidth: 1))
    }
}

struct PresetPicker: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Picker("Preset", selection: Binding(
            get: { model.activePreset?.id ?? "custom" },
            set: { id in
                if let preset = model.availablePresets.first(where: { $0.id == id }) { model.settings.apply(preset) }
            }
        )) {
            ForEach(model.availablePresets) { Text($0.name).tag($0.id) }
            if model.activePreset == nil { Text("Custom").tag("custom") }
        }
        .labelsHidden()
    }
}

struct Metric: View {
    var title: String
    var value: String

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 22, weight: .semibold).monospacedDigit())
                .lineLimit(1)
        }
    }
}

/// What a checkout needs before it runs: its arm64 host and the lifted title.
struct BuildBadges: View {
    @Environment(\.theme) private var theme
    @Environment(\.colorScheme) private var colorScheme
    var build: BuildInfo

    var body: some View {
        let parts: [(title: String, ready: Bool, help: String)] = [
            ("arm64", build.isRunnable, build.sourceSupportsArm64 ? "The arm64 host" : "This checkout predates the arm64 path"),
            ("lift", build.liftReady, "The lifted title (tools/macos/lift-all.sh)"),
        ]
        HStack(spacing: 5) {
            ForEach(parts, id: \.title) { part in
                let ready = part.ready
                Text(part.title)
                    .font(.system(size: 10.5, weight: .medium))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2.5)
                    .foregroundStyle(ready ? (colorScheme == .dark ? theme.accentSoft : theme.accent) : .secondary)
                    .background(
                        ready
                            ? theme.accent.opacity(colorScheme == .dark ? 0.16 : 0.11)
                            : Color.primary.opacity(0.05),
                        in: RoundedRectangle(cornerRadius: 5, style: .continuous)
                    )
                    .help(ready ? "\(part.help): ready" : "\(part.help): missing")
            }
        }
    }
}

struct ScreenshotStrip: View {
    @Environment(\.colorScheme) private var colorScheme
    var urls: [URL]

    var body: some View {
        ScrollView(.horizontal) {
            HStack(spacing: 10) {
                ForEach(urls, id: \.self) { url in
                    VStack(alignment: .leading, spacing: 4) {
                        if let image = NSImage(contentsOf: url) {
                            Image(nsImage: image)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(height: 108)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                                        .strokeBorder(colorScheme == .dark ? Color.white.opacity(0.10) : Color.black.opacity(0.10), lineWidth: 1)
                                )
                        } else {
                            Image(systemName: "photo")
                                .foregroundStyle(.secondary)
                                .frame(width: 156, height: 108)
                                .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        }
                        Text(url.lastPathComponent)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .frame(maxWidth: 176, alignment: .leading)
                    }
                    .onTapGesture(count: 2) { NSWorkspace.shared.open(url) }
                    .help("Double-click to open")
                }
            }
        }
    }
}

struct ConsolePicker: View {
    @Environment(AppModel.self) private var model
    @Binding var selection: ConsoleModel

    var body: some View {
        Picker("Console", selection: $selection) {
            ForEach(ConsoleModel.allCases) { console in
                Text(console.title).tag(console)
                    .selectionDisabled(console == .seriesX && model.seriesXUnavailable)
            }
        }
    }
}
