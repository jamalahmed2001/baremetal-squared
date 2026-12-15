import Charts
import SwiftUI

/// The main screen: architectural backdrop, BareMetalVI title lockup, presets, launch control,
/// docked quick-settings inspector, and bottom telemetry drawer.
struct HomeView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var drawerOpen = false
    @State private var drawerTab = DrawerTab.live
    @State private var quickChoice: Bool?

    private var quickOpen: Bool {
        quickChoice ?? (model.activePreset == nil
            || model.activePreset?.showQuickSettings == true
            || !model.settings.data.pinnedSwitches.isEmpty)
    }

    init(drawerOpen: Bool = false, drawerTab: DrawerTab = .live) {
        _drawerOpen = State(initialValue: drawerOpen)
        _drawerTab = State(initialValue: drawerTab)
    }

    enum DrawerTab: String, CaseIterable, Identifiable {
        case live = "Live", results = "After the run"
        var id: String { rawValue }
    }

    var body: some View {
        let runner = model.runner
        VStack(spacing: 0) {
            HStack(spacing: 0) {
                stage
                if quickOpen {
                    Rectangle()
                        .fill(Color.white.opacity(0.08))
                        .frame(width: 1)
                    QuickPanel()
                        .frame(width: 326)
                        .disabled(model.needsGameFolder)
                        .opacity(model.needsGameFolder ? 0.45 : 1)
                        .transition(reduceMotion ? .opacity : .move(edge: .trailing).combined(with: .opacity))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            drawer
        }
        .background(theme.canvasBottom)
        .ignoresSafeArea()
        .environment(\.colorScheme, .dark)
        .animation(reduceMotion ? nil : .spring(duration: 0.28, bounce: 0), value: drawerOpen)
        .animation(reduceMotion ? nil : .spring(duration: 0.28, bounce: 0), value: quickOpen)
        .onChange(of: runner.state) { _, state in
            if case .finished = state { drawerTab = .results; drawerOpen = true }
            if state == .starting { drawerTab = .live }
        }
    }

    private var stage: some View {
        ZStack(alignment: .bottomLeading) {
            SceneBackground(theme: theme, art: model.art.background)
            VStack(alignment: .leading, spacing: 0) {
                topBar
                Spacer(minLength: 24)
                hero
                    .frame(maxWidth: 680, alignment: .leading)
                    .padding(.leading, 44)
                    .padding(.trailing, 32)
                    .padding(.bottom, drawerOpen ? 24 : 38)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
    }

    private var topBar: some View {
        HStack(spacing: 8) {
            Spacer()
            StageToolbarButton(title: "Runs", symbol: "clock.arrow.circlepath") {
                model.settingsPage = .runs
            }
            StageToolbarButton(title: "Saves", symbol: "folder") {
                model.openSaves()
            }
            StageToolbarButton(title: "Settings", symbol: "gearshape") {
                model.settingsPage = .general
            }
            StageToolbarToggle(
                symbol: "sidebar.right",
                help: quickOpen ? "Hide quick settings" : "Show quick settings",
                active: quickOpen
            ) {
                quickChoice = !quickOpen
            }
        }
        .disabled(model.needsGameFolder)
        .opacity(model.needsGameFolder ? 0.45 : 1)
        .padding(.leading, 80)
        .padding(.trailing, 18)
        .frame(height: 50)
    }

    private var hero: some View {
        let runner = model.runner
        return VStack(alignment: .leading, spacing: 0) {
            if let name = model.art.displayName {
                HStack(spacing: 8) {
                    if let logo = model.art.logo {
                        Image(nsImage: logo)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: 20, height: 20)
                            .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
                    }
                    Text(name)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary.opacity(0.86))
                        .lineLimit(1)
                }
                .padding(.bottom, 10)
                .help("Read from your game folder")
            }

            Wordmark(theme: theme, size: 54)

            Text("Native Metal runtime for Apple Silicon")
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(theme.inkPrimary.opacity(0.78))
                .padding(.top, 5)

            PresetDropdown()
                .disabled(model.needsGameFolder)
                .opacity(model.needsGameFolder ? 0.45 : 1)
                .padding(.top, 24)

            HStack(alignment: .center, spacing: 14) {
                PlayButton()
                if runner.isActive || runner.state != .idle {
                    liveStatusBar
                }
            }
            .padding(.top, 20)

            if model.needsGameFolder {
                if let message = model.gameFolderMessage {
                    Label(message, systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(theme.inkPrimary)
                        .padding(.top, 22)
                }
            } else {
                buildLine
                    .padding(.top, 22)
            }
        }
    }

    private var buildLine: some View {
        let settings = model.settings
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                if let build = model.selectedBuild {
                    HStack(spacing: 7) {
                        Image(systemName: "hammer")
                            .font(.system(size: 11.5))
                            .foregroundStyle(theme.inkSecondary)
                        Text(build.label)
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(theme.inkPrimary.opacity(0.9))
                            .lineLimit(1)
                        MonoBadge(text: build.commit, darkStage: true)
                    }
                    metaDivider
                    Text(settings.data.console.title)
                        .font(.system(size: 12.5))
                        .foregroundStyle(theme.inkSecondary)
                    if model.effectiveSwitches["BAREMETAL_MUTE"] == "1" {
                        metaDivider
                        Label("Muted", systemImage: "speaker.slash")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                    }
                } else if model.builds.loading {
                    ProgressView().controlSize(.small)
                    Text("Looking for builds…")
                        .font(.system(size: 12.5))
                        .foregroundStyle(theme.inkSecondary)
                }
            }

            if let problem = model.launchProblem, !model.runner.isActive {
                HStack(spacing: 10) {
                    RoundedRectangle(cornerRadius: 1.5)
                        .fill(Color.orange.opacity(0.9))
                        .frame(width: 3, height: 18)
                    Text(problem.text)
                        .font(.system(size: 12.5))
                        .foregroundStyle(theme.inkPrimary.opacity(0.92))
                    if let page = problem.page {
                        Button("Open Settings") { model.settingsPage = page }
                            .buttonStyle(.plain)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.accentSoft)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(theme.controlSurface.opacity(0.85), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color.white.opacity(0.09), lineWidth: 1)
                )
            }
        }
    }

    private var metaDivider: some View {
        Rectangle()
            .fill(Color.white.opacity(0.14))
            .frame(width: 1, height: 12)
    }

    private var liveStatusBar: some View {
        let runner = model.runner
        return HStack(spacing: 12) {
            HStack(spacing: 6) {
                Circle()
                    .fill(statusDotColor(for: runner.state))
                    .frame(width: 7, height: 7)
                Text(runner.phase)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(1)
            }
            metaDivider
            Text(runner.fps.map { String(format: "%.1f fps", $0) } ?? "– fps")
                .font(.system(size: 12.5, weight: .medium).monospacedDigit())
                .foregroundStyle(theme.inkPrimary.opacity(0.86))
            metaDivider
            TimelineView(.periodic(from: .now, by: 1)) { context in
                Text(GeneralView.elapsed(
                    from: runner.started,
                    to: runner.isActive ? context.date : (runner.record?.ended ?? context.date)
                ))
                .font(.system(size: 12.5).monospacedDigit())
                .foregroundStyle(theme.inkSecondary)
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 46)
        .background(theme.controlSurface.opacity(0.78), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(Color.white.opacity(0.10), lineWidth: 1)
        )
    }

    private func statusDotColor(for state: GameRunner.State) -> Color {
        switch state {
        case .starting, .running: Color(hex: 0x45C47A)
        case .stopping: Color(hex: 0xE89B42)
        case .finished(let code): model.runner.endedWell(code) ? Color(hex: 0x45C47A) : Color(hex: 0xE89B42)
        case .idle: theme.inkSecondary
        }
    }

    private var drawer: some View {
        let runner = model.runner
        let available = runner.state != .idle
        return VStack(spacing: 0) {
            if available {
                Hairline(darkStage: true)
                Button {
                    drawerOpen.toggle()
                } label: {
                    HStack(spacing: 10) {
                        Image(systemName: drawerOpen ? "chevron.down" : "chevron.up")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(theme.inkSecondary)
                            .frame(width: 14)
                        Circle()
                            .fill(statusDotColor(for: runner.state))
                            .frame(width: 6, height: 6)
                        Text(drawerOpen ? "Hide details" : "Run details")
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(theme.inkPrimary)
                        if !drawerOpen {
                            Text(runner.phase)
                                .font(.system(size: 12))
                                .foregroundStyle(theme.inkSecondary)
                            if let fps = runner.fps {
                                MonoBadge(text: String(format: "%.1f fps", fps), darkStage: true)
                            }
                        }
                        Spacer()
                        if let log = runner.logURL {
                            Text(log.deletingLastPathComponent().lastPathComponent)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(theme.inkSecondary)
                        }
                    }
                    .padding(.horizontal, 20)
                    .frame(height: 38)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            if drawerOpen && available {
                Hairline(darkStage: true)
                VStack(alignment: .leading, spacing: 12) {
                    Picker("View", selection: $drawerTab) {
                        ForEach(DrawerTab.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .fixedSize()

                    Group {
                        switch drawerTab {
                        case .live: LivePanel()
                        case .results: ResultsPanel()
                        }
                    }
                    .frame(height: 272)
                }
                .padding(.horizontal, 20)
                .padding(.top, 12)
                .padding(.bottom, 16)
                .transition(reduceMotion ? .opacity : .move(edge: .bottom).combined(with: .opacity))
            }
        }
        .foregroundStyle(theme.inkPrimary)
        .background(available ? theme.inspectorSurface : .clear)
    }
}

struct PresetDropdown: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hover = false

    var body: some View {
        let settings = model.settings
        let active = model.activePreset
        let activeSymbol = active?.symbol ?? "slider.horizontal.below.square.and.square.filled"
        let activeTitle = active?.name ?? "Custom"
        let activeHelp = active.map(presetHelp) ?? "Your own switches: Custom opens the full switch list."

        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: activeSymbol)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.accentSoft)
                Text(activeTitle)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.inkPrimary.opacity(0.92))
                    .lineLimit(1)
                Image(systemName: "chevron.down")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.inkSecondary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                theme.controlSurface.opacity(hover ? 0.95 : 0.85),
                in: RoundedRectangle(cornerRadius: 8, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(Color.white.opacity(hover ? 0.18 : 0.09), lineWidth: 1)
            )
            .overlay {
                Menu {
                    Picker("Preset", selection: Binding(
                        get: { model.activePreset?.id ?? "custom" },
                        set: { id in
                            if let preset = model.availablePresets.first(where: { $0.id == id }) {
                                settings.apply(preset)
                            }
                        }
                    )) {
                        ForEach(model.availablePresets) { preset in
                            Label(preset.name, systemImage: preset.symbol).tag(preset.id)
                        }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                    Divider()
                    Button("Custom", systemImage: "slider.horizontal.below.square.and.square.filled") {
                        settings.markCustom()
                        model.settingsPage = .switches
                    }
                } label: {
                    Color.clear
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .accessibilityLabel("Preset: \(activeTitle)")
            }
            .onHover { hover = $0 }
            .help(activeHelp)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.12), value: hover)

            if let warning = active?.warning {
                Label(warning, systemImage: "exclamationmark.triangle")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func presetHelp(_ preset: LauncherPreset) -> String {
        var lines = [preset.summary]
        let switches = preset.allSwitches().sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }
        lines.append(switches.isEmpty ? "Sets no switch." : "Sets: " + switches.joined(separator: " "))
        if let console = preset.console { lines.append("Console: --console \(console.rawValue)") }
        if let warning = preset.warning { lines.append("Note: " + warning) }
        return lines.joined(separator: "\n")
    }
}

struct PlayButton: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @State private var hover = false

    var body: some View {
        let runner = model.runner
        let active = runner.isActive
        let stopping = runner.state == .stopping
        let selecting = !active && model.needsGameFolder
        let checking = selecting && (model.isCheckingSelection ||
            (model.settings.data.gameFolder != nil && model.gameFolderReady == nil))
        let blocked = checking || (!active && !selecting && model.launchProblem != nil)
        let ink: Color = active ? .white : theme.playInk

        Button {
            if active { runner.stop() }
            else if selecting { model.chooseGameFolder() }
            else { model.launch() }
        } label: {
            HStack(spacing: 10) {
                if stopping || checking {
                    ProgressView().controlSize(.small).tint(ink)
                } else {
                    Image(systemName: active ? "stop.fill" : (selecting ? "folder.badge.plus" : "play.fill"))
                        .font(.system(size: 13.5, weight: .semibold))
                }
                Text(selecting ? "Select Game Folder…" : (stopping ? "Stopping…" : (active ? "Stop" : "Play")))
                    .font(.system(size: 15.5, weight: .semibold))
                Spacer(minLength: 8)
                if !stopping && !checking {
                    Text("⌘↩")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(ink.opacity(0.55))
                }
            }
            .padding(.horizontal, 16)
            .frame(width: selecting ? 240 : 182, height: 46)
        }
        .buttonStyle(LaunchButtonStyle(
            top: active ? theme.stopTop : theme.playTop,
            bottom: active ? theme.stopBottom : theme.playBottom,
            ink: ink,
            hovering: hover && !blocked
        ))
        .onHover { hover = $0 }
        .keyboardShortcut(.return, modifiers: [.command])
        .disabled(stopping || blocked)
        .opacity(blocked ? 0.45 : 1)
        .help(active ? "Stops the game cleanly: it drains its GPU work and frees the GPU memory first."
            : (selecting ? "Choose your game folder" : "Launch the game"))
    }
}

/// Docked right-hand quick settings inspector. Each row presents a single control, its
/// concise note, and an inline disclosure showing the exact flags or switches it sets.
struct QuickPanel: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @State private var addingSwitch = false

    var body: some View {
        let settings = model.settings
        let quick = settings.data.quick
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Text("Quick settings")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Spacer()
                HStack(spacing: 5) {
                    Image(systemName: model.activePreset?.symbol ?? "slider.horizontal.below.square.and.square.filled")
                        .font(.system(size: 10.5, weight: .medium))
                    Text(model.activePreset?.name ?? "Custom")
                        .font(.system(size: 11, weight: .medium))
                        .lineLimit(1)
                }
                .foregroundStyle(theme.accentSoft)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(theme.accent.opacity(0.16), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .strokeBorder(theme.accent.opacity(0.28), lineWidth: 1)
                )
            }
            .padding(.horizontal, 16)
            .frame(height: 50)

            Hairline(darkStage: true)

            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    let consoleHelp = settings.data.console == .seriesX && model.seriesXUnavailable
                        ? ConsoleModel.seriesXUnavailableReason : model.automaticConsole.label
                    QuickLine(
                        row: QuickHelp.console(label: consoleHelp),
                        sets: ["--console \(model.consoleLaunchArgument)"]
                    ) {
                        ConsolePicker(selection: Binding(get: { settings.data.console }, set: { settings.data.console = $0 }))
                    }

                    let qualitySwitches = QuickHelp.quality.switchNames + ["BAREMETAL_UPSCALER"]
                    QuickLine(row: QuickHelp.quality, sets: pairs(onlyKeys(qualitySwitches, quick))) {
                        Picker("", selection: binding(\.quality)) {
                            ForEach(QuickSettings.Quality.allCases) { level in
                                Text(level.output.map { "\(level.title) (\($0.split(separator: "x").last ?? "")p)" } ?? level.title)
                                    .tag(level)
                            }
                        }
                    }

                    QuickLine(row: QuickHelp.rayTracing, sets: pairs(onlyKeys(QuickHelp.rayTracing, quick))) {
                        Picker("", selection: binding(\.rayTracing)) {
                            Text("Off").tag(false)
                            Text("Experimental").tag(true)
                        }
                    }

                    QuickLine(row: QuickHelp.warmup, sets: pairs(onlyKeys(QuickHelp.warmup, quick))) {
                        Picker("", selection: binding(\.warmup)) {
                            ForEach(QuickSettings.Warmup.allCases) { Text($0.title).tag($0) }
                        }
                    }

                    QuickLine(row: QuickHelp.audio, sets: pairs(onlyKeys(QuickHelp.audio, quick))) {
                        Picker("", selection: binding(\.mute)) {
                            Text("On").tag(false)
                            Text("Muted").tag(true)
                        }
                    }

                    QuickLine(row: QuickHelp.hud, sets: pairs(onlyKeys(QuickHelp.hud, quick))) {
                        Picker("", selection: binding(\.hud)) {
                            Text("Off").tag(false)
                            Text("On").tag(true)
                        }
                    }

                    QuickLine(row: QuickHelp.memory, sets: pairs(onlyKeys(QuickHelp.memory, quick))) {
                        Picker("", selection: binding(\.memory)) {
                            ForEach(QuickSettings.Memory.allCases) { Text($0.title).tag($0) }
                        }
                    }

                    QuickLine(
                        row: QuickHelp.window,
                        sets: ["WindowMode=\(quick.windowMode.rawValue)"],
                        showDivider: !settings.data.pinnedSwitches.isEmpty
                    ) {
                        Picker("", selection: binding(\.windowMode)) {
                            ForEach(QuickSettings.WindowMode.allCases) { Text($0.title).tag($0) }
                        }
                    }

                    ForEach(Array(settings.data.pinnedSwitches.enumerated()), id: \.element) { index, name in
                        PinnedSwitchLine(
                            name: name,
                            info: model.switches.first { $0.name == name },
                            showDivider: index < settings.data.pinnedSwitches.count - 1
                        )
                    }
                }
                .padding(.vertical, 4)
            }

            Hairline(darkStage: true)
            Button {
                addingSwitch = true
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "plus.circle")
                        .font(.system(size: 12, weight: .medium))
                    Text("Add switch…")
                        .font(.system(size: 12.5, weight: .medium))
                    Spacer()
                }
                .foregroundStyle(theme.accentSoft)
                .padding(.horizontal, 16)
                .frame(height: 38)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(model.switches.isEmpty)
            .opacity(model.switches.isEmpty ? 0.45 : 1)
            .help(model.switches.isEmpty ? "Select a build with docs/switches.md to pin switches." : "Pin a switch to Quick settings")
            .popover(isPresented: $addingSwitch, arrowEdge: .leading) {
                AddQuickSwitchPopover()
                    .environment(model)
                    .environment(\.theme, theme)
            }
        }
        .foregroundStyle(theme.inkPrimary)
        .background(theme.inspectorSurface)
    }

    private func binding<T: Equatable>(_ path: WritableKeyPath<QuickSettings, T>) -> Binding<T> {
        Binding(
            get: { model.settings.data.quick[keyPath: path] },
            set: { value in model.settings.updateQuick { $0[keyPath: path] = value } }
        )
    }

    private func onlyKeys(_ row: QuickRow, _ quick: QuickSettings) -> [String: String] {
        onlyKeys(row.switchNames, quick)
    }

    private func onlyKeys(_ names: [String], _ quick: QuickSettings) -> [String: String] {
        quick.switches().filter { names.contains($0.key) }
    }

    private func pairs(_ values: [String: String]) -> [String] {
        values.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }
    }
}

struct QuickLine<Control: View>: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    var row: QuickRow
    var sets: [String]
    var showDivider = true
    @ViewBuilder var control: Control
    @State private var expanded = false

    var body: some View {
        if model.missingSwitches(row.switchNames).isEmpty {
            VStack(alignment: .leading, spacing: 0) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Image(systemName: row.symbol)
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                            .frame(width: 16)
                        Text(row.title)
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(theme.inkPrimary)
                        Spacer(minLength: 8)
                        control
                            .labelsHidden()
                            .controlSize(.small)
                            .fixedSize()
                    }

                    Button {
                        withAnimation(reduceMotion ? nil : .easeOut(duration: 0.16)) {
                            expanded.toggle()
                        }
                    } label: {
                        HStack(alignment: .top, spacing: 6) {
                            Text(row.explanation)
                                .font(.system(size: 11))
                                .foregroundStyle(theme.inkSecondary.opacity(0.86))
                                .lineSpacing(1.5)
                                .multilineTextAlignment(.leading)
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 4)
                            Image(systemName: "chevron.right")
                                .font(.system(size: 9.5, weight: .semibold))
                                .foregroundStyle(theme.inkSecondary.opacity(0.65))
                                .rotationEffect(.degrees(expanded ? 90 : 0))
                                .padding(.top, 2)
                        }
                        .padding(.leading, 24)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help("Show the switches this sets")

                    if expanded {
                        Text(sets.isEmpty ? "Build default (no extra switches)" : sets.joined(separator: "\n"))
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(sets.isEmpty ? theme.inkSecondary : theme.accentSoft)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .background(Color.black.opacity(0.28), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .strokeBorder(Color.white.opacity(0.06), lineWidth: 1)
                            )
                            .padding(.leading, 24)
                            .padding(.top, 2)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 10)

                if showDivider {
                    Hairline(darkStage: true)
                        .padding(.leading, 16)
                }
            }
        }
    }
}

struct PinnedSwitchLine: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    var name: String
    var info: SwitchInfo?
    var showDivider = true
    @State private var expanded = false

    var body: some View {
        let settings = model.settings
        let value = settings.data.switchValues[name]
        let shortName = info?.shortName ?? String(name.dropFirst("BAREMETAL_".count))

        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Image(systemName: "switch.2")
                        .font(.system(size: 12))
                        .foregroundStyle(theme.inkSecondary)
                        .frame(width: 16)
                    Text(shortName)
                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                        .foregroundStyle(theme.inkPrimary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 6)
                    control(value: value)
                    Button { settings.unpinSwitch(name) } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundStyle(theme.inkSecondary)
                            .frame(width: 18, height: 18)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help("Remove from Quick settings")
                }

                Button { withAnimation(reduceMotion ? nil : .easeOut(duration: 0.16)) { expanded.toggle() } } label: {
                    HStack(alignment: .top, spacing: 6) {
                        Text(info?.purpose ?? "Not listed in this build's docs/switches.md")
                            .font(.system(size: 11))
                            .foregroundStyle(theme.inkSecondary.opacity(0.86))
                            .lineSpacing(1.5)
                            .multilineTextAlignment(.leading)
                            .fixedSize(horizontal: false, vertical: true)
                        Spacer(minLength: 4)
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundStyle(theme.inkSecondary.opacity(0.65))
                            .rotationEffect(.degrees(expanded ? 90 : 0))
                            .padding(.top, 2)
                    }
                    .padding(.leading, 24)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Show the switch this sets")

                if expanded {
                    Text(value.map { "\(name)=\($0)" } ?? "Build default (no extra switches)")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(value == nil ? theme.inkSecondary : theme.accentSoft)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 9).padding(.vertical, 6)
                        .background(Color.black.opacity(0.28), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Color.white.opacity(0.06), lineWidth: 1))
                        .padding(.leading, 24).padding(.top, 2)
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 10)

            if showDivider { Hairline(darkStage: true).padding(.leading, 16) }
        }
    }

    @ViewBuilder
    private func control(value: String?) -> some View {
        let settings = model.settings
        let binding = Binding(get: { value ?? "" }, set: { settings.setSwitch(name, $0.isEmpty ? nil : $0) })
        if let info, info.isBool && (value == nil || value == "1" || value == "0") {
            Picker("", selection: binding) {
                Text("Default (\(info.defaultIsOn ? "on" : "off"))").tag("")
                Text("On").tag("1")
                if info.zeroTurnsOff { Text("Off").tag("0") }
            }
            .labelsHidden().controlSize(.small).fixedSize()
        } else {
            TextField(info?.defaultValue ?? "value", text: binding)
                .textFieldStyle(.roundedBorder).controlSize(.small)
                .font(.system(size: 11, design: .monospaced)).frame(width: 96)
        }
    }
}

struct AddQuickSwitchPopover: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @State private var query = ""

    var body: some View {
        let settings = model.settings
        let filtered = model.switches.filter {
            $0.matches(query) && ($0.status != "deprecated" || !query.isEmpty || settings.isSwitchPinned($0.name))
        }

        VStack(spacing: 0) {
            TextField("Search switches…", text: $query)
                .textFieldStyle(.roundedBorder).padding(12)
            Hairline(darkStage: true)
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(filtered) { info in
                        let pinned = settings.isSwitchPinned(info.name)
                        HStack(alignment: .top, spacing: 10) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(info.shortName)
                                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                                    .foregroundStyle(theme.inkPrimary).lineLimit(1)
                                Text(info.purpose)
                                    .font(.system(size: 11)).foregroundStyle(theme.inkSecondary).lineLimit(2)
                            }
                            Spacer(minLength: 8)
                            Button { settings.togglePinSwitch(info.name) } label: {
                                Label(pinned ? "Pinned" : "Add", systemImage: pinned ? "checkmark" : "plus")
                                    .font(.system(size: 11, weight: .medium))
                            }
                            .buttonStyle(.bordered).controlSize(.small).tint(pinned ? theme.accentSoft : nil)
                        }
                        .padding(.horizontal, 12).padding(.vertical, 8)
                        Hairline(darkStage: true).padding(.leading, 12)
                    }
                }
            }
        }
        .frame(width: 360, height: 380)
        .background(theme.inspectorSurface)
        .environment(\.colorScheme, .dark)
    }
}

struct StageToolbarButton: View {
    @Environment(\.theme) private var theme
    var title: String
    var symbol: String
    var action: () -> Void
    @State private var hover = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: symbol)
                    .font(.system(size: 12, weight: .medium))
                Text(title)
                    .font(.system(size: 12.5, weight: .medium))
            }
            .foregroundStyle(theme.inkPrimary.opacity(hover ? 1.0 : 0.90))
            .padding(.horizontal, 10)
            .frame(height: 28)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(Color.black.opacity(hover ? 0.42 : 0.24))
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hover = $0 }
    }
}

struct StageToolbarToggle: View {
    @Environment(\.theme) private var theme
    var symbol: String
    var help: String
    var active: Bool
    var action: () -> Void
    @State private var hover = false

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(active ? theme.inkPrimary : theme.inkPrimary.opacity(hover ? 0.98 : 0.86))
                .frame(width: 30, height: 28)
                .background(
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .fill(Color.black.opacity(active ? 0.42 : (hover ? 0.36 : 0.24)))
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hover = $0 }
        .help(help)
    }
}

struct LivePanel: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme

    var body: some View {
        let runner = model.runner
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 24) {
                    Metric(title: "Frames per second", value: runner.fps.map { String(format: "%.1f", $0) } ?? "–")
                    Metric(title: "Frame", value: runner.frame > 0 ? "\(runner.frame)" : "–")
                }
                if runner.fpsSamples.count > 1 {
                    Chart(runner.fpsSamples) { sample in
                        AreaMark(x: .value("Seconds", sample.seconds), y: .value("fps", sample.fps))
                            .foregroundStyle(.linearGradient(
                                colors: [theme.accentSoft.opacity(0.28), .clear],
                                startPoint: .top,
                                endPoint: .bottom
                            ))
                            .interpolationMethod(.monotone)
                        LineMark(x: .value("Seconds", sample.seconds), y: .value("fps", sample.fps))
                            .foregroundStyle(theme.accentSoft)
                            .lineStyle(StrokeStyle(lineWidth: 1.75))
                            .interpolationMethod(.monotone)
                    }
                    .chartXAxisLabel("Seconds")
                    .chartYAxis {
                        AxisMarks(position: .leading) {
                            AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5, dash: [3, 3]))
                                .foregroundStyle(Color.white.opacity(0.10))
                            AxisValueLabel()
                                .foregroundStyle(theme.inkSecondary)
                        }
                    }
                } else {
                    Text("The frame rate graph starts after the first 128 frames.")
                        .font(.caption)
                        .foregroundStyle(theme.inkSecondary)
                    Spacer()
                }
            }
            .frame(width: 290)
            LogView(lines: runner.logTail.isEmpty ? runner.output : runner.logTail, minHeight: 120)
        }
    }
}

struct ResultsPanel: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme

    var body: some View {
        let runner = model.runner
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 12) {
                if case .finished(let code) = runner.state {
                    let good = runner.endedWell(code)
                    Label(
                        good ? (code == 0 ? "The game ended normally." : "Stopped cleanly after draining GPU work.") : "Exited with code \(code).",
                        systemImage: good ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                    )
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(good ? Color(hex: 0x45C47A) : Color(hex: 0xE89B42))
                    .fixedSize(horizontal: false, vertical: true)
                } else {
                    Label("Running: the summary appears once the game stops.", systemImage: "hourglass")
                        .font(.system(size: 12.5))
                        .foregroundStyle(theme.inkSecondary)
                }

                if let log = runner.logURL, let record = runner.record {
                    HStack(spacing: 8) {
                        Button("Copy tester report", systemImage: "doc.on.clipboard") {
                            Task {
                                await runner.copyTesterReport(
                                    log: log,
                                    checkout: URL(fileURLWithPath: record.buildPath),
                                    switches: record.switches
                                )
                            }
                        }
                        .controlSize(.small)
                        Button("Show log", systemImage: "doc.text.magnifyingglass") { Panels.reveal(log) }
                            .controlSize(.small)
                    }
                }

                if let message = runner.reportMessage {
                    Text(message)
                        .font(.caption)
                        .foregroundStyle(theme.inkSecondary)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if !runner.screenshots.isEmpty {
                    ScreenshotStrip(urls: runner.screenshots)
                }
                Spacer(minLength: 0)
            }
            .frame(width: 300, alignment: .leading)

            if runner.summary.isEmpty {
                VStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Running run-summary.sh…")
                        .font(.caption)
                        .foregroundStyle(theme.inkSecondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.black.opacity(0.22), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            } else {
                LogView(lines: runner.summary.components(separatedBy: "\n"), minHeight: 120)
            }
        }
    }
}
