import SwiftUI

struct SwitchesView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var colorScheme
    @State private var query = ""
    @State private var status = "all"
    @State private var onlySet = false
    @State private var showDeprecated = false
    @State private var naming = false
    @State private var newName = ""

    private static let statuses = ["all", "stable", "experimental", "kill switch", "diagnostic"]

    var body: some View {
        let settings = model.settings
        VStack(spacing: 0) {
            presetBar
            Hairline()
            filterBar
            Hairline()
            list
        }
        .sheet(isPresented: $naming) {
            VStack(alignment: .leading, spacing: 14) {
                Text("Save switches as a preset")
                    .font(.system(size: 15, weight: .semibold))
                TextField("Preset name", text: $newName)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 310)
                HStack {
                    Spacer()
                    Button("Cancel", role: .cancel) { naming = false }
                    Button("Save") {
                        settings.saveCurrentAsPreset(named: newName.trimmingCharacters(in: .whitespaces))
                        naming = false
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(newName.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
            .padding(22)
        }
    }

    private var presetBar: some View {
        let settings = model.settings
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                PresetPicker().fixedSize()
                Spacer()
                Button("Save as preset…", systemImage: "square.and.arrow.down") { newName = ""; naming = true }
                if let preset = settings.activePreset, !preset.builtIn {
                    Button("Delete preset", systemImage: "trash", role: .destructive) { settings.deletePreset(preset) }
                }
                Button("Clear extra switches", systemImage: "eraser") {
                    settings.data.switchValues = [:]
                    settings.markCustom()
                }
                .disabled(settings.data.switchValues.isEmpty)
            }

            Text(model.activePreset?.summary ?? "Custom settings and switch overrides.")
                .font(.caption)
                .foregroundStyle(.secondary)

            let all = model.effectiveSwitches
            if !all.isEmpty {
                let formatted = all.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: "  ")
                let fill: Color = colorScheme == .dark ? Color.black.opacity(0.24) : Color.black.opacity(0.04)
                let border: Color = colorScheme == .dark ? Color.white.opacity(0.06) : Color.black.opacity(0.06)
                let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
                Text(formatted)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(3)
                    .textSelection(.enabled)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(fill, in: shape)
                    .overlay(shape.strokeBorder(border, lineWidth: 1))
            }

            Text("Quick settings on the main screen set some switches themselves; a value set here takes precedence.")
                .font(.caption2)
                .foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 14)
    }

    private var filterBar: some View {
        HStack(spacing: 12) {
            TextField("Search names and descriptions", text: $query)
                .textFieldStyle(.roundedBorder)
                .frame(maxWidth: 320)
            Picker("Status", selection: $status) {
                ForEach(Self.statuses, id: \.self) { Text($0.capitalized).tag($0) }
            }
            .frame(maxWidth: 185)
            Toggle("Only set", isOn: $onlySet)
            Toggle("Deprecated", isOn: $showDeprecated)
                .help("Switches read only by the retired Windows host")
            Spacer()
            Text("\(filtered.count) of \(model.switches.count)")
                .font(.caption)
                .foregroundStyle(.secondary)
                .monospacedDigit()
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 10)
    }

    private var filtered: [SwitchInfo] {
        let values = model.settings.data.switchValues
        return model.switches.filter { info in
            info.matches(query)
                && (status == "all" || info.status == status)
                && (showDeprecated || info.status != "deprecated" || values[info.name] != nil)
                && (!onlySet || values[info.name] != nil)
        }
    }

    @ViewBuilder
    private var list: some View {
        if model.switches.isEmpty {
            ContentUnavailableView(
                "No switch list",
                systemImage: "switch.2",
                description: Text("docs/switches.md was not found in the selected build's checkout.")
            )
        } else {
            let groups = Dictionary(grouping: filtered, by: \.section)
            let order = model.switches.map(\.section).reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
            List {
                ForEach(order.filter { groups[$0] != nil }, id: \.self) { section in
                    Section {
                        ForEach(groups[section] ?? []) { info in
                            SwitchRow(info: info)
                        }
                    } header: {
                        Text(section)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .listStyle(.inset)
            .scrollContentBackground(.hidden)
        }
    }
}

struct SwitchRow: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.colorScheme) private var colorScheme
    var info: SwitchInfo

    var body: some View {
        let value = model.settings.data.switchValues[info.name]
        let isSet = value != nil
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(info.shortName)
                        .font(.system(size: 12.5, weight: isSet ? .semibold : .medium, design: .monospaced))
                        .textSelection(.enabled)
                    Tag(text: info.status, tone: statusTone(info.status))
                    Tag(text: info.kind, tone: .neutral)
                }
                Text(info.purpose)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 12) {
                    Text("Default: \(info.defaultValue)")
                    Text("On when: \(info.rule)")
                }
                .font(.caption2)
                .foregroundStyle(.tertiary)
            }
            Spacer(minLength: 12)
            HStack(spacing: 8) {
                control(value: value).frame(width: 220, alignment: .trailing)
                let pinned = model.settings.isSwitchPinned(info.name)
                Button {
                    model.settings.togglePinSwitch(info.name)
                } label: {
                    Image(systemName: pinned ? "pin.fill" : "pin")
                        .font(.system(size: 11.5))
                        .foregroundStyle(pinned ? (colorScheme == .dark ? theme.accentSoft : theme.accent) : .secondary)
                        .frame(width: 24, height: 24)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(pinned ? "Remove from Quick settings" : "Add to Quick settings")
            }
        }
        .padding(.vertical, 4)
        .overlay(alignment: .leading) {
            if isSet {
                RoundedRectangle(cornerRadius: 1.5)
                    .fill(colorScheme == .dark ? theme.accentSoft : theme.accent)
                    .frame(width: 2.5)
                    .padding(.vertical, 4)
                    .offset(x: -9)
            }
        }
    }

    private func statusTone(_ status: String) -> Tag.Tone {
        switch status {
        case "stable": .accent
        case "experimental": .amber
        case "kill switch": .rose
        default: .neutral
        }
    }

    @ViewBuilder
    private func control(value: String?) -> some View {
        let settings = model.settings
        if info.isBool && (value == nil || value == "1" || value == "0") {
            Picker(info.shortName, selection: Binding(
                get: { value ?? "" },
                set: { settings.setSwitch(info.name, $0.isEmpty ? nil : $0) }
            )) {
                Text("Default (\(info.defaultIsOn ? "on" : "off"))").tag("")
                Text("On").tag("1")
                if info.zeroTurnsOff { Text("Off").tag("0") }
            }
            .labelsHidden()
            .frame(width: 160)
        } else {
            HStack(spacing: 4) {
                TextField(info.defaultValue, text: Binding(
                    get: { value ?? "" },
                    set: { settings.setSwitch(info.name, $0.isEmpty ? nil : $0) }
                ))
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 11.5, design: .monospaced))
                if value != nil {
                    Button("Reset", systemImage: "xmark.circle.fill") { settings.setSwitch(info.name, nil) }
                        .labelStyle(.iconOnly)
                        .buttonStyle(.borderless)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}

struct Tag: View {
    enum Tone { case neutral, accent, amber, rose }

    @Environment(\.theme) private var theme
    @Environment(\.colorScheme) private var colorScheme
    var text: String
    var tone: Tone = .neutral

    var body: some View {
        Text(text)
            .font(.system(size: 10, weight: .medium))
            .padding(.horizontal, 6)
            .padding(.vertical, 1.5)
            .foregroundStyle(foreground)
            .background(background, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
    }

    private var foreground: Color {
        switch tone {
        case .neutral: .secondary
        case .accent: colorScheme == .dark ? theme.accentSoft : theme.accent
        case .amber: colorScheme == .dark ? Color(hex: 0xE8B25D) : Color(hex: 0x9A610C)
        case .rose: colorScheme == .dark ? Color(hex: 0xE58086) : Color(hex: 0xA8323B)
        }
    }

    private var background: Color {
        switch tone {
        case .neutral: Color.primary.opacity(0.06)
        case .accent: theme.accent.opacity(colorScheme == .dark ? 0.16 : 0.11)
        case .amber: Color.orange.opacity(colorScheme == .dark ? 0.16 : 0.12)
        case .rose: Color.red.opacity(colorScheme == .dark ? 0.16 : 0.10)
        }
    }
}
