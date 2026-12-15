import SwiftUI

struct SavesView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @FocusState private var nameFocused: Bool
    @State private var pendingFolder: URL?
    @State private var name = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(pendingFolder == nil ? "Select Save" : "Add Save")
                .font(.title2.weight(.semibold))

            if let folder = pendingFolder {
                TextField("Save Name", text: $name, prompt: Text("e.g. House"))
                    .focused($nameFocused)
                    .onAppear { nameFocused = true }
                folderPath(folder)
            } else {
                Text(model.runner.isActive ? "Stop the current run to switch saves." :
                        "Play uses this selection for saves and your usual folder for other game data.")
                    .foregroundStyle(.secondary)
                List {
                    row("Usual Save Folder", folder: model.settings.dataDirectory, profile: nil)
                    ForEach(model.settings.data.saveProfiles) { profile in
                        row(profile.name, folder: profile.folder, profile: profile)
                    }
                }
                .listStyle(.inset)
                .frame(minHeight: 160, idealHeight: 244)
                .disabled(model.runner.isActive)
            }

            if let message = model.saveMessage {
                Label(message, systemImage: "exclamationmark.triangle")
            }

            HStack {
                if let folder = pendingFolder {
                    Spacer()
                    Button("Cancel", role: .cancel) { clearDraft() }
                        .keyboardShortcut(.cancelAction)
                    Button("Add Save") {
                        if model.addSave(name: name, folder: folder) { clearDraft() }
                    }
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .disabled(model.runner.isActive || name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                } else {
                    Button("Add Save…", systemImage: "plus") { chooseFolder() }
                        .disabled(model.runner.isActive)
                    Spacer()
                    Button("Done") { dismiss() }
                        .keyboardShortcut(.cancelAction)
                        .buttonStyle(.borderedProminent)
                }
            }
        }
        .padding(24)
        .frame(width: 520)
    }

    private func row(_ title: String, folder: URL, profile: SaveProfile?) -> some View {
        let selected = profile?.id == model.settings.selectedSaveProfile?.id
        return Button {
            model.selectSave(profile)
        } label: {
            HStack(spacing: 12) {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.body.weight(.medium))
                    folderPath(folder)
                }
                Spacer(minLength: 0)
            }
            .padding(.vertical, 4)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private func folderPath(_ folder: URL) -> some View {
        Text(folder.path)
            .font(.caption.monospaced())
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .truncationMode(.middle)
            .help(folder.path)
    }

    private func chooseFolder() {
        guard let picked = Panels.chooseFolder(
            message: "Choose an extracted SARC save folder or a BareMetalVI data folder containing saves.",
            start: model.settings.selectedSaveProfile?.folder ?? model.settings.dataDirectory
        ) else { return }
        model.saveMessage = nil
        name = picked.lastPathComponent
        pendingFolder = picked
    }

    private func clearDraft() {
        pendingFolder = nil
        name = ""
        model.saveMessage = nil
    }
}
