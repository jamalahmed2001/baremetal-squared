import Foundation

/// One row of docs/switches.md, which `cargo xtask switches` generates from the registry
/// (crates/baremetal-core/src/switches/list.rs). Reading the page of the chosen checkout keeps the
/// list in step with the build that runs.
struct SwitchInfo: Identifiable, Hashable {
    var id: String { name }
    var name: String
    var kind: String
    var defaultValue: String
    var rule: String
    var status: String
    var purpose: String
    var section: String

    var shortName: String { String(name.dropFirst("BAREMETAL_".count)) }
    var isBool: Bool { kind == "bool" }
    /// Bool switches whose rule turns them off with `0`; for "set" any value is on.
    var zeroTurnsOff: Bool { rule != "set" && rule != "value" }
    var defaultIsOn: Bool { defaultValue == "on" }

    func matches(_ query: String) -> Bool {
        query.isEmpty || name.localizedCaseInsensitiveContains(query) || purpose.localizedCaseInsensitiveContains(query)
            || section.localizedCaseInsensitiveContains(query)
    }
}

enum SwitchCatalog {
    static func load(from checkout: URL) -> [SwitchInfo] {
        guard let text = try? String(contentsOf: checkout.appendingPathComponent("docs/switches.md"), encoding: .utf8) else { return [] }
        var result: [SwitchInfo] = []
        var section = ""
        for raw in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(raw)
            if line.hasPrefix("## ") {
                if line.hasPrefix("## Notes") { break }
                section = String(line.dropFirst(3)).replacingOccurrences(of: " \\(\\d+\\)$", with: "", options: .regularExpression)
                    .replacingOccurrences(of: "`", with: "")
                continue
            }
            // A switch with a note is a link: [`BAREMETAL_X`](#baremetal_x).
            guard line.hasPrefix("| `BAREMETAL_") || line.hasPrefix("| [`BAREMETAL_") else { continue }
            let cells = splitRow(line)
            guard cells.count >= 6 else { continue }
            result.append(SwitchInfo(
                name: (cells[0].replacingOccurrences(of: "`", with: "").replacingOccurrences(of: "[", with: "")
                    .components(separatedBy: "]").first ?? cells[0]).trimmingCharacters(in: .whitespaces),
                kind: cells[1], defaultValue: unescape(cells[2]), rule: cells[3], status: cells[4],
                purpose: unescape(cells[5]), section: section))
        }
        return result
    }

    /// Cells of a Markdown table row; `\|` stays inside its cell.
    private static func splitRow(_ line: String) -> [String] {
        var cells: [String] = []
        var cell = ""
        var escaped = false
        for character in line.dropFirst() {
            if escaped { cell.append(character); escaped = false; continue }
            if character == "\\" { escaped = true; continue }
            if character == "|" { cells.append(cell.trimmingCharacters(in: .whitespaces)); cell = ""; continue }
            cell.append(character)
        }
        return cells
    }

    private static func unescape(_ text: String) -> String {
        text.replacingOccurrences(of: "&lt;", with: "<").replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&amp;", with: "&").replacingOccurrences(of: "`", with: "")
    }
}
