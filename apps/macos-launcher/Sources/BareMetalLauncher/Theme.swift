import AppKit
import SwiftUI

/// Visual tokens for the launcher. Every surface is built in SwiftUI using system typography
/// and calibrated tonal palettes; no external fonts or stock imagery are used.
struct Theme: Identifiable, Equatable {
    var id: String
    var name: String
    var subtitle: String

    // Main stage vertical top-to-bottom backdrop gradient
    var canvasTop: Color
    var canvasMid: Color
    var canvasBottom: Color
    var scrimTint: Color

    // Stage surfaces & typography (always on dark canvas)
    var inspectorSurface: Color
    var controlSurface: Color
    var inkPrimary: Color
    var inkSecondary: Color

    // Settings dark-mode harmonized surfaces
    var sheetDark: Color
    var sidebarDark: Color

    // Interactive accents
    var accent: Color
    var accentSoft: Color
    var playTop: Color
    var playBottom: Color
    var playInk: Color
    var stopTop: Color
    var stopBottom: Color

    // Swatch preview stops for the Settings theme selector (top to bottom)
    var swatchStops: [Color]

    static let dusk = Theme(
        id: "neonSunset",
        name: "Dusk",
        subtitle: "Twilight plum and coastal rose",
        canvasTop: Color(hex: 0x7A2B54),
        canvasMid: Color(hex: 0x39193D),
        canvasBottom: Color(hex: 0x120B1D),
        scrimTint: Color(hex: 0x4C1D42),
        inspectorSurface: Color(hex: 0x171322),
        controlSurface: Color(hex: 0x251E34),
        inkPrimary: Color(hex: 0xF7F4F1),
        inkSecondary: Color(hex: 0xC2B8CC),
        sheetDark: Color(hex: 0x181522),
        sidebarDark: Color(hex: 0x13101B),
        accent: Color(hex: 0xD1496E),
        accentSoft: Color(hex: 0xF08DA1),
        playTop: Color(hex: 0xD6486E),
        playBottom: Color(hex: 0xB33255),
        playInk: Color(hex: 0xFFF9FA),
        stopTop: Color(hex: 0xC43E43),
        stopBottom: Color(hex: 0x9F2D32),
        swatchStops: [Color(hex: 0x8F3363), Color(hex: 0x411B45), Color(hex: 0x120B1D)]
    )

    static let oceanDrive = Theme(
        id: "oceanDrive",
        name: "Ocean Drive",
        subtitle: "Deep Atlantic slate and sea-glass",
        canvasTop: Color(hex: 0x1A737C),
        canvasMid: Color(hex: 0x0F3E4E),
        canvasBottom: Color(hex: 0x07131B),
        scrimTint: Color(hex: 0x0D4B59),
        inspectorSurface: Color(hex: 0x101E26),
        controlSurface: Color(hex: 0x182C38),
        inkPrimary: Color(hex: 0xF1F7F8),
        inkSecondary: Color(hex: 0xA8C0CA),
        sheetDark: Color(hex: 0x121C23),
        sidebarDark: Color(hex: 0x0E161C),
        accent: Color(hex: 0x228A86),
        accentSoft: Color(hex: 0x6FD0C9),
        playTop: Color(hex: 0x289B96),
        playBottom: Color(hex: 0x1C7B78),
        playInk: Color(hex: 0xF4FCFB),
        stopTop: Color(hex: 0xC43E43),
        stopBottom: Color(hex: 0x9F2D32),
        swatchStops: [Color(hex: 0x1F8A94), Color(hex: 0x11495A), Color(hex: 0x07131B)]
    )

    static let titanium = Theme(
        id: "midnightChrome",
        name: "Titanium",
        subtitle: "Anodized graphite and satin aluminum",
        canvasTop: Color(hex: 0x414C60),
        canvasMid: Color(hex: 0x222836),
        canvasBottom: Color(hex: 0x0E1016),
        scrimTint: Color(hex: 0x2A3242),
        inspectorSurface: Color(hex: 0x171A20),
        controlSurface: Color(hex: 0x232730),
        inkPrimary: Color(hex: 0xF4F5F7),
        inkSecondary: Color(hex: 0xACB3C0),
        sheetDark: Color(hex: 0x181B21),
        sidebarDark: Color(hex: 0x13151A),
        accent: Color(hex: 0x527DA8),
        accentSoft: Color(hex: 0x97BCE0),
        playTop: Color(hex: 0xECEEF2),
        playBottom: Color(hex: 0xD6DAE2),
        playInk: Color(hex: 0x131518),
        stopTop: Color(hex: 0xC43E43),
        stopBottom: Color(hex: 0x9F2D32),
        swatchStops: [Color(hex: 0x505D75), Color(hex: 0x272E3E), Color(hex: 0x0E1016)]
    )

    static let all = [dusk, oceanDrive, titanium]

    static func named(_ id: String) -> Theme {
        switch id.lowercased() {
        case "dusk", "neonsunset": return dusk
        case "oceandrive", "ocean": return oceanDrive
        case "titanium", "midnightchrome", "graphite": return titanium
        default: return all.first { $0.id == id } ?? dusk
        }
    }
}

extension Color {
    init(hex: UInt32, opacity: Double = 1.0) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 0xFF) / 255.0,
            green: Double((hex >> 8) & 0xFF) / 255.0,
            blue: Double(hex & 0xFF) / 255.0,
            opacity: opacity
        )
    }
}

private struct ThemeKey: EnvironmentKey { static let defaultValue = Theme.dusk }

extension EnvironmentValues {
    var theme: Theme {
        get { self[ThemeKey.self] }
        set { self[ThemeKey.self] = newValue }
    }
}

/// Calm, static backdrop for the launcher stage: either a vertical top-to-bottom theme gradient
/// or a game splash / custom picture framed with top-to-bottom readability scrims. Zero per-frame
/// timers or idle GPU cost.
struct SceneBackground: View {
    var theme: Theme
    var art: NSImage?

    var body: some View {
        GeometryReader { proxy in
            let size = proxy.size
            ZStack {
                LinearGradient(
                    stops: [
                        .init(color: theme.canvasTop, location: 0.0),
                        .init(color: theme.canvasMid, location: 0.48),
                        .init(color: theme.canvasBottom, location: 1.0)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )

                if let art {
                    Image(nsImage: art)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: size.width, height: size.height)
                        .clipped()

                    // Aggressive, color-tinted top-to-bottom readability gradient: keeps the
                    // top toolbar crisp and builds a rich colored dusk/teal/slate backdrop
                    // behind the title, subtitle, presets, and launch controls.
                    LinearGradient(
                        stops: [
                            .init(color: theme.canvasBottom.opacity(0.80), location: 0.0),
                            .init(color: theme.scrimTint.opacity(0.38), location: 0.13),
                            .init(color: theme.canvasTop.opacity(0.16), location: 0.28),
                            .init(color: theme.scrimTint.opacity(0.52), location: 0.44),
                            .init(color: theme.canvasMid.opacity(0.88), location: 0.60),
                            .init(color: theme.canvasBottom.opacity(0.97), location: 0.78),
                            .init(color: theme.canvasBottom, location: 1.0)
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                }
            }
        }
        .ignoresSafeArea()
    }
}

/// Unified typographic mark for BareMetalVI. Single disciplined tonal voice with optical
/// tight tracking and subtle top-lit sheen — no multi-color word splits or faux outlines.
struct Wordmark: View {
    var theme: Theme
    var size: CGFloat = 54

    var body: some View {
        Text("BareMetalVI")
            .font(.system(size: size, weight: .bold, design: .default))
            .tracking(-size * 0.032)
            .foregroundStyle(
                LinearGradient(
                    colors: [theme.inkPrimary, theme.inkPrimary.opacity(0.84)],
                    startPoint: .top,
                    endPoint: .bottom
                )
            )
            .fixedSize()
            .accessibilityLabel("BareMetalVI")
    }
}

/// Weighted, hardware-inspired primary button style for Play and Stop.
struct LaunchButtonStyle: ButtonStyle {
    var top: Color
    var bottom: Color
    var ink: Color
    var hovering: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        let pressed = configuration.isPressed
        configuration.label
            .foregroundStyle(ink)
            .background {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(LinearGradient(colors: [top, bottom], startPoint: .top, endPoint: .bottom))
                    .brightness(pressed ? -0.07 : (hovering ? 0.045 : 0))
            }
            .overlay {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(
                        LinearGradient(
                            colors: [.white.opacity(pressed ? 0.14 : 0.28), .white.opacity(0.05)],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 1
                    )
            }
            .shadow(color: Color.black.opacity(pressed ? 0.22 : 0.38), radius: pressed ? 4 : 12, y: pressed ? 2 : 6)
            .scaleEffect(pressed && !reduceMotion ? 0.985 : 1.0)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.12), value: pressed)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.15), value: hovering)
    }
}

/// Flow layout for chips and token strips so user-created presets wrap cleanly instead of clipping.
struct WrapLayout: Layout {
    var spacing: CGFloat = 8
    var rowSpacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var totalWidth: CGFloat = 0

        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > maxWidth {
                x = 0
                y += rowHeight + rowSpacing
                rowHeight = 0
            }
            rowHeight = max(rowHeight, size.height)
            x += size.width + spacing
            totalWidth = max(totalWidth, min(maxWidth, x - spacing))
        }
        return CGSize(width: totalWidth, height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0

        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowHeight + rowSpacing
                rowHeight = 0
            }
            view.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            rowHeight = max(rowHeight, size.height)
            x += size.width + spacing
        }
    }
}

/// Adaptive grouped container modeled on native macOS Settings sections.
struct SettingsSection<HeaderAccessory: View, Content: View>: View {
    @Environment(\.colorScheme) private var colorScheme
    var title: String?
    var footer: String?
    var padding: CGFloat = 14
    @ViewBuilder var headerAccessory: HeaderAccessory
    @ViewBuilder var content: Content

    init(
        _ title: String? = nil,
        footer: String? = nil,
        padding: CGFloat = 14,
        @ViewBuilder headerAccessory: () -> HeaderAccessory,
        @ViewBuilder content: () -> Content
    ) {
        self.title = title
        self.footer = footer
        self.padding = padding
        self.headerAccessory = headerAccessory()
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            if title != nil || !(HeaderAccessory.self == EmptyView.self) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    if let title {
                        Text(title)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(.primary.opacity(0.88))
                    }
                    Spacer(minLength: 8)
                    headerAccessory
                }
                .padding(.horizontal, 2)
            }
            VStack(alignment: .leading, spacing: 10) {
                content
            }
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(sectionFill, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(sectionBorder, lineWidth: 1)
            )
            if let footer {
                Text(footer)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 2)
            }
        }
    }

    private var sectionFill: Color {
        colorScheme == .dark ? Color.white.opacity(0.042) : Color(nsColor: .controlBackgroundColor)
    }

    private var sectionBorder: Color {
        colorScheme == .dark ? Color.white.opacity(0.085) : Color.black.opacity(0.08)
    }
}

extension SettingsSection where HeaderAccessory == EmptyView {
    init(
        _ title: String? = nil,
        footer: String? = nil,
        padding: CGFloat = 14,
        @ViewBuilder content: () -> Content
    ) {
        self.init(title, footer: footer, padding: padding, headerAccessory: { EmptyView() }, content: content)
    }
}

/// Quiet 1pt hairline divider that adapts cleanly on dark stage and Settings surfaces.
struct Hairline: View {
    var darkStage = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Rectangle()
            .fill(darkStage || colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.08))
            .frame(height: 1)
    }
}

/// Recessed monospace badge for genuine technical tokens (commits, counts, flags).
struct MonoBadge: View {
    var text: String
    var darkStage = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let isDark = darkStage || colorScheme == .dark
        let ink: Color = darkStage ? Color.white.opacity(0.84) : Color.primary.opacity(0.82)
        let surface: Color = isDark ? Color.white.opacity(0.08) : Color.black.opacity(0.06)
        let shape = RoundedRectangle(cornerRadius: 5, style: .continuous)
        Text(text)
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .foregroundStyle(ink)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(surface, in: shape)
            .overlay(shape.strokeBorder(surface, lineWidth: 1))
    }
}
