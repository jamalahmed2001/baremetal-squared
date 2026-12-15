#!/bin/bash
# Builds the tester launcher and wraps it in "BareMetalVI Launcher.app" beside this script
# (or in the folder given as the first argument). Needs full Xcode (SwiftUI's macros ship
# with Xcode, not with the Command Line Tools). No Xcode? Download the prebuilt app from the
# repository's Releases page instead (see README, "Launcher").
# Usage: apps/macos-launcher/build-app.sh [output folder]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="${1:-$here/build}"
cd "$here"
if [[ -z "${DEVELOPER_DIR:-}" && "$(xcode-select -p 2>/dev/null)" == *CommandLineTools* ]]; then
  xcode=$(mdfind "kMDItemCFBundleIdentifier == 'com.apple.dt.Xcode'" 2>/dev/null | head -1)
  [[ -n "$xcode" ]] || xcode=/Applications/Xcode.app
  if [[ -d "$xcode/Contents/Developer" ]]; then
    export DEVELOPER_DIR="$xcode/Contents/Developer"
    echo "Using $xcode (the Command Line Tools lack SwiftUI's macro plugins)" >&2
  else
    echo "This build needs full Xcode: the Command Line Tools lack SwiftUI's macro plugins" >&2
    echo "('plugin for module SwiftUIMacros not found'). Install Xcode from the App Store," >&2
    echo "or download the prebuilt launcher from the Releases page (README, \"Launcher\")." >&2
    exit 1
  fi
fi
swift build -c release --arch arm64
bin=$(swift build -c release --arch arm64 --show-bin-path)/BareMetalLauncher
app="$out/BareMetalVI Launcher.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$bin" "$app/Contents/MacOS/BareMetalLauncher"
# The app icon is best effort: an actool too old for Icon Composer's .icon format leaves the
# launcher without it rather than failing the build.
icon_ok=0
if [[ -d "$here/baremetal.icon" ]] && xcrun --find actool >/dev/null 2>&1; then
  # shellcheck source=../../tools/macos/native-binary.sh
  source "$here/../../tools/macos/native-binary.sh"
  icon_log=$(mktemp "${TMPDIR:-/tmp}/baremetal-icon-log.XXXXXX")
  if compile_baremetal_icon "$here/baremetal.icon" "$app/Contents/Resources" >"$icon_log" 2>&1 &&
    [[ -f "$app/Contents/Resources/Assets.car" ]]; then
    icon_ok=1
  else
    echo "Could not compile the app icon; building without it. actool said:" >&2
    sed 's/^/  /' "$icon_log" >&2
  fi
  rm -f "$icon_log"
fi
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>BareMetalVI Launcher</string>
  <key>CFBundleExecutable</key>
  <string>BareMetalLauncher</string>
  <key>CFBundleIdentifier</key>
  <string>dev.baremetal.launcher</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>BareMetalVI Launcher</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST
if (( icon_ok )); then
  /usr/bin/plutil -insert CFBundleIconFile -string baremetal "$app/Contents/Info.plist"
  /usr/bin/plutil -insert CFBundleIconName -string baremetal "$app/Contents/Info.plist"
fi
/usr/bin/codesign --force --sign - "$app" >/dev/null 2>&1
echo "Built $app"
