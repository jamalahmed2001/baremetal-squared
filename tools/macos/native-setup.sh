#!/bin/bash
# One-time setup for the native macOS port: checks the prerequisites, installs
# the pinned Rust toolchain, and builds `baremetal` (native arm64).
# The first run of tools/macos/run-native.sh lifts the title (about 40 minutes, once per game build).
# Usage: tools/macos/native-setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }
fail() { printf '  \033[31mfail\033[0m  %s\n' "$1"; exit 1; }

echo "Checking your Mac"
[[ "$(uname -s)" == Darwin ]] || fail "this script is for macOS"
[[ "$(uname -m)" == arm64 ]] || fail "an Apple Silicon Mac (M1 or newer) is required"
ok "Apple Silicon, macOS $(sw_vers -productVersion)"

if xcode-select -p >/dev/null 2>&1; then ok "Xcode command line tools"
else fail "Xcode command line tools are missing: run  xcode-select --install"; fi

source tools/macos/native-binary.sh
source tools/macos/prereqs.sh
if ! find_rustup; then
  fail "rustup is missing: install it from https://rustup.rs (Homebrew's plain 'rust' package will not work)"
elif [[ -n "$rustup_found" ]]; then
  warn "rustup is in $rustup_found but not on your PATH; using it. Open a new terminal, or add that folder to your PATH"
else ok "rustup"; fi

msc_locate
if [[ -f "$MSC" ]] && ! msc_is_current; then
  warn "the Metal Shader Converter at $MSC is older than 3.0, and baremetal refuses it"
  echo "        Install Apple's 3.0 or newer from https://developer.apple.com/metal/shader-converter/"
elif [[ -f "$MSC" ]]; then ok "Metal Shader Converter ($MSC)"
else
  warn "Metal Shader Converter not found at $MSC"
  echo "        Download \"Metal shader converter\" from https://developer.apple.com/metal/shader-converter/"
  echo "        and run its installer. It is free with an Apple ID. Without it shaders cannot be translated"
  echo "        (tools/macos/test-native.sh fails fast on the same check, #379)."
fi

echo
echo "Installing the pinned Rust toolchain (1.98.1)"
rustup toolchain install 1.98.1 --profile minimal --component rustfmt,clippy >/dev/null
ok "toolchain ready"

echo
echo "Building baremetal (release, arm64). The first build takes a few minutes."
use_pinned_toolchain
bin=$(native_binary) || fail "could not locate the Cargo build output"
cargo build --release -p baremetal
[[ ! -x "$bin" ]] || stage_native_bundle "$bin" >/dev/null || fail "could not stage baremetal.app bundle"
ok "built $bin"

echo
echo "Done. Run the game with:"
echo "  tools/macos/run-native.sh /path/to/your/game/folder"
echo "The first run lifts the title for the arm64 host (tools/macos/lift-all.sh): about 40 minutes,"
echo "once per game build. Later runs reuse the lift."
