#!/bin/bash
# cargo test for the native macOS host, failing fast when the Metal Shader Converter is
# missing: without it the shader-translating tests panic inside the converter's dlopen
# and look like GPU bugs (#379). Package subsets that need no converter (baremetal-shader
# alone, say) can still call cargo test directly.
# Usage: tools/macos/test-native.sh [cargo test arguments]
set -euo pipefail
cd "$(dirname "$0")/../.."

source tools/macos/prereqs.sh
msc_require

# A Homebrew rustc earlier on PATH has no arm64 std.
use_pinned_toolchain
cargo test "$@"
