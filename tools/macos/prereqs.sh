# Prerequisite checks shared by native-setup.sh, test-native.sh and verify.sh.
# Sourced, POSIX sh so that verify.sh (sh) and the bash scripts can all use it.

# Sets MSC to the Metal Shader Converter dylib the host will load.
msc_locate() { MSC="${BAREMETAL_MSC_DYLIB:-/usr/local/lib/libmetalirconverter.dylib}"; }

# Returns 0 when $MSC exports the 3.0 symbol. Converters before 3.0 lack it and
# need array textures, which baremetal does not bind (#295).
msc_is_current() {
  [ -f "$MSC" ] || return 1
  msc_exports=$(nm -gU "$MSC" 2>/dev/null || true)
  case "$msc_exports" in *_IRCompilerSetFunctionConstantResourceSpace*) return 0 ;; *) return 1 ;; esac
}

# Fails fast (exit 1) when the converter is missing: without it the shader-translating
# tests panic inside the converter's dlopen and look like GPU bugs (#379).
msc_require() {
  msc_locate
  [ -f "$MSC" ] && return 0
  {
    echo "fail: Metal Shader Converter not found at $MSC"
    echo "      Download \"Metal shader converter\" from https://developer.apple.com/metal/shader-converter/"
    echo "      and run its installer (free with an Apple ID), or point BAREMETAL_MSC_DYLIB at Apple's"
    echo "      libmetalirconverter.dylib. A copy bundled with another tool is not a substitute (#379)."
  } >&2
  exit 1
}

# Puts the pinned toolchain's own bin first: a Homebrew rustc earlier on PATH is not the pinned one.
use_pinned_toolchain() {
  sysroot=$(rustup run 1.98.1 rustc --print sysroot) || return $?
  PATH="$sysroot/bin:$PATH"
  export PATH
}
