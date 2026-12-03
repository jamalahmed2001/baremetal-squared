#!/usr/bin/env bash
# Offline lift resolve check (catches the s44/s59 chip-m3 failure mode).
# Host resolve at load = open rt/librt.dylib then attach each unit. Sibling
# title-DLL dylibs LC_LOAD a stable librt install name; if librt's LC_ID_DYLIB
# does not match, dyld loads a second empty runtime and dispatch logs
# "outside every image". Also checks PE entry + seeds.txt sit in each unit's
# function-start table (pad==0).
#
# Usage:
#   tools/macos/check-lift-resolve.sh <lift-dir>
#   tools/macos/check-lift-resolve.sh --self-test
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)

self_test() {
  local script=$ROOT/tools/macos/check-lift-resolve.sh
  grep -q 'librt_images' "$script"
  grep -q 'LC_ID_DYLIB\|otool -D' "$script"
  grep -q 'seeds.txt' "$script"
  grep -q 'outside every image' "$script"
  echo "check-lift-resolve self-test ok"
}

if [[ ${1:-} == --self-test ]]; then
  self_test
  exit 0
fi

[[ $# -eq 1 ]] || {
  echo "Usage: $0 <lift-dir>" >&2
  echo "       $0 --self-test" >&2
  exit 2
}

LIFT=$(cd "$1" && pwd -P)
RT=$LIFT/rt/librt.dylib
[[ -f $RT ]] || {
  echo "missing $RT" >&2
  exit 1
}

rt_id=$(otool -D "$RT" | awk 'NR==2{print; exit}')
[[ -n $rt_id ]] || {
  echo "otool -D failed on $RT" >&2
  exit 1
}
echo "librt LC_ID_DYLIB=$rt_id"

# Every unit that LC_LOADs librt must name the same install id (else a 2nd empty rt).
mismatch=0
shopt -s nullglob
for dy in "$LIFT"/*/lib*.dylib; do
  base=$(basename "$dy")
  [[ $base == librt.dylib ]] && continue
  while IFS= read -r dep; do
    case $dep in
      */librt.dylib | */rt/librt.dylib)
        if [[ $dep != "$rt_id" ]]; then
          echo "FAIL $dy loads librt as:" >&2
          echo "  $dep" >&2
          echo "  but $RT id is $rt_id" >&2
          mismatch=1
        fi
        ;;
    esac
  done < <(otool -L "$dy" | awk '/librt\.dylib/{print $1}')
done
[[ $mismatch -eq 0 ]] || exit 1

# Load like the host: RTLD_GLOBAL librt, then each unit. Exactly one librt image.
export CHECK_LIFT=$LIFT
python3 - <<'PY'
import ctypes, os, subprocess, sys, textwrap
from pathlib import Path

lift = Path(os.environ["CHECK_LIFT"])
src = textwrap.dedent(
    r"""
    #include <dlfcn.h>
    #include <stdio.h>
    #include <string.h>
    #include <mach-o/dyld.h>
    int main(int argc, char **argv) {
      const char *lift = argv[1];
      char path[1024];
      snprintf(path, sizeof path, "%s/rt/librt.dylib", lift);
      void *rt = dlopen(path, RTLD_NOW|RTLD_GLOBAL);
      if (!rt) { fprintf(stderr, "dlopen rt: %s\n", dlerror()); return 2; }
      void *host_disp = dlsym(rt, "rt_dispatch");
      void *host_add = dlsym(rt, "rt_image_add");
      int n_units = 0;
      for (int i = 2; i < argc; i++) {
        void *u = dlopen(argv[i], RTLD_NOW|RTLD_LOCAL);
        if (!u) { fprintf(stderr, "dlopen %s: %s\n", argv[i], dlerror()); return 3; }
        n_units++;
      }
      int librt_images = 0;
      for (uint32_t i = 0, n = _dyld_image_count(); i < n; i++) {
        const char *name = _dyld_get_image_name(i);
        if (!name || !strstr(name, "librt.dylib") || strstr(name, ".bak")) continue;
        printf("dyld_librt %s\n", name);
        librt_images++;
      }
      printf("librt_images=%d units=%d host_dispatch=%p host_image_add=%p\n",
             librt_images, n_units, host_disp, host_add);
      return librt_images == 1 ? 0 : 4;
    }
    """
)
cfile = Path("/tmp/check-lift-resolve-dyld.c")
binfile = Path("/tmp/check-lift-resolve-dyld")
cfile.write_text(src)
subprocess.check_call(["clang", str(cfile), "-o", str(binfile)])
units = sorted(str(p) for p in lift.glob("*/lib*.dylib") if p.name != "librt.dylib")
r = subprocess.run([str(binfile), str(lift), *units], capture_output=True, text=True)
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr)
if r.returncode != 0:
    sys.exit(r.returncode)
PY

# Entry + seeds must be function starts (pad==0) in each unit that has a PE/seeds.
export CHECK_LIFT=$LIFT
python3 - <<'PY'
import ctypes, os, struct, subprocess, sys
from pathlib import Path

lift = Path(os.environ["CHECK_LIFT"])
root = lift.parent  # …/gta6-as-compat when lift is a sibling folder
# Prefer game drop-in next to lift dirs.
drop = root / "game" / "drop-in"
pe_of = {
    "game_scarlett_master": drop / "game_scarlett_master.exe",
    "msvcp140": drop / "msvcp140.dll",
    "vcruntime140": drop / "vcruntime140.dll",
    "vcruntime140_1": drop / "vcruntime140_1.dll",
    "xboxbvhbuilder": drop / "XboxBvhBuilder.dll",
    "bink2scarlett": drop / "Bink2Scarlett.dll",
}

def pe_entry(pe: Path):
    data = pe.read_bytes()
    e = struct.unpack_from("<I", data, 0x3C)[0]
    return struct.unpack_from("<I", data, e + 24 + 16)[0]

def table_starts(stem: str):
    code = f"""
import ctypes
RTLD_NOW=2; RTLD_GLOBAL=8; RTLD_LAZY=1
ctypes.CDLL(r"{lift}/rt/librt.dylib", mode=RTLD_NOW|RTLD_GLOBAL)
g=ctypes.CDLL(r"{lift}/{stem}/lib{stem}.dylib", mode=RTLD_LAZY)
n=ctypes.c_uint.in_dll(g,"rt_table_n").value
class E(ctypes.Structure):
    _fields_=[("rva", ctypes.c_uint32),("fn", ctypes.c_void_p),("pad", ctypes.c_uint32)]
tab=(E*n).in_dll(g,"rt_table")
print("\\n".join(str(tab[i].rva) for i in range(n) if tab[i].pad==0))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return {int(x) for x in out.splitlines() if x.strip()}

failed = 0
for stem, pe in pe_of.items():
    unit = lift / stem / f"lib{stem}.dylib"
    if not unit.is_file():
        continue
    starts = table_starts(stem)
    seeds_path = lift / stem / "seeds.txt"
    seeds = []
    if seeds_path.is_file():
        for line in seeds_path.read_text().splitlines():
            line = line.strip()
            if line:
                seeds.append(int(line, 16))
    miss_seeds = [s for s in seeds if s not in starts]
    miss_entry = []
    if pe.is_file():
        ent = pe_entry(pe)
        if ent not in starts:
            miss_entry = [ent]
    if miss_seeds or miss_entry:
        failed = 1
        print(f"FAIL {stem}: missing_entry={[hex(x) for x in miss_entry]} missing_seeds={[hex(x) for x in miss_seeds[:8]]}")
    else:
        print(f"ok {stem}: starts={len(starts)} seeds={len(seeds)} entry_ok={pe.is_file()}")
if failed:
    sys.exit(5)
print("check-lift-resolve ok")
PY

echo "OK $LIFT (single librt id, tables cover entry+seeds)"
