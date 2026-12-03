#!/bin/bash
# Builds the lifted title for the arm64 host (docs/recompiler.md, "Running the lifted title on dev"):
# every image of the game folder lifted with lift-split into <lift dir>/<stem>/, the runtime built once as
# <lift dir>/rt/librt.dylib (-DRT_MULTI), and each image as <lift dir>/<stem>/lib<stem>.dylib with rt_unit.c.
# The main executable is lifted from a patched copy (examples/lift_input, "Lifting what the title runs"),
# made with the same BAREMETAL_* switches as the runs (default BAREMETAL_UPSCALER=6 BAREMETAL_OUTPUT=1280x720).
# Incremental: lift-split rewrites only changed units, and only changed units recompile.
# Usage: tools/macos/lift-all.sh <game folder> <lift dir> [jobs]
#        tools/macos/lift-all.sh <game folder> --store <root> --link <path> [jobs]
# Store mode (#816) keys the lift by what it depends on, not by where it is built: the lift folder is
# <root>/<key>, where <key> hashes the compiler, this script, the recompiler's sources (not its binary,
# whose bytes depend on the checkout path), the runtime sources and the input images, the patched
# executable included, and no path. A new key starts from an APFS clone of the most recent lift in
# <root> that no run is lifting, so only changed units recompile. <path> becomes a symlink to the lift
# folder; a real lift folder already at <path> moves into <root> as legacy-<time>. <root> keeps the 3
# most recently used lifts.
# The lift dir holds game-derived code: keep it outside the repository, never share it.
set -euo pipefail
usage() {
  echo "Usage: $0 <game folder> <lift dir> [jobs]" >&2
  echo "       $0 <game folder> --store <root> --link <path> [jobs]" >&2
  exit 2
}
[[ $# -ge 2 ]] || usage
GAME=$(cd "$1" && pwd -P)
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)

# Prints the absolute path, or fails when it is inside or above the game folder or the repository.
# With nofollow, the last component is kept as given (a link to replace, not its target).
outside() { # <path> [nofollow]
  python3 - "$1" "$GAME" "$ROOT" "${2:-}" <<'CHECK_PATH'
import sys
from pathlib import Path

path = Path(sys.argv[1])
path = path.parent.resolve() / path.name if sys.argv[4] == 'nofollow' else path.resolve()
game, repo = (Path(arg).resolve() for arg in sys.argv[2:4])
if any(path == root or root in path.parents or path in root.parents for root in (game, repo)):
    sys.exit("The lift directory must be separate from the input and repository.")
print(path)
CHECK_PATH
}

build_tools() {
  export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
  export BMVI_LIFT_JOBS="$JOBS"
  export BAREMETAL_UPSCALER=${BAREMETAL_UPSCALER:-6}
  export BAREMETAL_OUTPUT=${BAREMETAL_OUTPUT:-1280x720}
  cargo build --release --locked -j "$JOBS" --manifest-path "$ROOT/Cargo.toml" -p baremetal-recomp >&2
  cargo build --release --locked -j "$JOBS" --manifest-path "$ROOT/Cargo.toml" -p baremetal --example lift_input >&2
  TARGET=$(cargo metadata --manifest-path "$ROOT/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
  RECOMP=$TARGET/release/baremetal-recomp
  cpu=apple-m1
  if [[ ${BAREMETAL_LIFT_HOST_CPU:-0} == 1 ]]; then
    # Resolve native to a named target so the same compiler cannot reuse another CPU's objects.
    host_cpu=$(clang -### -arch arm64 -mcpu=native -x c -c /dev/null 2>&1 | awk -F '"' '
      { for (i = 2; i + 2 < NF; i += 2) if ($i == "-target-cpu") print $(i+2) }
    ') || host_cpu=
    if [[ $host_cpu =~ ^apple-[a-z0-9][a-z0-9-]*$ ]]; then
      cpu=$host_cpu
    else
      echo "clang did not resolve the host CPU. Using $cpu." >&2
    fi
  fi
  # BAREMETAL_LIFT_TSO: default/relaxed use -DRT_TSO; strict orders the stack too (-DRT_TSO_ALL).
  case ${BAREMETAL_LIFT_TSO:-default} in
    default | relaxed) defs=(-DRT_TSO) ;;
    strict) defs=(-DRT_TSO_ALL) ;;
    *) echo "BAREMETAL_LIFT_TSO must be default, strict or relaxed" >&2; exit 2 ;;
  esac
  # BAREMETAL_LIFT_NEON_HELPERS: bit-exact NEON fast paths for hot vector helpers (rt_vec.h). Default off.
  if [[ ${BAREMETAL_LIFT_NEON_HELPERS:-0} == 1 ]]; then defs+=(-DRT_NEON_HELPERS); fi
  CFLAGS=(-arch arm64 -O2 -ffp-contract=off "-mcpu=$cpu" -mllvm -disable-machine-sink -mllvm -enable-misched=false "${defs[@]}" -Wno-unused -w)
  L7_FIXED_BASE=0
  if [[ ${BAREMETAL_LIFT_FIXED_BASE:-0} == 1 ]]; then L7_FIXED_BASE=1; fi
  compiler_key=$({
    clang --version || exit
    printf '%s\n' "${CFLAGS[@]}"
    if [[ ${BAREMETAL_LIFT_HOST_CPU:-0} == 1 ]]; then printf 'host-cpu=%s\n' "$cpu"; fi
    if [[ ${BAREMETAL_LIFT_TSO:-default} == relaxed ]]; then printf 'tso=relaxed\n'; fi
    if [[ ${BAREMETAL_LIFT_FIXED_BASE:-0} == 1 ]]; then printf 'fixed-base=1\n'; fi
    if [[ ${BAREMETAL_LIFT_MEM_RO_PLAIN:-0} == 1 ]]; then printf 'mem-ro-plain=1\n'; fi
    if [[ ${BAREMETAL_LIFT_TSO_ALIGN:-0} == 1 ]]; then printf 'tso-align=1\n'; fi
    if [[ ${BAREMETAL_LIFT_EA_SHIFT:-0} == 1 ]]; then printf 'ea-shift=1\n'; fi
    if [[ ${BAREMETAL_LIFT_ABI_SPILL:-0} == 1 ]]; then printf 'abi-spill=1\n'; fi
    if [[ ${BAREMETAL_LIFT_CALL_LIVE:-0} == 1 ]]; then printf 'call-live=1\n'; fi
    if [[ ${BAREMETAL_LIFT_TAIL_CALL:-0} == 1 ]]; then printf 'tail-call=1\n'; fi
    if [[ ${BAREMETAL_LIFT_LIVE_SPILL:-0} == 1 ]]; then printf 'live-spill=1\n'; fi
    if [[ ${BAREMETAL_LIFT_DEAD_FLAGS:-0} == 1 ]]; then printf 'dead-flags=1\n'; fi
    if [[ ${BAREMETAL_LIFT_NEON_HELPERS:-0} == 1 ]]; then printf 'neon-helpers=1\n'; fi
    if [[ ${BAREMETAL_LIFT_XORPS_ZERO:-0} == 1 ]]; then printf 'xorps-zero=1\n'; fi
  } | shasum -a 256 | awk '{print $1}')
  case ${BAREMETAL_LIFT_ABI_SPILL:-0} in 0|1) ;; *) echo "BAREMETAL_LIFT_ABI_SPILL must be 0 or 1" >&2; exit 2 ;; esac
  case ${BAREMETAL_LIFT_CALL_LIVE:-0} in 0|1) ;; *) echo "BAREMETAL_LIFT_CALL_LIVE must be 0 or 1" >&2; exit 2 ;; esac
  case ${BAREMETAL_LIFT_TAIL_CALL:-0} in 0|1) ;; *) echo "BAREMETAL_LIFT_TAIL_CALL must be 0 or 1" >&2; exit 2 ;; esac
  case ${BAREMETAL_LIFT_DEAD_FLAGS:-0} in 0|1) ;; *) echo "BAREMETAL_LIFT_DEAD_FLAGS must be 0 or 1" >&2; exit 2 ;; esac
}

# Match lift_input's code patches to the current launcher switches. The patched
# bytes are the input, so unrelated changes to the host do not invalidate the lift.
prepare_inputs() { # <folder>: patched executables go to <folder>/input
  mkdir -p "$1/input"
  shopt -s nullglob
  images=("$GAME"/*.exe "$GAME"/*.dll)
  (( ${#images[@]} > 0 )) || { echo "No input images in $GAME" >&2; exit 2; }
  inputs=()
  known_files=()
  stems=()
  for pe in "${images[@]}"; do
    name=$(basename "$pe")
    stems+=("$(echo "${name%.*}" | tr '[:upper:]' '[:lower:]')")
    if [[ $name == *.exe ]]; then
      "$TARGET/release/examples/lift_input" "$pe" "$1/input/$name" | sed 's/^/  /'
      pe=$1/input/$name
      known_files+=("$pe.known")
    fi
    inputs+=("$pe")
  done
}

# Store mode's identity of a lift: one line per input, without any path (#816). The recompiler counts
# by its sources, the toolchain and RUSTFLAGS, because its binary differs between checkouts.
lift_identity() {
  python3 - "$ROOT" "$compiler_key" "${inputs[@]}" ${known_files[@]+"${known_files[@]}"} <<'IDENTITY'
import hashlib, os, subprocess, sys
from pathlib import Path

root, compiler, files = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

print('compiler', compiler)
print('script', sha(root / 'tools/macos/lift-all.sh'))
tree = hashlib.sha256()
for top in ('crates/baremetal-recomp', 'crates/baremetal-pe', 'Cargo.lock', 'Cargo.toml', 'rust-toolchain.toml'):
    base = root / top
    found = [base] if base.is_file() else sorted(base.rglob('*')) if base.is_dir() else []
    for path in found:
        rel = path.relative_to(root)
        if path.is_file() and not any(part.startswith('.') for part in rel.parts):
            tree.update(f'{rel}\0{sha(path)}\n'.encode())
try:
    tree.update(subprocess.run(['rustc', '-vV'], capture_output=True, text=True).stdout.encode())
except OSError:
    tree.update(b'rustc unavailable\n')
tree.update(os.environ.get('RUSTFLAGS', '').encode())
print('recompiler', tree.hexdigest())
for path in files:
    print('input', sha(path), Path(path).name)
IDENTITY
}

# Store mode: under <root>/.store.lock, moves a real lift folder at <link> into <root>, then picks
# <root>/<key>, cloning the most recently used complete lift into it when it does not exist yet.
# A lift that a run is lifting is never cloned: it may hold half-written units with fresh times, which
# the clone's incremental compile would keep. When every lift is being lifted, the new one starts empty.
store_select() { # <root> <key> <link>: prints the lift folder
  python3 - "$@" <<'SELECT'
import fcntl, os, shutil, subprocess, sys, time
from pathlib import Path

store, key, link = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
store.mkdir(parents=True, exist_ok=True)
guard = open(store / '.store.lock', 'w')
fcntl.flock(guard, fcntl.LOCK_EX)

def lock(folder):  # the folder's lock, or None while a lift-all.sh run holds it
    f = open(folder / '.lock', 'a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None

def held(folder):
    f = lock(folder)
    if f:
        f.close()
    return f is None

def used(folder):
    for name in ('.used', '.inputs'):
        if (folder / name).exists():
            return (folder / name).stat().st_mtime
    return 0

if link.is_dir() and not link.is_symlink():
    if held(link):
        sys.exit(f'{link} is being lifted; try again when that lift is done')
    old_key = (link / '.key').read_text().strip() if (link / '.key').is_file() else ''
    dest = store / key
    if old_key != key or dest.exists():
        dest = store / time.strftime('legacy-%Y%m%d-%H%M%S')
        while dest.exists():
            dest = Path(f'{dest}-1')
    shutil.move(str(link), str(dest))
    print(f'moved the lift at {link} to {dest.name}', file=sys.stderr)

target = store / key
if not target.is_dir():
    sources = [d for d in store.iterdir()
               if d.is_dir() and not d.name.startswith('.') and (d / '.inputs').is_file()]
    sources.sort(key=used, reverse=True)
    # Hold the source's lock through the copy, so no run starts lifting into it meanwhile.
    source = held_source = None
    for source in sources:
        held_source = lock(source)
        if held_source:
            break
        print(f'skipped {source.name} as a clone source: it is being lifted', file=sys.stderr)
    staging = store / f'.clone-{key}-{os.getpid()}'
    origin = None
    if held_source and subprocess.run(['cp', '-c', '-pR', str(source), str(staging)]).returncode == 0:
        for name in ('.lock', '.inputs', '.key', '.used'):
            (staging / name).unlink(missing_ok=True)
        origin = source.name
    else:
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
    if held_source:
        held_source.close()
    os.rename(staging, target)
    print(f'new lift {key}, ' + (f'cloned from {origin}' if origin else 'empty'), file=sys.stderr)
(target / '.used').touch()  # recent, so a concurrent prune keeps it
print(target)
SELECT
}

# Store mode, after a successful or current lift: marks it used, points the link at it, and keeps the
# 3 most recently used lifts in the store (never one a run is lifting).
store_finish() {
  python3 - "$BMVI_LIFT_STORE" "$LIFT" "$BMVI_LIFT_KEY" "$BMVI_LIFT_LINK" <<'FINISH'
import fcntl, os, shutil, sys
from pathlib import Path

store, lift, key, link = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
# Pruning does not look at other checkouts' links: one to a removed lift dangles until that checkout's
# next build, which lifts again from a clone of a kept lift (only changed units recompile). A running
# game keeps its mapped dylibs. A full lift of the title is about 4.5 GB, so the store takes up to
# about 13 GB, less while the clones still share unchanged files on APFS.
KEEP = 3
guard = open(store / '.store.lock', 'w')
fcntl.flock(guard, fcntl.LOCK_EX)
(lift / '.key').write_text(key + '\n')
(lift / '.used').touch()
link.parent.mkdir(parents=True, exist_ok=True)
pending = link.parent / f'.{link.name}.{os.getpid()}'
pending.unlink(missing_ok=True)
os.symlink(lift, pending)
os.replace(pending, link)

def used(folder):
    for name in ('.used', '.inputs'):
        if (folder / name).exists():
            return (folder / name).stat().st_mtime
    return 0

def held(folder):
    with open(folder / '.lock', 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True

lifts = sorted((d for d in store.iterdir() if d.is_dir() and not d.name.startswith('.')), key=used, reverse=True)
for old in lifts[KEEP:]:
    if old != lift and not held(old):
        shutil.rmtree(old)
        print(f'removed the older lift {old.name}', file=sys.stderr)
FINISH
}

if [[ ${2:-} == --store ]]; then
  [[ ($# -eq 5 || $# -eq 6) && $4 == --link ]] || usage
  JOBS=${6:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8)}
  [[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "jobs must be a positive integer" >&2; exit 2; }
  STORE=$(outside "$3")
  LINK=$(outside "$5" nofollow)
  mkdir -p "$STORE" "$(dirname "$LINK")"
  build_tools
  staging=$(mktemp -d "$STORE/.staging.XXXXXX")
  trap 'rm -rf "$staging"' EXIT
  prepare_inputs "$staging"
  key=$(lift_identity | shasum -a 256 | cut -c1-16)
  lift=$(store_select "$STORE" "$key" "$LINK")
  rm -rf "$staging"
  trap - EXIT
  export BMVI_LIFT_STORE="$STORE" BMVI_LIFT_LINK="$LINK" BMVI_LIFT_KEY="$key"
  exec "$0" "$GAME" "$lift" "$JOBS"
fi

[[ $# -le 3 ]] || usage
JOBS=${3:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8)}
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "jobs must be a positive integer" >&2; exit 2; }
LIFT=$(outside "$2")
mkdir -p "$LIFT"

# Hold the lock from input preparation to the last successful link.
if [[ ${BMVI_LIFT_LOCKED:-} != "$LIFT" ]]; then
  exec /usr/bin/lockf -k "$LIFT/.lock" env BMVI_LIFT_LOCKED="$LIFT" "$0" "$GAME" "$LIFT" "$JOBS"
fi

build_tools
log() { echo "$(date +%H:%M:%S) $*"; }
mkdir -p "$LIFT/rt" "$LIFT/input"
runtime="$ROOT/crates/baremetal-recomp/src"
prepare_inputs "$LIFT"
stamp=$(mktemp "$LIFT/.inputs.XXXXXX")
trap 'rm -f "$stamp"' EXIT
{
  if [[ -n ${BMVI_LIFT_KEY:-} ]]; then
    # Store mode: the stamp is the identity, so checkouts sharing this lift agree on it.
    lift_identity > "$stamp.identity"
    [[ $(shasum -a 256 < "$stamp.identity" | cut -c1-16) == "$BMVI_LIFT_KEY" ]] ||
      { rm -f "$stamp.identity"; echo "The lift's inputs changed while it was being chosen; run it again." >&2; exit 1; }
    cat "$stamp.identity"
    rm -f "$stamp.identity"
  else
    printf '%s\n' "$compiler_key"
    shasum -a 256 "$ROOT/tools/macos/lift-all.sh" "$RECOMP" "$runtime/rt_host.c" "$runtime/rt_fma.c" "$runtime/rt_unit.c" "${inputs[@]}" ${known_files[@]+"${known_files[@]}"}
  fi
  if [[ -f "$LIFT/runtime-seeds.txt" ]]; then
    awk 'NF >= 2 { print $1, $2 }' "$LIFT/runtime-seeds.txt" | sort -u
  fi
} > "$stamp"
complete=true
for stem in rt "${stems[@]}"; do
  [[ -s "$LIFT/$stem/lib$stem.dylib" ]] || complete=false
done
if $complete && cmp -s "$stamp" "$LIFT/.inputs"; then
  log "lift is current"
  if [[ -n ${BMVI_LIFT_KEY:-} ]]; then store_finish; fi
  exit 0
fi
# An interrupted attempt must not leave a valid stamp for partially replaced libraries.
rm -f "$LIFT/.inputs"

for i in "${!inputs[@]}"; do
  pe=${inputs[i]}
  stem=${stems[i]}
  dir="$LIFT/$stem"
  mkdir -p "$dir"
  args=()
  if [[ -f "$LIFT/runtime-seeds.txt" ]]; then
    awk -v stem="$stem" '$1 == stem { print $2 }' "$LIFT/runtime-seeds.txt" | sort -u > "$dir/seeds.txt"
    args+=("$dir/seeds.txt")
  fi
  if [[ $pe == "$LIFT/input/"* ]]; then args+=(--known "$pe.known"); fi
  log "lift $stem"
  "$RECOMP" lift-split "$pe" "$dir" 2000 ${args[@]+"${args[@]}"} > "$dir/lift.log" 2>&1     || { log "lift FAILED $stem (see $dir/lift.log)"; exit 1; }
  # Only the shared runtime defines rt_host.c.
  rm -f "$dir/rt_host.c"
done

log "runtime"
cp "$runtime/rt_host.c" "$LIFT/rt/rt_host.c"
cp "$runtime/rt_fma.c" "$LIFT/rt/rt_fma.c"
cp "$LIFT/${stems[0]}/rt.h" "$LIFT/rt/rt.h"
clang "${CFLAGS[@]}" -DRT_MULTI -dynamiclib "$LIFT/rt/rt_host.c" "$LIFT/rt/rt_fma.c" -o "$LIFT/rt/librt.dylib"

log "compile with $JOBS jobs"
export CF="${CFLAGS[*]}"
# A changed compiler invalidates the objects, including after an interrupted
# rebuild. Earlier lifts without a compiler stamp also need this one-time rebuild.
reuse=false
if [[ -f "$LIFT/.compiler" && $(cat "$LIFT/.compiler") == "$compiler_key" ]]; then reuse=true; fi
if ! $reuse; then rm -f "$LIFT/.compiler"; fi
{
  for i in "${!stems[@]}"; do
    stem=${stems[i]}
    pe=${inputs[i]}
    dir="$LIFT/$stem"
    fixed_stem=0
    if [[ $L7_FIXED_BASE == 1 && $pe == "$LIFT/input/"* ]]; then fixed_stem=1; fi
    for c in "$dir"/tu_*.c "$dir/table.c" "$dir/rt_unit.c"; do
      o=${c%.c}.o
      if ! $reuse || [[ ! -f "$o" || ! "$o" -nt "$c" || ! "$o" -nt "$dir/rt.h" ]]; then
        tag=base
        if [[ $fixed_stem == 1 && $(basename "$c") != rt_unit.c ]]; then tag=fixed; fi
        printf '%s\0%s\0' "$tag" "$c"
      fi
    done
  done
} | xargs -0 -P "$JOBS" -n 2 sh -c '
  [ "$#" -eq 2 ] || exit 0
  tag=$1; src=$2
  set -- $CF
  case "$tag" in
    fixed) set -- "$@" -DRT_FIXED_BASE ;;
  esac
  clang "$@" -I "$(dirname "$src")" -c "$src" -o "${src%.c}.o" ||
    { rm -f "${src%.c}.o"; echo "COMPILE FAILED $src" >&2; exit 255; }
' sh

for stem in "${stems[@]}"; do
  dir="$LIFT/$stem"
  objects=()
  for c in "$dir"/tu_*.c "$dir/table.c" "$dir/rt_unit.c"; do objects+=("${c%.c}.o"); done
  log "link $stem"
  clang -arch arm64 -dynamiclib -Wl,-undefined,dynamic_lookup "${objects[@]}" -o "$dir/lib$stem.dylib"
done
printf '%s\n' "$compiler_key" > "$LIFT/.compiler"
mv -f "$stamp" "$LIFT/.inputs"
if [[ -n ${BMVI_LIFT_KEY:-} ]]; then
  store_finish
  log "done: tools/macos/run-native.sh --lifted $BMVI_LIFT_LINK $GAME"
else
  log "done: tools/macos/run-native.sh --lifted $LIFT $GAME"
fi
