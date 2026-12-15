#!/bin/bash
# Runs the game natively (arm64, on the lifted title) and keeps a log you can attach to a tester report.
# Usage: tools/macos/run-native.sh [--headless] [--seconds N] [--console automatic|series-s|series-x] [--lifted DIR] [--relift] [game folder or .exe]
#        tools/macos/run-native.sh --settings
#   --headless            no window; frames go to an offscreen layer
#   --seconds N, --seconds=N stop the run after N decimal seconds (default: run until you close it)
#   --console MODEL       override the saved console (Automatic lets the runtime choose)
#   --lifted DIR          use the lift in DIR (default: one per game build and baked settings, shared by checkouts)
#   --relift              run tools/macos/lift-all.sh before the run even when a lift exists (incremental)
# Without a lift, the run first lifts the title with tools/macos/lift-all.sh: about 40 minutes, once per game build
# and BAREMETAL_OUTPUT/RENDER_SCALE/UPSCALER/NO_HANG_WATCHDOG/MAX_FRAME_DELTA values, which the lift bakes in.
# Extra BAREMETAL_* variables in your environment are passed through
# (see docs/native-host.md, "Bring-up diagnostics").
set -uo pipefail

if [[ "${1:-}" == --settings ]]; then
  [[ $# -eq 1 ]] || { echo "--settings takes no game path or launch options" >&2; exit 2; }
  exec /bin/bash "$(dirname "$0")/launcher-settings.sh"
fi

initial_directory="$PWD"
launch_args=("$@")
headless=()
seconds=0
console=""
lifted=""
relift=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) headless=(--headless); shift ;;
    --seconds)
      [[ $# -ge 2 ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
      seconds="$2"; shift 2 ;;
    --seconds=*) seconds="${1#--seconds=}"; shift ;;
    --console)
      [[ -n "${2:-}" && "$2" != -* ]] || { echo "--console requires a model" >&2; exit 2; }
      console="$2"; shift 2 ;;
    --console=) echo "--console requires a model" >&2; exit 2 ;;
    --console=*) console="${1#--console=}"; shift ;;
    --lifted)
      [[ -n "${2:-}" && "$2" != -* ]] || { echo "--lifted requires the folder of the lifted title" >&2; exit 2; }
      lifted="$2"
      [[ "$lifted" == /* ]] || lifted="$initial_directory/$lifted"
      shift 2 ;;
    --relift) relift=1; shift ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    *) break ;;
  esac
done
[[ "$seconds" =~ ^[0-9]+$ ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
decimal_seconds=$((10#$seconds))
# Bash silently wraps overflowing integers, which could disable or shorten the timer.
[[ "$seconds" =~ ^0*$decimal_seconds$ ]] || { echo "--seconds exceeds the timer range" >&2; exit 2; }
[[ $# -le 1 ]] || { sed -n 2,14p "$0"; exit 2; }
script_dir=$(cd "$(dirname "$0")" && pwd) || exit 2
source "$script_dir/native-binary.sh"
settings_dir=$(launcher_settings_dir)

target="${1:-}"
if [[ $# -eq 0 ]]; then
  [[ ! -f "$settings_dir/GamePath" ]] || target=$(cat "$settings_dir/GamePath")
  [[ -n "$target" ]] || { echo "Choose a game folder with --settings or pass a game path." >&2; exit 2; }
fi
if [[ -d "$target" ]]; then
  exe=$(find "$target" -maxdepth 1 -iname 'game_*master.exe' | head -1)
  [[ -n "$exe" ]] || { echo "No compatible game executable found in $target"; exit 2; }
else
  exe="$target"
fi
[[ -f "$exe" ]] || { echo "Not a file: $exe"; exit 2; }
# Absolute before moving to the repo root, so a relative game path still works.
exe="$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")"
if [[ -d "$target" ]]; then
  target=$(cd "$target" && pwd) || exit 2
else
  target="$exe"
fi
cd "$script_dir/../.." || exit 2

ram_bytes=$(sysctl -n hw.memsize 2>/dev/null) || ram_bytes=0
[[ "$ram_bytes" =~ ^[0-9]+$ ]] || ram_bytes=0
ram_gb=$((ram_bytes / 1073741824))
if [[ -z "$console" && -f "$settings_dir/Console" ]]; then
  saved_console=$(cat "$settings_dir/Console")
  case "$saved_console" in series-s|series-x) console="$saved_console" ;; esac
fi
console="${console:-automatic}"
forced_console=""
# Match the runtime's explicit Series X policy (#770).
if [[ "$console" == series-x && "${BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY:-0}" != 1 ]] &&
    (( ram_bytes < 24 * 1073741824 )); then
  console=series-s
  forced_console="console=series-s (forced: ${ram_gb} GB)"
  if (( ram_bytes == 0 )); then
    forced_console="console=series-s (forced: physical memory unavailable)"
  fi
fi
bin=$(native_binary) || exit 2
[[ -x "$bin" ]] || { echo "baremetal is not executable at $bin: run tools/macos/native-setup.sh first"; exit 2; }
lift="${lifted:-${BAREMETAL_LIFT_DIR:-}}"
if [[ -z "$lift" ]]; then
  lift=$(default_lift_dir "$exe") || { echo "Cannot hash $exe to find its lift" >&2; exit 2; }
  mkdir -p "$(lift_root)" || exit 1
  # Migration: a new key starts from this checkout's lift of the old layout, cloned (APFS: no
  # copy, the original stays where the launcher reads it). lift-all.sh then relifts the clone for
  # these settings: only what they change is lifted and compiled again.
  legacy=$(checkout_lift_dir "$PWD")
  # The clone drops the old stamp first: lift-all.sh removes it only after its builds, so an
  # interrupted migration would otherwise leave a folder that looks lifted for these settings.
  # perl's rename(2) fails if another run's migration got there first (mv would move into it).
  if [[ ! -e "$lift" && -f "$legacy/.inputs" ]] && clone=$(mktemp -d "$lift.XXXXXX"); then
    if /bin/cp -c -pR "$legacy/." "$clone/" 2>/dev/null && rm -f "$clone/.inputs" "$clone/.settings" &&
        /usr/bin/perl -e 'rename($ARGV[0], $ARGV[1]) or exit 1' "$clone" "$lift"; then
      echo "Starting from this checkout's earlier lift in $legacy"
      relift=1
    else
      rm -rf "$clone"
    fi
  fi
fi
# lift-all.sh writes .inputs last, after every image linked.
if (( relift )) || [[ ! -f "$lift/.inputs" ]]; then
  # .compiler: objects from an earlier lift (or a migrated one) are there to reuse.
  if [[ -f "$lift/.inputs" || -f "$lift/.compiler" ]]; then
    echo "Updating the lifted title in $lift"
  else
    echo "Lifting the title for the arm64 host into $lift"
    echo "This takes about 40 minutes, once per game build. Later runs reuse the lift."
  fi
  nice -n 15 /bin/bash tools/macos/lift-all.sh "$(dirname "$exe")" "$lift" ||
    { echo "The lift failed: see the output above. Run again to continue (the lift is incremental)." >&2; exit 1; }
fi
export BAREMETAL_LIFT_DIR="$lift"
# The lift bakes these switches in; a run that asks for others runs slower or looks wrong (#7).
# Only a folder chosen with --lifted or BAREMETAL_LIFT_DIR can differ: the default is keyed by them.
# A warning, not a refusal: the launcher runs its quality presets on its own lift folder.
lift_warning=""
if [[ ! -f "$lift/.settings" ]]; then
  lift_warning="the lift in $lift does not record its baked settings (lifted before they were recorded). Run with --relift to check and record them."
elif [[ $(cat "$lift/.settings") != "$(lift_settings)" ]]; then
  lift_warning="the lift in $lift was made with $(paste -sd' ' "$lift/.settings"), but this run asks for $(lift_settings | paste -sd' ' -). It runs slower or looks wrong: run with --relift to lift it again for these settings, or use the same settings."
fi
[[ -z "$lift_warning" ]] || echo "Warning: $lift_warning" >&2
app_bin=$(stage_native_bundle "$bin") || { echo "Failed to stage Game Mode bundle for $bin" >&2; exit 1; }

mkdir -p runs || exit 1
run_dir=$(mktemp -d "runs/$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
log="$run_dir/baremetal.log"
# Persist an explicit valid launch path. Reading the saved path never rewrites it.
if [[ $# -eq 1 ]]; then
  remember_game_path "$target" || echo "Could not remember the game path." >&2
fi
{
  echo "# $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), ${ram_gb} GB, console=${console}"
  [[ -z "$forced_console" ]] || echo "# $forced_console"
  echo "# commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "# arm64, lifted title in $lift"
  [[ -z "$lift_warning" ]] || echo "# warning: $lift_warning"
} > "$log"

# Native loads can outlast the console watchdog; an explicit 0 keeps it enabled.
export BAREMETAL_NO_HANG_WATCHDOG="${BAREMETAL_NO_HANG_WATCHDOG:-1}"
export BAREMETAL_GUESS_GRAPHICS="${BAREMETAL_GUESS_GRAPHICS:-1}"
# Press Enter (the pad's A) every 2 s from 4 s to 80 s unless BAREMETAL_KEYS is set.
if [[ -z "${BAREMETAL_KEYS+x}" ]]; then
  export BAREMETAL_KEYS="$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)"
fi
export BAREMETAL_SETTINGS_SCRIPT="$PWD/tools/macos/launcher-settings.sh"
export BAREMETAL_SETTINGS_BINARY="$bin"
export BAREMETAL_SETTINGS_ICON_PATH="$settings_dir/AppIcon.icns"
export BAREMETAL_SETTINGS_HUD_PATH="$settings_dir/StatsHUD"
export BAREMETAL_SETTINGS_WINDOW_FRAME_PATH="$settings_dir/RememberWindowFrame"
export BAREMETAL_SETTINGS_RESTART_PATH="$PWD/$run_dir/restart-requested"
export BAREMETAL_SETTINGS_WINDOW_MODE=windowed
if [[ -z "${headless[0]:-}" && -f "$settings_dir/WindowMode" &&
      $(cat "$settings_dir/WindowMode") == fullscreen ]]; then
  export BAREMETAL_SETTINGS_WINDOW_MODE=fullscreen
fi
echo "Running $exe (console=$console)"
echo "Log: $log"

"$app_bin" run --execute --console "$console" ${headless[@]+"${headless[@]}"} --unimplemented zero "$exe" >> "$log" 2>&1 &
pid=$!
timer=""
if (( decimal_seconds > 0 )); then
  # The marker tells run-summary.sh that the limit, not a crash, ended the run.
  ( sleep "$decimal_seconds" && { echo "# stopped by --seconds" >> "$log"; kill "$pid" 2>/dev/null; } ) &
  timer=$!
fi
# A background job ignores Ctrl-C in a script, so pass it on: stop the game, its
# children (a restarted game) and the timer, or they outlive the script.
stop_timer() {
  [[ -z "$timer" ]] || { pkill -P "$timer" 2>/dev/null; kill "$timer" 2>/dev/null; }
}
trap 'pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null; stop_timer; wait "$pid"; echo; echo "Stopped. Log: $log"; exit 130' INT TERM
wait "$pid"
rc=$?
# For run-summary.sh: a host crash (139) writes no log line of its own.
echo "# exit code $rc" >> "$log"
stop_timer
if [[ "$rc" == 0 && -f "$BAREMETAL_SETTINGS_RESTART_PATH" ]]; then
  cd "$initial_directory" || exit 1
  exec /bin/bash "$script_dir/run-native.sh" ${launch_args[@]+"${launch_args[@]}"}
fi

echo
echo "Exit code $rc. Last lines of the log:"
sed 's/\x1b\[[0-9;]*m//g' "$log" | tail -15 | cut -c1-200
echo
echo "To report: open a Tester report issue and attach $log"
exit "$rc"
