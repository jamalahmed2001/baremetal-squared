#!/bin/bash
# Weekly kill-switch sweep (#56): each default-on seeded switch, turned off with =0 on the reference
# command (README step 3), must still reach the world with 0 hangs and no new errors until #23
# deletes its losing branch. The list is `cargo xtask switches --seeded` (`APPROVED` in
# crates/baremetal-core/src/switches/mod.rs), never a hand-kept one, so a deleted switch drops out.
#
# Usage:
#   tools/macos/killswitch-weekly.sh [options] <game folder>
#   tools/macos/killswitch-weekly.sh --from-logs [--baseline-log FILE] <SWITCH=LOG> [...]
#
# Options:
#   --seconds N          Seconds per headless run (default: 480, as in README step 3)
#   --console MODEL      Console for run-native.sh (default: series-x)
#   --out-dir DIR        Folder outside the repo for the logs and results.tsv
#                        (default: $HOME/.cache/baremetal-killswitch-weekly/<timestamp>)
#   --lock FILE          Run lock (default: /tmp/baremetal-game.lock)
#   --lock-timeout N     Give up on a run after waiting N seconds for the lock (default: wait)
#   --baseline-log FILE  Compare with this log (all defaults on) instead of a fresh baseline run
#   --no-baseline        Skip the baseline run; then every GPU error counts as new
#   --switch NAME        Run only this seeded switch (repeatable; default: all of them)
#   --lifted DIR         Passed on to run-native.sh --lifted DIR
#   --dry-run            Print the queued commands; run nothing
#   --from-logs          Score existing logs (SWITCH=LOG ...); run nothing
#   -h, --help           Show this help
#
# Environment: KILLSWITCH_OUT_DIR (--out-dir default), KILLSWITCH_LOCK (--lock default).
#
# By default one baseline run (all defaults on) goes first; each switch run is compared with it
# through `run-summary.sh --compare`. A row passes when the run reaches the world, has no GPU hang,
# no frame stall (no new 64-frame report in the last 90 s of a run that reached the world), no new
# GPU error, dropped-work kind or refusal cause, and ends by the time limit or with exit code 0.
# median_fps is the median of the 64-frame windows after the first world frame.
#
# Output: a TSV on stdout and in <out-dir>/results.tsv, numbers only, never game data:
#   switch  reached_world  hangs  errors  median_fps  ended  status  commit  date  log
# Exit code: 0 when every row passes, 1 when one fails, 2 on a usage error.
#
# Weekly on the team Mac (~2.5 hours with baseline): tools/macos/killswitch-weekly.sh <game folder>
# Optional crontab (cron's PATH lacks rustup/Homebrew):
#   0 3 * * 0 PATH=$HOME/.cargo/bin:/opt/homebrew/bin:/usr/bin:/bin /path/to/repo/tools/macos/killswitch-weekly.sh <game> >>$HOME/.cache/baremetal-killswitch-weekly.log 2>&1
# Each run queues under `/usr/bin/lockf -k /tmp/baremetal-game.lock nice` and moves logs out of runs/.
set -uo pipefail
export LC_ALL=C

usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; }
die() { echo "killswitch-weekly: $*" >&2; exit 2; }
abs_path() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s/%s\n' "$initial_dir" "$1" ;; esac; }
normalize_switch() { case "$1" in BAREMETAL_*) printf '%s\n' "$1" ;; *) printf 'BAREMETAL_%s\n' "$1" ;; esac; }

initial_dir="$PWD"
script_dir=$(cd "$(dirname "$0")" && pwd) || exit 2
repo_root=$(cd "$script_dir/../.." && pwd) || exit 2
run_native="$script_dir/run-native.sh"
run_summary="$script_dir/run-summary.sh"

seconds=480; console="series-x"; out_dir="${KILLSWITCH_OUT_DIR:-}"; out_dir_explicit=0
lock_file="${KILLSWITCH_LOCK:-/tmp/baremetal-game.lock}"; lock_timeout=""
baseline_log=""; no_baseline=0; lifted=""; dry_run=0; from_logs=0
requested_switches=()

take_val() {
  if [[ "$has_eq" -eq 1 ]]; then val="$eq_val"; shift_n=1
  elif [[ "$#" -ge 2 ]]; then val="$2"; shift_n=2
  else die "$opt needs a value"; fi
}

while [[ $# -gt 0 ]]; do
  opt="$1"; has_eq=0
  if [[ "$opt" == --*=* ]]; then eq_val="${opt#*=}"; opt="${opt%%=*}"; has_eq=1; fi
  case "$opt" in
    --seconds) take_val "$@"; seconds="$val"; shift "$shift_n" ;;
    --console) take_val "$@"; [[ -n "$val" && "$val" != -* ]] || die "--console needs a model"; console="$val"; shift "$shift_n" ;;
    --out-dir) take_val "$@"; [[ -n "$val" ]] || die "--out-dir needs a path"; out_dir="$val"; out_dir_explicit=1; shift "$shift_n" ;;
    --lock) take_val "$@"; [[ -n "$val" ]] || die "--lock needs a path"; lock_file="$val"; shift "$shift_n" ;;
    --lock-timeout) take_val "$@"; lock_timeout="$val"; shift "$shift_n" ;;
    --baseline-log) take_val "$@"; [[ -n "$val" ]] || die "--baseline-log needs a path"; baseline_log="$val"; shift "$shift_n" ;;
    --switch) take_val "$@"; [[ -n "$val" ]] || die "--switch needs a name"; requested_switches+=("$(normalize_switch "$val")"); shift "$shift_n" ;;
    --lifted) take_val "$@"; [[ -n "$val" ]] || die "--lifted needs a path"; lifted="$val"; shift "$shift_n" ;;
    --no-baseline) [[ "$has_eq" -eq 0 ]] || die "--no-baseline takes no value"; no_baseline=1; shift ;;
    --dry-run) [[ "$has_eq" -eq 0 ]] || die "--dry-run takes no value"; dry_run=1; shift ;;
    --from-logs) [[ "$has_eq" -eq 0 ]] || die "--from-logs takes no value"; from_logs=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    -*) die "unknown option: $1" ;;
    *) break ;;
  esac
done

if ! [[ "$seconds" =~ ^[0-9]+$ ]] || (( 10#$seconds <= 0 )); then die "--seconds must be a positive integer"; fi
if [[ -n "$lock_timeout" ]] && { ! [[ "$lock_timeout" =~ ^[0-9]+$ ]] || (( 10#$lock_timeout <= 0 )); }; then
  die "--lock-timeout must be a positive integer"
fi
if [[ -n "$baseline_log" && "$no_baseline" -eq 1 ]]; then die "--baseline-log and --no-baseline conflict"; fi
if [[ "$from_logs" -eq 1 && "$dry_run" -eq 1 ]]; then die "--from-logs and --dry-run conflict"; fi
# A fresh baseline run goes first unless a baseline log is given, it is turned off, or nothing runs.
with_baseline=0
if [[ -z "$baseline_log" && "$no_baseline" -eq 0 && "$from_logs" -eq 0 ]]; then with_baseline=1; fi

if [[ -n "$baseline_log" ]]; then
  baseline_log=$(abs_path "$baseline_log")
  [[ -f "$baseline_log" ]] || die "baseline log not found: $baseline_log"
fi
if [[ -n "$lifted" ]]; then lifted=$(abs_path "$lifted"); fi
lock_file=$(abs_path "$lock_file")

ensure_outside_repo() {
  local target="$1" probe="$1" real_probe real_repo
  while [[ ! -d "$probe" && "$probe" != "/" && "$probe" != "." ]]; do probe=$(dirname "$probe"); done
  [[ -d "$probe" ]] || return 0
  real_probe=$(cd "$probe" && pwd -P) || die "cannot resolve path: $target"
  real_repo=$(cd "$repo_root" && pwd -P) || die "cannot resolve repo root: $repo_root"
  case "$real_probe" in
    "$real_repo"|"$real_repo"/*) die "--out-dir must be outside the repository ($real_repo)" ;;
  esac
}

# The pinned toolchain first on PATH, as lift-all.sh does: Homebrew's rustc breaks the build.
setup_rust_toolchain() {
  local sysroot
  command -v rustup >/dev/null 2>&1 || export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:/opt/homebrew/opt/rustup/bin:$PATH"
  sysroot=$(rustup run 1.98.1 rustc --print sysroot 2>/dev/null) ||
    die "rustup toolchain 1.98.1 not found: run tools/macos/native-setup.sh"
  export PATH="$sysroot/bin:$PATH"
}

seeded_switches=()
load_seeded_switches() {
  local raw line
  setup_rust_toolchain
  command -v cargo >/dev/null 2>&1 || die "cargo not found on PATH (install rustup)"
  raw=$(cd "$repo_root" && CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}" nice cargo xtask switches --seeded) ||
    die "cargo xtask switches --seeded failed"
  seeded_switches=()
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    [[ "$line" =~ ^BAREMETAL_[A-Z0-9_]+$ ]] || die "unexpected switch name from xtask: $line"
    seeded_switches+=("$line")
  done <<< "$raw"
  [[ ${#seeded_switches[@]} -gt 0 ]] || die "cargo xtask switches --seeded returned no switches"
}

run_date=$(date -u +%Y-%m-%dT%H:%M:%SZ)
repo_commit=$(git -C "$repo_root" rev-parse --short HEAD 2>/dev/null || echo "unknown")
results_file=""
failures=0

emit_line() {
  printf '%s\n' "$1"
  if [[ -n "$results_file" ]]; then printf '%s\n' "$1" >> "$results_file"; fi
}
emit_header() { emit_line "$(printf 'switch\treached_world\thangs\terrors\tmedian_fps\tended\tstatus\tcommit\tdate\tlog')"; }

# Score one log with tools/macos/run-summary.sh and emit one TSV row.
# Args: <switch_name> <log_file> <log_label> <run_rc>
score_log() {
  local sw="$1" log_file="$2" log_label="$3" run_rc="$4"
  local cmp_before has_baseline cmp parsed row_commit world_frame fps_median hangs errors ended
  local esc wf reached_world world_fps stalled median_fps status row

  if [[ -z "$log_file" || ! -f "$log_file" ]]; then
    if [[ "$run_rc" -eq 75 ]]; then ended="lock timeout"; else ended="no log (exit ${run_rc})"; fi
    failures=$((failures + 1))
    row=$(printf '%s\tno\t0\t1\t-\t%s\tFAIL\t%s\t%s\t%s' "$sw" "$ended" "$repo_commit" "$run_date" "$log_label")
    emit_line "$row"; return 0
  fi

  if [[ -n "$baseline_log" ]]; then cmp_before="$baseline_log"; has_baseline=1
  else cmp_before="$log_file"; has_baseline=0; fi

  if ! cmp=$("$run_summary" --compare "$cmp_before" "$log_file"); then
    failures=$((failures + 1))
    row=$(printf '%s\tno\t0\t1\t-\trun-summary failed\tFAIL\t%s\t%s\t%s' "$sw" "$repo_commit" "$run_date" "$log_label")
    emit_line "$row"; return 0
  fi

  parsed=$(printf '%s\n' "$cmp" | awk -v has_baseline="$has_baseline" '
    function trim(s) { sub(/^ +/, "", s); sub(/ +$/, "", s); return s }
    /^metric  +before  +after  +change$/ { in_t = 1; b_end = index($0, "before") + 5; a_end = index($0, "after") + 4; next }
    in_t && /^$/ { in_t = 0; next }
    in_t && /^-+$/ { next }
    in_t {
      if (substr($0, 1, 8) == "commit  ") commit = $(NF - 1)
      else if (substr($0, 1, 19) == "first world frame  ") world_frame = $(NF - 1)
      else if (substr($0, 1, 12) == "fps median  ") fps_median = $(NF - 1)
      else if ($0 ~ /^GPU errors: /) {
        b = $(NF - 2) + 0; a = $(NF - 1) + 0
        if ($0 ~ /^GPU errors: Hang  /) hangs += a
        else if (has_baseline) { if (a > b) gpu_errors += (a - b) }
        else gpu_errors += a
      } else if ($0 ~ /^dropped: / && has_baseline) {
        if (($(NF - 2) + 0) == 0 && ($(NF - 1) + 0) > 0) new_drops++
      } else if (substr($0, 1, 7) == "ended  ") {
        ended = (b_end > 0 && a_end > b_end + 2) ? trim(substr($0, b_end + 3, a_end - b_end - 2)) : $(NF - 1)
      }
      next
    }
    /^-- refusals by cause/ { in_ref = 1; next }
    in_ref && has_baseline && $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ && ($1 + 0) == 0 && ($2 + 0) > 0 && $4 == "new" { new_ref++ }
    END {
      gsub(/\t/, " ", ended)
      bad_exit = (ended != "time limit" && ended != "exit code 0") ? 1 : 0
      errors = gpu_errors + new_drops + new_ref + bad_exit
      printf "%s\t%s\t%s\t%d\t%d\t%s\n", (commit == "" ? "-" : commit), (world_frame == "" ? "-" : world_frame),
        (fps_median == "" ? "-" : fps_median), hangs + 0, errors + 0, (ended == "" ? "-" : ended)
    }')
  IFS=$'\t' read -r row_commit world_frame fps_median hangs errors ended <<< "$parsed"
  if [[ "$row_commit" == "-" ]]; then row_commit="$repo_commit"; fi

  wf=""
  if [[ "$world_frame" =~ ^[0-9]+$ ]]; then
    wf="$world_frame"
  else
    # Fallback matching bench.sh: first 64-frame report whose draw count jumps by >= 1000.
    esc=$(printf '\033')
    wf=$(sed "s/${esc}\\[[0-9;]*m//g" "$log_file" | awk '
      /native draws so far/ && match($0, / recorded=[0-9]+/) {
        r = substr($0, RSTART + 10, RLENGTH - 10) + 0
        if (r - p >= 1000 && match($0, /frame=[0-9]+/)) { print substr($0, RSTART + 6, RLENGTH - 6); exit }
        p = r
      }')
  fi

  if [[ -n "$wf" ]]; then
    reached_world="yes"
    # The fps windows after the world frame, and whether the reports stop over 90 s before the end
    # (a freeze the GPU error lines miss). The end is the log span, or --seconds when longer.
    read -r world_fps stalled <<< "$("$run_summary" "$log_file" | awk -v wf="$wf" -v run_s="$run_s" '
      /^lines [0-9]+, log span / { span = $5 + 0 }
      /^  first world frame:/ && match($0, /\+[0-9.]+s/) {
        t = substr($0, RSTART + 1, RLENGTH - 2) + 0
        if (!has_t || t > last) { last = t; has_t = 1 }
      }
      /^  frame .* fps$/ {
        if (match($0, /\+ *[0-9.]+s/)) { t = substr($0, RSTART + 1, RLENGTH - 2); gsub(/ /, "", t); if (!has_t || t + 0 > last) { last = t + 0; has_t = 1 } }
        if ($2 + 0 >= wf) v[++n] = $(NF - 1) + 0
      }
      END {
        m = "-"
        for (i = 2; i <= n; i++) { x = v[i]; for (j = i - 1; j >= 1 && v[j] > x; j--) v[j + 1] = v[j]; v[j + 1] = x }
        if (n) m = sprintf("%.1f", (v[int((n + 1) / 2)] + v[int(n / 2) + 1]) / 2)
        if (!has_t) last = span
        printf "%s %d\n", m, ((run_s > span ? run_s : span) - last > 90)
      }')"
    median_fps="$world_fps"; [[ "$median_fps" != "-" ]] || median_fps="$fps_median"
    if [[ "$stalled" == 1 && "$ended" == "time limit" ]]; then hangs=$((hangs + 1)); ended="time limit, frames stopped"; fi
  else
    reached_world="no"; median_fps="-"
  fi

  if [[ "$reached_world" == "yes" && "$hangs" -eq 0 && "$errors" -eq 0 ]]; then status="PASS"
  else status="FAIL"; failures=$((failures + 1)); fi
  row=$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
    "$sw" "$reached_world" "$hangs" "$errors" "$median_fps" "$ended" "$status" "$row_commit" "$run_date" "$log_label")
  emit_line "$row"
}

run_s="$seconds"
if [[ "$from_logs" -eq 1 ]]; then
  [[ $# -ge 1 ]] || die "--from-logs requires at least one SWITCH=LOG argument"
  run_s=0 # the run length is unknown: the frame-stall check uses the log span
  if [[ "$out_dir_explicit" -eq 1 ]]; then
    out_dir=$(abs_path "$out_dir"); ensure_outside_repo "$out_dir"
    mkdir -p "$out_dir" || exit 1
    results_file="$out_dir/results.tsv"; : > "$results_file"
  fi
  emit_header
  for spec in "$@"; do
    [[ "$spec" == *=* ]] || die "expected SWITCH=LOG, got: $spec"
    [[ -n "${spec%%=*}" ]] || die "empty switch name in: $spec"
    sw=$(normalize_switch "${spec%%=*}"); log_path=$(abs_path "${spec#*=}")
    score_log "$sw" "$log_path" "$(basename "$log_path")" 0
  done
  if [[ "$failures" -eq 0 ]]; then exit 0; else exit 1; fi
fi

[[ $# -eq 1 ]] || die "usage: $0 [options] <game folder>"
game_path=$(abs_path "$1")
if [[ "$dry_run" -eq 0 ]]; then [[ -e "$game_path" ]] || die "game path not found: $game_path"; fi

# Always read the registry: --switch must name a seeded switch, and the others are unset in each run.
load_seeded_switches
switches=("${seeded_switches[@]}")
if [[ ${#requested_switches[@]} -gt 0 ]]; then
  for sw in "${requested_switches[@]}"; do
    [[ " ${seeded_switches[*]} " == *" $sw "* ]] || die "$sw is not a seeded switch (cargo xtask switches --seeded)"
  done
  switches=("${requested_switches[@]}")
fi

if [[ -z "$out_dir" ]]; then out_dir="$HOME/.cache/baremetal-killswitch-weekly/$(date +%Y%m%d-%H%M%S)"
else out_dir=$(abs_path "$out_dir"); fi
ensure_outside_repo "$out_dir"

build_run_cmd() {
  local target_sw="$1" other
  cmd=(/usr/bin/lockf -k)
  if [[ -n "$lock_timeout" ]]; then cmd+=(-t "$lock_timeout"); fi
  cmd+=("$lock_file" nice /usr/bin/env)
  # Unset the other seeded switches: a value left in the shell must not change the run.
  for other in "${seeded_switches[@]}"; do
    if [[ "$other" != "$target_sw" ]]; then cmd+=(-u "$other"); fi
  done
  # Reference command switches (README step 3).
  cmd+=(
    "BAREMETAL_CONSOLE_PIPELINES=0" "BAREMETAL_METAL_RESIDENCY_SETS=1"
    "BAREMETAL_TEXTURE_DROP_TOP_MIP=0" "BAREMETAL_OUTPUT=1920x1080"
    "BAREMETAL_RENDER_SCALE=0.6667" "BAREMETAL_UPSCALER=6"
  )
  if [[ -n "$target_sw" ]]; then cmd+=("${target_sw}=0"); fi
  cmd+=("$run_native" --headless --console "$console" --seconds "$seconds")
  if [[ -n "$lifted" ]]; then cmd+=(--lifted "$lifted"); fi
  cmd+=("$game_path")
}

print_cmd() {
  local arg
  printf '+ %q' "${cmd[0]}"
  for arg in "${cmd[@]:1}"; do printf ' %q' "$arg"; done
  printf '\n'
}

if [[ "$dry_run" -eq 1 ]]; then
  echo "# out_dir=$out_dir"
  echo "# lock=$lock_file"
  if [[ "$with_baseline" -eq 1 ]]; then build_run_cmd ""; print_cmd; fi
  for sw in "${switches[@]}"; do build_run_cmd "$sw"; print_cmd; done
  exit 0
fi

mkdir -p "$out_dir" || exit 1
results_file="$out_dir/results.tsv"; : > "$results_file"
echo "# killswitch-weekly: out_dir=$out_dir switches=${#switches[@]} seconds=$seconds console=$console" >&2

# Queue one run, move its log out of runs/ into $out_dir/<label>.log, and set last_log/last_rc.
queue_one_run() {
  local target_sw="$1" label="$2"
  local runner_log="$out_dir/${label}.runner.log" dst_log="$out_dir/${label}.log"
  local rel_log src_log src_dir
  last_log=""; last_rc=0
  build_run_cmd "$target_sw"
  "${cmd[@]}" >"$runner_log" 2>&1
  last_rc=$?
  rel_log=$(sed -n 's/^Log: //p' "$runner_log" | tail -1)
  if [[ -n "$rel_log" ]]; then
    case "$rel_log" in /*) src_log="$rel_log" ;; *) src_log="$repo_root/$rel_log" ;; esac
    if [[ -f "$src_log" ]]; then
      if mv "$src_log" "$dst_log"; then
        last_log="$dst_log"
        src_dir=$(dirname "$src_log")
        case "$src_dir" in "$repo_root/runs/"*) rmdir "$src_dir" 2>/dev/null || true ;; esac
      else last_log="$src_log"; fi
    fi
  fi
}

# run-native.sh stops the game cleanly on Ctrl-C; then stop the sweep too instead of starting the next run.
trap 'echo "killswitch-weekly: interrupted; results so far in $results_file" >&2; exit 130' INT TERM
emit_header
if [[ "$with_baseline" -eq 1 ]]; then
  echo "# running baseline (all defaults on)..." >&2
  queue_one_run "" "BASELINE"
  baseline_log=""
  score_log "BASELINE" "$last_log" "BASELINE.log" "$last_rc"
  if [[ -n "$last_log" && -f "$last_log" ]]; then baseline_log="$last_log"
  else echo "killswitch-weekly: baseline run left no log (exit $last_rc); continuing without baseline diff" >&2; fi
fi

for sw in "${switches[@]}"; do
  echo "# running ${sw}=0..." >&2
  queue_one_run "$sw" "$sw"
  score_log "$sw" "$last_log" "${sw}.log" "$last_rc"
done

echo "# results written to $results_file" >&2
if [[ "$failures" -eq 0 ]]; then exit 0; else exit 1; fi
