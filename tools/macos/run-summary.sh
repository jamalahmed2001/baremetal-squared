#!/usr/bin/env bash
# Summarise a run log: fps, shader work, dropped work, audio, GPU errors, how it ended.
# Usage: run-summary.sh [runs/<date>/baremetal.log]   (default: newest log under runs/)
#        run-summary.sh --compare <before.log> <after.log>   (a before/after table for an issue)
#        run-summary.sh --kv <log>   (the --compare rows of one log, tab-separated: kind, key, value)
#        run-summary.sh --self-test
set -u
export LC_ALL=C

summarise() {
  # The logger colours every line even into a file, and macOS's sed has no `\x1b` escape (it
  # matches a literal "x1b"), so the escape is built here: the timestamp-driven parts below read
  # nothing otherwise.
  esc=$(printf '\033')
  sed "s/${esc}\\[[0-9;]*m//g" "$1" | awk -v file="$1" -v mode="${2:-summary}" '
function secs(ts,   h) { # ISO time of day to seconds; wraps at midnight
  h = substr(ts, 12, 2) * 3600 + substr(ts, 15, 2) * 60 + substr(ts, 18, 9)
  if (h < lastsec - 43200) day++
  lastsec = h
  return h + day * 86400
}
function norm(s) {
  gsub(/0x[0-9a-fA-F]+/, "H", s); gsub(/[0-9a-f]{12,}/, "H", s); gsub(/[0-9]+/, "N", s)
  return substr(s, 1, 150)
}
function tomsec(v,   n) {
  n = v + 0
  if (v ~ /us$/) return n / 1000
  if (v ~ /ms$/ || v !~ /[0-9]s$/) return n
  return n * 1000
}
function kvnum(s, k,   p) {
  p = " " k "=[0-9]+"
  if (match(" " s, p)) return substr(" " s, RSTART + length(k) + 2, RLENGTH - length(k) - 2) + 0
  return 0
}
BEGIN {
  ab_terms = split("wall lock_held lock_wait timer_pump sync_probe sync_prepare safe_read mirror prep execute build enc_compute enc_render present sync_upload copy_back gpu_span", ab_keys)
  ab_unions = split("union_wall cpu_union gpu_union cpu_gpu_overlap", ab_union_keys)
  fw_terms = split("wall hold_sync pump prep_remirror", fw_keys)
}
function fw_stat(key, q,   a, i) { # median (q = 50) or nearest-rank percentile q of a world frame-time term
  for (i = 1; i <= fw_n; i++) a[i] = fw[key, i]
  if (fw_n > 1) ab_sort(a, 1, fw_n)
  return sprintf("%.1f", q == 50 ? ab_median(a, fw_n) : a[int((q * fw_n + 99) / 100)])
}
function ab_value(line, key,   re) {
  re = " " key "=[0-9]+([.][0-9]+)?"
  if (match(line, re)) return substr(line, RSTART + length(key) + 2, RLENGTH - length(key) - 2) + 0
  return ""
}
function ab_sort(a, lo, hi,   i, j, pivot, tmp) {
  i = lo; j = hi; pivot = a[int((lo + hi) / 2)]
  while (i <= j) {
    while (a[i] < pivot) i++
    while (a[j] > pivot) j--
    if (i <= j) {
      tmp = a[i]; a[i++] = a[j]; a[j--] = tmp
    }
  }
  if (lo < j) ab_sort(a, lo, j)
  if (i < hi) ab_sort(a, i, hi)
}
function ab_values(p, key, a,   j, n) {
  n = ab_n[p, key]
  for (j = 1; j <= n; j++) a[j] = ab_data[p, key, j]
  if (n > 1) ab_sort(a, 1, n)
  return n
}
function ab_median(a, n) {
  return (a[int((n + 1) / 2)] + a[int(n / 2) + 1]) / 2
}
function ab_report(   p, i, n, key, a, median, p5, k, windows) {
  if (!ab_phases) return
  print "-- A/B phases (first 5s excluded from each phase)"
  for (i = 1; i <= ab_phases; i++) {
    p = ab_order[i]
    n = ab_n[p, "wall"]
    printf "  phase %d: %s\n", p, (ab_label[p] == "" ? "(switch set missing)" : ab_label[p])
    if (!n) { print "    no settled frames"; continue }
    for (k = 1; k <= ab_terms; k++) {
      key = ab_keys[k]
      n = ab_values(p, key, a)
      if (!n) continue
      median = ab_median(a, n)
      if (key == "wall") {
        # Nearest-rank fifth percentile of per-frame FPS, the inverse of sorted wall times.
        p5 = 1000 / a[n - int((n + 19) / 20) + 1]
        printf "    %d frames, measured wall %.3fs, median frame %.2fms, median FPS %.2f, p5 FPS %.2f, presents/s %.2f\n", n, ab_wall[p] / 1000, median, 1000 / median, p5, 1000 * n / ab_wall[p]
        printf "    median terms (ms):"
      } else {
        printf " %s=%.2f", key, median
      }
    }
    print ""
    if (ab_union_seen[p]) {
      windows = ab_n[p, "union_wall"] + 0
      printf "    complete clock windows %d / %d settled frames (%d incomplete):", windows, ab_n[p, "wall"], ab_union_seen[p] - windows
      for (k = 1; k <= ab_unions; k++) {
        key = ab_union_keys[k]
        n = ab_values(p, key, a)
        if (n) printf " %s=%.2f", key, ab_median(a, n)
      }
      print ""
    }
  }
  print ""
}
{
  ts = ""
  if ($0 ~ /^20[0-9][0-9]-[0-9][0-9]-[0-9][0-9]T/) { ts = $1; t = secs(ts); if (!tset) { t0 = t; tset = 1 } tlast = t; nlines++ }
  line = $0
  if (mode != "kv" && match(line, /ab phase [0-9]+: /)) {
    abp = substr(line, RSTART + 9, RLENGTH - 11) + 0
    if (!(abp in ab_label)) ab_order[++ab_phases] = abp
    ab_label[abp] = substr(line, RSTART + RLENGTH)
  }
  if (mode != "kv" && line ~ /frame time: wall=.* ab_settled=1 /) {
    abp = kvnum(line, "ab_phase")
    abw = ab_value(line, "wall")
    if (abp > 0 && abw > 0) {
      if (!(abp in ab_label)) { ab_order[++ab_phases] = abp; ab_label[abp] = "" }
      ab_wall[abp] += abw
      for (abk = 1; abk <= ab_terms; abk++) {
        abkey = ab_keys[abk]
        abv = ab_value(line, abkey)
        if (abv != "") ab_data[abp, abkey, ++ab_n[abp, abkey]] = abv
      }
    }
  }
  if (mode != "kv" && line ~ /frame time: wall=.* union_settled=1( |$)/) {
    # Clock fields belong to the earlier window, which can be in a different phase.
    abp = kvnum(line, "union_phase")
    if (abp > 0) {
      ab_union_seen[abp]++
      if (kvnum(line, "gpu_union_complete") == 1) {
        for (abk = 1; abk <= ab_unions; abk++) {
          abkey = ab_union_keys[abk]
          abv = ab_value(line, abkey)
          if (abv != "") ab_data[abp, abkey, ++ab_n[abp, abkey]] = abv
        }
      }
    }
  }
  # BAREMETAL_TRACE_FRAME_TIME frames in the world, for the regression gate (tools/macos/gate.sh, #58): from the
  # first frame of 1000 draws or more (menus and loading draw a few dozen; the world thousands) to the end.
  if (line ~ /frame time: wall=/ && (fw_n || kvnum(line, "draws") >= 1000)) {
    fw_n++
    for (k = 1; k <= fw_terms; k++) fw[fw_keys[k], fw_n] = ab_value(line, fw_keys[k]) + 0
  }
  if (match(line, /frame=[0-9]+/)) {
    f = substr(line, RSTART + 6, RLENGTH - 6) + 0
    if (ts != "" && (line ~ /native draws so far/ || line ~ /frame presented/)) {
      if (!(f in ft)) { ft[f] = t; fts[f] = ts }
    }
    if (f > curframe && ts != "") curframe = f
  }
  if (line ~ /baremetal_gpu::pipeline: first bind/) {
    nbind++
    if (match(line, /(took|stall|elapsed|translat[a-z]*)[a-z_]*=[0-9.]+(us|ms|s)?/)) {
      kv = substr(line, RSTART, RLENGTH); sub(/^[^=]*=/, "", kv); ms = tomsec(kv)
      nstall++; tot += ms; stall[nstall] = ms
      desc = ""
      if (match(line, /frame=[0-9]+/)) desc = substr(line, RSTART, RLENGTH)
      if (match(line, /stage="[a-z]+"/)) desc = desc " " substr(line, RSTART, RLENGTH)
      if (match(line, /hash=[0-9a-f]+/)) desc = desc " " substr(line, RSTART, RLENGTH)
      sdesc[nstall] = desc
    }
    if (match(line, /frame=[0-9]+/)) bindf[substr(line, RSTART + 6, RLENGTH - 6) + 0]++
  }
  # Translations of 20 ms or more (shader_cache::native_shader), named by hash and stage (#184).
  if (line ~ /native shader translation ms=/ && line ~ / hit=false([[:space:]]|$)/ && match(line, /ms=[0-9]+/)) {
    ms = substr(line, RSTART + 3, RLENGTH - 3) + 0
    ntr++; trtot += ms; trms[ntr] = ms; desc = ""
    if (match(line, /hash=[0-9a-f]+/)) desc = substr(line, RSTART, RLENGTH)
    if (match(line, /stage=[A-Za-z]+/)) desc = desc " " substr(line, RSTART, RLENGTH)
    if (match(line, /size=[0-9]+/)) desc = desc " " substr(line, RSTART, RLENGTH)
    trdesc[ntr] = desc
  }
  if (line ~ /native draws so far/ && line ~ / mesh_refused_no_pipeline=[0-9]+/) {
    if (match(line, /mesh_refused_no_pipeline=[0-9]+/)) mr_np = substr(line, RSTART + 25, RLENGTH - 25) + 0
    if (match(line, /mesh_refused_over_limit=[0-9]+/)) mr_ol = substr(line, RSTART + 24, RLENGTH - 24) + 0
    if (match(line, /mesh_refused_conversion=[0-9]+/)) mr_cv = substr(line, RSTART + 24, RLENGTH - 24) + 0
    if (match(line, /mesh_drawn=[0-9]+/)) mr_dr = substr(line, RSTART + 11, RLENGTH - 11) + 0
    mr_seen = 1
  }
  # Work dropped or zeroed that no other line counts (#17; BAREMETAL_TRACE_FRAME_TIME): totals for
  # the run, from its last line.
  if (line ~ /dropped or zeroed work so far/) {
    dz_seen = 1
    dz_rect = kvnum(line, "depth_rect_clears"); dz_tex = kvnum(line, "zero_texture_reads")
    dz_ref = kvnum(line, "shaders_refused"); dz_imp = kvnum(line, "unimplemented_zero")
  }
  # BAREMETAL_TRACE_TARGETS: refused mesh dispatches by pipeline, from the
  # "draws dropped" lines of every present (#184), summed over the run.
  if (line ~ /draws dropped \(no host pipeline/ && line ~ / mesh refused / && match(line, /[ ]n=[0-9]+/)) {
    k = substr(line, RSTART + 3, RLENGTH - 3) + 0
    w = line; sub(/.* what="/, "", w); sub(/"$/, "", w); gsub(/\\"/, "", w)
    if (!(w in mpipe)) mpk[++nmp] = w
    mpipe[w] += k
  }
  if (line ~ /no prewarm before the title/) w_off = 1
  # BAREMETAL_TRACE_FRAME_TIME: totals logged once (#2), "<what>: name=value ..."; the last of each.
  if (match(line, /(load time|dstorage totals|run totals): [a-z_]+=[0-9].*/)) {
    ox = substr(line, RSTART, RLENGTH); okind = ox; sub(/: .*/, "", okind)
    if (!(okind in once)) once_k[++nonce] = okind
    once[okind] = ox
  }
  if (line ~ /shaders translated before the title/) {
    w_tr_seen = 1
    w_cont = kvnum(line, "containers"); w_cached = kvnum(line, "cached")
    w_has_cached_refused = line ~ / cached_refused=[0-9]+/
    w_cached_refused = kvnum(line, "cached_refused")
    w_tr = kvnum(line, "translated"); w_ref = kvnum(line, "refused"); w_dmg = kvnum(line, "damaged")
    w_tr_s = kvnum(line, "secs")
  }
  if (line ~ /compute pipelines made before the title; starting it/) {
    w_cp_seen = 1
    w_sh = kvnum(line, "shaders"); w_made = kvnum(line, "made"); w_fail = kvnum(line, "failed")
    w_cp_s = kvnum(line, "secs"); w_tot_s = kvnum(line, "total_secs")
    if (line ~ / conversions_hit=[0-9]+/) {
      w_has_cache = 1
      w_ch = kvnum(line, "conversions_hit"); w_cm = kvnum(line, "conversions_miss")
      w_ah = kvnum(line, "archive_hit"); w_am = kvnum(line, "archive_miss")
    }
  }
  if (line ~ /shaders prewarmed/) {
    if (match(line, /n=[0-9]+/)) pre_n = substr(line, RSTART + 2, RLENGTH - 2) + 0
    if (match(line, /dxil_mb=[0-9]+/)) pre_mb = substr(line, RSTART + 8, RLENGTH - 8) + 0
    if (!pre_seen) { pre_seen = 1; pre_from = t - t0 }
    pre_to = t - t0
  }
  # BAREMETAL_SUBMIT_TIMING=1 (#461): one line per ExecuteCommandLists.
  if (line ~ /submit timing: /) {
    nsub++
    if (match(line, /prep=[0-9.]+ms/)) sub_prep += substr(line, RSTART + 5, RLENGTH - 7) + 0
    if (match(line, /encode_commit=[0-9.]+ms/)) sub_enc += substr(line, RSTART + 14, RLENGTH - 16) + 0
    if (match(line, /total=[0-9.]+ms/)) {
      v = substr(line, RSTART + 6, RLENGTH - 8) + 0
      sub_tot += v
      if (v > sub_max) sub_max = v
    }
  }
  # BAREMETAL_TRACE_UNMAPPED_LEVELS=1 (#458): one line per 64 submissions; keep the last, sans prefix.
  if (line ~ /unmapped levels: /) {
    nunm++
    x = line
    if (ts != "") { sub(/^[^ ]+ +[A-Z]+ +/, "", x) }
    unm_last = x
  }
  # BAREMETAL_TRACE_SILENT=1: per two seconds, "silent: <kind> <program> slot=N class=C n=N [uses=N] first=A"
  # and one "silent: null n=N keys=K" line; summed over the run by key.
  if (line ~ /silent: null n=[0-9]+/) { match(line, /n=[0-9]+/); sil_null += substr(line, RSTART + 2, RLENGTH - 2) }
  else if (line ~ /silent: [a-z-]+ .* slot=[0-9]+ class=[a-z-]+ n=[0-9]+/) {
    x = line; sub(/.*silent: /, "", x)
    k = x; sub(/ n=[0-9]+.*/, "", k)
    match(x, / n=[0-9]+/); sn = substr(x, RSTART + 3, RLENGTH - 3) + 0
    su = 0; if (match(x, / uses=[0-9]+/)) su = substr(x, RSTART + 6, RLENGTH - 6) + 0
    if (k ~ / class=null$/) sil_null += sn # logs from before the null line ranked these
    else {
      if (!(k in siln)) silk[++nsil] = k
      siln[k] += sn; silu[k] += su; sil_tot += sn
    }
  }
  # cpu_watch: other processes kept the host CPU busy (at most one line a minute).
  if (line ~ /host CPU is busy/) {
    ncpu++
    oc = "?"; if (match(line, /other_cores=[0-9.]+/)) oc = substr(line, RSTART + 12, RLENGTH - 12)
    hb = "?"; if (match(line, /host_busy_pct=[0-9]+/)) hb = substr(line, RSTART + 14, RLENGTH - 14)
    if (ncpu <= 8) cpul[ncpu] = sprintf("t=+%.1fs frame~%d other_cores=%s host_busy_pct=%s", t - t0, curframe, oc, hb)
  }
  if (line ~ /title shader refused/) {
    sh = ""; rs = line
    if (match(line, /shader="[^"]*"/)) sh = substr(line, RSTART, RLENGTH)
    sub(/.*reason=/, "", rs); rs = norm(rs)
    if (!((rs SUBSEP sh) in seen)) { seen[rs SUBSEP sh] = 1; refc[rs]++ }
    if (nref == 0) { reff = curframe; reft = t - t0 }
    refl = curframe
    nref++
  }
  if (line ~ /command buffer failed/ || line ~ /out of memory/ || line ~ /OutOfMemory/) {
    kind = "Other"
    if (line ~ /ErrorHang/) kind = "Hang"
    else if (line ~ /ErrorInnocentVictim/) kind = "InnocentVictim"
    else if (line ~ /ErrorTimeout/) kind = "Timeout"
    else if (line ~ /ErrorOutOfMemory|[Oo]ut of memory|OutOfMemory/) kind = "OutOfMemory"
    gk[kind]++
    if (++ngpu <= 12) gl[ngpu] = sprintf("%-14s t=+%.1fs frame~%d", kind, lastt - t0, curframe)
  }
  if (ts != "") lastt = t
  if (line !~ /title shader refused|dropped or zeroed work so far|shaders translated before the title|frame targets|dstorage|BacktraceBreakpad|frame time: wall=|native draws so far/ &&
      line ~ /dropped|refused|not in a mapped pool|not mirrored|out of range|drops work|not implemented|not represent|without shaders|pool_corrupt|work held|pending queue work|held wait was broken|no program/) {
    x = line
    if (ts != "") { sub(/^[^ ]+ +[A-Z]+ +/, "", x) }
    x = norm(x); drop[x]++
  }
  if (line ~ /unhandled exception/) { exc = line; excf = curframe; exct = lastt - t0 }
  # The host fatal-signal line (app::log_fatal_signals, #392): written straight to stderr with no
  # timestamp, before the process dies by the fault. It names what the exit status alone cannot.
  if (line ~ /baremetal: fatal signal / && fatal == "") { fatal = line; fatalf = curframe; fatalt = lastt - t0 }
  if (line ~ /no audio device: sound is mixed and dropped/) {
    naud++
    aerr = line; sub(/.*error=/, "", aerr)
    # norm() without its long-hex rule (an interval expression that some
    # awks read differently): an error name has no long hex runs in it.
    gsub(/0x[0-9a-fA-F]+/, "H", aerr); gsub(/[0-9]+/, "N", aerr)
    if (naud <= 6) aud[naud] = sprintf("output fell back to silence t=+%.1fs frame~%d (%s)", lastt - t0, curframe, aerr)
  }
  if (line ~ /spatial audio stream activated/) nspat++
  if (line ~ /render client released frames in the last second/) nmix++
  if (line ~ /audio DSP connected/) ndsp++
  if (line ~ /audio DSP stream activated/) ndstream++
  if (line ~ /[Ww]atchdog|[Kk]illed|[Tt]erminated|timed out|time limit/ && line !~ /BacktraceBreakpad|GPU Timeout|dstorage|command buffer failed/) {
    if (++nend <= 3) endl[nend] = substr(line, 1, 160)
  }
  # Lines only the --compare table reads (run-native.sh writes the "# " ones).
  if (line ~ /^# commit /) commit = $3
  if (line ~ /^# .*console=/ && console == "") { console = line; sub(/.*console=/, "", console) }
  if (line ~ /^console  /) { console = line; sub(/^console +/, "", console) }
  if (line ~ /^# exit code /) exitcode = $4
  if (line ~ /^# stopped by --seconds/) timedout = 1
  if (line ~ /the world.s first frame/ && world == "" && match(line, /frame=[0-9]+/)) {
    world = substr(line, RSTART + 6, RLENGTH - 6)
    if (ts != "") world_t = sprintf("%.1f", t - t0)
  }
}
function top(arr, n, outn, idx,   i, j, best, bi, used) { # selection sort of arr[1..n] indices by value
  for (i = 1; i <= outn && i <= n; i++) {
    best = -1; bi = 0
    for (j = 1; j <= n; j++) if (!(j in used) && arr[j] > best) { best = arr[j]; bi = j }
    idx[i] = bi; used[bi] = 1
  }
  return i - 1
}
function emit(kind, key, value) { gsub(/\t/, " ", key); printf "%s\t%s\t%s\n", kind, key, value }
function metrics(   i, k, w, nw, v, r, u, kd, d, end) { # the --compare rows, one per line
  emit("row", "commit", commit == "" ? "-" : commit)
  emit("row", "console", console == "" ? "-" : console)
  emit("row", "run length (s)", sprintf("%.1f", tlast - t0))
  emit("row", "last frame", curframe + 0)
  # fps of each 64-frame window: consecutive frame counters, as the summary reads them.
  nw = 0
  for (i = 2; i <= n; i++) if (ft[fr[i]] > ft[fr[i - 1]]) win[++nw] = (fr[i] - fr[i - 1]) / (ft[fr[i]] - ft[fr[i - 1]])
  if (nw) {
    v = win[nw]
    for (i = 2; i <= nw; i++) { w = win[i]; for (k = i - 1; k >= 1 && win[k] > w; k--) win[k + 1] = win[k]; win[k + 1] = w }
    # Median of an even count: the mean of the two middle windows.
    emit("row", "fps median", sprintf("%.1f", (win[int((nw + 1) / 2)] + win[int(nw / 2) + 1]) / 2))
    emit("row", "fps last", sprintf("%.1f", v))
  } else { emit("row", "fps median", "-"); emit("row", "fps last", "-") }
  if (fw_n) {
    emit("row", "world frames (frame time)", fw_n)
    emit("row", "frame ms median", fw_stat("wall", 50))
    emit("row", "frame ms p95", fw_stat("wall", 95))
    emit("row", "hold_sync ms median", fw_stat("hold_sync", 50))
    emit("row", "pump ms median", fw_stat("pump", 50))
    emit("row", "prep_remirror ms median", fw_stat("prep_remirror", 50))
  }
  if (w_tr_seen) emit("row", "warm-up translate (s)", w_tr_s)
  if (w_cp_seen) {
    emit("row", "warm-up compute (s)", w_cp_s)
    emit("row", "warm-up total (s)", w_tot_s)
  }
  emit("row", "first world frame", world == "" ? "-" : world)
  if (world_t != "") emit("row", "first world frame (s)", world_t)
  emit("row", "first binds", nbind + 0)
  emit("row", "prewarm shaders", pre_n + 0)
  emit("row", "prewarm DXIL MB", pre_mb + 0)
  emit("row", "slow translations", ntr + 0)
  emit("row", "slow translation s", sprintf("%.1f", trtot / 1000))
  if (mr_seen) emit("row", "mesh refused (no pipeline)", mr_np + 0)
  if (dz_seen) {
    emit("row", "depth rect clears dropped", dz_rect)
    emit("row", "texture reads assumed zero", dz_tex)
    emit("row", "shader refusals (total)", dz_ref)
    emit("row", "unimplemented imports returned 0", dz_imp)
  }
  if (nsub) {
    emit("row", "submit timing: submissions", nsub)
    emit("row", "submit timing: total ms", sprintf("%.1f", sub_tot))
    emit("row", "submit timing: slowest ms", sprintf("%.1f", sub_max))
  }
  if (nunm) emit("row", "unmapped levels lines", nunm)
  for (i = 1; i <= nonce; i++) {
    ox = once[once_k[i]]; sub(/^[^:]*: /, "", ox)
    onf = split(ox, oparts, " ")
    for (k = 1; k <= onf; k++) { split(oparts[k], opair, "="); emit("row", once_k[i] ": " opair[1], opair[2]) }
  }
  emit("row", "host CPU busy lines", ncpu + 0)
  if (nsil || sil_null) { emit("row", "silent zeros (not null)", sil_tot + 0); emit("row", "silent zeros null", sil_null + 0) }
  u = 0; for (r in refc) { u += refc[r]; emit("cause", r, refc[r]) }
  emit("row", "refused lines", nref + 0)
  emit("row", "refused (unique reason+shader)", u)
  emit("gpu", "Timeout", gk["Timeout"] + 0); emit("gpu", "OutOfMemory", gk["OutOfMemory"] + 0)
  for (kd in gk) if (kd != "Timeout" && kd != "OutOfMemory") emit("gpu", kd, gk[kd])
  for (d in drop) emit("drop", d, drop[d])
  if (exc != "") { end = exc; sub(/.* at /, "", end); sub(/ .*/, "", end); end = "fault at " end }
  else if (fatal != "") { end = fatal; sub(/^baremetal: /, "", end); sub(/ at address /, " at ", end) }
  else if (exitcode == 139) end = "SIGSEGV"
  else if (timedout) end = "time limit"
  else if (nend) end = "watchdog/kill line"
  else if (exitcode != "") end = "exit code " exitcode
  else end = "unknown (no exit line)"
  emit("row", "ended", end)
}
END {
  n = 0; for (f in ft) fr[++n] = f + 0
  for (i = 2; i <= n; i++) { v = fr[i]; for (j = i - 1; j >= 1 && fr[j] > v; j--) fr[j + 1] = fr[j]; fr[j + 1] = v }
  if (mode == "kv") { metrics(); exit }

  printf "== %s\n", file
  printf "lines %d, log span %.1fs, last frame %d\n\n", nlines, tlast - t0, curframe
  ab_report()

  if (w_off || w_tr_seen || w_cp_seen || n >= 1 || world != "") {
    print "-- startup / warm-up"
    if (w_off) print "  prewarm before title:   disabled (BAREMETAL_PREWARM_FIRST=0)"
    if (w_tr_seen) printf "  translate before title: %ds (%d containers: %d cached, %d translated, %d refused, %d damaged)\n", w_tr_s, w_cont, w_cached, w_tr, w_ref, w_dmg
    if (w_has_cached_refused) printf "  cached shader results:  %d translated, %d refused\n", w_cached - w_cached_refused, w_cached_refused
    if (w_cp_seen) {
      if (w_has_cache) printf "  compute before title:   %ds (%d shaders: %d made, %d failed; conversions %d hit / %d miss, archive %d hit / %d miss)\n", w_cp_s, w_sh, w_made, w_fail, w_ch, w_cm, w_ah, w_am
      else printf "  compute before title:   %ds (%d shaders: %d made, %d failed)\n", w_cp_s, w_sh, w_made, w_fail
      printf "  warm-up total:          %ds\n", w_tot_s
    }
    if (n >= 1) printf "  first frame counter:    +%.1fs (frame %d)\n", ft[fr[1]] - t0, fr[1]
    if (world != "") {
      if (world_t != "") printf "  first world frame:      +%ss (frame %s)\n", world_t, world
      else printf "  first world frame:      frame %s\n", world
    }
    print ""
  }

  print "-- frame rate (per frame block)"
  if (n < 2) print "  (fewer than two frame counters)"
  step = (n > 41) ? int(n / 40) + 1 : 1
  pf = 0
  for (i = 1; i <= n; i++) {
    f = fr[i]
    if (i > 1 && i % step != 0 && i != n) continue
    if (pf && ft[f] > ft[pf]) printf "  frame %6d  +%7.1fs  %6.1f fps\n", f, ft[f] - t0, (f - pf) / (ft[f] - ft[pf])
    pf = f
  }
  if (n >= 2) printf "  overall frames %d..%d: %.1f fps\n", fr[1], fr[n], (fr[n] - fr[1]) / (ft[fr[n]] - ft[fr[1]] + 1e-9)
  print ""

  print "-- shader work"
  printf "  first binds: %d\n", nbind
  if (pre_seen) printf "  prewarm: %d shaders, %d MB of DXIL, from t=+%.1fs to t=+%.1fs\n", pre_n, pre_mb, pre_from, pre_to
  if (nstall) {
    printf "  stalls with timing: %d, total %.1f ms; slowest 10:\n", nstall, tot
    k = top(stall, nstall, 10, ix)
    for (i = 1; i <= k; i++) printf "    %9.2f ms  %s\n", stall[ix[i]], sdesc[ix[i]]
  } else {
    print "  no timing fields on first-bind lines in this log; busiest frames by first binds:"
    nb = 0; for (f in bindf) { bf[++nb] = bindf[f]; bk[nb] = f }
    k = top(bf, nb, 5, ix)
    for (i = 1; i <= k; i++) printf "    frame %6d  %d first binds\n", bk[ix[i]], bf[ix[i]]
  }
  nr = 0; for (r in refc) nr++
  printf "  refused shaders: %d lines, unique by reason:\n", nref
  if (nref) printf "  at frame~%d..%d (first t=+%.1fs)\n", reff, refl, reft
  nr = 0; for (r in refc) { rc[++nr] = refc[r]; rk[nr] = r }
  k = top(rc, nr, 12, ix)
  for (i = 1; i <= k; i++) printf "    %5d  %s\n", rc[ix[i]], rk[ix[i]]
  if (ntr) {
    printf "  slow translations (20 ms or more): %d, total %.1f s; slowest 10:\n", ntr, trtot / 1000
    k = top(trms, ntr, 10, ix)
    for (i = 1; i <= k; i++) printf "    %9d ms  %s\n", trms[ix[i]], trdesc[ix[i]]
  }
  if (nsub) printf "\n  submit timing (BAREMETAL_SUBMIT_TIMING): %d submissions, total %.1f ms (prep %.1f ms, encode+commit %.1f ms), slowest %.1f ms\n", nsub, sub_tot, sub_prep, sub_enc, sub_max
  if (nunm) printf "\n  unmapped mip levels (BAREMETAL_TRACE_UNMAPPED_LEVELS): %d lines, last: %s\n", nunm, substr(unm_last, 1, 150)
  print ""

  if (mr_seen) {
    printf "-- mesh refused (last native draws line): no pipeline %d, over limit %d, conversion %d; drawn %d\n", mr_np, mr_ol, mr_cv, mr_dr
    if (nmp) {
      print "  by pipeline (BAREMETAL_TRACE_TARGETS, all presents):"
      for (i = 1; i <= nmp; i++) mpn[i] = mpipe[mpk[i]]
      k = top(mpn, nmp, 10, ix)
      for (i = 1; i <= k; i++) printf "  %6d  %s\n", mpn[ix[i]], substr(mpk[ix[i]], 1, 150)
    } else if (mr_np + mr_ol + mr_cv) print "  (BAREMETAL_TRACE_TARGETS=1 names their pipelines)"
    print ""
  }

  if (dz_seen) printf "-- dropped or zeroed work (last line): depth rect clears %d, texture reads assumed zero %d, shader refusals %d, unimplemented imports returned 0 %d\n\n", dz_rect, dz_tex, dz_ref, dz_imp
  print "-- dropped work / warnings (by template)"
  nd = 0; for (d in drop) { dc[++nd] = drop[d]; dk[nd] = d }
  k = top(dc, nd, 20, ix)
  if (!k) print "  none"
  for (i = 1; i <= k; i++) printf "  %6d  %s\n", dc[ix[i]], dk[ix[i]]
  print ""

  print "-- GPU errors"
  if (!ngpu) print "  none"
  else {
    s = ""; for (kd in gk) s = s " " kd "=" gk[kd]; print " " s
    for (i = 1; i <= ngpu && i <= 12; i++) print "  " gl[i]
    if (ngpu > 12) printf "  ... %d more\n", ngpu - 12
  }
  print ""

  if (nsil || sil_null) {
    printf "-- silent zeros (BAREMETAL_TRACE_SILENT): %d silent, %d keys; null (address 0, often on purpose): %d\n", sil_tot, nsil, sil_null
    for (i = 1; i <= nsil; i++) sc[i] = siln[silk[i]]
    k = top(sc, nsil, 12, ix)
    for (i = 1; i <= k; i++) {
      s = silk[ix[i]]; u = silu[s]
      if (u) printf "  %8d  %s  (%.0f%% of %d uses in its windows)\n", sc[ix[i]], s, 100 * sc[ix[i]] / u, u
      else printf "  %8d  %s\n", sc[ix[i]], s
    }
    print ""
  }

  print "-- host CPU (cpu_watch)"
  if (!ncpu) print "  no \"host CPU is busy\" line"
  else {
    printf "  busy with other work: %d lines (a run measured for speed should have none after its start)\n", ncpu
    for (i = 1; i <= ncpu && i <= 8; i++) print "  " cpul[i]
    if (ncpu > 8) printf "  ... %d more\n", ncpu - 8
  }
  print ""

  print "-- audio"
  if (!naud && !nspat && !nmix && !ndsp) print "  no audio lines"
  else {
    for (i = 1; i <= naud && i <= 6; i++) print "  " aud[i]
    if (naud > 6) printf "  ... %d more\n", naud - 6
    if (!naud) print "  the device kept playing (no fallback to silence)"
    printf "  mixer seconds: %d, spatial stream activations: %d, DSP connects: %d, DSP streams: %d\n", nmix, nspat, ndsp, ndstream
  }
  print ""

  if (nonce) {
    print "-- run totals (BAREMETAL_TRACE_FRAME_TIME)"
    for (i = 1; i <= nonce; i++) print "  " once[once_k[i]]
    print ""
  }

  print "-- how it ended"
  if (exc != "") printf "  %s\n  (at +%.1fs, frame~%d)\n", substr(exc, 1, 120), exct, excf
  if (fatal != "") printf "  %s\n  (at +%.1fs, frame~%d)\n", substr(fatal, 1, 120), fatalt, fatalf
  for (i = 1; i <= nend && i <= 3; i++) print "  " endl[i]
  if (exc == "" && fatal == "" && !nend) print "  no unhandled exception, fatal-signal or watchdog line (killed by --seconds or clean exit)"
  printf "  last frame reached: %d\n\n", curframe
}'
}

# A before/after table of two logs, joined from summarise's key/value rows. Plain text, no colour.
compare() {
  { summarise "$1" kv; echo "--"; summarise "$2" kv; } | awk -F'\t' -v before="$1" -v after="$2" '
function isnum(s) { return s ~ /^-?[0-9]+(\.[0-9]+)?$/ }
function change(b, a,   d) {
  if (!isnum(b) || !isnum(a)) return b == a ? "same" : "changed"
  d = a - b
  if (d == 0) return "0"
  return (b ~ /\./ || a ~ /\./) ? sprintf("%+.1f", d) : sprintf("%+d", d)
}
function get(s, k) { return ((s, k) in val) ? val[s, k] : (substr(k, 1, 3) == "row" ? "-" : 0) }
function absd(k,   d) { d = get(2, k) - get(1, k); return d < 0 ? -d : d }
function bysize(list, n,   i, j, t) { # largest absolute change first, then by name
  for (i = 2; i <= n; i++) {
    t = list[i]
    for (j = i - 1; j >= 1 && (absd(list[j]) < absd(t) || (absd(list[j]) == absd(t) && list[j] > t)); j--) list[j + 1] = list[j]
    list[j + 1] = t
  }
}
function add(label, k) { nt++; c1[nt] = label; c2[nt] = get(1, k); c3[nt] = get(2, k); c4[nt] = change(c2[nt], c3[nt]) }
$0 == "--" { side = 1; next }
{ k = $1 SUBSEP $2; if (!(k in seen)) { seen[k] = 1; order[++no] = k }; val[side + 1, k] = $3 }
END {
  printf "== before: %s\n== after:  %s\n\n", before, after
  nt = 0; c1[0] = "metric"; c2[0] = "before"; c3[0] = "after"; c4[0] = "change"
  for (i = 1; i <= no; i++) {
    split(order[i], p, SUBSEP)
    if (p[1] == "drop") drops[++nd] = order[i]
    else if (p[1] == "cause") causes[++nc] = order[i]
    else if (p[1] == "gpu") add("GPU errors: " p[2], order[i])
    else if (p[2] != "ended") add(p[2], order[i])
  }
  bysize(drops, nd)
  for (i = 1; i <= nd; i++) {
    split(drops[i], p, SUBSEP); sub(/^[a-z0-9_:]+: /, "", p[2]) # the module path, for display only
    add("dropped: " (length(p[2]) > 60 ? substr(p[2], 1, 57) "..." : p[2]), drops[i])
  }
  add("ended", "row" SUBSEP "ended")
  for (i = 0; i <= nt; i++) {
    if (length(c1[i]) > w1) w1 = length(c1[i]); if (length(c2[i]) > w2) w2 = length(c2[i])
    if (length(c3[i]) > w3) w3 = length(c3[i]); if (length(c4[i]) > w4) w4 = length(c4[i])
  }
  fmt = "%-" w1 "s  %" w2 "s  %" w3 "s  %" w4 "s\n"
  for (i = 0; i <= nt; i++) {
    printf fmt, c1[i], c2[i], c3[i], c4[i]
    if (i == 0) { s = sprintf(fmt, "", "", "", ""); gsub(/ /, "-", s); print substr(s, 1, length(s) - 1) }
  }

  print "\n-- refusals by cause (unique reason+shader; code addresses as H)"
  if (!nc) print "  none"
  else printf "  %6s %6s %7s  %-4s  %s\n", "before", "after", "change", "", "reason"
  bysize(causes, nc)
  for (i = 1; i <= nc; i++) {
    b = get(1, causes[i]); a = get(2, causes[i]); split(causes[i], p, SUBSEP)
    printf "  %6s %6s %7s  %-4s  %s\n", b, a, change(b, a), (b == 0 ? "new" : a == 0 ? "gone" : ""), p[2]
  }
}'
}

self_test() {
  local f f2 out cmp ok=1 esc
  f=$(mktemp) || exit 1
  f2=$(mktemp) || exit 1
  # Synthetic log, made up for this test. Its lines wear the colours the logger writes even into a
  # file (`ESC[2m` … `ESC[0m`); without stripping them the timestamps below read as nothing, so
  # this also covers the strip.
  esc=$(printf '\033')
  sed "s/@ESC@/${esc}/g" > "$f" <<'LOG'
# fake header
@ESC@[2m2026-01-01T00:00:00.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal::warm: shaders translated before the title containers=21544 cached=12607 translated=8552 refused=385 damaged=0 secs=180
@ESC@[2m2026-01-01T00:00:00.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal::warm: compute pipelines made before the title; starting it shaders=871 made=864 failed=7 conversions_hit=800 conversions_miss=64 archive_hit=790 archive_miss=74 secs=131 total_secs=311
@ESC@[2m2026-01-01T00:00:00.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::glue: native draws so far frame=64 recorded=1
@ESC@[2m2026-01-01T00:00:02.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::glue: native draws so far frame=128 recorded=1 mesh_drawn=10 mesh_split_drawn=1 mesh_refused_over_limit=2 mesh_refused_conversion=0 mesh_refused_no_pipeline=40
@ESC@[2m2026-01-01T00:00:02.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::dropped_work: dropped or zeroed work so far frame=128 depth_rect_clears=3 zero_texture_reads=17 shaders_refused=300 unimplemented_zero=5
@ESC@[2m2026-01-01T00:00:02.100000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::glue: draws dropped (no host pipeline, or an indirect execution) n=37 what="[\"mesh 6727d4b9c8c84c2f\", \"pixel c1e97a61dd4cb575\"] mesh refused NoPipeline into TargetFormats { color: [Rgba8Unorm], depth: None }"
@ESC@[2m2026-01-01T00:00:02.100000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::glue: draws dropped (no host pipeline, or an indirect execution) n=5 what="[\"vertex aa\", \"pixel bb\"] into TargetFormats { color: [Rgba8Unorm], depth: None }"
@ESC@[2m2026-01-01T00:00:02.200000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::glue: draws dropped (no host pipeline, or an indirect execution) n=3 what="[\"mesh 6727d4b9c8c84c2f\", \"pixel c1e97a61dd4cb575\"] mesh refused NoPipeline into TargetFormats { color: [Rgba8Unorm], depth: None }"
@ESC@[2m2026-01-01T00:00:02.300000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::shader_cache: native shader translation ms=82912 hit=false size=250000 hash=0123456789abcdef stage=Ms
@ESC@[2m2026-01-01T00:00:02.400000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::shader_cache: native shader translation ms=25 hit=false size=1000 hash=fedcba9876543210 stage=refused
@ESC@[2m2026-01-01T00:00:02.500000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::shader_cache: native shader translation ms=99000 hit=true size=1200 hash=1111111111111111 stage=Ps
@ESC@[2m2026-01-01T00:00:02.500000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::capture: the world's first frame frame=120 draws=2048
@ESC@[2m2026-01-01T00:00:03.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::pipeline: first bind pipeline=0x1 frame=100 stage="pixel" size=1 hash=abc took=12.5ms
@ESC@[2m2026-01-01T00:00:03.050000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::pipeline: shaders prewarmed n=8192 pending=8 dxil_mb=31
@ESC@[2m2026-01-01T00:00:03.100000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::native::shaders: title shader refused; its work is dropped shader="vertex aa pixel bb" reason=translation: code at 0x10: a thing
@ESC@[2m2026-01-01T00:00:03.200000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::list: indirect execution dropped (first time) stride=12 address=Some("0xdead")
@ESC@[2m2026-01-01T00:00:03.300000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::list: indirect execution dropped (first time) stride=16 address=Some("0xbeef")
metal: command buffer failed: NSError { code: 2, "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)" }
@ESC@[2m2026-01-01T00:00:03.500000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_hle::host_posix::coreaudio: no audio device: sound is mixed and dropped error=AudioQueueStart failed with OSStatus 2003329396
@ESC@[2m2026-01-01T00:00:04.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_hle::host_posix::wasapi::spatial: WASAPI: spatial audio stream activated static_mask=6
@ESC@[2m2026-01-01T00:00:04.500000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_hle::host_posix::wasapi: WASAPI: render client released frames in the last second frames=48000
@ESC@[2m2026-01-01T00:00:05.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::host: submit timing: lists=2 cmds=17 prep=1.5ms encode_commit=0.3ms total=1.8ms
@ESC@[2m2026-01-01T00:00:05.100000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::host: submit timing: lists=1 cmds=9 prep=2.5ms encode_commit=0.5ms total=3.0ms
@ESC@[2m2026-01-01T00:00:05.200000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::native::textures: unmapped levels: 12.0MB in 3 levels of 2 textures (f28=10.0MB f45=2.0MB)
@ESC@[2m2026-01-01T00:00:05.300000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::native::glue: pending queue work or incomplete fence: ["queue 0x1: 2 held, head for 2.0s, waits []"]
@ESC@[2m2026-01-01T00:00:05.400000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::native::silent: silent: root-view compute aa slot=2 class=unmapped n=3 uses=12 first=0x1000
@ESC@[2m2026-01-01T00:00:05.500000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::native::silent: silent: null n=9 keys=2 (address 0, often set on purpose)
@ESC@[2m2026-01-01T00:00:07.400000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::native::silent: silent: root-view compute aa slot=2 class=unmapped n=1 uses=4 first=0x1000
@ESC@[2m2026-01-01T00:00:07.500000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::native::silent: silent: table-view compute bb slot=1 class=entry n=2 first=0x2000
@ESC@[2m2026-01-01T00:00:08.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal_gpu::native::cpu_watch: host CPU is busy with other work; loading and frame rate will be slower frame=128 other_cores=12.2 self_cores=2.1 metal_compile_cores=0.3 host_busy_pct=81 logical_cores=18 load_1m=7.4
@ESC@[2m2026-01-01T00:00:00.000000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal::native_run: load time: read_ms=12.5 hash_ms=3.0 sections_ms=40.1 imports_ms=7.2 total_ms=90.0
baremetal: unhandled exception 0xc0000005 at image+0x1234 [0]
@ESC@[2m2026-01-01T00:00:08.100000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal: dstorage totals: plain_bytes=100 packed_bytes=2000 decoded_bytes=8000 read_cpu_ms=5.5 decode_cpu_ms=20.0
@ESC@[2m2026-01-01T00:00:08.100000Z@ESC@[0m  @ESC@[33mWARN@ESC@[0m baremetal: run totals: peak_footprint_mb=24800
baremetal: fatal signal 11 (code 1) at address 0x7ff8deadbeef
baremetal_metal::frame_time: frame time: wall=999.0 prep=999.0
@ESC@[33mWARN@ESC@[0m baremetal_gpu::native::ab: ab phase 1: BAREMETAL_PLAIN_READS=0
baremetal_metal::frame_time: frame time: wall=800.0 ab_phase=1 ab_settled=0 prep=800.0
baremetal_metal::frame_time: frame time: wall=50.0 ab_phase=1 ab_settled=1 prep=2.0 copy_back=1.0
baremetal_metal::frame_time: frame time: wall=20.0 ab_phase=1 ab_settled=1 prep=0.0 copy_back=0.5
baremetal_gpu::native::ab: ab phase 2: BAREMETAL_PLAIN_READS=1
baremetal_metal::frame_time: frame time: wall=100.0 ab_phase=2 ab_settled=1 prep=4.0 union_lag=2 union_wall=50.0 cpu_union=32.0 gpu_union=24.0 cpu_gpu_overlap=9.0 gpu_union_complete=1 union_phase=1 union_settled=1
baremetal_gpu::native::ab: ab phase 3: BAREMETAL_PLAIN_READS=0
baremetal_metal::frame_time: frame time: wall=900.0 ab_phase=3 ab_settled=0 prep=900.0 union_lag=2 union_wall=20.0 cpu_union=9.0 gpu_union=1.0 cpu_gpu_overlap=0.0 gpu_union_complete=0 union_phase=1 union_settled=1
LOG
  out=$(summarise "$f")
  sed "s/@ESC@/${esc}/g" > "$f2" <<'LOG2'
# fake header
@ESC@[2m2026-01-01T00:00:00.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal::warm: shaders translated before the title containers=21544 cached=21159 cached_refused=200 translated=0 refused=385 damaged=0 secs=2
@ESC@[2m2026-01-01T00:00:02.000000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal::warm: compute pipelines made before the title; starting it shaders=871 made=864 failed=7 conversions_hit=864 conversions_miss=0 archive_hit=864 archive_miss=0 secs=5 total_secs=7
@ESC@[2m2026-01-01T00:00:09.500000Z@ESC@[0m  @ESC@[32mINFO@ESC@[0m baremetal_gpu::capture: the world's first frame frame=120 draws=2048
LOG2
  warm_out=$(summarise "$f2")
  cmp=$(compare "$f" "$f2")
  rm -f "$f" "$f2"
  chk() { printf '%s\n' "$out" | grep -q -- "$1" || { echo "self-test FAIL: missing '$1'"; ok=0; }; }
  chk 'translate before title: 180s (21544 containers: 12607 cached, 8552 translated, 385 refused, 0 damaged)'
  printf '%s\n' "$warm_out" | grep -q 'cached shader results:  20959 translated, 200 refused' || { echo "self-test FAIL: cached shader results"; ok=0; }
  chk 'complete clock windows 1 / 2 settled frames (1 incomplete): union_wall=50.00 cpu_union=32.00 gpu_union=24.00 cpu_gpu_overlap=9.00'
  chk 'presents/s 28.57'
  chk 'compute before title:   131s (871 shaders: 864 made, 7 failed; conversions 800 hit / 64 miss, archive 790 hit / 74 miss)'
  chk 'warm-up total:          311s'
  chk 'first world frame:      +2.5s (frame 120)'
  if printf '%s\n' "$out" | grep -q 'shaders translated before the title'; then
    echo "self-test FAIL: warm translation summary misclassified as dropped work"
    ok=0
  fi
  printf '%s\n' "$cmp" | grep -q 'warm-up total (s).*311.*7.*-304' || { echo "self-test FAIL: compare warm-up total"; ok=0; }
  chk '32.0 fps'; chk '12.50 ms  frame=100 stage="pixel"'; chk '2 .*indirect execution dropped'
  chk 'Hang=1'; chk 'unhandled exception 0xc0000005 at image+0x1234'; chk 'last frame reached: 128'
  chk '1 .*pending queue work or incomplete fence'
  chk '1  translation: code at H: a thing'
  chk 'prewarm: 8192 shaders, 31 MB of DXIL, from t=+3.0s to t=+3.0s'
  chk 'slow translations (20 ms or more): 2, total 82.9 s; slowest 10:'
  chk '82912 ms  hash=0123456789abcdef stage=Ms size=250000'; chk '25 ms  hash=fedcba9876543210 stage=refused size=1000'
  chk '-- dropped or zeroed work (last line): depth rect clears 3, texture reads assumed zero 17, shader refusals 300, unimplemented imports returned 0 5'
  printf '%s\n' "$out" | grep -q 'N .*dropped or zeroed work so far' && { echo "self-test FAIL: the dropped or zeroed line counted as a warning"; ok=0; }
  printf '%s\n' "$cmp" | grep -q 'shader refusals (total) *300 *- *changed' || { echo "self-test FAIL: compare shader refusals"; ok=0; }
  chk '-- mesh refused (last native draws line): no pipeline 40, over limit 2, conversion 0; drawn 10'
  chk '    40  .mesh 6727d4b9c8c84c2f, pixel c1e97a61dd4cb575. mesh refused NoPipeline into TargetFormats'
  printf '%s\n' "$out" | grep -q 'vertex aa, pixel bb' && { echo "self-test FAIL: a draw counted as a mesh refusal"; ok=0; }
  chk 'at frame~128..128 (first t=+3.1s)'
  chk 'output fell back to silence t=+3.5s frame~128 (AudioQueueStart failed with OSStatus N)'
  chk 'mixer seconds: 1, spatial stream activations: 1, DSP connects: 0, DSP streams: 0'
  chk 'baremetal: fatal signal 11 (code 1) at address 0x7ff8deadbeef'
  chk 'submit timing (BAREMETAL_SUBMIT_TIMING): 2 submissions, total 4.8 ms (prep 4.0 ms, encode+commit 0.8 ms), slowest 3.0 ms'
  chk 'unmapped mip levels (BAREMETAL_TRACE_UNMAPPED_LEVELS): 1 lines, last: baremetal_gpu::native::textures: unmapped levels: 12.0MB in 3 levels of 2 textures'
  chk 'silent zeros (BAREMETAL_TRACE_SILENT): 6 silent, 2 keys; null (address 0, often on purpose): 9'
  chk '       4  root-view compute aa slot=2 class=unmapped  (25% of 16 uses in its windows)'
  chk '       2  table-view compute bb slot=1 class=entry$'
  chk 'busy with other work: 1 lines'
  chk 't=+8.0s frame~128 other_cores=12.2 host_busy_pct=81'
  chk 'phase 1: BAREMETAL_PLAIN_READS=0'
  chk '2 frames, measured wall 0.070s, median frame 35.00ms, median FPS 28.57, p5 FPS 20.00'
  chk 'median terms (ms): prep=1.00 copy_back=0.75'
  chk '-- run totals (BAREMETAL_TRACE_FRAME_TIME)'
  chk '  load time: read_ms=12.5 hash_ms=3.0 sections_ms=40.1 imports_ms=7.2 total_ms=90.0'
  chk '  dstorage totals: plain_bytes=100 packed_bytes=2000 decoded_bytes=8000 read_cpu_ms=5.5 decode_cpu_ms=20.0'
  chk '  run totals: peak_footprint_mb=24800'
  printf '%s\n' "$cmp" | grep -q 'run totals: peak_footprint_mb  *24800  *-  *changed' || { echo "self-test FAIL: compare peak footprint"; ok=0; }
  printf '%s\n' "$cmp" | grep -q 'dstorage totals: decode_cpu_ms  *20.0  *-' || { echo "self-test FAIL: compare dstorage totals"; ok=0; }
  chk 'phase 2: BAREMETAL_PLAIN_READS=1'
  chk '1 frames, measured wall 0.100s, median frame 100.00ms, median FPS 10.00, p5 FPS 10.00'
  chk 'phase 3: BAREMETAL_PLAIN_READS=0'
  chk 'no settled frames'
  [ "$ok" = 1 ] && echo "self-test ok" || { printf '%s\n' "$out"; exit 1; }
}

case "${1:-}" in
  --self-test) self_test; exit ;;
  -h|--help) sed -n 2,5p "$0"; exit 0 ;;
  --compare)
    [ $# -eq 3 ] || { echo "usage: $0 --compare <before.log> <after.log>" >&2; exit 2; }
    for log in "$2" "$3"; do [ -f "$log" ] || { echo "not a file: $log" >&2; exit 2; }; done
    compare "$2" "$3"; exit ;;
  --kv)
    [ $# -eq 2 ] && [ -f "$2" ] || { echo "usage: $0 --kv <log>" >&2; exit 2; }
    summarise "$2" kv; exit ;;
esac
log=${1:-}
if [ -z "$log" ]; then
  root=$(cd "$(dirname "$0")/../.." && pwd)
  log=$(ls -t "$root"/runs/*/baremetal.log 2>/dev/null | head -1)
  [ -n "$log" ] || { echo "no runs/*/baremetal.log found" >&2; exit 2; }
fi
[ -f "$log" ] || { echo "not a file: $log" >&2; exit 2; }
summarise "$log"
