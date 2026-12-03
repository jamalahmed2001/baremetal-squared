#!/usr/bin/env python3
"""Read-only aggregate of settled frame-time lines. Run: python3 .tmp_agg_frames.py"""
import re, statistics, sys
from pathlib import Path

KEYS = [
    "wall", "gpu", "gpu_span", "hold_sync", "present", "drawable", "fence_wait",
    "passes_compute", "passes_render", "passes_blit", "draws", "dispatches", "cbs",
    "rp_same_subresource", "rp_repeat_targets", "side_passes", "private_stages",
    "enc_compute", "enc_render",
]
RUNS = [
    "q-newmain-base-230041",
    "q-newmain-base-230042",
    "q-newmain-opt-231435",
    "q-remote-best8-022655",
]
ROOT = Path("/Users/jamalahmed/Desktop/Projects/gta6-as-compat/upstream/runs")
KV = re.compile(r"(\w+)=([-+0-9.]+)")
RES = re.compile(r"\b(1280x720|1920x1080|1600x900)\b")
WALL_OK = re.compile(r"frame time:.*\bwall=([0-9.]+)\b")

def parse_line(line):
    if "frame time:" not in line:
        return None
    d = {k: float(v) for k, v in KV.findall(line)}
    if "wall" not in d or "draws" not in d:
        return None
    if not (150.0 <= d["wall"] <= 250.0 and d["draws"] >= 3000):
        return None
    return d

def med(xs):
    return statistics.median(xs) if xs else None

def mean(xs):
    return statistics.fmean(xs) if xs else None

def main():
    for name in RUNS:
        d = ROOT / name
        log = d / "baremetal.log"
        print(f"=== {name} ===")
        if not log.exists():
            print("missing log"); continue
        rows = []
        pass_timing = 0
        res_counts = {k: 0 for k in ("1280x720", "1920x1080", "1600x900")}
        sample_count_n = msaa_n = 0
        with log.open("r", errors="replace") as f:
            for line in f:
                if "pass timing" in line:
                    pass_timing += 1
                for k in res_counts:
                    res_counts[k] += line.count(k)
                if "sampleCount" in line or "sample_count" in line:
                    sample_count_n += 1
                if re.search(r"\bMSAA\b|\bmsaa\b", line):
                    msaa_n += 1
                row = parse_line(line)
                if row:
                    rows.append(row)
        print(f"settled_n={len(rows)}")
        for k in KEYS:
            xs = [r[k] for r in rows if k in r]
            miss = len(rows) - len(xs)
            print(f"  {k}: n={len(xs)} miss={miss} med={med(xs)} mean={mean(xs)}")
        print(f"pass_timing_lines={pass_timing}")
        print(f"res={res_counts} sampleCount_lines={sample_count_n} msaa_lines={msaa_n}")
        rt = d / "result.txt"
        if rt.exists():
            for line in rt.read_text().splitlines():
                if line.startswith("qfps"):
                    print(line)
        else:
            print("result.txt=MISSING (running?)")
        env = d / "env.sh"
        if env.exists():
            flags = [ln for ln in env.read_text().splitlines() if ln.startswith("export BAREMETAL_") or ln.startswith("export QRUN_")]
            print("env_flags=", " ".join(x.split("=",1)[0].replace("export ","") for x in flags if "KEYS" not in x and "FRAME_DUMP" not in x))
        print()

if __name__ == "__main__":
    main()
