#!/usr/bin/env bash
# merge-pso-manifest.sh — Merge v2 BAREMETAL_PSO_MANIFEST files, compute lists, and run logs
# into one deduplicated manifest.
#
# Preserves exact `v2` descriptor lines ahead of legacy stage-only fallback lines:
# - Every unique `v2` line from `--manifest` inputs is kept verbatim.
# - Compute hashes from `--manifest`, `--compute`, and `--log` are emitted as
#   `v2 compute stages=compute:<h16> rect=0 one=0 exact=1` if not already covered.
# - Graphics (`vertex`[+`pixel`]) and mesh (`mesh`[+`pixel`]) first-bind sets from `--log` are
#   appended as legacy fallback lines ONLY when no existing `v2` entry already covers that pair.
#
# Usage:
#   tools/macos/merge-pso-manifest.sh --out <dest.txt> \
#       [--manifest <v2.txt>...] [--compute <hashes.txt>...] [--log <baremetal.log>...] \
#       [--containers <containers_dir>]
#   tools/macos/merge-pso-manifest.sh --self-test
set -euo pipefail

python3 - "$@" <<'PY'
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
V2_RE = re.compile(r"^v2\s+(compute|render|mesh)\s+stages=([^\s]+)")
LEGACY_RE = re.compile(r"^(compute|render|mesh)\s+([0-9a-f]{16})(?:\s+([0-9a-f]{16}))?\b", re.IGNORECASE)
FIRST_BIND_RE = re.compile(
    r'first bind\s+pipeline=(0x[0-9a-f]+)\s+frame=(\d+)\s+stage="(compute|vertex|mesh|pixel)"\s+size=\d+\s+hash=([0-9a-f]{16})',
    re.IGNORECASE,
)
HEX16_RE = re.compile(r"^[0-9a-f]{16}$", re.IGNORECASE)


def parse_v2_stages(stages_str: str) -> tuple[tuple[str, str], ...] | None:
    out: list[tuple[str, str]] = []
    for piece in stages_str.split(","):
        if ":" not in piece:
            return None
        role, h = piece.split(":", 1)
        if not HEX16_RE.match(h):
            return None
        out.append((role.strip().lower(), h.lower()))
    return tuple(out) if out else None


def stage_pair_key(kind: str, stages: tuple[tuple[str, str], ...]) -> tuple[str, str, str | None]:
    by_role = dict(stages)
    if kind == "compute":
        return ("compute", by_role.get("compute", stages[0][1]), None)
    if kind == "mesh":
        return ("mesh", by_role.get("mesh", stages[0][1]), by_role.get("pixel"))
    return ("render", by_role.get("vertex", stages[0][1]), by_role.get("pixel"))


def merge_sources(
    manifest_texts: list[str],
    compute_texts: list[str],
    log_texts: list[str],
) -> tuple[list[str], dict[str, int]]:
    v2_lines: OrderedDict[str, None] = OrderedDict()
    covered_pairs: set[tuple[str, str, str | None]] = set()
    legacy_candidates: OrderedDict[tuple[str, str, str | None], str] = OrderedDict()

    stats = {
        "v2_kept": 0,
        "v2_compute_added": 0,
        "legacy_mesh_added": 0,
        "legacy_render_added": 0,
        "log_compute_seen": 0,
        "log_render_seen": 0,
        "log_mesh_seen": 0,
    }

    for text in manifest_texts:
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = V2_RE.match(line)
            if m:
                kind = m.group(1).lower()
                stages = parse_v2_stages(m.group(2))
                if stages is None:
                    continue
                if line not in v2_lines:
                    v2_lines[line] = None
                    stats["v2_kept"] += 1
                covered_pairs.add(stage_pair_key(kind, stages))
                continue
            lm = LEGACY_RE.match(line)
            if lm:
                kind = lm.group(1).lower()
                h1 = lm.group(2).lower()
                h2 = lm.group(3).lower() if lm.group(3) else None
                key = (kind, h1, h2 if kind != "compute" else None)
                legacy_candidates.setdefault(key, line)

    for text in compute_texts:
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            h = toks[1].lower() if len(toks) >= 2 and toks[0].lower() == "compute" else toks[0].lower()
            if not HEX16_RE.match(h):
                continue
            key = ("compute", h, None)
            if key not in covered_pairs:
                v2_line = f"v2 compute stages=compute:{h} rect=0 one=0 exact=1"
                if v2_line not in v2_lines:
                    v2_lines[v2_line] = None
                    stats["v2_compute_added"] += 1
                covered_pairs.add(key)

    for text in log_texts:
        pipes: OrderedDict[str, dict[str, str]] = OrderedDict()
        for raw in text.splitlines():
            clean = ANSI_RE.sub("", raw)
            m = FIRST_BIND_RE.search(clean)
            if not m:
                continue
            ptr, _frame, stage, h = m.group(1), m.group(2), m.group(3).lower(), m.group(4).lower()
            pipes.setdefault(ptr, {})[stage] = h

        seen_c, seen_r, seen_m = set(), set(), set()
        for st in pipes.values():
            if "compute" in st:
                h = st["compute"]
                seen_c.add(h)
                key = ("compute", h, None)
                if key not in covered_pairs:
                    v2_line = f"v2 compute stages=compute:{h} rect=0 one=0 exact=1"
                    if v2_line not in v2_lines:
                        v2_lines[v2_line] = None
                        stats["v2_compute_added"] += 1
                    covered_pairs.add(key)
            elif "mesh" in st:
                pair = (st["mesh"], st.get("pixel"))
                seen_m.add(pair)
                key = ("mesh", pair[0], pair[1])
                if key not in covered_pairs:
                    line = f"mesh {pair[0]} {pair[1]}" if pair[1] else f"mesh {pair[0]}"
                    legacy_candidates.setdefault(key, line)
            elif "vertex" in st:
                pair = (st["vertex"], st.get("pixel"))
                seen_r.add(pair)
                key = ("render", pair[0], pair[1])
                if key not in covered_pairs:
                    line = f"render {pair[0]} {pair[1]}" if pair[1] else f"render {pair[0]}"
                    legacy_candidates.setdefault(key, line)
        stats["log_compute_seen"] += len(seen_c)
        stats["log_render_seen"] += len(seen_r)
        stats["log_mesh_seen"] += len(seen_m)

    out = list(v2_lines.keys())
    for key, line in legacy_candidates.items():
        if key in covered_pairs:
            continue
        kind, h1, _h2 = key
        if kind == "compute":
            v2_line = f"v2 compute stages=compute:{h1} rect=0 one=0 exact=1"
            if v2_line not in v2_lines:
                out.append(v2_line)
                stats["v2_compute_added"] += 1
        elif kind == "mesh":
            out.append(line)
            stats["legacy_mesh_added"] += 1
        else:
            out.append(line)
            stats["legacy_render_added"] += 1
        covered_pairs.add(key)

    return out, stats


def collect_hashes(lines: list[str]) -> set[str]:
    hashes: set[str] = set()
    for line in lines:
        m = V2_RE.match(line)
        if m:
            st = parse_v2_stages(m.group(2))
            if st:
                hashes.update(h for _, h in st)
            continue
        lm = LEGACY_RE.match(line)
        if lm:
            hashes.add(lm.group(2).lower())
            if lm.group(3):
                hashes.add(lm.group(3).lower())
    return hashes


def self_test() -> int:
    m1 = "\n".join([
        "# existing v2",
        "v2 compute stages=compute:aaaaaaaaaaaaaaaa rect=0 one=0 exact=1",
        "v2 mesh stages=mesh:bbbbbbbbbbbbbbbb,pixel:cccccccccccccccc rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=Some(D32Float)",
        "v2 render stages=vertex:1111111111111111,pixel:2222222222222222 rect=0 one=0 exact=1 color=[Rgba8Unorm] depth=None",
    ])
    c1 = "compute aaaaaaaaaaaaaaaa\ncompute dddddddddddddddd\n"
    log1 = "\n".join([
        '2026-12-22T09:04:31Z INFO baremetal_gpu::pipeline: first bind pipeline=0x1 frame=3070 stage="compute" size=100 hash=eeeeeeeeeeeeeeee',
        '2026-12-22T09:04:31Z INFO baremetal_gpu::pipeline: first bind pipeline=0x2 frame=3070 stage="mesh" size=100 hash=bbbbbbbbbbbbbbbb',
        '2026-12-22T09:04:31Z INFO baremetal_gpu::pipeline: first bind pipeline=0x2 frame=3070 stage="pixel" size=100 hash=cccccccccccccccc',
        '2026-12-22T09:04:31Z INFO baremetal_gpu::pipeline: first bind pipeline=0x3 frame=3070 stage="mesh" size=100 hash=3333333333333333',
        '2026-12-22T09:04:31Z INFO baremetal_gpu::pipeline: first bind pipeline=0x3 frame=3070 stage="pixel" size=100 hash=4444444444444444',
        '2026-12-22T09:04:31Z INFO baremetal_gpu::pipeline: first bind pipeline=0x4 frame=3070 stage="mesh" size=100 hash=5555555555555555',
    ])
    lines, stats = merge_sources([m1], [c1], [log1])
    assert stats["v2_kept"] == 3, stats
    assert stats["v2_compute_added"] == 2, stats
    assert stats["legacy_mesh_added"] == 2, stats
    assert stats["legacy_render_added"] == 0, stats
    assert "mesh bbbbbbbbbbbbbbbb cccccccccccccccc" not in lines
    assert "mesh 3333333333333333 4444444444444444" in lines
    assert "mesh 5555555555555555" in lines
    assert "v2 compute stages=compute:eeeeeeeeeeeeeeee rect=0 one=0 exact=1" in lines
    assert len(collect_hashes(lines)) == 10
    print("merge-pso-manifest.sh: self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge v2 PSO manifests, compute lists, and run logs.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--manifest", action="append", default=[], help="Existing v2/legacy manifest file(s)")
    ap.add_argument("--compute", action="append", default=[], help="Compute hash list file(s)")
    ap.add_argument("--log", action="append", default=[], help="baremetal.log file(s) to extract first binds from")
    ap.add_argument("--containers", type=Path, help="Optional native-shaders/containers dir to report coverage")
    ap.add_argument("--out", type=Path, help="Destination unified manifest file")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.out:
        ap.error("--out is required unless --self-test is given")

    manifests = [Path(p).read_text(encoding="utf-8", errors="replace") for p in args.manifest]
    computes = [Path(p).read_text(encoding="utf-8", errors="replace") for p in args.compute]
    logs = [Path(p).read_text(encoding="utf-8", errors="replace") for p in args.log]

    lines, stats = merge_sources(manifests, computes, logs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Unified BAREMETAL_PSO_MANIFEST generated by tools/macos/merge-pso-manifest.sh",
        f"# v2_kept={stats['v2_kept']} v2_compute_added={stats['v2_compute_added']} "
        f"legacy_mesh_added={stats['legacy_mesh_added']} legacy_render_added={stats['legacy_render_added']}",
    ]
    args.out.write_text("\n".join(header + lines) + "\n", encoding="utf-8")

    hashes = collect_hashes(lines)
    msg = (
        f"wrote {len(lines)} entries ({len(hashes)} unique hashes) to {args.out}: "
        f"v2_kept={stats['v2_kept']}, v2_compute_added={stats['v2_compute_added']}, "
        f"legacy_mesh_added={stats['legacy_mesh_added']}, legacy_render_added={stats['legacy_render_added']}"
    )
    if args.containers and args.containers.is_dir():
        on_disk = set(os.listdir(args.containers))
        present = len(hashes & on_disk)
        missing = len(hashes - on_disk)
        msg += f", containers_present={present}/{len(hashes)} (missing={missing})"
    print(msg)
    return 0


sys.exit(main())
PY
