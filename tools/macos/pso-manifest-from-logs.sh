#!/usr/bin/env bash
# pso-manifest-from-logs.sh — Diff `first bind` stage/hash lines from run logs against a
# BAREMETAL_PSO_MANIFEST file and emit the missing entries.
#
# Capture path (existing): a run with BAREMETAL_PSO_MANIFEST=<path> appends exact v2 lines
# (crates/baremetal-gpu/src/native/pipeline_manifest.rs). Logs always emit
# `first bind pipeline=... stage="X" size=N hash=<16 hex>` (crates/baremetal-gpu/src/pipeline.rs);
# tools/macos/merge-pso-manifest.sh --log already folds those into a unified manifest.
# This tool only reports what the logs still lack relative to one manifest.
#
# Usage:
#   tools/macos/pso-manifest-from-logs.sh --manifest <v2.txt> --log <baremetal.log>... [--out <missing.txt>]
#   tools/macos/pso-manifest-from-logs.sh --selftest
set -euo pipefail

python3 - "$@" <<'PY'
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
V2_RE = re.compile(r"^v2\s+(compute|render|mesh)\s+stages=([^\s]+)")
LEGACY_RE = re.compile(
    r"^(compute|render|mesh)\s+([0-9a-f]{16})(?:\s+([0-9a-f]{16}))?\b",
    re.IGNORECASE,
)
FIRST_BIND_RE = re.compile(
    r'first bind\s+pipeline=(0x[0-9a-f]+)\s+frame=(\d+)\s+stage="(compute|vertex|mesh|pixel)"'
    r"\s+size=\d+\s+hash=([0-9a-f]{16})",
    re.IGNORECASE,
)
HEX16_RE = re.compile(r"^[0-9a-f]{16}$", re.IGNORECASE)

STAGES = ("compute", "vertex", "mesh", "pixel")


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


def covered_from_manifest(text: str) -> tuple[set[tuple[str, str]], set[tuple[str, str, str | None]]]:
    stage_hashes: set[tuple[str, str]] = set()
    pairs: set[tuple[str, str, str | None]] = set()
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
            pairs.add(stage_pair_key(kind, stages))
            stage_hashes.update(stages)
            continue
        lm = LEGACY_RE.match(line)
        if not lm:
            continue
        kind = lm.group(1).lower()
        h1 = lm.group(2).lower()
        h2 = lm.group(3).lower() if lm.group(3) else None
        if kind == "compute":
            pairs.add(("compute", h1, None))
            stage_hashes.add(("compute", h1))
        elif kind == "mesh":
            pairs.add(("mesh", h1, h2))
            stage_hashes.add(("mesh", h1))
            if h2:
                stage_hashes.add(("pixel", h2))
        else:
            pairs.add(("render", h1, h2))
            stage_hashes.add(("vertex", h1))
            if h2:
                stage_hashes.add(("pixel", h2))
    return stage_hashes, pairs


def extract_first_binds(log_text: str) -> tuple[OrderedDict[tuple[str, str], None], list[dict[str, str]]]:
    """Unique (stage, hash) in order of first sight, and per-pipeline stage maps."""
    stage_hashes: OrderedDict[tuple[str, str], None] = OrderedDict()
    pipes: OrderedDict[str, dict[str, str]] = OrderedDict()
    for raw in log_text.splitlines():
        clean = ANSI_RE.sub("", raw)
        m = FIRST_BIND_RE.search(clean)
        if not m:
            continue
        ptr, _frame, stage, h = m.group(1), m.group(2), m.group(3).lower(), m.group(4).lower()
        key = (stage, h)
        if key not in stage_hashes:
            stage_hashes[key] = None
        pipes.setdefault(ptr, {})[stage] = h
    return stage_hashes, list(pipes.values())


def missing_entries(
    manifest_text: str,
    log_texts: list[str],
) -> tuple[list[str], dict[str, int], dict[str, int], dict[str, int]]:
    covered_stages, covered_pairs = covered_from_manifest(manifest_text)

    seen_stages: OrderedDict[tuple[str, str], None] = OrderedDict()
    missing_stage_lines: OrderedDict[tuple[str, str], str] = OrderedDict()
    missing_pair_lines: OrderedDict[tuple[str, str, str | None], str] = OrderedDict()
    log_stage_unique = Counter()

    for text in log_texts:
        stage_hashes, pipe_maps = extract_first_binds(text)
        for stage, h in stage_hashes:
            key = (stage, h)
            if key in seen_stages:
                continue
            seen_stages[key] = None
            log_stage_unique[stage] += 1
            if key not in covered_stages:
                # One-stage seed line: merge-pso-manifest / warm can lift compute to exact v2;
                # graphics/mesh stay legacy until a capture run writes the full descriptor.
                if stage == "compute":
                    missing_stage_lines[key] = (
                        f"v2 compute stages=compute:{h} rect=0 one=0 exact=1"
                    )
                else:
                    missing_stage_lines[key] = f"{stage} {h}"

        for st in pipe_maps:
            if "compute" in st:
                pair = ("compute", st["compute"], None)
                line = f"v2 compute stages=compute:{st['compute']} rect=0 one=0 exact=1"
            elif "mesh" in st:
                pair = ("mesh", st["mesh"], st.get("pixel"))
                line = (
                    f"mesh {pair[1]} {pair[2]}" if pair[2] else f"mesh {pair[1]}"
                )
            elif "vertex" in st:
                pair = ("render", st["vertex"], st.get("pixel"))
                line = (
                    f"render {pair[1]} {pair[2]}" if pair[2] else f"render {pair[1]}"
                )
            else:
                continue
            if pair not in covered_pairs and pair not in missing_pair_lines:
                missing_pair_lines[pair] = line

    missing_per_stage = {s: 0 for s in STAGES}
    for stage, _h in missing_stage_lines:
        missing_per_stage[stage] += 1

    missing_per_kind = Counter(k[0] for k in missing_pair_lines)
    # Prefer pipeline-grouped lines (same shape merge-pso-manifest --log emits) when present;
    # fall back to per-stage seeds so a lone stage hash is still reported.
    out_lines = list(missing_pair_lines.values())
    covered_by_pairs: set[tuple[str, str]] = set()
    for kind, h1, h2 in missing_pair_lines:
        if kind == "compute":
            covered_by_pairs.add(("compute", h1))
        elif kind == "mesh":
            covered_by_pairs.add(("mesh", h1))
            if h2:
                covered_by_pairs.add(("pixel", h2))
        else:
            covered_by_pairs.add(("vertex", h1))
            if h2:
                covered_by_pairs.add(("pixel", h2))
    for key, line in missing_stage_lines.items():
        if key not in covered_by_pairs:
            out_lines.append(line)

    return (
        out_lines,
        missing_per_stage,
        dict(log_stage_unique),
        {k: int(missing_per_kind.get(k, 0)) for k in ("compute", "render", "mesh")},
    )


def selftest() -> int:
    manifest = "\n".join(
        [
            "# fixture manifest",
            "v2 compute stages=compute:aaaaaaaaaaaaaaaa rect=0 one=0 exact=1",
            "v2 render stages=vertex:1111111111111111,pixel:2222222222222222 rect=0 one=0 exact=1 "
            "color=[Rgba8Unorm] depth=None",
            "v2 mesh stages=mesh:bbbbbbbbbbbbbbbb,pixel:cccccccccccccccc rect=0 one=0 exact=1 "
            "color=[Rgba8Unorm] depth=None",
        ]
    )
    # ANSI-coloured fields match a real baremetal.log line after tracing's target format.
    esc = "\x1b[3m"
    end = "\x1b[0m"
    dim = "\x1b[2m"
    log = "\n".join(
        [
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x1 '
            f'frame=1 {esc}stage{end}{dim}={end}"compute" size=8 hash=aaaaaaaaaaaaaaaa',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x2 '
            f'frame=2 {esc}stage{end}{dim}={end}"compute" size=8 hash=dddddddddddddddd',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x3 '
            f'frame=3 {esc}stage{end}{dim}={end}"vertex" size=8 hash=1111111111111111',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x3 '
            f'frame=3 {esc}stage{end}{dim}={end}"pixel" size=8 hash=2222222222222222',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x4 '
            f'frame=4 {esc}stage{end}{dim}={end}"vertex" size=8 hash=3333333333333333',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x4 '
            f'frame=4 {esc}stage{end}{dim}={end}"pixel" size=8 hash=4444444444444444',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x5 '
            f'frame=5 {esc}stage{end}{dim}={end}"mesh" size=8 hash=5555555555555555',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x5 '
            f'frame=5 {esc}stage{end}{dim}={end}"pixel" size=8 hash=6666666666666666',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x6 '
            f'frame=6 {esc}stage{end}{dim}={end}"mesh" size=8 hash=bbbbbbbbbbbbbbbb',
            f'INFO baremetal_gpu::pipeline: first bind {esc}pipeline{end}{dim}={end}0x6 '
            f'frame=6 {esc}stage{end}{dim}={end}"pixel" size=8 hash=cccccccccccccccc',
        ]
    )
    lines, per_stage, _log_unique, per_kind = missing_entries(manifest, [log])
    assert per_stage["compute"] == 1, per_stage
    assert per_stage["vertex"] == 1, per_stage
    assert per_stage["pixel"] == 2, per_stage
    assert per_stage["mesh"] == 1, per_stage
    assert per_kind["compute"] == 1, per_kind
    assert per_kind["render"] == 1, per_kind
    assert per_kind["mesh"] == 1, per_kind
    assert "v2 compute stages=compute:dddddddddddddddd rect=0 one=0 exact=1" in lines
    assert "render 3333333333333333 4444444444444444" in lines
    assert "mesh 5555555555555555 6666666666666666" in lines
    assert "v2 compute stages=compute:aaaaaaaaaaaaaaaa rect=0 one=0 exact=1" not in lines
    assert "render 1111111111111111 2222222222222222" not in lines
    assert "mesh bbbbbbbbbbbbbbbb cccccccccccccccc" not in lines

    empty_lines, empty_stage, _, empty_kind = missing_entries(manifest, [log[:0]])
    assert empty_lines == [] and all(v == 0 for v in empty_stage.values()), (empty_lines, empty_stage)
    assert all(v == 0 for v in empty_kind.values()), empty_kind

    print(
        "pso-manifest-from-logs.sh: selftest PASS "
        f"(fixture missing per stage: compute={per_stage['compute']} "
        f"vertex={per_stage['vertex']} mesh={per_stage['mesh']} pixel={per_stage['pixel']})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Diff first-bind stage/hash lines from run logs against a PSO manifest."
    )
    ap.add_argument("--selftest", "--self-test", action="store_true", dest="selftest")
    ap.add_argument("--manifest", type=Path, help="Existing v2/legacy manifest to diff against")
    ap.add_argument(
        "--log",
        action="append",
        default=[],
        type=Path,
        help="baremetal.log / run.log file(s) with first-bind lines",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="Write missing entries here (default: stdout). Operator merges with merge-pso-manifest.sh.",
    )
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.manifest:
        ap.error("--manifest is required unless --selftest is given")
    if not args.log:
        ap.error("at least one --log is required unless --selftest is given")

    manifest_text = args.manifest.read_text(encoding="utf-8", errors="replace")
    log_texts = [p.read_text(encoding="utf-8", errors="replace") for p in args.log]
    lines, per_stage, log_unique, per_kind = missing_entries(manifest_text, log_texts)

    header = [
        "# Missing BAREMETAL_PSO_MANIFEST entries from first-bind log lines",
        f"# source_manifest={args.manifest}",
        f"# logs={','.join(str(p) for p in args.log)}",
        "# missing_per_stage "
        + " ".join(f"{s}={per_stage[s]}" for s in STAGES),
        "# missing_pipeline_kinds "
        + " ".join(f"{k}={per_kind[k]}" for k in ("compute", "render", "mesh")),
        "# log_unique_stage_hashes "
        + " ".join(f"{s}={log_unique.get(s, 0)}" for s in STAGES),
    ]
    body = "\n".join(header + lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body, encoding="utf-8")
        dest = str(args.out)
    else:
        sys.stdout.write(body)
        dest = "stdout"

    print(
        f"pso-manifest-from-logs: wrote {len(lines)} missing entries to {dest}; "
        f"missing_per_stage "
        + " ".join(f"{s}={per_stage[s]}" for s in STAGES)
        + "; missing_pipeline_kinds "
        + " ".join(f"{k}={per_kind[k]}" for k in ("compute", "render", "mesh")),
        file=sys.stderr,
    )
    return 0


sys.exit(main())
PY
