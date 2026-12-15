# Picture regression harness (#59)

Runs a fixed route on a fixed save, dumps frames, and compares them with approved references.
**Frames, references and diffs are game data.** Keep every folder outside the repo; never commit,
attach or send them. Reports quote scores and counts only.

## Run a route

`BENCH_PROFILES=<dir> tools/picture/run-route.sh <scene> <route file> <game folder> <out dir>`

Uses `<scene>/data.clean` under `BENCH_PROFILES`, runs headless under `/tmp/baremetal-game.lock`,
and writes PPM dumps plus `manifest.txt` into a new/empty `<out dir>` outside the repo.
Route syntax (`#` comments): `seconds <N>` (default 150), one `dump <second> [<every>]` line, and
`<second>:<key>` lines (defaults to `<scene>/keys`, else `run-native.sh` with `BAREMETAL_KEYS` unset).

## Compare two runs

`cargo xtask picture-diff <reference dir> <candidate dir> [--min-ssim 0.8] [--max-shift 0.1] [--allow-missing]`

- Strips `t<n>_` from target-dump names (keeping original names on collision); unmatched target
  dumps pair by second, suffix and size when unique.
- Reports `ssim` (luma SSIM <= 512 px) and `shift` (max channel-mean delta, 0..1); exits 1 on flags.

## Noise floor & approving references

Measure noise across two identical runs: `cargo xtask picture-diff <A> <B> --min-ssim 0 --max-shift 1 --allow-missing`
Approve candidate as reference (record commit from `manifest.txt` in #59): `rm -rf <ref> && cp -R <cand> <ref>`
