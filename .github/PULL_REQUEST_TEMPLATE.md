## What this changes

<!-- One issue per pull request, against `beta` (never `main`), at most 400 changed non-test lines. -->

Refs #<issue>

## Evidence

<!-- Without evidence the pull request stays a draft. Keep the one that applies and delete the rest.
     Pictures stay on your machine: no screenshots, no game files, no dumps. See CONTRIBUTING.md, "Evidence". -->

- **Picture change:** `BENCH_PROFILES=<dir> tools/macos/bench.sh <scene> <game folder>` on the scene `<name>`, 3 runs before and 3 after. Until the M0 picture score exists, paste the bench rows and say in words what changed in the picture:

  | | Before | After |
  | --- | --- | --- |
  | Bench rows, run 1 / 2 / 3 | | |

- **Speed change:** median fps of 3 runs before and after, and the run-to-run spread from docs/status.md:

  | | Before | After |
  | --- | --- | --- |
  | Median fps | | |

- **Stability change:** runs and minutes without the failure signature, against the baseline rate:
- **Translator change:** fill the "Shader corpus sweep" section below:
- **Bug found by reading code:** the unit test that fails without the fix:
- **Exempt:** tests-only or docs-only (say which):

## Commands run and the tail of each output

<!-- Paste the command and the last lines of its output. At least the checks in CONTRIBUTING.md. -->

```
$ cargo test --workspace --locked --no-run
...
$ tools/macos/clippy-macos.sh
...
$ cargo xtask policy
...
```

## Shader corpus sweep

<!-- Only if the PR changes non-test code under `crates/baremetal-shader/`; CI fails such a PR without this section and a number after `Regressions:`, which must be 0. Otherwise delete the section.
     The sweep runs on a team Mac before and after the change (AGENTS.md, "Checking a translator change on a shader corpus"). The corpus is game data: the corpus and sweep files stay out of the repo and the PR; quote counts, shader hashes and refusal messages, never a path to the corpus. -->

- Shaders swept: <n>
- Newly translated: <n>
- Regressions: <n, must be 0>
- Output changed (each one explained):
- Refused for another reason:
- `SHADER_OPT` used (0 before #3, the shipped 1024 after):

## Switch

<!-- A new `BAREMETAL_*` switch needs a row in the switch registry (crates/baremetal-core): kind, default, owner issue and, for a kill switch or experiment, the expiry date. See CONTRIBUTING.md, "Switches".
     Write "none" if the change adds no switch. -->

## Checklist

- [ ] No game files, game code, disassembly listings, dumps or SDK files are included
- [ ] I read the diff myself (agent-written code included), and no review is left unanswered
- [ ] Guesses about undocumented console behaviour are marked in the code with a comment that cites an issue number
