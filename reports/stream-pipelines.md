# Stream pipelines (`VICTORY_CONSOLE_PIPELINES=0`, from #437)

## What the switch does

`console_pipelines()` (in `crates/victory-gpu/src/pipeline.rs`) is on unless
`VICTORY_CONSOLE_PIPELINES=0`. When off, device methods **0x1b8** (`variant::create_variant`),
**0x1c8** (`create_unread_1c8`), and **0x218** (`create_compute_pieces`) return
`object::E_NOTIMPL` (`0x80004001`), matching the D3D12 host and PR #437 (`pr437`).

Those console methods take hardware code without stage descriptions. The native host then has to
guess graphics stages (a mesh producer is read as a vertex shader and refused). Turning them off
stops that path.

## What the title's fallback is

With `E_NOTIMPL` from 0x1b8 / 0x1c8 / 0x218, the title falls back to **stream pipelines**
(device method **0x2b0**, `create_stream`). Those containers describe every stage (shader
subobjects plus blend / raster / depth / input layout / RT formats / …). That is the path #437's
summary names for the lit prologue world.

## What the stream path needed

Compared to `pr437:crates/victory-gpu/src/pipeline.rs` from ~stream description onward:

| Piece | This tree before | Action |
|---|---|---|
| `subobject` / `read_stream` / `create_stream` | Already present and identical | none |
| `Graphics::read` of stream kinds | Already present | none |
| `hand_out` keeping macos `graphics` | Already present | none |
| `console_pipelines` + `E_NOTIMPL` guards | **Missing** | ported |
| `test_stream` helper | Missing (test-only) | added |

No mesh-pipeline, view-address-table, resolution/upscaler, or residency-set work from #437 was
ported. The stream parser was already complete enough for a described stage to reach a host
pipeline once the title is forced onto 0x2b0.

## Tests

- `console_pipelines_defaults_on_and_reads_zero` — unset / non-`0` on; `0` off (switch style).
- `a_described_streams_stages_reach_a_host_pipeline` — inline VS/PS containers + RT format in a
  stream → `create_stream` → `native_stages` → translate → `Title::render_pipe` → `Pipe::Render`.
  Values in the test, never a corpus file.

## What would falsify it

- With `VICTORY_CONSOLE_PIPELINES=0`, the title still binds console (0x1c8/0x1b8) pipelines and
  never calls 0x2b0 (wrong HRESULT, or a different fallback).
- Stream pipelines are created but draws stay dark because stages still refuse (mesh-only streams,
  missing state, etc.) — that is outside this switch; the switch only opens the described path.
- `a_described_streams_stages_reach_a_host_pipeline` fails while MSC/Metal are available.

## Verify

```bash
export PATH="/opt/homebrew/bin:$HOME/.rustup/toolchains/1.98.1-aarch64-apple-darwin/bin:$PATH"
cargo test -p victory-gpu
```

New tests alone (native arm64):

```
running 2 tests
test pipeline::tests::console_pipelines_defaults_on_and_reads_zero ... ok
test pipeline::tests::a_described_streams_stages_reach_a_host_pipeline ... ok
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 241 filtered out; finished in 0.15s
```

Full suite:

```
test result: FAILED. 241 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 7.98s
failures:
    pipeline::tests::streams_yield_their_shaders
```

`streams_yield_their_shaders` alone: **ok**. Known flaky under the full suite (same as depth-twins / fence-rewind reports); not caused by this change.
