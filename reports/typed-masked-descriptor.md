# Typed buffer load through a `0xc000ffff`-masked descriptor

## Failing shape

A buffer V# is loaded (`s_load_dwordx4`), then dword 1 is masked with exactly
`s_and_b32 …, 0xc000ffff` (clears stride bits 16–29; keeps base 15:0 and swizzle
30–31). A typed format load then reads through that descriptor:

- unit-test form: `buffer_load_format_x` with `idxen` (`0xE000_2000`), then a
  dword store of the result;
- corpus form: the FidelityFX-style made-raw sequence (stride clear, records ×
  stride, byte OOB) then `tbuffer_load_format_*`.

Before this change both were refused as:

```
a descriptor changed after loading: dword 1 masked or merged (s_and_b32 with 0xc000ffff)
```

Pinned in `emit::gfx_refusal_tests::a_descriptor_with_its_stride_cleared_reads_the_loaded_view_raw`
(the `typed` arm used to assert that refusal).

## Fix

In `resource::Tracer`:

1. **`stride_cleared`** — accept `buffer_load_format_*` / `tbuffer_load_format_*`
   as well as untyped dword loads. The mask check is unchanged: only a constant
   that clears exactly the stride field (`0xc000ffff`) rewrites dword 1 back to
   the load. Wider (`0xc03fffff`) or narrower (`0xc000fffe`) masks stay refused
   for every form, including typed.
2. **`made_raw`** — the same typed format loads may take the made-raw rewrite
   (loaded view), matching the corpus shape. Format *stores* stay out.

With stride 0 the index adds nothing (RDNA2 ISA 8.1.5); sites still go in
`Resources::unstrided`, so lowering drops `idxen` and the typed path reads the
loaded view (format load by bytes, or `bufferLoad` at element 0).

## Why the mask is safe for the typed form

A format load’s element size comes from the instruction’s format (MTBUF) or the
host typed view (`buffer_load_format_*`), not from the V# stride field. Clearing
that field does not rebuild the view; it only makes `index × stride` zero, which
is already how the dword `idxen`/`offen` forms are translated. Anything that
leaves a non-zero stride, or clears base-address bits, is still a real edit and
stays refused.

## Corpus A/B

Corpus: `/Users/jamalahmed/Desktop/Projects/gta6-as-compat/rca/refused-299`
(6141 dumped refused containers; outside the repo). Offline
`translate_with(Options::default())` sweep:

| | total | ok | `0xc000ffff` | other masked | other |
|---|---:|---:|---:|---:|---:|
| before | 6141 | 43 | **961** | 154 | 4983 |
| after | 6141 | 51 | **2** | 476 | 5612 |

- `0xc000ffff` refusals: 961 → 2 (both remaining are vertex containers at
  `0x4e0c` / `0x4dd0`, not the compute made-raw+tbuffer shape).
- Fully translating: +8. The other former `0xc000ffff` hits now fail later
  (lane-mask joins, heap high half, other dword edits, …) — this class alone
  does not clear the pipeline drop.

## What would falsify it

- A typed format load that needs a non-zero descriptor stride after a
  `0xc000ffff` mask (addressing would then disagree with dropping the index).
- A `buffer_store_format_*` / `tbuffer_store_format_*` through the same mask
  that must write a non-zero element index (stores are still refused here).
- The two leftover vertex `0xc000ffff` bins translating under this rule without
  a separate graphics-path change (they do not today).
- GPU golden: typed load through a structured view with stride cleared reading
  a non-zero `idxen` as if the host view stride applied.

## Verify

```
cargo test -p victory-shader
# → 265 passed; 0 failed; 2 ignored
```
