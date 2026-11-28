# Why fat-CB compute reads a ZERO root constant

## Measured target (given; do not re-derive)

Offline `victory-metal --cost` on real bindings (M3 Max) plus fat-CB timing:

| case | `--cbv-fill` | result |
|---|---|---|
| `d95f…` @ 15×270 | `zero` | **7.1 ms @ 9 GB/s** (scratch) / **15.5 ms @ 4.1 GB/s** (real mem) |
| `d95f…` @ 15×270 | `u32:1` | **0.150 ms @ 428 GB/s** (~47×) |
| hangers `2a9c`/`53ec`/`6962` @ 1×1×1 | `zero` | **TIMEOUT** (>5 s; prior full wait ~84 s) |
| hangers @ 1×1×1 | `u32:1` | **~7–12 ms** (terminates; scales with fill) |
| barrier serial ×22 | — | **~0.06 ms** → not barriers |
| in-game fat CB | — | **~59 ms**; multi-ms members sit at **4–21 GB/s** class |

`dropped_unset_root` is **0** on the frame line: the host believes every read root is set.

Prior: `reports/gpu-stalls.md`, `reports/fat-cb-mem.md`.

---

## 1. Which constant each pass reads (CONFIRMED, offline ISA)

Shared shape (except `af1d`): root0 Table UAV ×12, root1 Table SRV ×19, **root2 Descriptor CBV** → console `s[6:7]`, `HostShader.root_cbvs=[2]`.

Root CBV is **not** `s_load_*`. Pattern (all CBV readers):

```
s_mov_b64 s[8:9], s[6:7]
s_mov_b32 s10, -1
s_mov_b32 s11, lit(0x31016fac)   ; fabricate buffer rsrc
s_buffer_load_dwordx2 …, s[8:11], <imm_byte_off>
```

| hash | root CBV | trip / control load | dest | note |
|---|---|---|---|---|
| **d95f558b98c9a026** | slot **2** | **0x50 → dwords 20–21** | `s8,s9` | Clear stride `align32(s8)×s9`; body gate `s_cmpk_gt_u32 s10, 0x010d` with `s10` from `s9` ± wg. `s9=0` → long path; `s9=1` → early-out (matches `--cbv-fill u32:1`). |
| **2a9c3a0930911a90** | slot **2** | **0x90 → dwords 36–37**; also **0xa8 → dword 42** | `s12,s13` (+ `s45`) | `v_rcp_f32` of dim A; extent `A×B−1`; inner spin capped `0x10000`. Zero → ÷0 + underflow → hang. |
| **53ec7735f2310af8** | slot **2** | **0x80 → dwords 32–33**; also **0xa8 → 42** | `s12,s13` (+ `s45`) | Same family as `2a9c`. |
| **6962fe252045c29a** | slot **2** | **0x90 → dwords 36–37**; also **0xa8 → 42** | `s12,s13` (+ `s82`) | Same family. |
| **6d057adb08fc61d0** | slot **2** | loads **0x90 → 36–37** into `s8,s9` | `s8,s9` | Prelude only; **`--cbv-fill` no timing effect**. Dominant cost = later **SRV** `s_buffer_load` at fixed offs `0x01ab00`, `0x01bc80`, … (table slot1). |
| **af1d4ced219adb29** | **none** (`root_cbvs=[]`) | — | — | No Descriptor CBV. Work = grid + SRV loads at `0x01e980` / `0x01ec00` / …. |
| **08aeb5e5…** (control) | slot **2** | **0xb0 → dwords 44–45** | `s8,s9` | Zero **early-outs** (`s_cmpk_gt_u32 s9, 0x010d`). |
| **1c88*** | — | — | — | Graphics only (`1c8819db…`, `1c8857f6…`); **not** in the fat compute CB. |

Decode: `victory-shader --example disasm` + `VICTORY_CONTAINER=<container>`; container `used` / `layout` via `victory-metal --cost` header. Hashes and dword indices only — no game bytes in-repo.

### `af1d` / `6d05` — where the “count” lives

| | Source | Can it be zero? |
|---|---|---|
| **af1d** | Dispatch grid + **SRV buffer** words at hardcoded byte offsets (no root CBV). | Grid 0 → skip; SRV zeros change ALU / traffic, **no** scalar wrap loop from a root constant. |
| **6d05** | CBV dwords 36–37 shape a small prelude (incl. a 64K-capped spin). **Body** = SRV traffic at fixed offsets. | CBV 0 can widen the prelude via `x−1` underflow; measured ms is SRV-bound. No single “SRV word N = trip count” offline. |

`fat-cb-mem.md` listed `af1d` with a root CBV; decode: **`root_cbvs=[]`**.

---

## 2. Why it is zero in-game (host path)

### Call chain (CONFIRMED)

```
SetComputeRootConstantBufferView(slot, va)   // also SRV/UAV share compute_view
  → glue::root_view → NativeList::set_compute_root_view → Root::View(va)
  → Dispatch snapshots compute_root
  → NativeHost::prep → translated_args:
       for Binding.views (root_cbvs first as View::Cbv):
         set(slot) must be Root::View
         resolve(va, 1) → Shared wrap_title_memory of pool/own/span
         RootArgs::address(metal_gpu_va)   // content NOT copied
  → encode_compute → setBytes(argument buffer) + useResource
```

Inline `Set*Root32BitConstant(s)` → `Root::Constants` → LE dwords in `RootArgs` (short vec → `unwrap_or(0)` for missing dwords).

These fat pipes use **root CBV** (slot 2), not inline constants.

### What `dropped_unset_root == 0` means (CONFIRMED)

Unset is only `None` at a slot the shader reads (`NEVER_SET`). It does **not** mean healthy values.

When the counter stays 0 for these pipes, the host actually bound:

| Bound | Shader sees |
|---|---|
| `Root::View(valid_va)` over **zero-filled** title pages | zeros (fat hang / multi-ms class) |
| `Root::View(va)` after a **failed producer** wrote that VA | zeros at that VA |
| `Root::Constants([0,…])` / short Constants | zeros (`unwrap_or(0)`) |

`View(0)` / unmapped VA → `resolve` fails → **`dropped_unmapped`** (dispatch not encoded). Wrong kind → **`dropped_failed`**. Neither is the zero-CBV spin path.

### Content path (CONFIRMED mechanism; in-game zeros ASSUMED)

In-game the host does **not** fill root CBVs (unlike offline `--cbv-fill`). It wraps title memory Shared and passes the Metal GPU VA. Offline zero scratch reproduces the multi-ms / hang; `u32:1` collapses `d95f` and unhangs the trio. Fat CB ~59 ms ≈ offline zero-path sum (~39 ms) + residual → **ASSUMED** the same pipes see zero / wrong trip dwords in-game too.

**Not** a remirror_tables clone: that path only refreshes **heap table** entries. Root CBV never goes through the descriptor heap (`translated_args` binds `Root::View` directly). Historic “content CB reads zero” (`docs/native-host.md` ~1048) was table CBV + missing root layout for graphics; compute always had `Binding::layout`.

**Ruled out as bind substitution:** `Binding.views` does not inject scratch or null views for root CBV in-game.

**Best host-fault fit (ASSUMED producer):** title pages at the bound VA are zero because a **producer** missed them — e.g. prior GPU copy/`CopyBufferRegion` from memory `resolve` cannot see, compute fill through a **null-mirrored** table UAV into that VA, or CPU never wrote the trip fields — while `Set*RootConstantBufferView` still succeeds. A real macOS gap: `allocate_upload` hands out a `Vec<u8>` **never** registered with `NativeHost` (Windows registers shadow memory); copies from it drop as unmapped. Docs tie that API to the BVH builder — **usage for these CBVs unproven**.

**Hanger caveat:** all-zero CBV offline times out for ~84 s; a ~59 ms fat CB cannot contain three full hangs. So either hangers see **partial** non-zero dims in-game, or only `d95f` / SRV-bound members own the measured multi-ms bill. Diagnostic below separates those.

---

## 3. Fix hypothesis (falsifiable)

**Claim:** Making the bound root-CBV trip dwords match the console (non-zero control fields at the offsets above) drops `d95f` from ~15.5 ms → **~0.15 ms** at 15×270, and stops hanger timeouts. `af1d` / `6d05` need **SRV / buffer content** (or grid), not root `--cbv-fill`.

**Change (after confirm):** fix the **producer** of the CBV VA (register macOS upload memory if that path feeds these buffers; remirror / un-null the fill UAV; or stop dropping the copy into the CB). Do **not** invent constants in the bind path.

**Predict:**

1. `VICTORY_TRACE_ROOT_VALUES=d95f558b98c9a026,…` on a warm world frame prints `nonzero_u32=0` (or trip dwords 20–21 / 36–37 / 32–33 == 0) while `dropped_unset_root=0`.
2. After the producer fix, the same line shows non-zero trip dwords; fat CB mean falls; offline `--cost` with captured dword pattern matches.
3. If the dump already shows healthy trip dwords but GPU still behaves as zero → reject “empty title pages” and chase argument-buffer / residency (unexpected).

**Confirm runs:**

```bash
# Offline (already green for the fill lever — re-check after any bind/producer fix):
cargo run --release -p victory-metal --target-dir target-rca -- --cost \
  ~/.cache/victory/cache/native-shaders/containers/d95f558b98c9a026 \
  --groups 15x270x1 --uav-tex auto --cbv-fill u32:1 --iters 8
# Expect: p50 ≲ 0.2 ms, GB/s near ~400.

# In-game (human / agent with game lock) — values only in the log, outside the repo:
VICTORY_TRACE_ROOT_VALUES=d95f558b98c9a026,2a9c3a0930911a90,53ec7735f2310af8,6962fe252045c29a \
VICTORY_TRACE_GPU_PASSES=1 \
  tools/macos/run-native.sh <game> --headless --seconds 90
# Expect before fix: "root CBV values" with trip dwords 0; after fix: non-zero; fat CB ms down.
```

---

## 4. Diagnostic (landed)

`VICTORY_TRACE_ROOT_VALUES=<hash>[,<hash>…][,dwords=N]` or `=1` — off by default, documented in `docs/native-host.md`.

At submit (`NativeHost::prep` / dispatch), for matching pipeline names: logs `root constant values` / `root CBV values` with slot, word count, `nonzero_u32`, and hex `u32` words — **no addresses**. Default 48 dwords (covers byte `0xa8`). Cap: 8 lines per pipeline name, 512 process-wide.

Trip dwords to read on the value line:

- `d95f`: words **20–21**
- `2a9c` / `6962`: **36–37** (and **42**)
- `53ec`: **32–33** (and **42**)

---

## Tests

```
cargo test -p victory-gpu -p victory-metal -p victory-shader --target-dir target-rca
# includes root_values_filter_matches_hash_substrings_and_dwords
```

## Status

- **CONFIRMED:**
  - Per-hash root CBV slot and trip dword offsets (ISA + `--cost` headers).
  - `af1d` has no root CBV; `6d05` ignores root fill; `1c88*` not in fat compute CB.
  - Host bind path: `Root::View(va)` → Shared wrap → GPU VA in `RootArgs`; content not copied.
  - `dropped_unset_root=0` only means the slot is `Some`; zero pages still count as set.
  - Offline zero vs `u32:1` cost table (stalls / hang vs BW floor).
- **ASSUMED:**
  - In-game title pages at the bound CBV VA are zero / wrong at those dwords (timing analogy).
  - Producer miss (null UAV fill, dropped copy, unregistered upload) rather than a wrong Metal GPU VA.
  - Hangers in-game are not all-zero for the full ~84 s path (else CB ≫ 59 ms).
- **BLOCKED:** none for offline. Exact in-game dword dump needs the new diagnostic on a warm run (no game in this RCA).
