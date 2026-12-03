# DESC-DEPS — three dependencies of “finished entry in the slot”

Date: 2026-12-01  
Worktree: `upstream/wt-consall` (`perf/consol-all`)  
Mode: **read-only** (no build, no game run, no code edits)

Review claim: write the finished 24-byte Metal `IRDescriptorTableEntry` into the title’s 32-byte descriptor slot at `Create*View`, keep 8 bytes of tag, so title memcpy moves finished entries and per-frame resolve / stamps / store marks / `table_entries_skipped` / remirror go away.

---

## (a) Does the title write the slot, or expect content other than our tag?

**Verdict: HOLDS** (view heaps) — slot is host-owned scratch; title only copies our bytes.  
**Sampler heaps: FAILS** for 24+8 (stride 16).

| Fact | Deciding site |
|---|---|
| View stride is **32**, sampler **16** | `crates/victory-gpu/src/descriptor.rs:325-326` (`increment`) |
| Module contract: title copies whole descriptors as bytes; host leaves `[tag, index, generation]` | `descriptor.rs:1-7`, `544-549`; `native/descriptors.rs:1-7` |
| Create*View write is only 12 bytes: `[VIEW_TAG, i, generation]` | `descriptor.rs:569`, `:609` |
| Host remirror / mirror reads **only 12 bytes** | `native/host.rs:588-602` (`record_at` / `record_loaded`) |
| Non-`VIEW_TAG` non-zero → `RecordError::Foreign` | `descriptor.rs:713-714` |
| Device `CopyDescriptors` is raw `memcpy` of slot bytes | `descriptor.rs:815-821` |
| Title plain-store copies of tagged records are the remirror reason (not RDNA invent) | `native/tests.rs:652-678`; `reports/change-proportional.md` (#43) |

Native path never writes RDNA image descriptors into the slot (Windows `descriptor/host` does). If the title expected RDNA layout in the CPU-visible slot, today’s tag-only Create*View would already be wrong. Code + tests treat the slot as opaque host tags the title memcpys.

**24 + 8 = 32** fits a view slot; trailing/leading 8 bytes are unused today (only first 12 written). Sampler slots are 16 bytes — cannot hold a 24-byte IR entry + tag.

**Frame counters that would confirm on box:** `device_mirrors`, `mirrors`, `remirror`, `table_entries_skipped`, `miss_foreign` (should stay ~0 if title never invents non-tag content). A `VICTORY_TRACE_DESCRIPTORS` / store-sites dump showing only copies of prior Create*View records (no foreign first-dword) would seal it.

**Status:** **CONFIRMED** for “title does not invent non-tag content; 24+8 fits views.” **ASSUMED** that title never *reads* slot bytes for CPU meaning beyond copy (no title disassembly in-repo; behaviour already matches tag-only).

---

## (b) Are buffer addresses stable (so gpuVA is arithmetic)? One Metal buffer over title memory?

**Verdict: FAILS** as the review’s “ONE Metal buffer over title memory” precondition.  
**Partial HOLD:** within one live pool wrap, gpuVA **is** arithmetic and cached.

| Fact | Deciding site |
|---|---|
| gpuVA = cached `MTLBuffer.gpuAddress()` + `(title − base)` | `crates/victory-metal/src/metal.rs:1074-1080` (`gpu_address`) |
| Wrap is `newBufferWithBytesNoCopy` Shared | `metal.rs:959-979` (`wrap_title_memory`) |
| **One wrap per pool id**, not one process-wide buffer | `crates/victory-gpu/src/native/host.rs:2041-2049` (`pool_buffer`) |
| Span / multi-pool ranges get separate wraps or stitches; spans can be **replaced** (new buffer → new gpu base) | `host.rs:299-317`, `:1442-1459`, retired-span path |
| Pool release drops the wrap; later mirrors make new ones | `host.rs:1564-1594` (`forget_released`) |
| `VICTORY_METAL_PHYSICAL_HEAPS=1`: physical section is one Shared MTLBuffer; title VA remapped onto its pages; gpu stored at create, slice arithmetic | `crates/victory-metal/src/physical.rs:57-91`, `:150-165`; wired in `xmem_physical.rs:166-190` |
| **Descriptor heap Metal buffer is separate** — `newBufferWithLength(count * 24)`, not a NoCopy over title slots | `crates/victory-metal/src/gfx.rs:1101-1104`, `:236-237` (`ENTRY = 24`); `heap_address` = `gpuAddress + index * 24` at `:1729-1730` |
| Title places shader-visible heap in its own memory (32×count bytes) | `descriptor.rs:905-932`, `:1273+` test |

So: resource gpuVA arithmetic HOLDS for the life of a pool wrap; it can change when that wrap is dropped/replaced. There is **already no** single Metal buffer spanning all title RAM. The finished-entry design also needs the **descriptor heap** itself to be (or alias) title slot memory; today it is a distinct 24-byte-stride buffer — that wrap **does not exist**.

**Stride clash (blocking for “GPU reads title slots”):** title indexes 32-byte slots; Metal heap indexing is 24-byte (`ENTRY`). Root-table / `ResourceDescriptorHeap[i]` math is built around 24. Putting a 24-byte IR entry at the start of each 32-byte title slot only works if heap indexing switches to stride 32 end-to-end (converter + `heap_address`). That is **not** shown as supported in-tree → **UNKNOWN** whether MSC/runtime allows it (needs a converter/unit prove, not guessed).

**Frame counters:** `title_wrap_refused`, memory / pool generation bumps correlated with remirrors of buffer views; with physical heaps on, stability of section gpu bases.

**Status:** **CONFIRMED** no single title-memory buffer; **CONFIRMED** arithmetic inside a wrap; **CONFIRMED** descriptor heap not wrapped over title slots; **UNKNOWN** 32-byte IR heap stride vs converter.

---

## (c) Lazy creation must move to create time (`texbuf_made`, `view_made`, `miss_stale`)

### `texbuf_made` (~680/frame)

| | |
|---|---|
| **Where created** | `Metal::write_typed_buffer` → `frame_time::count(TexbufMade)` at `crates/victory-metal/src/gfx.rs:1895` (cache miss path `:1870-1900`, cap `BUFFER_VIEWS = 8192` at `:122`) |
| **Who calls it** | `NativeHost::materialize_typed_buffers` at draw/dispatch prep: `host.rs:3890-3933`, wired from execute/remirror path `:5510` / `:5519` |
| **Why lazy today** | Explicit: keep Create*View/`mirror` free of Metal texture_buffer allocs across ~40k-entry heaps — `docs/native-host.md` ~1722-1734; only when bound shader has DXIL TypedBuffer |
| **Move to Create*View?** | Mechanically yes (call `write_typed_buffer` from `mirror_record` instead of setting `typed_pending`). |
| **What breaks** | Eager `MTLTextureTypeTextureBuffer` for every typed-capable view at create (memory + residency bookkeeping); create-time may run **before** title memory is mapped → null/pending path `host.rs:3094-3127` still needs a later fix-up; alignment fallback already demotes to raw (`gfx.rs:1850-1866`). Deletes the binding-gated filter that avoids unused views. |

**Counter:** `texbuf_made` / `texbuf_cached` / `typed_views`.

### `view_made`

| | |
|---|---|
| **Where created** | `Metal::create_texture_view` → `ViewMade` at `gfx.rs:2089` (cache `:2069-2094`, cap `TEXTURE_VIEWS = 64` at `:123`) |
| **Who calls it** | `mirror_record` image path `host.rs:3204-3215` (also attachments elsewhere). Create*View already reaches this via `glue::mirror` → `host.mirror` (`glue.rs:2332+`). |
| **Move to create time?** | Device Create*View **already** creates views at mirror/apply time. Remaining `view_made` is mostly **remirror of title-copied slots** and cache misses after `TEXTURE_VIEWS` clear. |
| **What breaks if “only at Create*View, never remirror”** | Pending/unrealized/evicted textures: mirror returns without a finished entry (`host.rs:3158-3178`); depth-twin plane views; title copies that land before the resource exists. Finished bytes in the slot still need an invalidation story when the Metal view object dies. |

**Counter:** `view_made` / `view_cached`.

### `miss_stale` (~1.8k)

| | |
|---|---|
| **Where** | `cached_mirror` returns `Miss::Stale` when stamp/span/kind fail: `native/mirror_cache.rs:100-111`; metric via `MissCounter` + `Miss::metric` `:39-44` |
| **Not a Metal object create** | It is cache invalidation during remirror/reuse. |
| **“Move to create time”?** | N/A — there is nothing to create. Deleting remirror/cache removes the counter. Resource release / pool remap / span version bump (`mirror_cache.rs:107`) still must invalidate any finished entry the title has copied. |

**Counter:** `miss_stale` / `miss_cold` / `miss_evicted` / `mirror_cached`.

**Verdict (c): HOLDS that all three are lazy relative to “finished entry lives only after remirror/materialize”; FAILS that they can all simply move to Create*View without a replacement invalidation + residency story.** Texbuf move is the sharpest cost regression risk (documented).

**Status:** **CONFIRMED** call sites; **ASSUMED** world `texbuf_made`≈680 is almost entirely materialize-gated (matches design); run would confirm with `typed_buffers` shaders vs Create*View volume.

---

## Go / no-go on building the finished-entry fix

### **NO-GO** (as stated: delete remirror by parking finished IR entries in title slots)

Blocking from code alone:

1. **(b)** Descriptor heap is not a NoCopy wrap of title slots; Metal stride is **24**, title stride is **32**. Without a proven 32-byte IR heap index path, GPU cannot “just read” title slots.
2. **(b)** No single buffer over all title memory; resource gpuVA can change on pool release / span replace — baked absolute gpuVA in a copied slot goes stale without a remirror-like repair.
3. **(c)** Typed-buffer views are deliberately **not** finished at Create*View; moving them there reopens the ~40k-entry allocation problem. Pending textures never finish at create.
4. **(a)** Sampler heaps remain 16-byte — finished-entry-in-slot cannot cover samplers the same way.

**(a)** alone is not the blocker for view heaps.

### What a run would still have to prove (if redesigning toward a narrower GO)

| Prove | How |
|---|---|
| Title never invents foreign slot dwords | World band + `miss_foreign` / descriptor trace; compare Create*View destinations vs plain-store destinations |
| Placed descriptor heap range is NoCopy-wrappable (page align / one mapping) | One-shot log of heap `start`/`size` vs `wrap_title_memory` success; counter `title_wrap_refused` |
| Converter accepts 32-byte table stride (or packed layout) | Offline MSC + `heap_tests` with stride-32 `heap_address` |
| Pool gpu bases never change while descriptors naming them stay live (or measure repair rate) | Trace pool release vs remirror of buffer entries |
| Eager texbuf at create is affordable | A/B `texbuf_made`, `metal allocated`, `heap_set_mb`, wall/lock |

### Labels

| Dependency | Code verdict | Evidence class |
|---|---|---|
| (a) slot ownership / tag-only | **HOLDS** (views); sampler **FAILS** size | **CONFIRMED** |
| (b) one buffer + stable gpuVA | **FAILS** (one buffer / desc heap wrap); arithmetic **HOLDS** per wrap; stride **UNKNOWN** | **CONFIRMED** / **UNKNOWN** |
| (c) lazy → create time | **FAILS** as a free move (texbuf + pending images); sites **CONFIRMED** | **CONFIRMED** |

**Overall: BLOCKED** on building the full remirror-deletion fix until (b) heap-wrap + stride and (c) typed/pending finish rules are redesigned. Do not treat (a) as the open question.
