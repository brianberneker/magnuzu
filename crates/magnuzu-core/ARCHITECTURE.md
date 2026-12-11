# magnuzu-core: Architecture

## Role

`magnuzu-core` holds the decisions that do not need a GPU: which backend and tier policy to use, what the backend contract looks like, and how speculative drafts and Engram rows are computed. It is the root of the dependency graph. It depends on no other workspace crate.

```
magnuzu-core  <--  magnuzu-residency  <--  magnuzu-metal
      ^                                <--  magnuzu-cuda
      |                                <--  magnuzu-server
      +-------------------------------  magnuzu-amd
      +-------------------------------  magnuzu-server
```

## Components

### Hardware gating (`hardware.rs`)

`HardwareProfile` is a plain data struct. `probe()` fills it from the host. `select_backend(&HardwareProfile)` is a pure function that returns `(BackendKind, TierPolicy)`. Keeping selection pure makes it testable without hardware.

Selection rules:

| Profile | Backend | Tiers |
|---|---|---|
| Apple vendor, unified memory | `UzuMetal` | `UnifiedTwoTier` |
| NVIDIA `(8,6)` / `(8,9)` / `(12,0)` or `(12,1)` | `CudaAmpere` / `CudaAda` / `CudaBlackwell` | `DiscreteThreeTier` |
| AMD `gfx1030` / `gfx1100` / `gfx90a` / `gfx942`, with the `rocm` feature | `AmdRocm` | `DiscreteThreeTier` |
| Other NVIDIA, AMD, Intel | `VulkanMagnitude` if the `vulkan` feature is on, else `CpuReference` | by `unified_memory` |
| Everything else | `CpuReference` | by `unified_memory` |

The AMD row requires the `rocm` feature and a `GfxArch` in `SUPPORTED_GFX`. `HardwareProfile::probe()` fills `gfx_arch` from `rocminfo` and VRAM from `rocm-smi`. Both are unavailable on hosts without ROCm, so the profile falls back to the other rows.

`TierPolicy` follows the `unified_memory` flag. This is what lets the residency crate collapse the RAM tier.

### Backend contract (`backend.rs`)

`ExecutionBackend` has four operations: `prefill`, `decode_step`, `verify_tree`, and `gather_engram`. The trait has no generics and uses no associated types, so backends can be stored as trait objects outside hot loops. Hot loops should pass raw slices and offsets, not trait objects.

### Speculative drafting (`speculative.rs`)

- `HostSuffixMatcher` keeps the token history and a hash index. The index maps each `min_match`-token window to up to `WAYS` recent positions. `propose` verifies candidates against the history, so hash collisions cannot produce wrong drafts. It scores matches by backward length, capped at `max_match`.
- `DraftTree` is a flattened prefix tree. `from_candidates` merges candidates that share prefixes. Parents always come before children, so one tree-attention pass can process the nodes in array order.

### Engram gather (`engram.rs`)

`ngram_row` hashes a token window to a row index with FNV-1a. `EngramTable` borrows the table bytes, so it works with an mmap or pinned RAM without copying. `gather` checks row bounds and the output buffer size, and returns errors instead of panicking.

### Context cache (`context_cache.rs`)

`DoubleBufferedContext` has two slots. Writers stage into the inactive slot, and `publish` swaps the active index. Readers never see a partially written slot. `ContextRouter` routes a query vector to the context with the highest cosine similarity among those with a non-empty tag.

## Invariants

- No `unsafe` code. No GPU, network, or file I/O.
- `select_backend` must give the same answer for the same profile.
- `EngramTable::new` rejects row sizes that do not divide the table length.
- `HostSuffixMatcher::new` only accepts `6 <= min <= max <= 128`.

## Open items

- Only the public Engram scalar gather exists. A SIMD version is planned.
- `probe()` does not yet measure PCIe or NVMe bandwidth.
