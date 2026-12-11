# magnuzu-core

Zero-GPU domain logic for Magnuzu. This crate has no GPU, I/O, or network dependencies. Backends, the server, and the residency crate all depend on it.

## Usage

```rust
use magnuzu_core::{select_backend, HardwareProfile};

let profile = HardwareProfile::probe();
let (backend, tiers) = select_backend(&profile);
```

Run the tests with `cargo test -p magnuzu-core`.

## Modules

| Module | Contents |
|---|---|
| `hardware` | `HardwareProfile::probe()`, `select_backend()`, `BackendKind`, `TierPolicy`, `GfxArch`, `SUPPORTED_GFX`. |
| `backend` | `ExecutionBackend` trait, `BackendError`, `BackendResult`. |
| `speculative` | `HostSuffixMatcher` (`WAYS = 16`, match range 6..=128) and `DraftTree`. |
| `engram` | `ngram_row()` (FNV-1a hash) and `EngramTable` (bounds-checked row gather). |
| `context_cache` | `DoubleBufferedContext`, `ContextRouter` (cosine routing), `slab_aligned_len()`. |

## Feature flags

- `vulkan`: allows `select_backend` to return `VulkanMagnitude` for AMD, Intel, and non-sm_86/89/120 NVIDIA GPUs. Without it, those fall back to `CpuReference`.
- `rocm`: allows `select_backend` to return `AmdRocm` for AMD GPUs whose `gfx` target is in `SUPPORTED_GFX` (`gfx1030`, `gfx1100`, `gfx90a`, `gfx942`). Without it, those AMD GPUs use the Vulkan or CPU fallback.

## Behavior notes

- `probe()` uses `nvidia-smi` for NVIDIA (first GPU only), `rocminfo` for the AMD `gfx` target and `rocm-smi --showmeminfo vram` for AMD VRAM, `/proc/meminfo` on Linux, and `sysctl hw.memsize` on macOS. On Apple Silicon it reports the unified pool as the GPU budget, which approximates the wired Metal limit.
- `HostSuffixMatcher::propose` returns the continuation of the longest earlier match of the current suffix. Ties go to the most recent position. It returns an empty vector when nothing matches.
- `EngramTable::gather` is a scalar row copy. A SIMD path can replace it without changing the interface.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design of this crate and its boundaries.
