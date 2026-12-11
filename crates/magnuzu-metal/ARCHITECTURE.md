# magnuzu-metal: Architecture

## Role

`magnuzu-metal` is the Apple Silicon execution backend. It is chosen when `select_backend` sees an Apple vendor with unified memory, which gives `BackendKind::UzuMetal` and `TierPolicy::UnifiedTwoTier`.

On unified memory, the CPU and GPU share one physical pool. The backend uses `MTLResourceStorageModeShared` buffers, so the expert arena and the NVMe read target are the same memory. There is no host staging tier.

## Components

```
            UzuMetalBackend
                 │ owns
                 ▼
            ExpertArena (magnuzu-residency)
                 │ slot_offset(slot)
                 ▼
  StorageModeShared MTLBuffer  ◄── direct NVMe reads (magnuzu-io, planned)
                 │
                 ▼
  shaders: fitq_dequant_gemv, gdn_qsa_fused, dflash2_tree_verify
```

### Shader build (`build.rs`)

The build script runs only when the target is macOS and the `metal` feature is on. For each `.metal` file in `shaders/`, it runs `xcrun -sdk macosx metal -c` to produce an `.air` file. It then runs `xcrun -sdk macosx metallib` on all of them to link `magnuzu.metallib`. Each source file gets a `rerun-if-changed` line. A failed compile fails the build.

### Backend (`lib.rs`)

`UzuMetalBackend` wraps `ExpertArena` and implements `ExecutionBackend`. The arena lives in the backend, so dispatch can resolve expert slots without a second lookup. The four trait methods return `BackendError::Unimplemented` for now.

## Planned design

- **Slot indirection, not contiguous weights.** Dispatch passes the arena and per-expert slot indices to the shaders. It does not bind one large weight buffer. This avoids the upfront allocation that causes OOM on 16 GB Macs.
- **Flat command-buffer ring.** Encoders are reused from a fixed ring to cut per-token allocation.
- **Kernel sources.** Gated DeltaNet and QSA attention come from `uzu`. Tree verification follows the DFlash2 structure from `nanoattention`. FITQ dequant follows `aktor-lab`.

## Constraints

- The Metal shader build and any Metal runtime code need macOS. On other hosts the crate compiles, but only the Rust code paths are exercised.
- Metal kernels are compiled ahead of time. The backend does not compile shader source at runtime.
