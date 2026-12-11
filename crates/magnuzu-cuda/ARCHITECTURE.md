# magnuzu-cuda: Architecture

## Role

`magnuzu-cuda` is the NVIDIA execution backend. `select_backend` chooses it for sm_86 (`CudaAmpere`), sm_89 (`CudaAda`), and sm_120 or sm_121 (`CudaBlackwell`). These parts use discrete memory, so `TierPolicy::DiscreteThreeTier` applies: VRAM, then pinned host RAM, then NVMe.

The design avoids Blackwell-only features on purpose. Ampere and Ada run the same FITQ weights, with instruction-level substitutions.

## Components

```
   select_backend ──► CudaBackend(kind)
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
   PTX per arch (build.rs)     VmmArenaPlan (vmm.rs)
   sm86 / sm89 / sm120         2 MiB pages, cuMemMap (planned)
             │                         │
             └────────────┬────────────┘
                          ▼
             ExpertArena slots (magnuzu-residency)
```

### Multi-arch PTX (`build.rs`)

Every kernel is compiled once per architecture. Each `.ptx` file has a single target, so the loader can pick the file that matches the probed `(major, minor)`. `ptx_file_name` defines the naming scheme, and the test checks it.

Using PTX, not fatbin, keeps the driver responsible for final compilation. The same PTX also works on future architectures that the driver can JIT.

### Kernel strategy

| Kernel | Ampere/Ada substitution | Blackwell feature replaced |
|---|---|---|
| `fitq_trellis_gemv` | `mma.sync.aligned.m16n8k16` (FP16); r4096 Hadamard via `__shfl_xor_sync` | tcgen05 |
| `gdn_recurrence` | `cp.async.ca.shared.global`; `__nv_fp8_e4m3` conversion on sm_86 | TMA bulk loads |
| `dflash2_tree_verify` | FP16 `mma.sync` | none (portable) |

### VMM arena (`vmm.rs`)

`VmmArenaPlan` rounds an arena size up to whole 2 MiB pages, which is the granularity of `cuMemCreate` and `cuMemMap`. `page_offset` checks alignment with `magnuzu-residency`'s contract, so any change to the page layout trips a debug assertion. The physical mapping calls are not written yet.

## Constraints

- No `cudarc` or other CUDA crate is linked yet. The backend cannot launch kernels.
- Building with the `cuda` feature needs `nvcc` on the path. The build fails with a clear message when it is missing.
- Only sm_86, sm_89, and sm_120 have dedicated PTX. Other NVIDIA GPUs are not routed here by `select_backend`.
