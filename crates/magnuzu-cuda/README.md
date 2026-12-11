# magnuzu-cuda

NVIDIA backend for Magnuzu. It compiles the CUDA kernels to PTX for sm_86, sm_89, and sm_120 when the `cuda` feature is on. The VMM arena plan and backend-kind checks are implemented. Kernel launch and the CUDA runtime are not.

## Build

```bash
cargo build -p magnuzu-cuda --features cuda
```

Requires the CUDA Toolkit. `build.rs` runs `nvcc -ptx -arch=sm_XX` for every `kernels/*.cu` file and every target architecture. The `NVCC` environment variable overrides the compiler path. Without the `cuda` feature, the build script does nothing.

Outputs go to `OUT_DIR` as `<kernel>_sm<major><minor>.ptx`, for example `fitq_trellis_gemv_sm86.ptx`. The directory is exported as `MAGNUZU_PTX_DIR`, and `magnuzu_cuda::PTX_DIR` exposes it.

## Contents

| Path | Contents |
|---|---|
| `build.rs` | Compiles each kernel for `86`, `89`, and `120`. |
| `kernels/fitq_trellis_gemv.cu` | Stub. Planned FITQ GEMV with `mma.sync.m16n8k16` and warp-shuffle Hadamard. |
| `kernels/gdn_recurrence.cu` | Stub. Planned GDN recurrence with `cp.async` and `fp8_scaled` states. |
| `kernels/dflash2_tree_verify.cu` | Stub. Planned FP16 tree-attention verification. |
| `src/lib.rs` | `CudaBackend`, `SUPPORTED_SM`, `ptx_file_name()`. |
| `src/vmm.rs` | `VmmArenaPlan`: page-count and offset planning in 2 MiB pages. |

Run the tests with `cargo test -p magnuzu-cuda`. They run on any host.

## Behavior notes

- `CudaBackend::new` accepts only the three CUDA `BackendKind` values. Other kinds return `InvalidInput`.
- Every `ExecutionBackend` method returns `Unimplemented`.
- `VmmArenaPlan::page_offset` returns `None` past the last page. It also checks the 2 MiB alignment contract.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design of this crate.
