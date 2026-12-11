# magnuzu-amd

AMD backend for Magnuzu, targeting ROCm. This is a stub. It validates ROCm targets and names code objects, but it has no kernels and no runtime yet. The backend is selected only when the `rocm` feature is on and the probed GPU is a supported `gfx` target.

## Build

```bash
cargo build -p magnuzu-amd --features rocm
cargo build -p magnuzu-server --features amd
```

Neither command needs ROCm installed, because the crate has no `build.rs` and no kernel sources yet. The feature only changes what `select_backend` can return.

## Supported targets

| Target | Family |
|---|---|
| `gfx1030` | RDNA2 |
| `gfx1100` | RDNA3 |
| `gfx90a` | CDNA2 |
| `gfx942` | CDNA3 |

The list is `magnuzu_core::SUPPORTED_GFX`. Other `gfx` targets, such as RDNA1 `gfx1010`, have no backend here.

## Contents

| Path | Contents |
|---|---|
| `src/lib.rs` | `AmdRocmBackend` (validates the target in `new`; every `ExecutionBackend` method returns `Unimplemented`) and `code_object_file_name()`. |

Run the tests with `cargo test -p magnuzu-amd --features rocm`. They run on any host.

## Behavior notes

- `AmdRocmBackend::new` returns `InvalidInput` for any target outside `SUPPORTED_GFX`.
- `code_object_file_name("fitq_trellis_gemv", gfx90a)` returns `fitq_trellis_gemv_gfx90a.hsaco`.
- Hardware probing is in `magnuzu-core`. It uses `rocminfo` for the target and `rocm-smi` for VRAM.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design of this crate.
