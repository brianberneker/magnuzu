# magnuzu-metal

Apple Silicon backend for Magnuzu. It compiles the Metal shaders when the `metal` feature is on and builds on any host. Only the shader build runs on macOS. Dispatch is not implemented yet.

## Build

```bash
cargo build -p magnuzu-metal --features metal   # on macOS: compiles shaders/*.metal
```

Requires Xcode command-line tools (`xcrun metal` and `xcrun metallib`). Without the `metal` feature, or when the target is not macOS, `build.rs` does nothing.

On success, `build.rs` writes `magnuzu.metallib` to `OUT_DIR` and sets `MAGNUZU_METALLIB`. The library path is available as `magnuzu_metal::METALLIB_PATH`.

## Contents

| Path | Contents |
|---|---|
| `build.rs` | Compiles each `shaders/*.metal` to `.air`, then links them into `magnuzu.metallib`. |
| `shaders/fitq_dequant_gemv.metal` | Stub. Planned FITQ dequant GEMV. |
| `shaders/gdn_qsa_fused.metal` | Stub. Planned Gated DeltaNet with QSA attention. |
| `shaders/dflash2_tree_verify.metal` | Stub. Planned tree verification. |
| `src/lib.rs` | `UzuMetalBackend`. Owns an `ExpertArena`. Every `ExecutionBackend` method returns `Unimplemented`. |

Run the tests with `cargo test -p magnuzu-metal`. They run on any host.

## Behavior notes

- `UzuMetalBackend::kind()` always returns `BackendKind::UzuMetal`. Selection is done by `magnuzu_core::select_backend`, not here.
- The shaders are compile-checked stubs. They contain no real work yet.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design of this crate.
