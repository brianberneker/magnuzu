# Magnuzu – Copilot Instructions

Magnuzu is a 100% pure-Rust, hardware-gated hybrid inference engine for sparse MoE and hybrid linear-attention models. Every change must obey these guardrails. See `ARCHITECTURE.md` for the full design.

1. **Pure Rust workspace.** Do not add Zig, CMake, Python bindings, Node/Bun wrappers, or C++ runtime frameworks. The only non-Rust sources allowed are `.metal` shaders (compiled with `xcrun metal` in `crates/magnuzu-metal/build.rs`), `.cu` kernels (compiled to `.ptx` with `nvcc` in `crates/magnuzu-cuda/build.rs`), and `.hip` kernels (compiled to per-target `.hsaco` code objects with `hipcc --genco` in `crates/magnuzu-amd/build.rs`, once that build script lands).

2. **Intersectional design, no monolith.** Keep the crate boundaries: `magnuzu-core` (zero-GPU logic), `magnuzu-residency` (slot arena, tiering, contracts), `magnuzu-io` (direct/mmap I/O, format parsers), `magnuzu-metal`, `magnuzu-cuda`, `magnuzu-amd`, `magnuzu-server`. Collapse the RAM tier to zero when `unified_memory == true`. Do not add `sm_120`-only gates that exclude `sm_86` or `sm_89`.

3. **Hardware-gated execution.** Backend and tier selection happens only in `magnuzu_core::select_backend(&HardwareProfile)`. New backends implement `ExecutionBackend` and must be reachable through that selection, not hard-coded at call sites.

4. **Dual-transport OpenAI IPC.** `magnuzu-server` serves identical routes (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) over a local socket (Unix Domain Socket or Windows Named Pipe) and optional TCP HTTP. `--socket`/`--no-socket` and `--http`/`--no-http` must independently disable transports. Route all transports through the same `serve_connection` and router.

5. **Lean code.** Avoid trait-object graphs in hot decode loops. Pass raw buffer offsets and slot indirection tables directly into backend calls. Use `debug_assert!`-based contracts from `magnuzu_residency::contracts` for bounds and alignment invariants.

Additional rules:
* Platform-specific code uses `#[cfg(target_os = ...)]` or `#[cfg(feature = ...)]`. `cargo check --workspace` must pass on Linux without GPU toolchains.
* Only comment code that needs clarification.
* Add tests for new behavior in the same crate's `#[cfg(test)]` module.
