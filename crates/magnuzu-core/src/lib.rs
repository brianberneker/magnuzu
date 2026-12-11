//! Zero-GPU domain logic for Magnuzu.
//!
//! This crate owns hardware gating, the `ExecutionBackend` contract, the host
//! speculative drafter and DFlash-style tree builder, the Engram CPU gatherer,
//! and the double-buffered context cache. It has no GPU or I/O dependencies.

pub mod backend;
pub mod context_cache;
pub mod engram;
pub mod hardware;
pub mod speculative;

pub use backend::{BackendError, BackendResult, ExecutionBackend};
pub use hardware::{
    select_backend, BackendKind, GfxArch, GpuVendor, HardwareProfile, TierPolicy, SUPPORTED_GFX,
};
