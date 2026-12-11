//! Apple Silicon execution backend.
//!
//! Skeleton: the expert slot indirection and shader bundle are wired, but
//! dispatch returns `BackendError::Unimplemented` until the Metal kernels land.

use magnuzu_core::hardware::BackendKind;
use magnuzu_core::speculative::DraftTree;
use magnuzu_core::{BackendError, BackendResult, ExecutionBackend};
use magnuzu_residency::arena::ExpertArena;

/// Path to the compiled `.metallib`, present only when built for macOS with the `metal` feature.
pub const METALLIB_PATH: Option<&str> = option_env!("MAGNUZU_METALLIB");

pub struct UzuMetalBackend {
    experts: ExpertArena,
}

impl UzuMetalBackend {
    pub fn new(experts: ExpertArena) -> Self {
        Self { experts }
    }

    pub fn experts(&self) -> &ExpertArena {
        &self.experts
    }

    pub fn experts_mut(&mut self) -> &mut ExpertArena {
        &mut self.experts
    }
}

impl ExecutionBackend for UzuMetalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::UzuMetal
    }

    fn prefill(&mut self, _tokens: &[u32]) -> BackendResult<()> {
        Err(BackendError::Unimplemented("UzuMetalBackend::prefill"))
    }

    fn decode_step(&mut self) -> BackendResult<u32> {
        Err(BackendError::Unimplemented("UzuMetalBackend::decode_step"))
    }

    fn verify_tree(&mut self, _tree: &DraftTree) -> BackendResult<usize> {
        Err(BackendError::Unimplemented("UzuMetalBackend::verify_tree"))
    }

    fn gather_engram(&self, _rows: &[u32], _out: &mut [u8]) -> BackendResult<()> {
        Err(BackendError::Unimplemented(
            "UzuMetalBackend::gather_engram",
        ))
    }
}
