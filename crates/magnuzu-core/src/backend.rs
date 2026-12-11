//! The `ExecutionBackend` contract implemented by every compute backend.

use std::fmt;

use crate::hardware::BackendKind;
use crate::speculative::DraftTree;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    /// The operation exists in the contract but the backend has not implemented it yet.
    Unimplemented(&'static str),
    InvalidInput(String),
    Device(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unimplemented(op) => write!(f, "not implemented: {op}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Device(msg) => write!(f, "device error: {msg}"),
        }
    }
}

impl std::error::Error for BackendError {}

pub type BackendResult<T> = Result<T, BackendError>;

/// Backends receive raw token slices and slot-indirection state. They must not
/// add dynamic dispatch inside per-token inner loops.
pub trait ExecutionBackend {
    fn kind(&self) -> BackendKind;

    /// Processes the prompt and fills the KV/state caches.
    fn prefill(&mut self, tokens: &[u32]) -> BackendResult<()>;

    /// Produces the next token for the current sequence.
    fn decode_step(&mut self) -> BackendResult<u32>;

    /// Verifies a draft tree in one tree-attention pass and returns the number
    /// of accepted draft tokens.
    fn verify_tree(&mut self, tree: &DraftTree) -> BackendResult<usize>;

    /// Copies the given Engram rows into `out`, which must hold `rows.len() * row_bytes` bytes.
    fn gather_engram(&self, rows: &[u32], out: &mut [u8]) -> BackendResult<()>;
}
