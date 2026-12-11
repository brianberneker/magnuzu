//! NVIDIA execution backend.
//!
//! Skeleton: PTX file naming, the VMM arena plan, and backend-kind validation
//! are real. Kernel dispatch returns `BackendError::Unimplemented` until the
//! cudarc runtime and kernels land.

pub mod vmm;

use magnuzu_core::hardware::BackendKind;
use magnuzu_core::speculative::DraftTree;
use magnuzu_core::{BackendError, BackendResult, ExecutionBackend};

/// Directory holding the compiled PTX, present only when built with the `cuda` feature.
pub const PTX_DIR: Option<&str> = option_env!("MAGNUZU_PTX_DIR");

/// Compute capabilities that have dedicated PTX builds.
pub const SUPPORTED_SM: [(u32, u32); 3] = [(8, 6), (8, 9), (12, 0)];

/// PTX file name for a kernel at a given compute capability, e.g. `fitq_trellis_gemv_sm86.ptx`.
pub fn ptx_file_name(kernel: &str, sm: (u32, u32)) -> String {
    format!("{kernel}_sm{}{}.ptx", sm.0, sm.1)
}

pub struct CudaBackend {
    kind: BackendKind,
}

impl CudaBackend {
    pub fn new(kind: BackendKind) -> BackendResult<Self> {
        match kind {
            BackendKind::CudaAmpere | BackendKind::CudaAda | BackendKind::CudaBlackwell => {
                Ok(Self { kind })
            }
            other => Err(BackendError::InvalidInput(format!(
                "{other:?} is not a CUDA backend kind"
            ))),
        }
    }
}

impl ExecutionBackend for CudaBackend {
    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn prefill(&mut self, _tokens: &[u32]) -> BackendResult<()> {
        Err(BackendError::Unimplemented("CudaBackend::prefill"))
    }

    fn decode_step(&mut self) -> BackendResult<u32> {
        Err(BackendError::Unimplemented("CudaBackend::decode_step"))
    }

    fn verify_tree(&mut self, _tree: &DraftTree) -> BackendResult<usize> {
        Err(BackendError::Unimplemented("CudaBackend::verify_tree"))
    }

    fn gather_engram(&self, _rows: &[u32], _out: &mut [u8]) -> BackendResult<()> {
        Err(BackendError::Unimplemented("CudaBackend::gather_engram"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_names_encode_the_arch() {
        assert_eq!(
            ptx_file_name("fitq_trellis_gemv", (8, 6)),
            "fitq_trellis_gemv_sm86.ptx"
        );
        assert_eq!(
            ptx_file_name("gdn_recurrence", (12, 0)),
            "gdn_recurrence_sm120.ptx"
        );
    }

    #[test]
    fn rejects_non_cuda_kinds() {
        assert!(CudaBackend::new(BackendKind::CudaAda).is_ok());
        assert!(CudaBackend::new(BackendKind::UzuMetal).is_err());
    }
}
