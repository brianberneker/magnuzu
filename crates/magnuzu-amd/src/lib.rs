//! AMD execution backend (ROCm).
//!
//! Skeleton: target validation and code-object naming are real. Kernel dispatch
//! returns `BackendError::Unimplemented` until the ROCm runtime and kernels land.

use magnuzu_core::hardware::BackendKind;
use magnuzu_core::speculative::DraftTree;
use magnuzu_core::{BackendError, BackendResult, ExecutionBackend, GfxArch, SUPPORTED_GFX};

/// Code object file name for a kernel at a given ROCm target, e.g. `fitq_trellis_gemv_gfx1100.hsaco`.
pub fn code_object_file_name(kernel: &str, arch: GfxArch) -> String {
    format!("{kernel}_{}.hsaco", arch.name())
}

pub struct AmdRocmBackend {
    arch: GfxArch,
}

impl AmdRocmBackend {
    /// Accepts only the ROCm targets in [`SUPPORTED_GFX`].
    pub fn new(arch: GfxArch) -> BackendResult<Self> {
        if SUPPORTED_GFX.contains(&arch) {
            Ok(Self { arch })
        } else {
            Err(BackendError::InvalidInput(format!(
                "{} has no dedicated ROCm backend",
                arch.name()
            )))
        }
    }

    pub fn arch(&self) -> GfxArch {
        self.arch
    }
}

impl ExecutionBackend for AmdRocmBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::AmdRocm
    }

    fn prefill(&mut self, _tokens: &[u32]) -> BackendResult<()> {
        Err(BackendError::Unimplemented("AmdRocmBackend::prefill"))
    }

    fn decode_step(&mut self) -> BackendResult<u32> {
        Err(BackendError::Unimplemented("AmdRocmBackend::decode_step"))
    }

    fn verify_tree(&mut self, _tree: &DraftTree) -> BackendResult<usize> {
        Err(BackendError::Unimplemented("AmdRocmBackend::verify_tree"))
    }

    fn gather_engram(&self, _rows: &[u32], _out: &mut [u8]) -> BackendResult<()> {
        Err(BackendError::Unimplemented("AmdRocmBackend::gather_engram"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_objects_are_named_by_target() {
        let arch = GfxArch::parse("gfx90a").expect("valid gfx name");
        assert_eq!(
            code_object_file_name("fitq_trellis_gemv", arch),
            "fitq_trellis_gemv_gfx90a.hsaco"
        );
    }

    #[test]
    fn rejects_targets_without_a_backend() {
        let rdna1 = GfxArch::parse("gfx1010").expect("valid gfx name");
        assert!(AmdRocmBackend::new(rdna1).is_err());
        let rdna3 = GfxArch::parse("gfx1100").expect("valid gfx name");
        let backend = AmdRocmBackend::new(rdna3).expect("gfx1100 is supported");
        assert_eq!(backend.kind(), BackendKind::AmdRocm);
    }
}
