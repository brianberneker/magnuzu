//! CUDA Virtual Memory Management expert arena plan (2 MB pages).

use magnuzu_residency::contracts::{verify_vmm_page_alignment, VMM_PAGE_BYTES};

/// Page-granular layout of an expert arena. Physical mapping (`cuMemCreate` / `cuMemMap`) is not wired yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmArenaPlan {
    pub pages: u64,
}

impl VmmArenaPlan {
    /// Rounds `bytes` up to whole VMM pages.
    pub fn for_bytes(bytes: u64) -> Self {
        Self {
            pages: bytes.div_ceil(VMM_PAGE_BYTES),
        }
    }

    pub fn total_bytes(&self) -> u64 {
        self.pages * VMM_PAGE_BYTES
    }

    /// Byte offset of page `index`, checked against the VMM alignment contract.
    pub fn page_offset(&self, index: u64) -> Option<u64> {
        if index >= self.pages {
            return None;
        }
        let offset = index * VMM_PAGE_BYTES;
        verify_vmm_page_alignment(offset);
        Some(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_up_to_whole_pages() {
        let plan = VmmArenaPlan::for_bytes(VMM_PAGE_BYTES + 1);
        assert_eq!(plan.pages, 2);
        assert_eq!(plan.total_bytes(), 2 * VMM_PAGE_BYTES);
        assert_eq!(plan.page_offset(1), Some(VMM_PAGE_BYTES));
        assert_eq!(plan.page_offset(2), None);
    }
}
