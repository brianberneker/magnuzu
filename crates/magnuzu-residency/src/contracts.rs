//! Checked execution contracts: slot bounds, VMM page alignment, and Engram gather bounds.
//!
//! The `is_valid_*` functions are pure checks. The `verify_*` functions assert
//! them with `debug_assert!`, so they panic in debug and test builds and compile
//! to nothing in release.

/// CUDA VMM physical page size.
pub const VMM_PAGE_BYTES: u64 = 2 * 1024 * 1024;

pub fn is_valid_slot_dispatch(
    slot: u32,
    offset: u64,
    slot_count: u32,
    slot_bytes: u64,
    arena_bytes: u64,
) -> bool {
    if slot >= slot_count {
        return false;
    }
    let Some(expected) = u64::from(slot).checked_mul(slot_bytes) else {
        return false;
    };
    offset == expected
        && offset
            .checked_add(slot_bytes)
            .is_some_and(|end| end <= arena_bytes)
}

pub fn verify_slot_dispatch(
    slot: u32,
    offset: u64,
    slot_count: u32,
    slot_bytes: u64,
    arena_bytes: u64,
) {
    debug_assert!(
        is_valid_slot_dispatch(slot, offset, slot_count, slot_bytes, arena_bytes),
        "invalid expert slot dispatch: slot={slot} offset={offset} slot_count={slot_count} slot_bytes={slot_bytes} arena_bytes={arena_bytes}"
    );
}

pub fn is_vmm_page_aligned(offset: u64) -> bool {
    offset % VMM_PAGE_BYTES == 0
}

pub fn verify_vmm_page_alignment(offset: u64) {
    debug_assert!(
        is_vmm_page_aligned(offset),
        "offset {offset} is not aligned to the {VMM_PAGE_BYTES}-byte VMM page"
    );
}

pub fn is_engram_gather_in_bounds(rows: &[u32], table_rows: u32) -> bool {
    rows.iter().all(|&r| r < table_rows)
}

pub fn verify_engram_gather_bounds(rows: &[u32], table_rows: u32) {
    debug_assert!(
        is_engram_gather_in_bounds(rows, table_rows),
        "engram gather index out of bounds for table of {table_rows} rows"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const SLOT_BYTES: u64 = 1 << 20;

    proptest! {
        #[test]
        fn in_range_dispatch_is_valid(slot_count in 1u32..512, slot in 0u32..512) {
            prop_assume!(slot < slot_count);
            let offset = u64::from(slot) * SLOT_BYTES;
            let arena = u64::from(slot_count) * SLOT_BYTES;
            prop_assert!(is_valid_slot_dispatch(slot, offset, slot_count, SLOT_BYTES, arena));
            verify_slot_dispatch(slot, offset, slot_count, SLOT_BYTES, arena);
        }

        #[test]
        fn misaligned_dispatch_is_rejected(slot_count in 2u32..512, slot in 0u32..511, skew in 1u64..SLOT_BYTES) {
            prop_assume!(slot < slot_count);
            let offset = u64::from(slot) * SLOT_BYTES + skew;
            let arena = u64::from(slot_count) * SLOT_BYTES;
            prop_assert!(!is_valid_slot_dispatch(slot, offset, slot_count, SLOT_BYTES, arena));
        }

        #[test]
        fn page_alignment_matches_modulo(pages in 0u64..1_000_000, skew in 0u64..VMM_PAGE_BYTES) {
            prop_assert!(is_vmm_page_aligned(pages * VMM_PAGE_BYTES));
            prop_assert_eq!(is_vmm_page_aligned(pages * VMM_PAGE_BYTES + skew), skew == 0);
        }

        #[test]
        fn engram_bounds_match_definition(rows in proptest::collection::vec(0u32..1000, 0..64), table in 1u32..1000) {
            prop_assert_eq!(is_engram_gather_in_bounds(&rows, table), rows.iter().all(|&r| r < table));
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "invalid expert slot dispatch")]
    fn out_of_bounds_slot_panics_in_debug() {
        verify_slot_dispatch(4, 4 * SLOT_BYTES, 4, SLOT_BYTES, 4 * SLOT_BYTES);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "not aligned")]
    fn unaligned_vmm_offset_panics_in_debug() {
        verify_vmm_page_alignment(VMM_PAGE_BYTES + 1);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "out of bounds")]
    fn engram_out_of_bounds_panics_in_debug() {
        verify_engram_gather_bounds(&[10], 10);
    }
}
