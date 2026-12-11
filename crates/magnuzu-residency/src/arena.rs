//! Fixed-slot LRU expert arena with an atomic expert -> slot indirection table.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::contracts;

/// Indirection value for an expert that is not resident.
pub const NO_SLOT: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Acquire {
    Hit { slot: u32 },
    Miss { slot: u32, evicted: Option<u32> },
}

/// `indirection` is atomic so readers can resolve experts without locks.
/// Mutation (`acquire`) requires `&mut self`, so writers stay serialized.
pub struct ExpertArena {
    slot_bytes: u64,
    indirection: Vec<AtomicU32>,
    slot_owner: Vec<Option<u32>>,
    last_used: Vec<u64>,
    clock: u64,
}

impl ExpertArena {
    pub fn new(expert_count: u32, slot_count: u32, slot_bytes: u64) -> Self {
        assert!(slot_count > 0, "arena needs at least one slot");
        Self {
            slot_bytes,
            indirection: (0..expert_count).map(|_| AtomicU32::new(NO_SLOT)).collect(),
            slot_owner: vec![None; slot_count as usize],
            last_used: vec![0; slot_count as usize],
            clock: 0,
        }
    }

    pub fn slot_count(&self) -> u32 {
        self.slot_owner.len() as u32
    }

    pub fn arena_bytes(&self) -> u64 {
        self.slot_owner.len() as u64 * self.slot_bytes
    }

    pub fn slot_offset(&self, slot: u32) -> u64 {
        u64::from(slot) * self.slot_bytes
    }

    /// Returns the slot holding `expert`, or `None` if it is not resident.
    pub fn resolve(&self, expert: u32) -> Option<u32> {
        let slot = self
            .indirection
            .get(expert as usize)?
            .load(Ordering::Acquire);
        (slot != NO_SLOT).then_some(slot)
    }

    /// Makes `expert` resident, evicting the least-recently-used slot if needed.
    pub fn acquire(&mut self, expert: u32) -> Acquire {
        assert!(
            (expert as usize) < self.indirection.len(),
            "expert id {expert} out of range"
        );
        self.clock += 1;
        if let Some(slot) = self.resolve(expert) {
            self.last_used[slot as usize] = self.clock;
            return Acquire::Hit { slot };
        }

        let slot = self
            .slot_owner
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| self.lru_slot());
        let evicted = self.slot_owner[slot];
        if let Some(old) = evicted {
            self.indirection[old as usize].store(NO_SLOT, Ordering::Release);
        }
        self.slot_owner[slot] = Some(expert);
        self.indirection[expert as usize].store(slot as u32, Ordering::Release);
        self.last_used[slot] = self.clock;

        let slot = slot as u32;
        contracts::verify_slot_dispatch(
            slot,
            self.slot_offset(slot),
            self.slot_count(),
            self.slot_bytes,
            self.arena_bytes(),
        );
        Acquire::Miss { slot, evicted }
    }

    fn lru_slot(&self) -> usize {
        (0..self.slot_owner.len())
            .min_by_key(|&s| self.last_used[s])
            .expect("arena has at least one slot")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn miss_then_hit() {
        let mut arena = ExpertArena::new(8, 2, 4096);
        assert_eq!(
            arena.acquire(3),
            Acquire::Miss {
                slot: 0,
                evicted: None
            }
        );
        assert_eq!(arena.acquire(3), Acquire::Hit { slot: 0 });
        assert_eq!(arena.resolve(3), Some(0));
        assert_eq!(arena.resolve(4), None);
    }

    #[test]
    fn evicts_least_recently_used_and_clears_indirection() {
        let mut arena = ExpertArena::new(8, 2, 4096);
        arena.acquire(0);
        arena.acquire(1);
        arena.acquire(0); // 1 is now LRU
        assert_eq!(
            arena.acquire(2),
            Acquire::Miss {
                slot: 1,
                evicted: Some(1)
            }
        );
        assert_eq!(arena.resolve(1), None);
        assert_eq!(arena.resolve(2), Some(1));
    }

    proptest! {
        #[test]
        fn resolve_matches_most_recent_acquire(ops in proptest::collection::vec(0u32..16, 1..200)) {
            let mut arena = ExpertArena::new(16, 4, 1 << 20);
            for expert in ops {
                let result = arena.acquire(expert);
                let slot = match result {
                    Acquire::Hit { slot } | Acquire::Miss { slot, .. } => slot,
                };
                prop_assert_eq!(arena.resolve(expert), Some(slot));
                prop_assert!(u64::from(slot) * (1 << 20) < arena.arena_bytes());
            }
        }
    }
}
