# magnuzu-residency

Expert placement and memory bookkeeping for Magnuzu. It decides which experts live in which tier, maps experts to arena slots, and checks dispatch invariants. It does not allocate GPU memory or move bytes. Backends call into it.

## Usage

```rust
use magnuzu_residency::arena::{Acquire, ExpertArena};
use magnuzu_residency::planner::{plan_tiers, ExpertStat, TierBudgets};

let mut arena = ExpertArena::new(256, 32, 4 << 20);
match arena.acquire(17) {
    Acquire::Hit { slot } | Acquire::Miss { slot, .. } => { /* slot offset: arena.slot_offset(slot) */ }
}
```

Run the tests with `cargo test -p magnuzu-residency`. Property tests use `proptest`.

## Modules

| Module | Contents |
|---|---|
| `planner` | `plan_tiers()` greedy placement by `activation_rate / bytes`. `TierPlan::tier_of()`. |
| `arena` | `ExpertArena`: fixed slots, LRU eviction, atomic expert -> slot indirection (`resolve`). |
| `contracts` | `is_valid_*` pure checks and `verify_*` wrappers that `debug_assert!`. |

## Behavior notes

- **Planner.** Experts are sorted by marginal value, with ties broken by id. Each goes to VRAM if it fits, then RAM, then NVMe. A zero-byte expert has infinite value. With `unified_memory` set, the RAM budget is treated as zero, so overflow goes straight to NVMe.
- **Arena.** `acquire` takes `&mut self`. The indirection table is `AtomicU32`, so readers can call `resolve` through a shared reference without locks. Writers stay serialized by the borrow checker.
- **Contracts.** Checks run only in debug and test builds. In release builds the `verify_*` calls compile away. The `is_valid_*` functions always work and are safe to call anywhere.

## Invariants

- For slot `s`, the arena offset must equal `s * slot_bytes` and must lie inside the arena.
- VMM offsets must be multiples of 2 MiB (`VMM_PAGE_BYTES`).
- Every Engram row index must be less than the table row count.
- After `acquire(e)`, `resolve(e)` returns the slot that `acquire` reported.

## Dependencies

No workspace dependencies. Dev-dependency: `proptest`.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design of this crate.
