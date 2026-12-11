# magnuzu-residency: Architecture

## Role

`magnuzu-residency` turns hardware budgets and expert statistics into placements and slot assignments. It works only on integers and indices. It owns no buffers, so the same logic applies whether the bytes end up in a Metal `StorageModeShared` buffer, CUDA VMM pages, or a Vulkan arena.

## Components

### Tier planner (`planner.rs`)

This is the three-tier marginal-value planner from `magnitude`, with the unified-memory collapse added.

```
experts ──sort by activation_rate/bytes──► greedy fill
                                           ├─ VRAM budget
                                           ├─ RAM budget  (0 when unified_memory)
                                           └─ NVMe (unbounded)
```

The placement is greedy, not optimal. Each expert is placed in the first tier with room, which keeps the planner O(n log n) and predictable. A large, hot expert can be skipped for a smaller, cooler one when it does not fit the remaining budget.

### Expert arena (`arena.rs`)

`ExpertArena` is a fixed set of `slot_count` slots of `slot_bytes` each.

- `slot_owner[s]` says which expert occupies slot `s`.
- `indirection[e]` says which slot holds expert `e`, or `NO_SLOT`. It is `AtomicU32`.
- `last_used[s]` plus a monotonic `clock` drives LRU eviction.

`acquire` first checks the indirection table. On a hit it updates recency. On a miss it uses a free slot, or else evicts the least-recently-used slot. Eviction clears the evicted expert's indirection entry before the new one is written. The result records the evicted expert, so the caller knows which bytes to overwrite.

Backends pass `slot_offset(slot)` into dispatch. Offsets are computed as `slot * slot_bytes`, not stored per expert.

### Contracts (`contracts.rs`)

Each invariant has a pure `is_valid_*` predicate and a `verify_*` assertion built on `debug_assert!`.

| Contract | Predicate | Used by |
|---|---|---|
| Slot dispatch | slot in range, offset == slot * slot_bytes, offset + slot_bytes <= arena | `ExpertArena::acquire` |
| VMM alignment | offset % 2 MiB == 0 | `magnuzu-cuda::vmm` |
| Engram bounds | every row < table rows | backend gather paths |

The predicates use checked arithmetic, so a large slot index cannot wrap and falsely pass the check.

## Design decisions

- **Why `AtomicU32` for the indirection table, if writes need `&mut`?** Readers can resolve experts through a shared reference, for example from a decode thread while a prefetch thread holds the arena behind an `Arc`. Atomics make that read safe without a lock. Writes still need exclusive access, so the borrow checker prevents races between writers.
- **Why contracts use `debug_assert!`?** The checks guard hot dispatch paths. Release builds keep the cost at zero. Tests and debug builds still panic on violations, and property tests cover the predicates.

## Limits

- The planner does not account for bytes already resident. It produces a fresh plan each time.
- The arena does not know about GPU memory. Allocation, mapping, and eviction I/O belong to the backend.
