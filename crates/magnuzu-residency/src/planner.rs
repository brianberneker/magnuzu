//! Marginal-value expert placement across VRAM, RAM, and NVMe.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Vram,
    Ram,
    Nvme,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertStat {
    pub id: u32,
    pub bytes: u64,
    /// Fraction of tokens that route to this expert.
    pub activation_rate: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierBudgets {
    pub vram_bytes: u64,
    pub ram_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierPlan {
    /// `(expert id, tier)` pairs in descending marginal value.
    pub placements: Vec<(u32, Tier)>,
}

impl TierPlan {
    pub fn tier_of(&self, expert: u32) -> Option<Tier> {
        self.placements
            .iter()
            .find(|(id, _)| *id == expert)
            .map(|(_, t)| *t)
    }
}

/// Greedily assigns experts by marginal value (`activation_rate / bytes`).
///
/// With `unified_memory` set, the RAM budget is treated as zero. The RAM tier
/// collapses, so overflow goes straight from the shared arena to NVMe.
pub fn plan_tiers(experts: &[ExpertStat], budgets: TierBudgets, unified_memory: bool) -> TierPlan {
    let ram_budget = if unified_memory { 0 } else { budgets.ram_bytes };
    let mut order: Vec<&ExpertStat> = experts.iter().collect();
    order.sort_by(|a, b| {
        marginal_value(b)
            .partial_cmp(&marginal_value(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.id.cmp(&b.id))
    });

    let mut vram_left = budgets.vram_bytes;
    let mut ram_left = ram_budget;
    let placements = order
        .into_iter()
        .map(|e| {
            let tier = if e.bytes <= vram_left {
                vram_left -= e.bytes;
                Tier::Vram
            } else if e.bytes <= ram_left {
                ram_left -= e.bytes;
                Tier::Ram
            } else {
                Tier::Nvme
            };
            (e.id, tier)
        })
        .collect();
    TierPlan { placements }
}

fn marginal_value(e: &ExpertStat) -> f32 {
    if e.bytes == 0 {
        f32::INFINITY
    } else {
        e.activation_rate / e.bytes as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expert(id: u32, bytes: u64, rate: f32) -> ExpertStat {
        ExpertStat {
            id,
            bytes,
            activation_rate: rate,
        }
    }

    #[test]
    fn hottest_dense_experts_fill_vram_first() {
        let experts = [
            expert(0, 100, 0.1),
            expert(1, 100, 0.5),
            expert(2, 100, 0.2),
        ];
        let budgets = TierBudgets {
            vram_bytes: 200,
            ram_bytes: 0,
        };
        let plan = plan_tiers(&experts, budgets, false);
        assert_eq!(plan.tier_of(1), Some(Tier::Vram));
        assert_eq!(plan.tier_of(2), Some(Tier::Vram));
        assert_eq!(plan.tier_of(0), Some(Tier::Nvme));
    }

    #[test]
    fn unified_memory_collapses_the_ram_tier() {
        let experts = [expert(0, 100, 0.9), expert(1, 100, 0.8)];
        let budgets = TierBudgets {
            vram_bytes: 100,
            ram_bytes: 1000,
        };
        let plan = plan_tiers(&experts, budgets, true);
        assert!(plan.placements.iter().all(|(_, t)| *t != Tier::Ram));
        assert_eq!(plan.tier_of(1), Some(Tier::Nvme));
    }

    #[test]
    fn discrete_overflow_uses_ram_before_nvme() {
        let experts = [expert(0, 100, 0.9), expert(1, 100, 0.8)];
        let budgets = TierBudgets {
            vram_bytes: 100,
            ram_bytes: 100,
        };
        let plan = plan_tiers(&experts, budgets, false);
        assert_eq!(plan.tier_of(0), Some(Tier::Vram));
        assert_eq!(plan.tier_of(1), Some(Tier::Ram));
    }
}
