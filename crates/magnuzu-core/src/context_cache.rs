//! Hierarchical context cache: slab-aligned, double-buffered state with a
//! tag-based router.

use std::cmp::Ordering;

/// Slab alignment in bytes.
pub const SLAB_ALIGN: usize = 4096;

/// Rounds `bytes` up to the next multiple of `SLAB_ALIGN`.
pub fn slab_aligned_len(bytes: usize) -> usize {
    bytes.div_ceil(SLAB_ALIGN) * SLAB_ALIGN
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContextSlab {
    /// Fixed-dimensional tag, e.g. a pooled Qwen4 hidden state, used for routing.
    pub tag: Vec<f32>,
    pub bytes: Vec<u8>,
}

/// Two slots: writers stage into the inactive slot and publish with a single swap.
#[derive(Debug, Default)]
pub struct DoubleBufferedContext {
    slots: [ContextSlab; 2],
    active: usize,
}

impl DoubleBufferedContext {
    pub fn active(&self) -> &ContextSlab {
        &self.slots[self.active]
    }

    /// Writes into the inactive slot. Readers still see the active slot.
    pub fn stage(&mut self, tag: &[f32], bytes: &[u8]) {
        let slot = &mut self.slots[1 - self.active];
        slot.tag.clear();
        slot.tag.extend_from_slice(tag);
        slot.bytes.clear();
        slot.bytes.extend_from_slice(bytes);
    }

    pub fn publish(&mut self) {
        self.active = 1 - self.active;
    }

    pub fn write_back(&mut self, tag: &[f32], bytes: &[u8]) {
        self.stage(tag, bytes);
        self.publish();
    }
}

/// Routes queries to the named context whose active tag is most similar (cosine).
#[derive(Debug, Default)]
pub struct ContextRouter {
    entries: Vec<(String, DoubleBufferedContext)>,
}

impl ContextRouter {
    pub fn insert(&mut self, name: impl Into<String>) {
        self.entries
            .push((name.into(), DoubleBufferedContext::default()));
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut DoubleBufferedContext> {
        self.entries
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, c)| c)
    }

    pub fn route(&self, query: &[f32]) -> Option<&str> {
        self.entries
            .iter()
            .filter(|(_, c)| !c.active().tag.is_empty())
            .map(|(n, c)| (n.as_str(), cosine(&c.active().tag, query)))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
            .map(|(n, _)| n)
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_to_slabs() {
        assert_eq!(slab_aligned_len(0), 0);
        assert_eq!(slab_aligned_len(1), SLAB_ALIGN);
        assert_eq!(slab_aligned_len(SLAB_ALIGN + 1), 2 * SLAB_ALIGN);
    }

    #[test]
    fn staged_writes_are_invisible_until_publish() {
        let mut ctx = DoubleBufferedContext::default();
        ctx.write_back(&[1.0], b"old");
        ctx.stage(&[0.0, 1.0], b"new");
        assert_eq!(ctx.active().bytes, b"old");
        ctx.publish();
        assert_eq!(ctx.active().bytes, b"new");
        assert_eq!(ctx.active().tag, vec![0.0, 1.0]);
    }

    #[test]
    fn routes_to_most_similar_tag() {
        let mut router = ContextRouter::default();
        router.insert("bible");
        router.insert("scene");
        router
            .get_mut("bible")
            .unwrap()
            .write_back(&[1.0, 0.0], b"b");
        router
            .get_mut("scene")
            .unwrap()
            .write_back(&[0.0, 1.0], b"s");
        assert_eq!(router.route(&[0.1, 0.9]), Some("scene"));
        assert_eq!(router.route(&[0.9, 0.1]), Some("bible"));
    }
}
