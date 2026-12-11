//! Pure-Rust speculative drafting: a host suffix matcher and a draft-tree builder.

use std::collections::{HashMap, VecDeque};
use std::fmt;

/// Positions remembered per hash bucket (most recent first).
pub const WAYS: usize = 16;
pub const MIN_MATCH_LOWER: usize = 6;
pub const MIN_MATCH_UPPER: usize = 128;
pub const DEFAULT_MIN_MATCH: usize = 6;
pub const DEFAULT_MAX_MATCH: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecError {
    InvalidMatchRange { min: usize, max: usize },
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMatchRange { min, max } => write!(
                f,
                "invalid match range min={min} max={max}: require {MIN_MATCH_LOWER} <= min <= max <= {MIN_MATCH_UPPER}"
            ),
        }
    }
}

impl std::error::Error for SpecError {}

/// Indexes every `min_match`-token window of the history and proposes the
/// continuation of the longest earlier match of the current suffix.
pub struct HostSuffixMatcher {
    min_match: usize,
    max_match: usize,
    history: Vec<u32>,
    /// Window hash -> positions `p` where `history[p - min_match..p]` hashes to the key.
    index: HashMap<u64, VecDeque<usize>>,
}

impl HostSuffixMatcher {
    pub fn new(min_match: usize, max_match: usize) -> Result<Self, SpecError> {
        let valid = (MIN_MATCH_LOWER..=MIN_MATCH_UPPER).contains(&min_match)
            && min_match <= max_match
            && max_match <= MIN_MATCH_UPPER;
        if !valid {
            return Err(SpecError::InvalidMatchRange {
                min: min_match,
                max: max_match,
            });
        }
        Ok(Self {
            min_match,
            max_match,
            history: Vec::new(),
            index: HashMap::new(),
        })
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.push(token);
        }
    }

    pub fn push(&mut self, token: u32) {
        self.history.push(token);
        let len = self.history.len();
        if len < self.min_match {
            return;
        }
        let key = window_hash(&self.history[len - self.min_match..]);
        let bucket = self.index.entry(key).or_default();
        bucket.push_front(len);
        bucket.truncate(WAYS);
    }

    /// Returns up to `draft_len` tokens that followed the longest earlier match
    /// of the current suffix. Returns an empty vector when nothing matches.
    pub fn propose(&self, draft_len: usize) -> Vec<u32> {
        let len = self.history.len();
        if draft_len == 0 || len < self.min_match {
            return Vec::new();
        }
        let suffix = &self.history[len - self.min_match..];
        let Some(bucket) = self.index.get(&window_hash(suffix)) else {
            return Vec::new();
        };

        // (match length, position of the token that follows the match)
        let mut best: Option<(usize, usize)> = None;
        for &pos in bucket {
            // `pos == len` is the current suffix itself.
            if pos >= len || &self.history[pos - self.min_match..pos] != suffix {
                continue;
            }
            let mut k = 0;
            while k < self.max_match
                && k < pos
                && self.history[pos - 1 - k] == self.history[len - 1 - k]
            {
                k += 1;
            }
            if best.is_none_or(|(best_k, _)| k > best_k) {
                best = Some((k, pos));
            }
        }

        match best {
            Some((_, pos)) => self.history[pos..(pos + draft_len).min(len)].to_vec(),
            None => Vec::new(),
        }
    }
}

fn window_hash(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// A flattened prefix tree of draft candidates. Node `i` has token `tokens[i]`
/// and parent `parents[i]` (`None` for roots). Parents always precede children.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<Option<usize>>,
}

impl DraftTree {
    /// Merges candidate continuations into one tree, sharing common prefixes.
    pub fn from_candidates(candidates: &[&[u32]]) -> Self {
        let mut tree = Self::default();
        for candidate in candidates {
            let mut parent: Option<usize> = None;
            for &token in candidate.iter() {
                let existing = tree.children_of(parent).find(|&i| tree.tokens[i] == token);
                let idx = match existing {
                    Some(i) => i,
                    None => {
                        tree.tokens.push(token);
                        tree.parents.push(parent);
                        tree.tokens.len() - 1
                    }
                };
                parent = Some(idx);
            }
        }
        tree
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    fn children_of(&self, parent: Option<usize>) -> impl Iterator<Item = usize> + '_ {
        (0..self.parents.len()).filter(move |&i| self.parents[i] == parent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    #[test]
    fn proposes_continuation_of_repeated_code() {
        let mut m = HostSuffixMatcher::new(DEFAULT_MIN_MATCH, DEFAULT_MAX_MATCH).unwrap();
        m.extend(&toks("fn main() { println!(\"hi\"); }\nfn main() { println!(\"hi\"); }\nfn main() { println!("));
        assert_eq!(m.propose(4), toks("\"hi\""));
    }

    #[test]
    fn proposes_screenplay_dialogue_deterministically() {
        let mut m = HostSuffixMatcher::new(6, 128).unwrap();
        m.extend(&toks(
            "INT. KITCHEN - NIGHT\n\nMARA\nWe leave at dawn.\n\nINT. KITCHEN - NIGHT\n\nMARA\n",
        ));
        let first = m.propose(8);
        assert_eq!(first, toks("We leave"));
        assert_eq!(m.propose(8), first);
    }

    #[test]
    fn returns_empty_without_a_match() {
        let mut m = HostSuffixMatcher::new(6, 128).unwrap();
        m.extend(&toks("abcdefghijklmnop"));
        assert!(m.propose(4).is_empty());
        assert!(m.propose(0).is_empty());
    }

    #[test]
    fn bucket_stays_capped_under_heavy_repetition() {
        let mut m = HostSuffixMatcher::new(6, 128).unwrap();
        for _ in 0..40 {
            m.extend(&toks("loop_x"));
        }
        assert!(m.index.values().all(|b| b.len() <= WAYS));
        assert_eq!(m.propose(3), toks("loo"));
    }

    #[test]
    fn rejects_invalid_match_ranges() {
        assert!(HostSuffixMatcher::new(5, 128).is_err());
        assert!(HostSuffixMatcher::new(10, 8).is_err());
        assert!(HostSuffixMatcher::new(6, 129).is_err());
        assert!(HostSuffixMatcher::new(6, 128).is_ok());
    }

    #[test]
    fn draft_tree_shares_common_prefixes() {
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[1, 2, 4];
        let c: &[u32] = &[9];
        let tree = DraftTree::from_candidates(&[a, b, c]);
        assert_eq!(tree.tokens, vec![1, 2, 3, 4, 9]);
        assert_eq!(tree.parents, vec![None, Some(0), Some(1), Some(1), None]);
    }
}
