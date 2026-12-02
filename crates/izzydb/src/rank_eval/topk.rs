//! Top-k collection (`score DESC, DocId ASC`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use izzydb_core::config::{DocId, RowId};
use izzydb_fts::Bm25Result;



// ------------------------------------------------------------------------------------------
// Compiled per-row evaluation tree
// ------------------------------------------------------------------------------------------


#[derive(Debug, Clone, Copy)]
pub(super) struct Ranked {
    pub(super) score: f32,
    pub(super) id: DocId,
    /// The hit's row; not part of the ordering.
    pub(super) row: RowId,
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    /// "Greater" means *worse* (lower score, then higher id) so the max-heap root is evicted first.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

pub(super) struct TopK {
    pub(super) k: usize,
    pub(super) heap: BinaryHeap<Ranked>,
}

impl TopK {
    pub(super) fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k.min(4096) + 1),
        }
    }

    pub(super) fn push(&mut self, row: RowId, id: DocId, score: f32) {
        let r = Ranked { score, id, row };
        if self.heap.len() < self.k {
            self.heap.push(r);
        } else if let Some(worst) = self.heap.peek()
            && r < *worst
        {
            self.heap.pop();
            self.heap.push(r);
        }
    }

    pub(super) fn into_sorted(self) -> Vec<RankedRow> {
        let mut v = self.heap.into_vec();
        v.sort_unstable();
        v.into_iter()
            .map(|r| {
                (
                    r.row,
                    Bm25Result {
                        id: r.id,
                        score: r.score,
                    },
                )
            })
            .collect()
    }
}

/// A rank hit with its row, so grouped search can read group keys without an id lookup.
///
/// ```text
/// (RowId(0x0000_0001_0000_0007), Bm25Result { id: DocId(42), score: 3.1 })
/// ```
pub(crate) type RankedRow = (RowId, Bm25Result);

pub(super) fn sort_results(v: &mut [RankedRow]) {
    v.sort_by(|(_, a), (_, b)| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
}

// ------------------------------------------------------------------------------------------
// Planning
// ------------------------------------------------------------------------------------------
