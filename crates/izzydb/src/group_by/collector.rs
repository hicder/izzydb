//! Bounded collection of the top groups and their best hits.

use std::collections::HashMap;

use izzydb_core::config::RowId;
use izzydb_core::schema::ScalarValue;

use super::key::GroupKeyId;

/// One hit kept inside a group.
///
/// ```text
/// KeptHit { rank: 3, row: RowId(0x0000_0001_0000_0007), hit: SearchResult { .. } }
/// ```
struct KeptHit<H> {
    /// Position of the hit in the overall query ranking (`0` is best); the only ordering used.
    rank: u64,
    /// The hit's row, kept for per-group aggregation.
    row: RowId,
    /// The caller's hit payload.
    hit: H,
}

/// One group being collected.
///
/// ```text
/// Entry { key: [Uint(42)], cap: 3, hits: [rank 0, rank 4, rank 9], singleton: false }
/// ```
struct Entry<H> {
    /// The group's key tuple.
    key: Vec<ScalarValue>,
    /// Most hits this group keeps: `group_size`, or `1` for a singleton null group.
    cap: usize,
    /// Whether the group is a single null-keyed document.
    singleton: bool,
    /// The best `cap` hits seen so far, ascending by `rank`.
    hits: Vec<KeptHit<H>>,
    /// Whether the source promised no further hits for this group.
    closed: bool,
}

impl<H> Entry<H> {
    fn best_rank(&self) -> u64 {
        self.hits.first().map_or(u64::MAX, |h| h.rank)
    }

    fn is_full(&self) -> bool {
        self.closed || self.hits.len() >= self.cap
    }
}

/// A finished group handed to the response builder.
///
/// ```text
/// CollectedGroup { key: [Uint(42)], rows: [r1, r2], hits: [h1, h2], singleton: false }
/// ```
pub(crate) struct CollectedGroup<H> {
    /// The group's key tuple.
    pub key: Vec<ScalarValue>,
    /// Identity the group was collected under, used to find its rows again.
    pub id: GroupKeyId,
    /// Rows of `hits`, in the same order.
    pub rows: Vec<RowId>,
    /// The group's best hits in query rank order.
    pub hits: Vec<H>,
    /// Whether the group is a single null-keyed document.
    pub singleton: bool,
}

/// Collects the best `max_groups` groups, each with its best `group_size` hits.
///
/// Hits carry their position in the query ranking (`rank`, smaller is better). They may be
/// pushed in any order: a group keeps its `group_size` best hits and [`GroupCollector::finish`]
/// orders groups by their best hit. When hits are pushed in rank order,
/// [`GroupCollector::is_saturated`] says when no later hit can change the result, so the
/// caller can stop reading candidates.
///
/// ```text
/// let mut c = GroupCollector::new(2, 2);
/// c.push(id_a, key_a, 1, 0, row0, hit0);   // group a, best hit
/// c.push(id_b, key_b, 1, 1, row1, hit1);   // group b
/// c.push(id_a, key_a, 1, 2, row2, hit2);   // group a is now full
/// c.push(id_b, key_b, 1, 3, row3, hit3);   // group b is now full -> is_saturated()
/// ```
pub(crate) struct GroupCollector<H> {
    /// Groups to return.
    max_groups: usize,
    /// Hits kept per ordinary group.
    group_size: usize,
    /// Index into `entries` by group identity.
    index: HashMap<GroupKeyId, usize>,
    /// Groups in order of first push, with their identities.
    entries: Vec<(GroupKeyId, Entry<H>)>,
    /// How many of the first `max_groups` entries are full (rank-ordered pushes only).
    full_in_front: usize,
}

impl<H> GroupCollector<H> {
    /// A collector for `max_groups` groups of up to `group_size` hits.
    pub(crate) fn new(max_groups: usize, group_size: usize) -> Self {
        Self {
            max_groups,
            group_size,
            index: HashMap::new(),
            entries: Vec::new(),
            full_in_front: 0,
        }
    }

    /// Offer a hit. `singleton` groups keep exactly one hit regardless of `group_size`.
    pub(crate) fn push(
        &mut self,
        id: GroupKeyId,
        key: Vec<ScalarValue>,
        singleton: bool,
        rank: u64,
        row: RowId,
        hit: H,
    ) {
        let cap = if singleton { 1 } else { self.group_size };
        let slot = match self.index.get(&id) {
            Some(&slot) => slot,
            None => {
                let slot = self.entries.len();
                self.index.insert(id.clone(), slot);
                self.entries.push((
                    id,
                    Entry {
                        key,
                        cap,
                        singleton,
                        hits: Vec::with_capacity(cap.min(8)),
                        closed: false,
                    },
                ));
                slot
            }
        };
        let entry = &mut self.entries[slot].1;
        let was_full = entry.is_full();
        let at = entry.hits.partition_point(|h| h.rank < rank);
        if at >= entry.cap {
            return;
        }
        entry.hits.insert(at, KeptHit { rank, row, hit });
        entry.hits.truncate(entry.cap);
        if !was_full && entry.is_full() && slot < self.max_groups {
            self.full_in_front += 1;
        }
    }

    /// Declare that no later hit belongs to group `id`, so it counts as full. A source whose
    /// batches are whole groups (an `ORDER BY` on the group key) closes each group it pushes.
    pub(crate) fn close(&mut self, id: &GroupKeyId) {
        let Some(&slot) = self.index.get(id) else {
            return;
        };
        let entry = &mut self.entries[slot].1;
        let was_full = entry.is_full();
        entry.closed = true;
        if !was_full && slot < self.max_groups {
            self.full_in_front += 1;
        }
    }

    /// Whether the first `max_groups` groups are all full.
    ///
    /// Valid only when hits were pushed in rank order: then every later hit belongs to a
    /// group that is full already or ranks after all `max_groups` groups, so it cannot change
    /// the result.
    pub(crate) fn is_saturated(&self) -> bool {
        self.max_groups == 0
            || (self.entries.len() >= self.max_groups && self.full_in_front >= self.max_groups)
    }

    /// The best `max_groups` groups ordered by their best hit.
    pub(crate) fn finish(self) -> Vec<CollectedGroup<H>> {
        let mut entries = self.entries;
        entries.sort_by_key(|(_, e)| e.best_rank());
        entries.truncate(self.max_groups);
        entries
            .into_iter()
            .map(|(id, e)| CollectedGroup {
                key: e.key,
                id,
                rows: e.hits.iter().map(|h| h.row).collect(),
                hits: e.hits.into_iter().map(|h| h.hit).collect(),
                singleton: e.singleton,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(v: u64) -> GroupKeyId {
        GroupKeyId::Fixed(Some(v))
    }

    fn key(v: u64) -> Vec<ScalarValue> {
        vec![ScalarValue::Uint(v)]
    }

    fn row(v: u32) -> RowId {
        RowId::new(0, v)
    }

    #[test]
    fn keeps_best_hits_per_group_in_rank_order() {
        let mut c = GroupCollector::new(2, 2);
        for (rank, group) in [(0u64, 1u64), (1, 2), (2, 1), (3, 3), (4, 1), (5, 2)] {
            c.push(id(group), key(group), false, rank, row(rank as u32), rank);
        }
        let out = c.finish();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].key, key(1));
        assert_eq!(out[0].hits, vec![0, 2]);
        assert_eq!(out[1].key, key(2));
        assert_eq!(out[1].hits, vec![1, 5]);
    }

    #[test]
    fn out_of_order_pushes_give_the_same_result() {
        let hits = [(0u64, 1u64), (1, 2), (2, 1), (3, 3), (4, 1), (5, 2)];
        let mut ordered = GroupCollector::new(2, 2);
        let mut shuffled = GroupCollector::new(2, 2);
        for &(rank, group) in &hits {
            ordered.push(id(group), key(group), false, rank, row(rank as u32), rank);
        }
        for &(rank, group) in hits.iter().rev() {
            shuffled.push(id(group), key(group), false, rank, row(rank as u32), rank);
        }
        let a: Vec<_> = ordered
            .finish()
            .into_iter()
            .map(|g| (g.key, g.hits))
            .collect();
        let b: Vec<_> = shuffled
            .finish()
            .into_iter()
            .map(|g| (g.key, g.hits))
            .collect();
        assert_eq!(a, b);
    }

    #[test]
    fn saturation_requires_full_front_groups() {
        let mut c = GroupCollector::new(2, 2);
        c.push(id(1), key(1), false, 0, row(0), ());
        c.push(id(2), key(2), false, 1, row(1), ());
        assert!(!c.is_saturated());
        c.push(id(1), key(1), false, 2, row(2), ());
        assert!(!c.is_saturated());
        // A third group does not count toward the first two.
        c.push(id(3), key(3), false, 3, row(3), ());
        c.push(id(3), key(3), false, 4, row(4), ());
        assert!(!c.is_saturated());
        c.push(id(2), key(2), false, 5, row(5), ());
        assert!(c.is_saturated());
    }

    #[test]
    fn singleton_groups_hold_one_hit() {
        let mut c = GroupCollector::new(3, 5);
        c.push(
            GroupKeyId::Singleton(0),
            vec![ScalarValue::Null],
            true,
            0,
            row(0),
            0,
        );
        c.push(
            GroupKeyId::Singleton(1),
            vec![ScalarValue::Null],
            true,
            1,
            row(1),
            1,
        );
        c.push(id(7), key(7), false, 2, row(2), 2);
        let out = c.finish();
        assert_eq!(out.len(), 3);
        assert!(out[0].singleton && out[0].hits == vec![0]);
        assert!(out[1].singleton && out[1].hits == vec![1]);
        assert!(!out[2].singleton);
    }

    #[test]
    fn zero_groups_is_saturated_and_empty() {
        let mut c: GroupCollector<()> = GroupCollector::new(0, 1);
        assert!(c.is_saturated());
        c.push(id(1), key(1), false, 0, row(0), ());
        assert!(c.finish().is_empty());
    }
}
