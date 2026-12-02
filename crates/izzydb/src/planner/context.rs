//! Catalog state captured once per query.

use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::Arc;

use izzydb_core::config::{AttrId, ColumnGen, SegmentId};
use izzydb_core::error::Result;
use izzydb_core::schema::{CollectionSchema, ColumnStorage};
use izzydb_storage::codec::{SEG_FLAG_HAS_COLUMNS, SegmentState};
use izzydb_storage::{LeafAttrSpec, SegmentTableSnapshot, Storage, ZoneTable};
use roaring::RoaringBitmap;

use crate::columns::force_row_fallback_enabled;
use crate::detached::all_detached_gens;
use crate::fts_index::FtsIndex;

/// Index of a [`SegmentClass`] in [`SegmentClasses`].
pub(crate) type SegmentClassId = usize;

/// The physical capabilities shared by a group of visible segments.
///
/// Access paths are chosen per `(predicate, class)`, so a plan stays small with hundreds of
/// segments and executors never re-derive eligibility from segment flags. Bit-sliced index
/// presence is not recorded in segment metadata, so it is not part of the class: sealed
/// segments may lack planes, and the range executor falls back to postings for those.
///
/// ```text
/// SegmentClass { sealed: true, has_columns: true, has_deletes: false }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SegmentClass {
    /// Whether the segments are sealed (immutable) rather than open.
    pub sealed: bool,
    /// Whether `cf_columns` blocks exist and may be read for inline columnar attributes.
    pub has_columns: bool,
    /// Whether the segments have tombstoned rows.
    pub has_deletes: bool,
}

impl std::fmt::Display for SegmentClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.sealed { "sealed" } else { "open" })?;
        if self.has_columns {
            f.write_str("+cols")?;
        }
        if self.has_deletes {
            f.write_str("+del")?;
        }
        Ok(())
    }
}

/// Visible segments of one snapshot grouped by [`SegmentClass`].
///
/// The planner iterates the classes to choose access paths, and executors map a segment back
/// to its class to find the chosen path.
///
/// ```text
/// classes: [open, sealed+cols]
/// members: [{12}, {0..=11}]
/// ```
#[derive(Debug, Default)]
pub(crate) struct SegmentClasses {
    /// Distinct classes in ascending order; a [`SegmentClassId`] indexes this list.
    classes: Vec<SegmentClass>,
    /// Segments belonging to each class, parallel to `classes`.
    members: Vec<RoaringBitmap>,
}

impl SegmentClasses {
    fn new(snap: &SegmentTableSnapshot) -> Self {
        let force_rows = force_row_fallback_enabled();
        let mut grouped: Vec<(SegmentClass, RoaringBitmap)> = Vec::new();
        for (&seg, entry) in &snap.segments {
            if !entry.is_visible() {
                continue;
            }
            let sealed = entry.meta.state == SegmentState::Sealed;
            let class = SegmentClass {
                sealed,
                has_columns: sealed && !force_rows && entry.meta.flags & SEG_FLAG_HAS_COLUMNS != 0,
                has_deletes: entry.meta.deleted_count > 0,
            };
            let index = match grouped.binary_search_by_key(&class, |&(c, _)| c) {
                Ok(index) => index,
                Err(index) => {
                    grouped.insert(index, (class, RoaringBitmap::new()));
                    index
                }
            };
            grouped[index].1.insert(seg);
        }
        let (classes, members) = grouped.into_iter().unzip();
        Self { classes, members }
    }

    /// `(id, class, member segments)` for every class.
    pub(crate) fn iter(
        &self,
    ) -> impl Iterator<Item = (SegmentClassId, SegmentClass, &RoaringBitmap)> {
        self.classes
            .iter()
            .zip(&self.members)
            .enumerate()
            .map(|(id, (&class, members))| (id, class, members))
    }

    /// Class of `seg`, or `None` when the segment is not visible in this snapshot.
    #[inline]
    pub(crate) fn class_of(&self, seg: SegmentId) -> Option<SegmentClassId> {
        self.members.iter().position(|m| m.contains(seg))
    }
}

/// Shape of the global ANN index, used to choose vector regimes.
///
/// ```text
/// AnnShape { num_vectors: 10_000_000, leaves: 109_499 }
/// ```
#[derive(Debug, Clone, Copy)]
pub(crate) struct AnnShape {
    /// Vectors indexed by the tree; the denominator of vector selectivity.
    pub num_vectors: u64,
    /// Leaf nodes in the tree, bounding filtered traversal.
    pub leaves: usize,
}

/// Catalog state captured once per query and shared by planning and execution.
///
/// Planning and execution both use this one segment snapshot, so a seal or compaction that
/// lands mid-query cannot make execution disagree with the plan. Anything that is not needed
/// by every query is loaded on first use.
///
/// ```text
/// let ctx = PlanContext::capture(&storage, &schema, &fts)?;  // one segment_snapshot()
/// let filter = FilterQuery::new(&ctx, CostParams::DEFAULT, &filter)?;
/// let rows = filter.execute(&ctx, &mut stats)?;              // same snapshot
/// ```
pub(crate) struct PlanContext<'a> {
    /// Storage handle for catalog reads (counts, term stats) and later execution.
    pub storage: &'a Storage,
    /// Collection schema used to resolve attribute names, types and storage.
    pub schema: &'a CollectionSchema,
    /// FTS index for term statistics and predicate evaluation.
    pub fts: &'a FtsIndex,
    /// The single segment table snapshot used by both planning and execution.
    pub snap: Arc<SegmentTableSnapshot>,
    /// Current detached generation per detached attribute.
    pub detached_gens: HashMap<AttrId, ColumnGen>,
    /// ANN shape when the query uses the vector index.
    pub ann: Option<AnnShape>,
    /// Range zone maps (`0x12`), loaded on first range predicate.
    zones: OnceCell<ZoneTable>,
    /// Leaf-colocated attribute specs, loaded on first filtered vector search.
    leaf_specs: OnceCell<Vec<LeafAttrSpec>>,
    /// Segments grouped by physical capability, built on first access-path choice.
    seg_classes: OnceCell<SegmentClasses>,
    /// Live row count across visible segments, summed on first use.
    live_rows: OnceCell<u64>,
}

impl<'a> PlanContext<'a> {
    /// Take the query's segment snapshot and detached generations.
    pub(crate) fn capture(
        storage: &'a Storage,
        schema: &'a CollectionSchema,
        fts: &'a FtsIndex,
    ) -> Result<Self> {
        let has_detached = schema
            .entries()
            .iter()
            .any(|e| e.storage == ColumnStorage::Detached);
        Ok(Self {
            storage,
            schema,
            fts,
            snap: storage.segment_snapshot(),
            detached_gens: if has_detached {
                all_detached_gens(storage)?
            } else {
                HashMap::new()
            },
            ann: None,
            zones: OnceCell::new(),
            leaf_specs: OnceCell::new(),
            seg_classes: OnceCell::new(),
            live_rows: OnceCell::new(),
        })
    }

    /// Current detached generation of `attr` (`0` when it has never been published).
    #[inline]
    pub(crate) fn detached_gen(&self, attr: AttrId) -> ColumnGen {
        self.detached_gens.get(&attr).copied().unwrap_or(0)
    }

    /// Range zone maps for this query.
    pub(crate) fn zones(&self) -> Result<&ZoneTable> {
        if let Some(zones) = self.zones.get() {
            return Ok(zones);
        }
        let zones = self.storage.get_zones_cached()?;
        Ok(self.zones.get_or_init(|| zones))
    }

    /// Attributes stored beside vectors in ANN leaves.
    pub(crate) fn leaf_specs(&self) -> &[LeafAttrSpec] {
        self.leaf_specs
            .get_or_init(|| self.storage.leaf_attr_specs())
    }

    /// Visible segments grouped by physical capability.
    pub(crate) fn seg_classes(&self) -> &SegmentClasses {
        self.seg_classes
            .get_or_init(|| SegmentClasses::new(&self.snap))
    }

    /// Live rows across visible segments.
    pub(crate) fn live_rows(&self) -> u64 {
        *self.live_rows.get_or_init(|| {
            self.snap
                .segments
                .values()
                .filter(|e| e.is_visible())
                .map(|e| (e.meta.row_count as u64).saturating_sub(e.meta.deleted_count as u64))
                .sum()
        })
    }
}
