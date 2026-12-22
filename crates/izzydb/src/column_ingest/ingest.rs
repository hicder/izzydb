//! Whole-column build (lock-free) and atomic publish.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Weak};

use izzydb_core::config::{AttrId, DocId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::Liveness;
use izzydb_core::schema::{AttributeValue, SchemaEntry};
use izzydb_storage::Storage;
use izzydb_storage::codec::encode_present_attr_key;
use izzydb_storage::TxContext;
use izzydb_storage::codec::SegPostingView;

use crate::collection::Collection;

use super::point_write::{
    CellChangeCtx, apply_cell_changes_in_tx, invalidate_touched_postings,
    mark_affected_leaves_dirty, rebuild_affected_bsi, validate_attr_value,
};

/// How whole-column [`ColumnIngestBuilder`] treats existing values on documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnWriteMode {
    /// Replace the entire column: live documents omitted from input become `Null`.
    #[default]
    Replace,
    /// Overlay input onto the existing column: omitted live documents retain their prior value.
    Merge,
}

/// How duplicate `DocId`s in a column ingest input stream are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnDuplicatePolicy {
    /// Keep the last value emitted for each `DocId`.
    #[default]
    LastWins,
    /// Keep the first value emitted for each `DocId`.
    FirstWins,
    /// Reject duplicate `DocId`s with `TreeError::InvalidSchema`.
    Error,
}

/// Statistics produced by [`ColumnIngestBuilder::build`].
///
/// Summarizes a staged job at build time: how many columns and input rows it carries
/// and how many of those rows resolved to live documents when the job was built.
/// Publish-time resolution may differ; see [`ColumnPublishStats`].
///
/// ```text
/// ColumnBuildStats { columns: 2, input_rows: 3, matched_rows: 2, unknown_ids: 1,
///                    watermark: RowId(seg=0, local=40) }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ColumnBuildStats {
    /// Number of target columns in the job.
    pub columns: usize,
    /// Input rows supplied to the builder (before de-duplication).
    pub input_rows: u64,
    /// De-duplicated rows whose `DocId` resolved to a live document at build time.
    pub matched_rows: u64,
    /// De-duplicated rows whose `DocId` did not resolve at build time.
    pub unknown_ids: u64,
    /// First unwritten row at build time (open segment end, or next segment start).
    pub watermark: RowId,
}

/// Statistics produced by [`Collection::publish_columns`].
///
/// Reports what the atomic publish actually did: how many input rows resolved at
/// publish time, how many stored values changed, and how the build-time snapshot
/// differed from the collection as it was at publish.
///
/// ```text
/// ColumnPublishStats { columns: 1, matched_rows: 10, updated_rows: 9,
///                      catchup_rows: 2, post_snapshot_deletes: 1, unknown_ids: 0 }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ColumnPublishStats {
    /// Number of target columns published.
    pub columns: usize,
    /// Input rows whose `DocId` resolved to a live document at publish time.
    pub matched_rows: u64,
    /// Rows whose stored values actually changed.
    pub updated_rows: u64,
    /// Changed rows allocated after the build snapshot.
    pub catchup_rows: u64,
    /// Build-time matched rows deleted before publish.
    pub post_snapshot_deletes: u64,
    /// Input rows that did not resolve to a live document at publish time.
    pub unknown_ids: u64,
}

/// Per-column plan captured at build time for one staged ingest job.
///
/// Carries the schema facts `publish_columns` needs after the builder is gone:
/// which attribute to patch and whether its postings/counts must be maintained.
///
/// ```text
/// ColumnPlan { attr_id: 3, filterable: true }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct ColumnPlan {
    /// Schema id of the target attribute.
    pub attr_id: AttrId,
    /// Whether the attribute is filterable (postings/counts maintained on publish).
    pub filterable: bool,
}

/// Staged whole-column ingest ready for [`Collection::publish_columns`].
///
/// The job owns only the de-duplicated input; `publish_columns` resolves every `DocId`
/// against the collection as it is then, which subsumes rows inserted, deleted, sealed,
/// or compacted between `build()` and publish. Dropping a job without publishing has
/// no effect on the collection. A job is tied to the collection (storage instance)
/// it was built on: publishing it into a different collection is rejected with
/// `TreeError::InvalidConfig`.
///
/// ```text
/// let job = col.column_ingest().column("pop")
///     .from_pairs([(1, AttributeValue::Float(2.5))].into_iter()).build()?;
/// col.publish_columns(job)?;
/// ```
#[derive(Debug)]
pub struct ColumnIngestJob {
    /// Identity of the storage instance on which the job was built; publishing
    /// into a different collection is rejected.
    pub(crate) storage: Weak<Storage>,
    /// Build-time statistics for this job.
    pub stats: ColumnBuildStats,
    /// Target columns, in builder order (aligned with each input row's values).
    pub(crate) cols: Vec<ColumnPlan>,
    /// Replace vs overlay semantics chosen by the builder.
    pub(crate) mode: ColumnWriteMode,
    /// De-duplicated `(DocId, values)` input sorted by `DocId`.
    pub(crate) sorted_input: Vec<(DocId, Vec<AttributeValue>)>,
    /// Open segment and its row end at build time, if any.
    pub(crate) snap_open_end: Option<(SegmentId, u32)>,
    /// Next segment id at build time; later segments count as catch-up rows.
    pub(crate) snap_next_segment_id: SegmentId,
    /// DocIds that resolved at build time (for post-snapshot delete accounting).
    pub(crate) build_matched_doc_ids: Vec<DocId>,
}

impl ColumnIngestJob {
    #[inline]
    fn is_catchup_row(&self, row: RowId) -> bool {
        if row.seg() >= self.snap_next_segment_id {
            return true;
        }
        match self.snap_open_end {
            Some((open_seg, open_rows)) => row.seg() == open_seg && row.local() >= open_rows,
            None => false,
        }
    }
}

/// Builder for staging a whole-column ingest on `&Collection`.
///
/// ```text
/// let job = col.column_ingest()
///     .column("popularity")
///     .mode(ColumnWriteMode::Replace)
///     .from_pairs([(1, AttributeValue::Int(10))].into_iter())
///     .build()?;
/// let stats = col.publish_columns(job)?;
/// ```
pub struct ColumnIngestBuilder<'a> {
    /// Collection the staged job will publish into (read-only during build).
    coll: &'a Collection,
    /// Target attribute names, in value order.
    columns: Vec<String>,
    /// Replace vs overlay semantics for omitted documents.
    mode: ColumnWriteMode,
    /// How duplicate `DocId`s in the input stream are handled.
    dup_policy: ColumnDuplicatePolicy,
    /// Raw `(DocId, values)` input rows as supplied, before de-duplication.
    raw_rows: Vec<(DocId, Vec<AttributeValue>)>,
}

impl<'a> ColumnIngestBuilder<'a> {
    pub(crate) fn new(coll: &'a Collection) -> Self {
        Self {
            coll,
            columns: Vec::new(),
            mode: ColumnWriteMode::Replace,
            dup_policy: ColumnDuplicatePolicy::LastWins,
            raw_rows: Vec::new(),
        }
    }

    pub fn column(mut self, name: impl Into<String>) -> Self {
        self.columns.push(name.into());
        self
    }

    pub fn columns<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for n in names {
            self.columns.push(n.into());
        }
        self
    }

    pub fn mode(mut self, mode: ColumnWriteMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn duplicate_policy(mut self, policy: ColumnDuplicatePolicy) -> Self {
        self.dup_policy = policy;
        self
    }

    pub fn from_iter<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = (DocId, Vec<AttributeValue>)>,
    {
        self.raw_rows.extend(iter);
        self
    }

    /// Convenience helper for single-column whole-column ingest.
    pub fn from_pairs<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = (DocId, AttributeValue)>,
    {
        self.raw_rows
            .extend(iter.into_iter().map(|(id, val)| (id, vec![val])));
        self
    }

    pub fn build(self) -> Result<ColumnIngestJob> {
        if self.columns.is_empty() {
            return Err(TreeError::InvalidSchema(
                "column_ingest requires at least one column".into(),
            ));
        }

        let mut schema_entries: Vec<&SchemaEntry> = Vec::with_capacity(self.columns.len());
        let mut seen_ids: Vec<AttrId> = Vec::with_capacity(self.columns.len());
        for name in &self.columns {
            let entry = self.coll.schema().get_by_name(name).ok_or_else(|| {
                TreeError::InvalidSchema(format!("unknown attribute '{name}'"))
            })?;
            if entry.full_text_search.is_some() {
                return Err(TreeError::InvalidSchema(format!(
                    "attribute '{name}' has full-text search and cannot be bulk column-ingested"
                )));
            }
            if seen_ids.contains(&entry.id) {
                return Err(TreeError::InvalidSchema(format!(
                    "duplicate column '{name}' in column_ingest"
                )));
            }
            seen_ids.push(entry.id);
            schema_entries.push(entry);
        }

        let num_cols = schema_entries.len();
        let input_rows = self.raw_rows.len() as u64;
        let mut staged: Vec<(DocId, usize, Vec<AttributeValue>)> =
            Vec::with_capacity(self.raw_rows.len());
        for (seq, (doc_id, vals)) in self.raw_rows.into_iter().enumerate() {
            if vals.len() != num_cols {
                return Err(TreeError::InvalidSchema(format!(
                    "column_ingest row for doc {doc_id} has {} values, expected {num_cols}",
                    vals.len()
                )));
            }
            for (val, entry) in vals.iter().zip(&schema_entries) {
                validate_attr_value(self.coll.schema(), entry, val)?;
            }
            staged.push((doc_id, seq, vals));
        }

        staged.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut sorted_input: Vec<(DocId, Vec<AttributeValue>)> =
            Vec::with_capacity(staged.len());
        for (doc_id, _seq, vals) in staged {
            if let Some(last) = sorted_input.last_mut()
                && last.0 == doc_id
            {
                match self.dup_policy {
                    ColumnDuplicatePolicy::LastWins => last.1 = vals,
                    ColumnDuplicatePolicy::FirstWins => {}
                    ColumnDuplicatePolicy::Error => {
                        return Err(TreeError::InvalidSchema(format!(
                            "duplicate doc_id {doc_id} in column_ingest"
                        )));
                    }
                }
            } else {
                sorted_input.push((doc_id, vals));
            }
        }

        // Snapshot statistics only; publish re-resolves against the then-current state.
        let manifest = self.coll.manifest.clone();
        let snap = self.coll.storage().segment_snapshot();
        let snap_open_end = manifest.open_segment.map(|seg| {
            (
                seg,
                snap.get(seg).map(|e| e.meta.row_count).unwrap_or(0),
            )
        });
        let snap_next_segment_id = manifest.next_segment_id;
        let watermark = match snap_open_end {
            Some((seg, rows)) => RowId::new(seg, rows),
            None => RowId::new(snap_next_segment_id, 0),
        };

        let doc_ids: Vec<DocId> = sorted_input.iter().map(|&(id, _)| id).collect();
        let mapped = self.coll.storage().multi_get_id_map(&doc_ids)?;
        let mut build_matched_doc_ids = Vec::new();
        let mut matched_rows = 0u64;
        for (&doc_id, opt) in doc_ids.iter().zip(mapped.iter()) {
            if opt.is_some() {
                matched_rows += 1;
                build_matched_doc_ids.push(doc_id);
            }
        }
        let unknown_ids = (sorted_input.len() as u64).saturating_sub(matched_rows);

        let cols: Vec<ColumnPlan> = schema_entries
            .iter()
            .map(|e| ColumnPlan {
                attr_id: e.id,
                filterable: e.filterable,
            })
            .collect();

        Ok(ColumnIngestJob {
            storage: Arc::downgrade(&self.coll.storage),
            stats: ColumnBuildStats {
                columns: cols.len(),
                input_rows,
                matched_rows,
                unknown_ids,
                watermark,
            },
            cols,
            mode: self.mode,
            sorted_input,
            snap_open_end,
            snap_next_segment_id,
            build_matched_doc_ids,
        })
    }
}

/// Atomically publish a staged [`ColumnIngestJob`], resolving `DocId`s at publish time.
pub(crate) fn publish_columns_job(
    coll: &mut Collection,
    job: ColumnIngestJob,
) -> Result<ColumnPublishStats> {
    if !Weak::ptr_eq(&job.storage, &Arc::downgrade(&coll.storage)) {
        return Err(TreeError::InvalidConfig(
            "column ingest belongs to a different collection".into(),
        ));
    }
    if job.cols.is_empty() {
        return Ok(ColumnPublishStats::default());
    }
    let cols_count = job.cols.len();

    // Phase 1: resolve every input DocId against the current id map.
    let doc_ids: Vec<DocId> = job.sorted_input.iter().map(|&(id, _)| id).collect();
    let mapped = coll.storage().multi_get_id_map(&doc_ids)?;
    let mut per_row: BTreeMap<RowId, Vec<(AttrId, AttributeValue)>> = BTreeMap::new();
    let mut matched_rows = 0u64;
    let mut unknown_ids = 0u64;
    let mut resolved_doc_ids: HashSet<DocId> = HashSet::new();
    for ((doc_id, vals), opt_row) in job
        .sorted_input
        .iter()
        .zip(mapped.iter())
    {
        match opt_row {
            Some(row) => {
                matched_rows += 1;
                resolved_doc_ids.insert(*doc_id);
                let changes: Vec<(AttrId, AttributeValue)> = job
                    .cols
                    .iter()
                    .zip(vals.iter())
                    .map(|(plan, v)| (plan.attr_id, v.clone()))
                    .collect();
                per_row.insert(*row, changes);
            }
            None => unknown_ids += 1,
        }
    }
    let post_snapshot_deletes = job
        .build_matched_doc_ids
        .iter()
        .filter(|id| !resolved_doc_ids.contains(id))
        .count() as u64;

    // Phase 2 (Replace only): find live rows to clear per column.
    if job.mode == ColumnWriteMode::Replace {
        let snap = coll.storage().segment_snapshot();
        let matched_row_set: HashSet<RowId> = per_row.keys().copied().collect();
        for plan in &job.cols {
            let clear_rows: Vec<RowId> = if plan.filterable {
                // Rows currently holding a non-null value, per TAG_PRESENT postings.
                let present_key = encode_present_attr_key(plan.attr_id);
                let mut rows = Vec::new();
                coll.storage()
                    .visit_attr_postings_for_value(&present_key, |seg, bytes| {
                        if !snap.is_visible_segment(seg) {
                            return Ok(());
                        }
                        let view = SegPostingView::parse(bytes)?;
                        let mut bm = roaring::RoaringBitmap::new();
                        view.or_into(&mut bm)?;
                        for local in bm.iter() {
                            let row = RowId::new(seg, local);
                            if snap.is_live(row) && !matched_row_set.contains(&row) {
                                rows.push(row);
                            }
                        }
                        Ok(())
                    })?;
                rows
            } else {
                // Non-filterable: every live row not present in the input.
                let mut rows = Vec::new();
                for seg in snap.visible_segments() {
                    if let Some(bm) = snap.live_bitmap(seg) {
                        for local in bm.iter() {
                            let row = RowId::new(seg, local);
                            if !matched_row_set.contains(&row) {
                                rows.push(row);
                            }
                        }
                    }
                }
                rows
            };
            for row in clear_rows {
                per_row
                    .entry(row)
                    .or_default()
                    .push((plan.attr_id, AttributeValue::Null));
            }
        }
    }

    let schema = coll.schema().clone();
    let bit_sliced_enabled = coll.config.bit_sliced_index;
    let has_ann = coll.ann.is_some();

    let (any_changed, committed, ctx, updated_rows, catchup_rows) = {
        let mut tx = TxContext::new(
            &coll.storage,
            &mut coll.internal_cache,
            &mut coll.leaf_parent,
            coll.manifest.clone(),
            coll.ann_meta.clone(),
        );
        let mut ctx = CellChangeCtx::default();
        let mut any_changed = false;
        let mut updated_rows = 0u64;
        let mut catchup_rows = 0u64;
        for (&row, changes) in &per_row {
            let mut sorted_changes = changes.clone();
            sorted_changes.sort_unstable_by_key(|&(id, _)| id);
            sorted_changes.dedup_by_key(|(id, _)| *id);
            if apply_cell_changes_in_tx(&mut tx, &schema, row, &sorted_changes, &mut ctx)? {
                any_changed = true;
                updated_rows += 1;
                if job.is_catchup_row(row) {
                    catchup_rows += 1;
                }
            }
        }
        let committed = if any_changed {
            rebuild_affected_bsi(&mut tx, &schema, &ctx.bsi_chunks, true, bit_sliced_enabled)?;
            if has_ann {
                mark_affected_leaves_dirty(&mut tx, &coll.storage, &ctx.leaf_rows)?;
            }
            let changed_internals = tx.dirty_internal_ids();
            let structural_change = tx.tree_structure_changed();
            let (m, am) = tx.commit()?;
            Some((m, am, changed_internals, structural_change))
        } else {
            None
        };
        (any_changed, committed, ctx, updated_rows, catchup_rows)
    };

    if any_changed && let Some((m, am, changed_internals, structural_change)) = committed {
        coll.apply_tx_commit(m, am, &changed_internals, structural_change);
        invalidate_touched_postings(&coll.storage, &ctx);
    }

    Ok(ColumnPublishStats {
        columns: cols_count,
        matched_rows,
        updated_rows,
        catchup_rows,
        post_snapshot_deletes,
        unknown_ids,
    })
}
