//! Two-phase whole-column ingest: [`ColumnIngestBuilder::build`] on `&Collection`, then
//! [`Collection::publish_columns`] on `&mut Collection`.

use std::collections::{BTreeMap, BTreeSet};

use roaring::RoaringBitmap;

use izzydb_core::config::{AttrId, DocId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::{Liveness, RowSet};
use izzydb_core::schema::{AttributeType, AttributeValue, SchemaEntry};
use izzydb_storage::TxContext;
use izzydb_storage::codec::{SegPostingView, decode_row_entries, encode_present_attr_key};

use super::point_write::{
    ApplyOptions, CellChanges, apply_cell_changes_in_tx, validate_attr_value,
    validate_ingest_entry,
};
use crate::collection::Collection;

/// How a whole-column ingest treats documents missing from its input.
///
/// ```text
/// column "score": doc 1 = 5, doc 2 = 7;  input = { doc 1 => 9 }
/// Replace => doc 1 = 9, doc 2 = Null
/// Merge   => doc 1 = 9, doc 2 = 7
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnWriteMode {
    /// Replace the entire column: live documents omitted from input become `Null`.
    #[default]
    Replace,
    /// Overlay input onto the existing column: omitted live documents retain their prior value.
    Merge,
}

/// How duplicate `DocId`s inside one ingest input are resolved.
///
/// ```text
/// input = [(7, 1), (7, 2)]  LastWins => 2,  FirstWins => 1,  Error => build() fails
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnDuplicatePolicy {
    /// Keep the last value emitted for each `DocId`.
    #[default]
    LastWins,
    /// Keep the first value emitted for each `DocId`.
    FirstWins,
    /// Reject duplicate `DocId`s with [`TreeError::InvalidQuery`].
    Error,
}

/// Statistics captured while building a [`ColumnIngestJob`].
///
/// ```text
/// ColumnBuildStats { columns: 1, input_rows: 1000, duplicates_dropped: 3, matched_rows: 990, unknown_ids: 7 }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ColumnBuildStats {
    /// Number of target columns.
    pub columns: usize,
    /// Rows supplied to the builder before de-duplication.
    pub input_rows: u64,
    /// Rows discarded by the [`ColumnDuplicatePolicy`].
    pub duplicates_dropped: u64,
    /// De-duplicated documents that existed when the job was built.
    pub matched_rows: u64,
    /// De-duplicated documents unknown when the job was built (they may exist by publish time).
    pub unknown_ids: u64,
}

/// Statistics produced by [`Collection::publish_columns`].
///
/// ```text
/// ColumnPublishStats { columns: 1, matched_rows: 990, unknown_ids: 10, cells_changed: 640, rows_changed: 640, leaves_marked: 12 }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ColumnPublishStats {
    /// Number of target columns.
    pub columns: usize,
    /// Input documents that resolved to a live row at publish time.
    pub matched_rows: u64,
    /// Input documents that no longer exist (or never existed) at publish time; they are skipped.
    pub unknown_ids: u64,
    /// `Replace` mode: live rows that held a value, were absent from the input, and were cleared.
    pub cleared_rows: u64,
    /// Cells whose stored value actually changed.
    pub cells_changed: u64,
    /// Rows with at least one changed cell.
    pub rows_changed: u64,
    /// Leaves whose colocated attribute blocks and summaries were recomputed.
    pub leaves_marked: u64,
}

/// One target column of a [`ColumnIngestJob`], pinned at build time so publish can detect a
/// column that was removed or retyped in between.
///
/// ```text
/// IngestColumn { attr_id: 4, name: "score", attr_type: Float }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct IngestColumn {
    /// Schema attribute id.
    pub attr_id: AttrId,
    /// Attribute name (for messages).
    pub name: String,
    /// Declared type at build time; publish rejects the job if it changed.
    pub attr_type: AttributeType,
}

/// A validated, de-duplicated column ingest ready for [`Collection::publish_columns`].
///
/// `build` only reads the collection, so jobs can be prepared while other threads query it.
/// Publishing resolves each `DocId` against the collection *at publish time*, which makes the job
/// safe against concurrent upserts, patches, deletes, seals and compactions between `build` and
/// `publish_columns`: documents that moved are found at their new row, documents deleted in
/// between are skipped, and documents inserted in between are included if the input names them.
///
/// ```text
/// let job = col.column_ingest().column("score").from_pairs([(1, Float(0.5))]).build()?;
/// col.publish_columns(job)?;
/// ```
#[derive(Debug)]
pub struct ColumnIngestJob {
    /// Statistics gathered at build time.
    pub stats: ColumnBuildStats,
    /// Target columns, in input-value order.
    pub(crate) cols: Vec<IngestColumn>,
    /// Replace or merge semantics.
    pub(crate) mode: ColumnWriteMode,
    /// De-duplicated input sorted by `DocId`; each value vector aligns with `cols`.
    pub(crate) input: Vec<(DocId, Vec<AttributeValue>)>,
    /// Identity of the storage the job was built against.
    pub(crate) origin: usize,
}

/// Builder for a [`ColumnIngestJob`], obtained from [`Collection::column_ingest`].
///
/// ```text
/// col.column_ingest()
///     .columns(["score", "rank"])
///     .mode(ColumnWriteMode::Merge)
///     .from_iter([(1, vec![Float(1.0), Int(3)])])
///     .build()?
/// ```
pub struct ColumnIngestBuilder<'a> {
    /// Collection the job is validated against.
    coll: &'a Collection,
    /// Target column names, in input-value order.
    columns: Vec<String>,
    /// Replace or merge semantics.
    mode: ColumnWriteMode,
    /// Duplicate `DocId` handling.
    dup_policy: ColumnDuplicatePolicy,
    /// Raw input rows, in emission order.
    raw_rows: Vec<(DocId, Vec<AttributeValue>)>,
}

impl<'a> ColumnIngestBuilder<'a> {
    pub(crate) fn new(coll: &'a Collection) -> Self {
        Self {
            coll,
            columns: Vec::new(),
            mode: ColumnWriteMode::default(),
            dup_policy: ColumnDuplicatePolicy::default(),
            raw_rows: Vec::new(),
        }
    }

    /// Add one target column.
    pub fn column(mut self, name: impl Into<String>) -> Self {
        self.columns.push(name.into());
        self
    }

    /// Add several target columns; input value vectors follow this order.
    pub fn columns<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.columns.extend(names.into_iter().map(Into::into));
        self
    }

    /// Choose [`ColumnWriteMode::Replace`] (default) or [`ColumnWriteMode::Merge`].
    pub fn mode(mut self, mode: ColumnWriteMode) -> Self {
        self.mode = mode;
        self
    }

    /// Choose how duplicate `DocId`s are resolved.
    pub fn duplicate_policy(mut self, policy: ColumnDuplicatePolicy) -> Self {
        self.dup_policy = policy;
        self
    }

    /// Supply `(DocId, values)` rows; `values` aligns with the configured columns.
    pub fn from_iter<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = (DocId, Vec<AttributeValue>)>,
    {
        self.raw_rows.extend(iter);
        self
    }

    /// Supply `(DocId, value)` rows for a single-column ingest.
    pub fn from_pairs<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = (DocId, AttributeValue)>,
    {
        self.raw_rows
            .extend(iter.into_iter().map(|(id, v)| (id, vec![v])));
        self
    }

    /// Validate the input against the schema and de-duplicate it.
    pub fn build(self) -> Result<ColumnIngestJob> {
        let schema = self.coll.schema();
        if self.columns.is_empty() {
            return Err(TreeError::InvalidSchema(
                "column_ingest requires at least one column".into(),
            ));
        }
        let mut entries: Vec<&SchemaEntry> = Vec::with_capacity(self.columns.len());
        for name in &self.columns {
            let entry = schema.get_by_name(name).ok_or_else(|| {
                TreeError::InvalidSchema(format!("unknown column '{name}' in column_ingest"))
            })?;
            validate_ingest_entry(entry)?;
            if entries.iter().any(|e| e.id == entry.id) {
                return Err(TreeError::InvalidSchema(format!(
                    "duplicate column '{name}' in column_ingest"
                )));
            }
            entries.push(entry);
        }

        let input_rows = self.raw_rows.len() as u64;
        let mut staged: Vec<(DocId, usize, Vec<AttributeValue>)> =
            Vec::with_capacity(self.raw_rows.len());
        for (seq, (doc_id, vals)) in self.raw_rows.into_iter().enumerate() {
            if vals.len() != entries.len() {
                return Err(TreeError::InvalidSchema(format!(
                    "column_ingest row for doc {doc_id} has {} values, expected {}",
                    vals.len(),
                    entries.len()
                )));
            }
            for (val, entry) in vals.iter().zip(&entries) {
                validate_attr_value(schema, entry, val)?;
            }
            staged.push((doc_id, seq, vals));
        }
        staged.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut input: Vec<(DocId, Vec<AttributeValue>)> = Vec::with_capacity(staged.len());
        let mut duplicates_dropped = 0u64;
        for (doc_id, _, vals) in staged {
            match input.last_mut() {
                Some(last) if last.0 == doc_id => match self.dup_policy {
                    ColumnDuplicatePolicy::LastWins => {
                        last.1 = vals;
                        duplicates_dropped += 1;
                    }
                    ColumnDuplicatePolicy::FirstWins => duplicates_dropped += 1,
                    ColumnDuplicatePolicy::Error => {
                        return Err(TreeError::InvalidQuery(format!(
                            "duplicate doc_id {doc_id} in column_ingest"
                        )));
                    }
                },
                _ => input.push((doc_id, vals)),
            }
        }

        let ids: Vec<DocId> = input.iter().map(|(id, _)| *id).collect();
        let resolved = self.coll.storage().multi_get_id_map(&ids)?;
        let matched_rows = resolved.iter().filter(|r| r.is_some()).count() as u64;
        let stats = ColumnBuildStats {
            columns: entries.len(),
            input_rows,
            duplicates_dropped,
            matched_rows,
            unknown_ids: input.len() as u64 - matched_rows,
        };
        Ok(ColumnIngestJob {
            stats,
            cols: entries
                .iter()
                .map(|e| IngestColumn {
                    attr_id: e.id,
                    name: e.name.clone(),
                    attr_type: e.attr_type,
                })
                .collect(),
            mode: self.mode,
            input,
            origin: std::sync::Arc::as_ptr(self.coll.storage()) as usize,
        })
    }
}

impl Collection {
    /// Start building a whole-column ingest job. Takes `&self`, so it can run while the
    /// collection is being queried; apply the result with [`Collection::publish_columns`].
    pub fn column_ingest(&self) -> ColumnIngestBuilder<'_> {
        ColumnIngestBuilder::new(self)
    }

    /// Atomically apply a [`ColumnIngestJob`] in place.
    ///
    /// Every input `DocId` is resolved against the collection as it is now (see
    /// [`ColumnIngestJob`]); the whole change commits in one transaction, so readers see either
    /// none or all of it. Fails — changing nothing — if a target column was removed or retyped
    /// since the job was built, or if the job came from a different collection.
    pub fn publish_columns(&mut self, job: ColumnIngestJob) -> Result<ColumnPublishStats> {
        if job.origin != std::sync::Arc::as_ptr(&self.storage) as usize {
            return Err(TreeError::InvalidQuery(
                "ColumnIngestJob was built against a different collection".into(),
            ));
        }
        let mut entries: Vec<&SchemaEntry> = Vec::with_capacity(job.cols.len());
        for col in &job.cols {
            let entry = self
                .schema
                .get_by_id(col.attr_id)
                .filter(|e| e.attr_type == col.attr_type)
                .ok_or_else(|| {
                    TreeError::InvalidSchema(format!(
                        "column '{}' changed since the ingest job was built",
                        col.name
                    ))
                })?;
            validate_ingest_entry(entry)?;
            entries.push(entry);
        }

        let ids: Vec<DocId> = job.input.iter().map(|(id, _)| *id).collect();
        let resolved = self.storage.multi_get_id_map(&ids)?;
        let mut stats = ColumnPublishStats {
            columns: job.cols.len(),
            ..Default::default()
        };
        let mut changes: CellChanges = BTreeMap::new();
        // Per column, the rows the input mentions (for Replace clearing).
        let mut mentioned: Vec<BTreeSet<RowId>> = vec![BTreeSet::new(); job.cols.len()];
        for ((_, vals), row) in job.input.iter().zip(resolved) {
            let Some(row) = row else {
                stats.unknown_ids += 1;
                continue;
            };
            stats.matched_rows += 1;
            let cells = changes.entry(row).or_default();
            for (i, (col, val)) in job.cols.iter().zip(vals).enumerate() {
                cells.push((col.attr_id, val.clone()));
                mentioned[i].insert(row);
            }
        }

        if job.mode == ColumnWriteMode::Replace {
            let mut cleared: BTreeSet<RowId> = BTreeSet::new();
            for (i, entry) in entries.iter().enumerate() {
                for row in self.rows_with_value(entry)? {
                    if !mentioned[i].contains(&row) {
                        changes
                            .entry(row)
                            .or_default()
                            .push((entry.id, AttributeValue::Null));
                        cleared.insert(row);
                    }
                }
            }
            stats.cleared_rows = cleared.len() as u64;
        }

        let opts = ApplyOptions {
            bsi_enabled: self.segments.bit_sliced_index,
            build_missing_bsi: true,
        };
        let mut tx = TxContext::new(
            &self.storage,
            &mut self.internal_cache,
            &mut self.leaf_parent,
            self.manifest.clone(),
            self.ann_meta.clone(),
        );
        let applied = apply_cell_changes_in_tx(&mut tx, &self.schema, &changes, opts)?;
        stats.cells_changed = applied.cells_changed;
        stats.rows_changed = applied.rows_changed;
        stats.leaves_marked = applied.leaves_marked;
        if applied.cells_changed > 0 {
            let (manifest, ann_meta) = tx.commit()?;
            self.apply_tx_commit(manifest, ann_meta);
        }
        Ok(stats)
    }

    /// Live rows currently holding a non-null value of `entry`.
    fn rows_with_value(&self, entry: &SchemaEntry) -> Result<Vec<RowId>> {
        let snap = self.storage.segment_snapshot();
        if entry.filterable {
            let key = encode_present_attr_key(entry.id);
            let mut by_seg: BTreeMap<SegmentId, RoaringBitmap> = BTreeMap::new();
            self.storage.visit_attr_postings_for_value(&key, |seg, bytes| {
                if snap.is_visible_segment(seg) {
                    SegPostingView::parse(bytes)?.or_into(by_seg.entry(seg).or_default())?;
                }
                Ok(())
            })?;
            let live = RowSet::from_sorted_segs(by_seg.into_iter().collect()).into_live(&*snap);
            return Ok(live.iter().collect());
        }
        let all: Vec<RowId> = RowSet::from_all_live(&*snap).iter().collect();
        let mut out = Vec::new();
        for batch in all.chunks(4096) {
            let slices = self.storage.multi_get_row_bytes_pinned(batch)?;
            for (&row, slice) in batch.iter().zip(slices.iter()) {
                let Some(bytes) = slice else { continue };
                if decode_row_entries(bytes)?
                    .iter()
                    .any(|(id, v)| *id == entry.id && !matches!(v, AttributeValue::Null))
                {
                    out.push(row);
                }
            }
        }
        Ok(out)
    }
}
