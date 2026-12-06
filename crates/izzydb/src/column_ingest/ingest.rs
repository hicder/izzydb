use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Weak};

use izzydb_core::config::{DocId, RowId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::Liveness;
use izzydb_core::schema::{AttributeValue, Attributes};
use izzydb_storage::Storage;
use izzydb_storage::codec::{RowView, SegPostingView, encode_present_attr_key};

use super::point_write::{Changes, apply_changes, writable_field};
use crate::Collection;

/// How an ingest treats live documents omitted from its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnWriteMode {
    /// Clear the target fields on omitted documents.
    #[default]
    Replace,
    /// Preserve the target fields on omitted documents.
    Merge,
}

/// How an ingest resolves repeated IDs in its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnDuplicatePolicy {
    /// Keep the final value tuple for each document.
    #[default]
    LastWins,
    /// Keep the first value tuple for each document.
    FirstWins,
    /// Reject repeated document IDs.
    Error,
}

/// A validated column ingest awaiting publication on its source collection.
///
/// ```text
/// let job = collection.column_ingest().column("status").from_pairs(pairs).build()?;
/// collection.publish_columns(job)?;
/// ```
#[derive(Debug)]
pub struct ColumnIngestJob {
    /// Identity of the storage instance on which the job was built.
    storage: Weak<Storage>,
    /// Field names in input tuple order.
    columns: Vec<String>,
    /// Whether publication clears omitted rows.
    mode: ColumnWriteMode,
    /// Deduplicated document IDs and their input value tuples.
    rows: BTreeMap<DocId, Vec<AttributeValue>>,
}

/// Result of atomically applying a column ingest.
///
/// ```text
/// ColumnPublishStats { columns: 1, matched_rows: 42, unknown_ids: 3, updated_rows: 40 }
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColumnPublishStats {
    /// Number of target fields.
    pub columns: usize,
    /// Number of distinct input IDs that existed at publication.
    pub matched_rows: usize,
    /// Number of distinct input IDs absent at publication.
    pub unknown_ids: usize,
    /// Number of changed rows, including clears in replace mode.
    pub updated_rows: usize,
}

/// Collect and validate a whole-column update without changing the live database.
///
/// ```text
/// collection.column_ingest().column("status").mode(ColumnWriteMode::Merge)
///     .from_pairs([(42, AttributeValue::String("ready".into()))]).build()?;
/// ```
pub struct ColumnIngestBuilder<'a> {
    /// Collection that supplies the schema and identifies the eventual publication target.
    collection: &'a Collection,
    /// Target fields in the order expected in each input row.
    columns: Vec<String>,
    /// Treatment of omitted documents.
    mode: ColumnWriteMode,
    /// Treatment of repeated input IDs.
    duplicate_policy: ColumnDuplicatePolicy,
    /// Input values in ingestion order.
    rows: Vec<(DocId, Vec<AttributeValue>)>,
}

impl ColumnIngestBuilder<'_> {
    pub fn column(mut self, name: impl Into<String>) -> Self {
        self.columns.push(name.into());
        self
    }

    pub fn columns(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.columns.extend(names.into_iter().map(Into::into));
        self
    }

    pub fn mode(mut self, mode: ColumnWriteMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn duplicate_policy(mut self, policy: ColumnDuplicatePolicy) -> Self {
        self.duplicate_policy = policy;
        self
    }

    pub fn from_iter(
        mut self,
        rows: impl IntoIterator<Item = (DocId, Vec<AttributeValue>)>,
    ) -> Self {
        self.rows.extend(rows);
        self
    }

    pub fn from_pairs(self, rows: impl IntoIterator<Item = (DocId, AttributeValue)>) -> Self {
        self.from_iter(rows.into_iter().map(|(id, value)| (id, vec![value])))
    }

    pub fn build(self) -> Result<ColumnIngestJob> {
        if self.columns.is_empty() {
            return Err(TreeError::InvalidSchema(
                "column ingest requires a target field".into(),
            ));
        }
        let mut distinct = BTreeSet::new();
        for name in &self.columns {
            writable_field(self.collection, name)?;
            if !distinct.insert(name) {
                return Err(TreeError::InvalidSchema(format!(
                    "duplicate target column '{name}'"
                )));
            }
        }
        let mut rows = BTreeMap::new();
        for (id, values) in self.rows {
            if values.len() != self.columns.len() {
                return Err(TreeError::InvalidSchema(format!(
                    "column ingest row for doc {id} has {} values, expected {}",
                    values.len(),
                    self.columns.len()
                )));
            }
            let attrs: Attributes = self
                .columns
                .iter()
                .cloned()
                .zip(values.iter().cloned())
                .collect();
            self.collection.schema.validate_attributes(&attrs)?;
            match rows.entry(id) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(values);
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    match self.duplicate_policy {
                        ColumnDuplicatePolicy::LastWins => {
                            entry.insert(values);
                        }
                        ColumnDuplicatePolicy::FirstWins => {}
                        ColumnDuplicatePolicy::Error => {
                            return Err(TreeError::InvalidSchema(format!(
                                "duplicate document ID {id}"
                            )));
                        }
                    }
                }
            }
        }
        Ok(ColumnIngestJob {
            storage: Arc::downgrade(&self.collection.storage),
            columns: self.columns,
            mode: self.mode,
            rows,
        })
    }
}

impl Collection {
    /// Begin preparing a non-FTS column update on a shared collection reference.
    pub fn column_ingest(&self) -> ColumnIngestBuilder<'_> {
        ColumnIngestBuilder {
            collection: self,
            columns: Vec::new(),
            mode: ColumnWriteMode::default(),
            duplicate_policy: ColumnDuplicatePolicy::default(),
            rows: Vec::new(),
        }
    }

    /// Atomically apply a prepared ingest to the documents live at publication.
    pub fn publish_columns(&mut self, job: ColumnIngestJob) -> Result<ColumnPublishStats> {
        if !Weak::ptr_eq(&job.storage, &Arc::downgrade(&self.storage)) {
            return Err(TreeError::InvalidConfig(
                "column ingest belongs to a different collection".into(),
            ));
        }
        let fields = job
            .columns
            .iter()
            .map(|name| writable_field(self, name).map(|entry| entry.id))
            .collect::<Result<Vec<_>>>()?;
        let ids: Vec<_> = job.rows.keys().copied().collect();
        let mut changes = Changes::new();
        let mut stats = ColumnPublishStats {
            columns: fields.len(),
            ..Default::default()
        };
        for ((_, values), row) in job
            .rows
            .into_iter()
            .zip(self.storage.multi_get_id_map(&ids)?)
        {
            if let Some(row) = row {
                changes
                    .entry(row)
                    .or_default()
                    .extend(fields.iter().copied().zip(values));
                stats.matched_rows += 1;
            } else {
                stats.unknown_ids += 1;
            }
        }
        if job.mode == ColumnWriteMode::Replace {
            let supplied: BTreeSet<_> = changes.keys().copied().collect();
            let snapshot = self.segment_snapshot();
            let mut unindexed = Vec::new();
            for id in fields {
                if !self.schema.get_by_id(id).unwrap().filterable {
                    unindexed.push(id);
                    continue;
                }
                let key = encode_present_attr_key(id);
                self.storage
                    .visit_attr_postings_for_value(&key, |seg, bytes| {
                        let mut locals = roaring::RoaringBitmap::new();
                        SegPostingView::parse(bytes)?.or_into(&mut locals)?;
                        for local in locals {
                            let row = RowId::new(seg, local);
                            if snapshot.is_live(row) && !supplied.contains(&row) {
                                changes
                                    .entry(row)
                                    .or_default()
                                    .insert(id, AttributeValue::Null);
                            }
                        }
                        Ok(())
                    })?;
            }
            if !unindexed.is_empty() {
                for seg in snapshot.visible_segments() {
                    self.storage.visit_segment_rows(seg, |row, bytes| {
                        if snapshot.is_live(row) && !supplied.contains(&row) {
                            let view = RowView::parse(bytes)?;
                            for &id in &unindexed {
                                if view.get_raw_field(id)?.is_some_and(|field| {
                                    !matches!(field, izzydb_storage::codec::RowFieldRef::Null)
                                }) {
                                    changes
                                        .entry(row)
                                        .or_default()
                                        .insert(id, AttributeValue::Null);
                                }
                            }
                        }
                        Ok(())
                    })?;
                }
            }
        }
        stats.updated_rows = apply_changes(self, changes)?;
        Ok(stats)
    }
}
