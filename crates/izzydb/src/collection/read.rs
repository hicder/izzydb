//! Point reads and vector search.


use izzydb_core::config::{DocId, RowId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::schema::Attributes;
use izzydb_storage::codec::{
    RowView, decode_row_attributes,
};
use izzydb_storage::node::decode_f32_slice;

use crate::filter_plan::FilterPlanTrace;
use crate::planner::{CostParams, ExecStats, FilterQuery};
use crate::search::{AnnSearchProfile, VectorIndex, search_at, search_planned};
use crate::segments::RowResolver;
use crate::SearchOptions;

use super::*;

impl Collection {
    /// Retrieve a document's stored vector and attributes by `id`.
    pub fn get(&self, id: DocId) -> Result<Option<Document>> {
        let Some(row) = self.storage.get_id_map(id)? else {
            return Ok(None);
        };
        let row_bytes = self.storage.get_row_bytes_pinned(row)?.ok_or_else(|| {
            TreeError::InvariantViolation(format!("doc {id} mapped to {row:?} missing in cf_rows"))
        })?;
        let view = RowView::parse(&row_bytes)?;
        let embedding = if view.has_vector() {
            Some(self.storage.get_vector(row)?.ok_or_else(|| {
                TreeError::InvariantViolation(format!("row {row:?} has_vector=1 missing in cf_vectors"))
            })?)
        } else {
            None
        };
        let attributes = decode_row_attributes(&self.schema, &row_bytes)?;
        Ok(Some(Document {
            id,
            embedding,
            attributes,
        }))
    }

    /// Batched `get` sorting lookups by `RowId` for segment locality.
    pub fn get_batch(&self, ids: &[DocId]) -> Result<Vec<Option<Document>>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mapped = self.storage.multi_get_id_map(ids)?;
        let mut to_fetch: Vec<(RowId, usize, DocId)> = Vec::with_capacity(ids.len());
        for (slot, (&doc_id, opt_row)) in ids.iter().zip(mapped.iter()).enumerate() {
            if let Some(row) = opt_row {
                to_fetch.push((*row, slot, doc_id));
            }
        }
        let mut out: Vec<Option<Document>> = vec![None; ids.len()];
        if to_fetch.is_empty() {
            return Ok(out);
        }
        to_fetch.sort_unstable_by_key(|&(row, _, _)| row);
        let sorted_rows: Vec<RowId> = to_fetch.iter().map(|&(r, _, _)| r).collect();
        let row_slices = self.storage.multi_get_row_bytes_pinned(&sorted_rows)?;

        let mut vec_rows: Vec<(RowId, usize)> = Vec::new();
        let mut decoded_attrs: Vec<(usize, DocId, Attributes)> =
            Vec::with_capacity(to_fetch.len());
        let mut per_row_attrs: Vec<Attributes> = Vec::with_capacity(to_fetch.len());

        for (i, (&(row, slot, doc_id), opt_slice)) in
            to_fetch.iter().zip(row_slices.iter()).enumerate()
        {
            let slice = opt_slice.as_ref().ok_or_else(|| {
                TreeError::InvariantViolation(format!("row {row:?} missing in cf_rows"))
            })?;
            let view = RowView::parse(slice)?;
            if view.has_vector() {
                vec_rows.push((row, i));
            }
            let attributes = decode_row_attributes(&self.schema, slice)?;
            per_row_attrs.push(attributes);
            decoded_attrs.push((slot, doc_id, Attributes::new()));
        }
        let mut embeddings: Vec<Option<Vec<f32>>> = vec![None; to_fetch.len()];
        if !vec_rows.is_empty() {
            let dim = self.storage.dim();
            let vrows: Vec<RowId> = vec_rows.iter().map(|&(r, _)| r).collect();
            self.storage.visit_vectors_pinned(&vrows, |i, opt_vec| {
                let (row, idx) = vec_rows[i];
                let slice = opt_vec.ok_or_else(|| {
                    TreeError::InvariantViolation(format!(
                        "row {row:?} has_vector=1 missing in vector storage"
                    ))
                })?;
                embeddings[idx] = Some(decode_f32_slice(slice, dim)?);
                Ok(())
            })?;
        }

        for (idx, ((slot, doc_id, _), attributes)) in
            decoded_attrs.into_iter().zip(per_row_attrs).enumerate()
        {
            out[slot] = Some(Document {
                id: doc_id,
                embedding: embeddings[idx].take(),
                attributes,
            });
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Stubbed subsystems (ported in Phases 3-6, 11)
    // -----------------------------------------------------------------------

    pub fn search(
        &self,
        query: &[f32],
        opts: SearchOptions,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        let mut trace = FilterPlanTrace::default();
        self.search_with_trace(query, opts, filter, &mut trace)
    }

    /// [`Collection::search`] with opt-in ANN stage profiling.
    ///
    /// Unfiltered queries run the same `search_at` execution as the planner's unfiltered
    /// regime, additionally filling `profile` (see [`AnnSearchProfile`]); filtered queries
    /// delegate to [`Collection::search_with_trace`] and leave the ANN stage fields unset.
    /// The unprofiled [`Collection::search`] path collects nothing.
    ///
    /// ```text
    /// let mut profile = AnnSearchProfile::default();
    /// let hits = collection.search_with_ann_profile(&q, opts, None, &mut profile)?;
    /// ```
    pub fn search_with_ann_profile(
        &self,
        query: &[f32],
        opts: SearchOptions,
        filter: Option<&Filter>,
        profile: &mut AnnSearchProfile,
    ) -> Result<Vec<SearchResult>> {
        let Some(filter) = filter else {
            let index = self.vector_index()?;
            let seg_snap = self.storage.segment_snapshot();
            let row_hits = search_at(
                &self.storage,
                &seg_snap,
                index.internal_cache,
                index.flat_tree,
                index.centroid_graph,
                index.meta,
                index.shape().leaves,
                index.quantizer,
                query,
                opts,
                index.config,
                Some(profile),
            )?;
            let resolve_start = std::time::Instant::now();
            let results = self.resolve_search_results(row_hits)?;
            profile.resolve_ns += resolve_start.elapsed().as_nanos() as u64;
            return Ok(results);
        };
        let mut trace = FilterPlanTrace::default();
        self.search_with_trace(query, opts, Some(filter), &mut trace)
    }

    /// [`Collection::search`] with planner and regime diagnostics.
    pub fn search_with_trace(
        &self,
        query: &[f32],
        opts: SearchOptions,
        filter: Option<&Filter>,
        trace: &mut FilterPlanTrace,
    ) -> Result<Vec<SearchResult>> {
        let index = self.vector_index()?;
        let ctx = index.context(&self.storage, &self.schema, &self.fts_index)?;
        let filter = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::for_search(&opts), f))
            .transpose()?;
        let mut stats = ExecStats::default();
        let row_hits = search_planned(&ctx, &index, query, opts, filter.as_ref(), &mut stats);
        *trace = stats.filter_trace();
        self.resolve_search_results(row_hits?)
    }

    /// The resident ANN index, or an error for vectorless collections.
    pub(crate) fn vector_index(&self) -> Result<VectorIndex<'_>> {
        let (Some(ann), Some(meta)) = (&self.ann, &self.ann_meta) else {
            return Err(TreeError::InvalidConfig(
                "collection has no vector index".into(),
            ));
        };
        Ok(VectorIndex {
            internal_cache: &self.internal_cache,
            leaf_parent: &self.leaf_parent,
            meta,
            quantizer: &ann.quantizer,
            config: &ann.config,
            flat_tree: self.flat_centroid_tree.as_ref(),
            centroid_graph: self.centroid_graph.as_ref(),
        })
    }

    pub(crate) fn resolve_search_results(&self, row_hits: Vec<(RowId, f32)>) -> Result<Vec<SearchResult>> {
        Ok(self
            .resolve_search_rows(row_hits)?
            .into_iter()
            .map(|(_, hit)| hit)
            .collect())
    }

    /// Like [`Collection::resolve_search_results`], keeping each hit's row.
    pub(crate) fn resolve_search_rows(
        &self,
        row_hits: Vec<(RowId, f32)>,
    ) -> Result<Vec<(RowId, SearchResult)>> {
        if row_hits.is_empty() {
            return Ok(Vec::new());
        }
        let mut sorted = row_hits;
        sorted.sort_unstable_by_key(|&(row, _)| row);
        let rows: Vec<RowId> = sorted.iter().map(|&(r, _)| r).collect();
        let doc_ids = RowResolver::resolve_all(&self.storage, &rows)?;
        let mut results: Vec<(RowId, SearchResult)> = doc_ids
            .into_iter()
            .zip(sorted)
            .map(|(id, (row, distance))| (row, SearchResult { id, distance }))
            .collect();
        results.sort_unstable_by(|(_, a), (_, b)| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(results)
    }
}
