//! Lexical, hybrid, and ordered queries.

use std::collections::HashMap;

use izzydb_core::config::DocId;
use izzydb_core::error::Result;
use izzydb_core::filter::Filter;
use izzydb_core::rank::{OrderBySpec, OrderedResult, RankBy};
use izzydb_fts::Bm25Result;


use super::*;

use crate::planner::{CostParams, ExecStats, FilterQuery, PlanContext};
use crate::search::{VectorIndex, search_planned};

/// Fused hits followed by the vector and lexical legs they were fused from.
pub(super) type HybridLegs = (Vec<HybridSearchResult>, Vec<SearchResult>, Vec<Bm25Result>);

impl Collection {
    pub fn query_bm25(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        top_k: usize,
    ) -> Result<Vec<Bm25Result>> {
        self.rank_query(rank_by, filter, top_k)
    }

    pub fn query(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        top_k: usize,
    ) -> Result<Vec<Bm25Result>> {
        self.rank_query(rank_by, filter, top_k)
    }

    pub fn hybrid_search(
        &self,
        query_vec: &[f32],
        rank_by: &RankBy,
        opts: HybridSearchOptions,
        filter: Option<&Filter>,
    ) -> Result<Vec<HybridSearchResult>> {
        let (results, _, _) = self.hybrid_search_with_legs(query_vec, rank_by, opts, filter)?;
        Ok(results)
    }

    pub(super) fn hybrid_search_with_legs(
        &self,
        query_vec: &[f32],
        rank_by: &RankBy,
        opts: HybridSearchOptions,
        filter: Option<&Filter>,
    ) -> Result<HybridLegs> {
        opts.validate()?;
        rank_by.validate(&self.schema)?;
        if let Some(f) = filter {
            f.validate(&self.schema)?;
        }
        let index = self.vector_index()?;
        let ctx = index.context(&self.storage, &self.schema, &self.fts_index)?;
        let filter = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::for_search(&opts.vector_search), f))
            .transpose()?;
        self.hybrid_in(
            &ctx,
            &index,
            query_vec,
            rank_by,
            opts,
            filter.as_ref(),
            &mut ExecStats::default(),
        )
    }

    /// Run both hybrid legs against one snapshot and one shared filter, then fuse them.
    /// `opts` and `rank_by` must be validated.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hybrid_in(
        &self,
        ctx: &PlanContext<'_>,
        index: &VectorIndex<'_>,
        query_vec: &[f32],
        rank_by: &RankBy,
        opts: HybridSearchOptions,
        filter: Option<&FilterQuery>,
        stats: &mut ExecStats,
    ) -> Result<HybridLegs> {
        let row_hits =
            search_planned(ctx, index, query_vec, opts.vector_search, filter, stats)?;
        let vec_hits = self.resolve_search_results(row_hits)?;
        let bm25_hits =
            self.rank_query_in(ctx, rank_by, filter, opts.bm25_candidates_or_default(), stats)?;
        if opts.k == 0 {
            return Ok((Vec::new(), vec_hits, bm25_hits));
        }

        let mut by_doc: HashMap<DocId, (f32, Option<usize>, Option<usize>)> =
            HashMap::with_capacity(vec_hits.len() + bm25_hits.len());

        for (idx, hit) in vec_hits.iter().enumerate() {
            let rank = idx + 1;
            let contrib = opts.vector_weight / (opts.rrf_k + rank as f32);
            let entry = by_doc.entry(hit.id).or_insert((0.0, None, None));
            entry.0 += contrib;
            entry.1 = Some(rank);
        }
        for (idx, hit) in bm25_hits.iter().enumerate() {
            let rank = idx + 1;
            let contrib = opts.bm25_weight / (opts.rrf_k + rank as f32);
            let entry = by_doc.entry(hit.id).or_insert((0.0, None, None));
            entry.0 += contrib;
            entry.2 = Some(rank);
        }

        let mut results: Vec<HybridSearchResult> = by_doc
            .into_iter()
            .map(|(id, (score, vector_rank, bm25_rank))| HybridSearchResult {
                id,
                score,
                vector_rank,
                bm25_rank,
            })
            .collect();
        results.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.id.cmp(&b.id))
        });
        results.truncate(opts.k);
        Ok((results, vec_hits, bm25_hits))
    }

    pub fn order_by(
        &self,
        order_by: &[OrderBySpec],
        filter: Option<&Filter>,
        top_k: usize,
    ) -> Result<Vec<OrderedResult>> {
        self.query_ordered(order_by, filter, top_k)
    }
}
