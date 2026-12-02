//! Grouped vector and hybrid search.

use std::collections::HashMap;

use izzydb_core::config::{DocId, RowId};
use izzydb_core::error::Result;
use izzydb_core::filter::Filter;
use izzydb_core::rank::RankBy;

use super::aggregate::MatchedPopulation;
use super::{
    Fetched, GroupBySpec, GroupedSearchResponse, build_response, collect_groups, growth_for,
};
use crate::collection::{Collection, HybridSearchOptions, HybridSearchResult, SearchResult};
use crate::filter_plan::FilteredSearchRegime;
use crate::planner::{CostParams, ExecStats, FilterQuery, PlanContext};
use crate::search::{SearchOptions, VectorIndex, search_planned};

/// `opts` asking for the best `raw_k` hits on expansion round `round`: more candidates, a
/// proportionally larger rerank, and a beam wide enough to probe the `raw_k / min_leaf`
/// leaves that many hits need at the tree's smallest leaf size (widened further on every expansion, within the caller's
/// `max_expanded_leaves`).
fn expanded_options(
    opts: SearchOptions,
    raw_k: usize,
    round: usize,
    min_leaf: usize,
) -> SearchOptions {
    let mut o = opts;
    o.k = raw_k;
    o.rerank_candidates = opts
        .rerank_candidates
        .map(|r| r.max(raw_k.saturating_mul(2)));
    let needed = raw_k.div_ceil(min_leaf.max(1));
    let widened = opts
        .beam_width
        .saturating_mul(1 << round.min(10))
        .max(needed);
    o.beam_width = widened
        .min(opts.max_expanded_leaves.unwrap_or(usize::MAX))
        .max(opts.beam_width);
    o
}

/// Whether the vector leg of a search has no hits beyond the `returned` it gave for `k`.
///
/// An approximate search can return fewer than `k` hits while more exist (its beam ran out),
/// so only exact regimes treat a short answer as exhaustive.
fn vector_leg_exhausted(
    regime: Option<FilteredSearchRegime>,
    returned: usize,
    k: usize,
    num_vectors: u64,
) -> bool {
    k as u64 >= num_vectors || (regime_is_exact(regime) && returned < k)
}

/// Whether the regime a search ran in returns exact top-k, so a longer prefix always extends
/// a shorter one.
fn regime_is_exact(regime: Option<FilteredSearchRegime>) -> bool {
    matches!(
        regime,
        Some(FilteredSearchRegime::ExactScan | FilteredSearchRegime::Empty)
    )
}

impl Collection {
    /// Vector search collapsed into up to `group_by.max_groups` groups.
    ///
    /// Groups are ordered by their nearest hit. The search oversamples candidates and widens
    /// its beam for a bounded number of rounds while groups are missing; regimes that scan
    /// exactly (`ExactScan`) keep expanding until the result is complete.
    pub fn search_grouped(
        &self,
        query: &[f32],
        opts: SearchOptions,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<SearchResult>> {
        group_by.validate(&self.schema)?;
        let index = self.vector_index()?;
        let ctx = index.context(&self.storage, &self.schema, &self.fts_index)?;
        let filter = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::for_search(&opts), f))
            .transpose()?;
        self.search_grouped_in(
            &ctx,
            &index,
            query,
            opts,
            filter.as_ref(),
            group_by,
            &mut ExecStats::default(),
        )
    }

    /// Run a grouped vector search against `ctx`. `spec` must be validated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_grouped_in(
        &self,
        ctx: &PlanContext<'_>,
        index: &VectorIndex<'_>,
        query: &[f32],
        opts: SearchOptions,
        filter: Option<&FilterQuery>,
        spec: &GroupBySpec,
        stats: &mut ExecStats,
    ) -> Result<GroupedSearchResponse<SearchResult>> {
        if spec.max_groups == 0 || self.is_empty() {
            return Ok(GroupedSearchResponse { groups: Vec::new() });
        }
        let params = CostParams::for_search(&opts);
        stats.group_strategy = Some("vector_oversample");
        let growth = growth_for(spec, &params, false);
        let num_vectors = index.meta.num_vectors;
        let groups = collect_groups(ctx, spec, growth, opts.k, stats, |raw_k, round, stats| {
            let o = expanded_options(opts, raw_k, round, index.config.min_leaf_size);
            let row_hits = search_planned(ctx, index, query, o, filter, stats)?;
            let returned = row_hits.len();
            Ok(Fetched {
                hits: self.resolve_search_rows(row_hits)?,
                exhaustive: vector_leg_exhausted(stats.regime, returned, raw_k, num_vectors),
                exact: regime_is_exact(stats.regime),
            })
        })?;
        let population = MatchedPopulation { filter, rank: None };
        build_response(ctx, spec, groups, &population, stats)
    }

    /// Hybrid RRF search collapsed into groups.
    ///
    /// Both legs fetch at least `max_groups * group_size * oversample` candidates, which are
    /// fused by reciprocal rank and collapsed in fused order.
    pub fn hybrid_search_grouped(
        &self,
        query_vec: &[f32],
        rank_by: &RankBy,
        opts: HybridSearchOptions,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<HybridSearchResult>> {
        opts.validate()?;
        rank_by.validate(&self.schema)?;
        group_by.validate(&self.schema)?;
        let index = self.vector_index()?;
        let ctx = index.context(&self.storage, &self.schema, &self.fts_index)?;
        let filter = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::for_search(&opts.vector_search), f))
            .transpose()?;
        self.hybrid_grouped_in(
            &ctx,
            &index,
            query_vec,
            rank_by,
            opts,
            filter.as_ref(),
            group_by,
            &mut ExecStats::default(),
        )
    }

    /// Run a grouped hybrid search against `ctx`. `opts`, `rank_by` and `spec` must be validated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hybrid_grouped_in(
        &self,
        ctx: &PlanContext<'_>,
        index: &VectorIndex<'_>,
        query_vec: &[f32],
        rank_by: &RankBy,
        opts: HybridSearchOptions,
        filter: Option<&FilterQuery>,
        spec: &GroupBySpec,
        stats: &mut ExecStats,
    ) -> Result<GroupedSearchResponse<HybridSearchResult>> {
        if spec.max_groups == 0 || self.is_empty() {
            return Ok(GroupedSearchResponse { groups: Vec::new() });
        }
        let params = CostParams::for_search(&opts.vector_search);
        stats.group_strategy = Some("hybrid_oversample");
        let growth = growth_for(spec, &params, false);
        let live = ctx.live_rows();
        let num_vectors = index.meta.num_vectors;
        let groups = collect_groups(ctx, spec, growth, opts.k, stats, |raw_k, round, stats| {
            let vector_k = opts.vector_search.k.max(raw_k);
            let lexical_k = opts.bm25_candidates_or_default().max(raw_k);
            let o = expanded_options(
                opts.vector_search,
                vector_k,
                round,
                index.config.min_leaf_size,
            );
            let row_hits = search_planned(ctx, index, query_vec, o, filter, stats)?;
            let vector_returned = row_hits.len();
            let vec_rows = self.resolve_search_rows(row_hits)?;
            let bm25_rows = self.rank_rows_in(ctx, rank_by, filter, lexical_k, stats)?;
            let rows: HashMap<DocId, RowId> = vec_rows
                .iter()
                .map(|(row, h)| (h.id, *row))
                .chain(bm25_rows.iter().map(|(row, h)| (h.id, *row)))
                .collect();
            let vec_hits: Vec<SearchResult> = vec_rows.into_iter().map(|(_, h)| h).collect();
            let bm25_hits: Vec<_> = bm25_rows.into_iter().map(|(_, h)| h).collect();
            let fused = opts.fuse(&vec_hits, &bm25_hits, usize::MAX);
            Ok(Fetched {
                hits: fused
                    .into_iter()
                    .filter_map(|h| rows.get(&h.id).map(|&row| (row, h)))
                    .collect(),
                exhaustive: (vector_leg_exhausted(
                    stats.regime,
                    vector_returned,
                    vector_k,
                    num_vectors,
                ) && bm25_hits.len() < lexical_k)
                    || raw_k as u64 >= live,
                exact: false,
            })
        })?;
        let population = MatchedPopulation { filter, rank: None };
        build_response(ctx, spec, groups, &population, stats)
    }
}
