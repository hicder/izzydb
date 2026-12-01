//! Faceted search entry points.

use std::sync::Arc;

use izzydb_core::config::{DocId, RowId};
use izzydb_core::error::Result;
use izzydb_core::facet::{
    FacetResults, FacetSpec, FacetedSearchResponse, HybridFacetScope, VectorFacetScope,
    validate_facet_specs,
};
use izzydb_core::filter::Filter;
use izzydb_core::rank::RankBy;
use izzydb_core::rowset::RowSet;
use izzydb_fts::Bm25Result;

use crate::facet::Population;
use crate::planner::{CostParams, ExecStats, FilterQuery};
use crate::search::search_planned;
use crate::segments::RowResolver;
use crate::SearchOptions;

use super::*;

impl Collection {
    /// Exact facets over the documents matching `filter`.
    pub fn facet(&self, filter: Option<&Filter>, facets: &[FacetSpec]) -> Result<FacetResults> {
        if let Some(f) = filter {
            f.validate(&self.schema)?;
        }
        let ctx = self.plan_context()?;
        let (res, _) = crate::facet::compute_facets(
            &ctx,
            facets,
            Population::Query {
                filter,
                rank_bm: None,
            },
            &mut ExecStats::default(),
        )?;
        Ok(res)
    }

    pub fn search_with_facets(
        &self,
        query: &[f32],
        opts: SearchOptions,
        filter: Option<&Filter>,
        facets: &[FacetSpec],
        scope: VectorFacetScope,
    ) -> Result<FacetedSearchResponse<SearchResult>> {
        validate_facet_specs(&self.schema, facets)?;
        if let Some(f) = filter {
            f.validate(&self.schema)?;
        }
        let index = self.vector_index()?;
        let ctx = index.context(&self.storage, &self.schema, &self.fts_index)?;
        let filter_query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::for_search(&opts), f))
            .transpose()?;
        let mut stats = ExecStats::default();
        let search = |opts: SearchOptions, stats: &mut ExecStats| {
            search_planned(&ctx, &index, query, opts, filter_query.as_ref(), stats)
        };
        let matches = Population::Query {
            filter,
            rank_bm: None,
        };
        let (hits, facet_res, total_hits) = match scope {
            VectorFacetScope::FilterMatches => {
                let row_hits = search(opts, &mut stats)?;
                let hits = self.resolve_search_results(row_hits)?;
                let (facet_res, total_hits) =
                    crate::facet::compute_facets(&ctx, facets, matches, &mut stats)?;
                (hits, facet_res, total_hits)
            }
            VectorFacetScope::TopK => {
                let row_hits = search(opts, &mut stats)?;
                let rs = RowSet::from_rows(row_hits.iter().map(|&(r, _)| r));
                let hits = self.resolve_search_results(row_hits)?;
                let (facet_res, total_hits) = crate::facet::compute_facets(
                    &ctx,
                    facets,
                    Population::RowSet(&rs),
                    &mut stats,
                )?;
                (hits, facet_res, total_hits)
            }
            VectorFacetScope::Candidates(n) => {
                let cand_opts = SearchOptions {
                    k: n.max(opts.k),
                    ..opts
                };
                let mut sorted_rows = search(cand_opts, &mut stats)?;
                sorted_rows.sort_unstable_by_key(|&(r, _)| r);
                let rows: Vec<RowId> = sorted_rows.iter().map(|&(r, _)| r).collect();
                let doc_ids = if rows.is_empty() {
                    Vec::new()
                } else {
                    RowResolver::resolve_all(&self.storage, &rows)?
                };
                let mut paired: Vec<(RowId, DocId, f32)> = sorted_rows
                    .into_iter()
                    .zip(doc_ids)
                    .map(|((r, dist), id)| (r, id, dist))
                    .collect();
                paired.sort_unstable_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.1.cmp(&b.1)));
                let rs = RowSet::from_rows(paired.iter().take(n).map(|&(r, _, _)| r));
                let hits: Vec<SearchResult> = paired
                    .into_iter()
                    .take(opts.k)
                    .map(|(_, id, distance)| SearchResult { id, distance })
                    .collect();
                let (facet_res, total_hits) = crate::facet::compute_facets(
                    &ctx,
                    facets,
                    Population::RowSet(&rs),
                    &mut stats,
                )?;
                (hits, facet_res, total_hits)
            }
        };
        Ok(FacetedSearchResponse {
            hits,
            facets: facet_res,
            total_hits,
        })
    }

    pub fn query_bm25_with_facets(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        top_k: usize,
        facets: &[FacetSpec],
    ) -> Result<FacetedSearchResponse<Bm25Result>> {
        validate_facet_specs(&self.schema, facets)?;
        rank_by.validate(&self.schema)?;
        let ctx = self.plan_context()?;
        let filter_query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::DEFAULT, f))
            .transpose()?;
        let mut stats = ExecStats::default();
        let hits =
            self.rank_query_in(&ctx, rank_by, filter_query.as_ref(), top_k, &mut stats)?;
        let rank_rs = Arc::new(self.rank_matching_rowset(&ctx, rank_by)?);
        let (facets, total_hits) = crate::facet::compute_facets(
            &ctx,
            facets,
            Population::Query {
                filter,
                rank_bm: Some(rank_rs),
            },
            &mut stats,
        )?;
        Ok(FacetedSearchResponse {
            hits,
            facets,
            total_hits,
        })
    }

    pub fn hybrid_search_with_facets(
        &self,
        query_vec: &[f32],
        rank_by: &RankBy,
        opts: HybridSearchOptions,
        filter: Option<&Filter>,
        facets: &[FacetSpec],
        scope: HybridFacetScope,
    ) -> Result<FacetedSearchResponse<HybridSearchResult>> {
        validate_facet_specs(&self.schema, facets)?;
        opts.validate()?;
        rank_by.validate(&self.schema)?;
        if let Some(f) = filter {
            f.validate(&self.schema)?;
        }
        let index = self.vector_index()?;
        let ctx = index.context(&self.storage, &self.schema, &self.fts_index)?;
        let filter_query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::for_search(&opts.vector_search), f))
            .transpose()?;
        let mut stats = ExecStats::default();
        let (hits, vec_hits, bm25_hits) = self.hybrid_in(
            &ctx,
            &index,
            query_vec,
            rank_by,
            opts,
            filter_query.as_ref(),
            &mut stats,
        )?;
        let (facets, total_hits) = match scope {
            HybridFacetScope::FilterMatches => crate::facet::compute_facets(
                &ctx,
                facets,
                Population::Query {
                    filter,
                    rank_bm: None,
                },
                &mut stats,
            )?,
            HybridFacetScope::FusedCandidates => {
                let mut union: Vec<DocId> = Vec::with_capacity(vec_hits.len() + bm25_hits.len());
                union.extend(vec_hits.iter().map(|h| h.id));
                union.extend(bm25_hits.iter().map(|h| h.id));
                crate::facet::compute_facets(&ctx, facets, Population::Docs(&union), &mut stats)?
            }
            HybridFacetScope::Bm25AndFilterMatches => {
                let rank_rs = Arc::new(self.rank_matching_rowset(&ctx, rank_by)?);
                crate::facet::compute_facets(
                    &ctx,
                    facets,
                    Population::Query {
                        filter,
                        rank_bm: Some(rank_rs),
                    },
                    &mut stats,
                )?
            }
        };
        Ok(FacetedSearchResponse {
            hits,
            facets,
            total_hits,
        })
    }
}
