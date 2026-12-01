//! Planning a request without running it, and running one with its trace.

use izzydb_core::config::RowId;
use izzydb_core::error::Result;
use izzydb_core::facet::{FacetSpec, validate_facet_specs};
use izzydb_core::filter::Filter;
use izzydb_core::rank::{RankBy, validate_order_by};

use super::*;

use crate::facet::Population;
use crate::filter_plan::materialize;
use crate::planner::{
    CostParams, ExecStats, FilterQuery, PlanNode, QueryOutput, QueryPlanReport, QueryRequest,
    QueryTrace, Renderer, describe_filter, facet_groups, plan_facet_group, plan_order, plan_rank,
    plan_vector,
};
use crate::search::{VectorIndex, search_planned};
use crate::segments::RowResolver;

/// A validated request with the context and compiled filter it is planned and run against.
///
/// ```text
/// let prepared = collection.prepare(&request)?;
/// let report = collection.report(&prepared)?;
/// let output = collection.run(&prepared, &mut stats)?;   // same snapshot and filter
/// ```
struct Prepared<'q, 'c> {
    /// The request being served.
    request: QueryRequest<'q>,
    /// The snapshot shared by planning and execution.
    ctx: PlanContext<'c>,
    /// The ANN index, for vector and hybrid requests.
    index: Option<VectorIndex<'c>>,
    /// The request's filter; facet requests compile one per group instead.
    filter: Option<FilterQuery>,
}

impl Collection {
    #[doc(hidden)]
    /// Plan `request` without running it. Planning reads value counts, FTS term statistics,
    /// zone maps and segment metadata, never postings, rows or vectors.
    ///
    /// The report's format is a debugging aid and may change between releases.
    pub fn explain(&self, request: &QueryRequest<'_>) -> Result<QueryPlanReport> {
        let prepared = self.prepare(request)?;
        self.report(&prepared)
    }

    #[doc(hidden)]
    /// Run `request` and return its results with the plan it ran, the counters it collected,
    /// and estimated versus actual rows for every executed filter node.
    pub fn run_with_trace(&self, request: &QueryRequest<'_>) -> Result<(QueryOutput, QueryTrace)> {
        let prepared = self.prepare(request)?;
        let plan = self.report(&prepared)?;
        let mut stats = ExecStats::detailed();
        let output = self.run(&prepared, &mut stats)?;
        Ok((output, QueryTrace { plan, stats }))
    }

    /// Validate `request` and capture the state it runs against.
    fn prepare<'q, 'c>(&'c self, request: &QueryRequest<'q>) -> Result<Prepared<'q, 'c>> {
        let (filter, params, vector) = match *request {
            QueryRequest::Search {
                options, filter, ..
            } => (filter, CostParams::for_search(&options), true),
            QueryRequest::Hybrid {
                rank_by,
                options,
                filter,
                ..
            } => {
                options.validate()?;
                rank_by.validate(&self.schema)?;
                (filter, CostParams::for_search(&options.vector_search), true)
            }
            QueryRequest::Rank {
                rank_by, filter, ..
            } => {
                rank_by.validate(&self.schema)?;
                (filter, CostParams::DEFAULT, false)
            }
            QueryRequest::OrderBy {
                order_by, filter, ..
            } => {
                validate_order_by(&self.schema, order_by)?;
                (filter, CostParams::DEFAULT, false)
            }
            QueryRequest::Facet { filter, facets } => {
                validate_facet_specs(&self.schema, facets)?;
                if let Some(f) = filter {
                    f.validate(&self.schema)?;
                }
                (None, CostParams::DEFAULT, false)
            }
            QueryRequest::Filter { filter } => (Some(filter), CostParams::DEFAULT, false),
        };
        let index = if vector {
            Some(self.vector_index()?)
        } else {
            None
        };
        let ctx = match &index {
            Some(index) => index.context(&self.storage, &self.schema, &self.fts_index)?,
            None => self.plan_context()?,
        };
        let filter = filter
            .map(|f| FilterQuery::new(&ctx, params, f))
            .transpose()?;
        Ok(Prepared {
            request: *request,
            ctx,
            index,
            filter,
        })
    }

    fn report(&self, prepared: &Prepared<'_, '_>) -> Result<QueryPlanReport> {
        let ctx = &prepared.ctx;
        let filter = prepared.filter.as_ref();
        let renderer = Renderer::new(ctx);
        let (header, plan) = match prepared.request {
            QueryRequest::Search { options, .. } => (
                format!("Vector k={} beam={}", options.k, options.beam_width),
                plan_vector(ctx, &CostParams::for_search(&options), &options, filter)?,
            ),
            QueryRequest::Rank { rank_by, top_k, .. } => (
                format!("Rank top_k={top_k}"),
                self.rank_plan(ctx, rank_by, filter, top_k)?,
            ),
            QueryRequest::OrderBy {
                order_by, top_k, ..
            } => {
                let keys: Vec<String> = order_by
                    .iter()
                    .map(|s| format!("{} {:?} nulls {:?}", s.attr, s.direction, s.nulls))
                    .collect();
                let plan = if top_k == 0 || self.is_empty() {
                    PlanNode::Empty
                } else {
                    plan_order(ctx, &CostParams::DEFAULT, filter)?
                };
                (format!("OrderBy [{}] top_k={top_k}", keys.join(", ")), plan)
            }
            QueryRequest::Hybrid {
                rank_by, options, ..
            } => {
                let params = CostParams::for_search(&options.vector_search);
                let vector = plan_vector(ctx, &params, &options.vector_search, filter)?;
                let candidates = options.bm25_candidates_or_default();
                let lexical = self.rank_plan(ctx, rank_by, filter, candidates)?;
                let shared_filter = filter.map(|f| f.as_source(ctx)).transpose()?;
                (
                    format!(
                        "Hybrid k={} vector_k={} bm25_candidates={candidates}",
                        options.k, options.vector_search.k
                    ),
                    PlanNode::Hybrid {
                        shared_filter,
                        vector: Box::new(vector),
                        lexical: Box::new(lexical),
                    },
                )
            }
            QueryRequest::Facet { filter, facets } => (
                format!("Facet specs={}", facets.len()),
                PlanNode::Facets(self.facet_plans(ctx, filter, facets)?),
            ),
            QueryRequest::Filter { .. } => {
                let Some(filter) = filter else {
                    return Ok(renderer.report("Filter".into(), &PlanNode::Empty));
                };
                let header = format!("Filter {}", describe_filter(filter.filter()));
                return Ok(renderer.source_report(header, filter.source(ctx)?));
            }
        };
        Ok(renderer.report(header, &plan))
    }

    fn rank_plan(
        &self,
        ctx: &PlanContext<'_>,
        rank_by: &RankBy,
        filter: Option<&FilterQuery>,
        top_k: usize,
    ) -> Result<PlanNode> {
        let norm = rank_by.normalize();
        if top_k == 0 || self.is_empty() || matches!(norm, RankBy::Const(c) if c <= 0.0) {
            return Ok(PlanNode::Empty);
        }
        plan_rank(ctx, &CostParams::DEFAULT, &norm, filter)
    }

    fn facet_plans(
        &self,
        ctx: &PlanContext<'_>,
        filter: Option<&Filter>,
        specs: &[FacetSpec],
    ) -> Result<Vec<(String, PlanNode)>> {
        let params = CostParams::DEFAULT;
        facet_groups(filter, specs)
            .into_iter()
            .filter(|(_, idxs)| !idxs.is_empty())
            .map(|(group_filter, idxs)| {
                let query = group_filter
                    .as_ref()
                    .map(|f| FilterQuery::new(ctx, params, f))
                    .transpose()?;
                let array_ranges = crate::facet::group_has_array_ranges(ctx, specs, &idxs)?;
                let plan = plan_facet_group(ctx, &params, query.as_ref(), None, array_ranges)?;
                let label = idxs
                    .iter()
                    .map(|&i| specs[i].output_name())
                    .collect::<Vec<_>>()
                    .join(", ");
                Ok((label, plan))
            })
            .collect()
    }

    fn run(&self, prepared: &Prepared<'_, '_>, stats: &mut ExecStats) -> Result<QueryOutput> {
        let ctx = &prepared.ctx;
        let filter = prepared.filter.as_ref();
        Ok(match prepared.request {
            QueryRequest::Search {
                vector, options, ..
            } => {
                let index = self.prepared_index(prepared)?;
                let hits = search_planned(ctx, index, vector, options, filter, stats)?;
                QueryOutput::Search(self.resolve_search_results(hits)?)
            }
            QueryRequest::Rank { rank_by, top_k, .. } => {
                QueryOutput::Rank(self.rank_query_in(ctx, rank_by, filter, top_k, stats)?)
            }
            QueryRequest::OrderBy {
                order_by, top_k, ..
            } => QueryOutput::OrderBy(self.query_ordered_in(ctx, order_by, filter, top_k, stats)?),
            QueryRequest::Hybrid {
                vector,
                rank_by,
                options,
                ..
            } => {
                let index = self.prepared_index(prepared)?;
                let (hits, _, _) =
                    self.hybrid_in(ctx, index, vector, rank_by, options, filter, stats)?;
                QueryOutput::Hybrid(hits)
            }
            QueryRequest::Facet { filter, facets } => {
                let population = Population::Query {
                    filter,
                    rank_bm: None,
                };
                let (results, _) = crate::facet::compute_facets(ctx, facets, population, stats)?;
                QueryOutput::Facet(results)
            }
            QueryRequest::Filter { .. } => {
                let rows: Vec<RowId> = match filter {
                    Some(filter) => materialize(ctx, filter.execute(ctx, stats)?)?
                        .iter()
                        .collect(),
                    None => Vec::new(),
                };
                let mut doc_ids = RowResolver::resolve_all(&self.storage, &rows)?;
                doc_ids.sort_unstable();
                QueryOutput::Filter(doc_ids)
            }
        })
    }

    fn prepared_index<'p, 'c>(
        &self,
        prepared: &'p Prepared<'_, 'c>,
    ) -> Result<&'p VectorIndex<'c>> {
        prepared.index.as_ref().ok_or_else(|| {
            izzydb_core::error::TreeError::InvariantViolation(
                "vector request prepared without an index".into(),
            )
        })
    }
}
