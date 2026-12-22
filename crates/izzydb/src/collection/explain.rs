//! Planning a request without running it, and running one with its trace.

use izzydb_core::config::RowId;
use izzydb_core::error::Result;
use izzydb_core::facet::{FacetSpec, validate_facet_specs};
use izzydb_core::filter::Filter;
use izzydb_core::group_by::GroupBySpec;
use izzydb_core::rank::{RankBy, validate_order_by};

use super::*;

use crate::facet::Population;
use crate::filter_plan::materialize;
use crate::planner::{
    CostParams, ExecStats, FilterQuery, GroupAggAttach, GroupByPlan, GroupByStrategy, PlanNode,
    QueryOutput, QueryPlanReport, QueryRequest, RankShape, rank_shape,
    QueryTrace, Renderer, describe_filter, facet_groups, plan_facet_group, plan_order, plan_rank,
    plan_vector,
    plan_group_aggregate,
};
use crate::group_by::{initial_candidates, strategy_for};
use crate::search::{VectorIndex, search_planned};
use crate::SearchOptions;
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
            QueryRequest::SearchGrouped {
                options,
                filter,
                group_by,
                ..
            } => {
                group_by.validate(&self.schema)?;
                (filter, CostParams::for_search(&options), true)
            }
            QueryRequest::RankGrouped {
                rank_by,
                filter,
                group_by,
            } => {
                rank_by.validate(&self.schema)?;
                group_by.validate(&self.schema)?;
                (filter, CostParams::DEFAULT, false)
            }
            QueryRequest::OrderByGrouped {
                order_by,
                filter,
                group_by,
            } => {
                validate_order_by(&self.schema, order_by)?;
                group_by.validate(&self.schema)?;
                (filter, CostParams::DEFAULT, false)
            }
            QueryRequest::HybridGrouped {
                rank_by,
                options,
                filter,
                group_by,
                ..
            } => {
                options.validate()?;
                rank_by.validate(&self.schema)?;
                group_by.validate(&self.schema)?;
                (filter, CostParams::for_search(&options.vector_search), true)
            }
            QueryRequest::GroupAggregate { filter, spec } => {
                spec.validate(&self.schema)?;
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

    /// Resolved routing parameters (`nprobe`, `internal_beam`, `rerank_cap`) for the header.
    fn routing_suffix(prepared: &Prepared<'_, '_>, options: &SearchOptions) -> String {
        let Some(index) = &prepared.index else {
            return String::new();
        };
        let nlist = index.shape().leaves;
        let nprobe = options.resolved_nprobe(nlist);
        let avg_fanout = crate::search::estimate_avg_internal_fanout(nlist, index.meta.root_level);
        let internal_beam = options.resolved_internal_beam(nprobe, avg_fanout);
        let rerank_cap = options.routing_rerank_cap(nprobe);
        format!(" nprobe={nprobe} internal_beam={internal_beam} rerank_cap={rerank_cap}")
    }

    fn report(&self, prepared: &Prepared<'_, '_>) -> Result<QueryPlanReport> {
        let ctx = &prepared.ctx;
        let filter = prepared.filter.as_ref();
        let renderer = Renderer::new(ctx);
        let (header, plan) = match prepared.request {
            QueryRequest::Search { options, .. } => (
                format!(
                    "Vector k={} beam={}{}",
                    options.k,
                    options.beam_width,
                    Self::routing_suffix(prepared, &options)
                ),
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
                        "Hybrid k={} vector_k={} bm25_candidates={candidates}{}",
                        options.k,
                        options.vector_search.k,
                        Self::routing_suffix(prepared, &options.vector_search)
                    ),
                    PlanNode::Hybrid {
                        shared_filter,
                        vector: Box::new(vector),
                        lexical: Box::new(lexical),
                    },
                )
            }
            QueryRequest::SearchGrouped {
                options, group_by, ..
            } => {
                let params = CostParams::for_search(&options);
                let raw_k = grouped_candidates(group_by, &params, options.k);
                let inner = plan_vector(ctx, &params, &SearchOptions { k: raw_k, ..options }, filter)?;
                (
                    format!(
                        "SearchGrouped k={} beam={}{}",
                        options.k,
                        options.beam_width,
                        Self::routing_suffix(prepared, &options)
                    ),
                    self.group_plan(ctx, group_by, strategy_for(group_by, &params, false), inner),
                )
            }
            QueryRequest::RankGrouped {
                rank_by, group_by, ..
            } => {
                let raw_k = grouped_candidates(group_by, &CostParams::DEFAULT, 0);
                let inner = self.rank_plan(ctx, rank_by, filter, raw_k)?;
                let strategy = match rank_shape(&self.schema, &rank_by.normalize()) {
                    RankShape::Monotone { .. } => GroupByStrategy::Stream { aligned: false },
                    _ => strategy_for(group_by, &CostParams::DEFAULT, true),
                };
                (
                    "RankGrouped".to_string(),
                    self.group_plan(ctx, group_by, strategy, inner),
                )
            }
            QueryRequest::OrderByGrouped {
                order_by, group_by, ..
            } => {
                let keys: Vec<String> = order_by
                    .iter()
                    .map(|s| format!("{} {:?} nulls {:?}", s.attr, s.direction, s.nulls))
                    .collect();
                let inner = if self.is_empty() {
                    PlanNode::Empty
                } else {
                    plan_order(ctx, &CostParams::DEFAULT, filter)?
                };
                let aligned = group_by.attrs.len() == 1 && group_by.attrs[0] == order_by[0].attr;
                (
                    format!("OrderByGrouped [{}]", keys.join(", ")),
                    self.group_plan(ctx, group_by, GroupByStrategy::Stream { aligned }, inner),
                )
            }
            QueryRequest::HybridGrouped {
                rank_by,
                options,
                group_by,
                ..
            } => {
                let params = CostParams::for_search(&options.vector_search);
                let raw_k = grouped_candidates(group_by, &params, options.k);
                let vector_opts = SearchOptions {
                    k: options.vector_search.k.max(raw_k),
                    ..options.vector_search
                };
                let vector = plan_vector(ctx, &params, &vector_opts, filter)?;
                let candidates = options.bm25_candidates_or_default().max(raw_k);
                let lexical = self.rank_plan(ctx, rank_by, filter, candidates)?;
                let shared_filter = filter.map(|f| f.as_source(ctx)).transpose()?;
                let inner = PlanNode::Hybrid {
                    shared_filter,
                    vector: Box::new(vector),
                    lexical: Box::new(lexical),
                };
                (
                    format!(
                        "HybridGrouped vector_k={} bm25_candidates={candidates}",
                        vector_opts.k
                    ),
                    self.group_plan(ctx, group_by, strategy_for(group_by, &params, false), inner),
                )
            }
            QueryRequest::GroupAggregate { spec, .. } => (
                format!(
                    "GroupAggregate [{}] aggregates={}",
                    spec.attrs.join(", "),
                    spec.aggregates.len()
                ),
                plan_group_aggregate(ctx, &CostParams::DEFAULT, filter, spec)?,
            ),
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

    /// Wrap `inner` in the grouping node of a grouped search.
    fn group_plan(
        &self,
        ctx: &PlanContext<'_>,
        spec: &GroupBySpec,
        strategy: GroupByStrategy,
        inner: PlanNode,
    ) -> PlanNode {
        if spec.max_groups == 0 || self.is_empty() || matches!(inner, PlanNode::Empty) {
            return PlanNode::Empty;
        }
        let aggregates = (!spec.aggregates.is_empty()).then(|| GroupAggAttach {
            scope: spec.aggregate_scope,
            aggregates: spec.aggregates.iter().map(|a| a.alias.clone()).collect(),
            key_filter: spec
                .attrs
                .iter()
                .all(|a| ctx.schema.get_by_name(a).is_some_and(|e| e.filterable))
                && (spec.attrs.len() == 1 || spec.max_groups <= 256),
        });
        PlanNode::GroupBy {
            inner: Box::new(inner),
            group: GroupByPlan {
                attrs: spec.attrs.clone(),
                max_groups: spec.max_groups,
                group_size: spec.group_size,
                null_policy: spec.null_policy,
                strategy,
            },
            aggregates,
        }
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
            QueryRequest::SearchGrouped {
                vector,
                options,
                group_by,
                ..
            } => {
                let index = self.prepared_index(prepared)?;
                QueryOutput::SearchGrouped(self.search_grouped_in(
                    ctx, index, vector, options, filter, group_by, stats,
                )?)
            }
            QueryRequest::RankGrouped {
                rank_by, group_by, ..
            } => QueryOutput::RankGrouped(self.query_grouped_in(ctx, rank_by, filter, group_by, stats)?),
            QueryRequest::OrderByGrouped {
                order_by, group_by, ..
            } => QueryOutput::OrderByGrouped(
                self.order_by_grouped_in(ctx, order_by, filter, group_by, stats)?,
            ),
            QueryRequest::HybridGrouped {
                vector,
                rank_by,
                options,
                group_by,
                ..
            } => {
                let index = self.prepared_index(prepared)?;
                QueryOutput::HybridGrouped(self.hybrid_grouped_in(
                    ctx, index, vector, rank_by, options, filter, group_by, stats,
                )?)
            }
            QueryRequest::GroupAggregate { spec, .. } => {
                QueryOutput::GroupAggregate(self.group_by_in(ctx, filter, spec, stats)?)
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

/// Candidates a grouped search fetches first, as planned and reported.
fn grouped_candidates(spec: &GroupBySpec, params: &CostParams, floor: usize) -> usize {
    let oversample = spec
        .oversample_factor
        .unwrap_or(params.group_oversample_factor);
    initial_candidates(spec, oversample, floor)
}
