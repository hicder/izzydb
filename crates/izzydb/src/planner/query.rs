//! Query-level planning: which strategy answers each kind of request.
//!
//! Every function here is read-only over the catalog, so a plan can be built for `explain`
//! without running it, and executors that build the same plan get the same answer.

use std::cell::{OnceCell, RefCell};
use std::sync::Arc;

use izzydb_core::error::Result;
use izzydb_core::facet::FacetSpec;
use izzydb_core::filter::Filter;
use izzydb_core::group_by::{AggregateKind, GroupAggregateSpec};
use izzydb_core::rank::RankBy;
use izzydb_core::rowset::RowSet;

use super::context::PlanContext;
use super::cost::CostParams;
use super::estimate::Estimator;
use super::logical::LogicalFilter;
use super::physical::{
    Arm, FacetGroupPlan, GroupAggPlan, LeafResolution, OrderPlan, PlanNode, ResidualEval, RowSource, Selectivity,
    SizeRule, TraversalMask, VectorPlan, Verifier,
};
use super::rank::{RankShape, rank_shape};
use super::rows::{count_range_zones, plan_residual, plan_rows};
use super::stats::ExecStats;
use crate::SearchOptions;
use crate::filter_plan::{LeafAttrFilter, RowOutcome, exec_row_source, materialize};
use crate::search::PostingMembership;

/// A query's filter with everything derived from it, each computed at most once.
///
/// Compilation happens in [`FilterQuery::new`]; the estimate, the planned row source and the
/// executed rows are produced on first use and reused afterwards. The two legs of a hybrid
/// query hold the same `FilterQuery`, which is how they share one materialization.
///
/// ```text
/// let filter = FilterQuery::new(&ctx, CostParams::DEFAULT, &user_filter)?;
/// let source = filter.source(&ctx)?;                 // plan: reads counts only
/// let rows = filter.execute(&ctx, &mut stats)?;      // execute: loads postings once
/// ```
pub(crate) struct FilterQuery {
    /// The validated, compiled filter.
    pub logical: LogicalFilter,
    /// Thresholds the filter is planned with.
    params: CostParams,
    /// Memoized cardinality estimates.
    estimator: RefCell<Option<Estimator>>,
    /// The planned row source.
    source: OnceCell<Arc<RowSource>>,
    /// The executed rows.
    outcome: OnceCell<RowOutcome>,
}

impl FilterQuery {
    /// Validate and compile `filter`.
    pub(crate) fn new(ctx: &PlanContext<'_>, params: CostParams, filter: &Filter) -> Result<Self> {
        Ok(Self {
            logical: LogicalFilter::new(ctx.schema, filter)?,
            params,
            estimator: RefCell::new(None),
            source: OnceCell::new(),
            outcome: OnceCell::new(),
        })
    }

    /// The caller's filter.
    pub(crate) fn filter(&self) -> &Filter {
        &self.logical.filter
    }

    fn with_estimator<T>(
        &self,
        ctx: &PlanContext<'_>,
        f: impl FnOnce(&mut Estimator) -> Result<T>,
    ) -> Result<T> {
        let mut slot = self.estimator.borrow_mut();
        let estimator = slot.get_or_insert_with(|| {
            Estimator::new(
                self.logical.nodes,
                self.params.materialize_limit(ctx.live_rows()),
            )
        });
        f(estimator)
    }

    /// Estimated matching rows, without planning access paths.
    pub(crate) fn estimate(&self, ctx: &PlanContext<'_>) -> Result<u64> {
        if ctx.live_rows() == 0 {
            return Ok(0);
        }
        self.with_estimator(ctx, |e| e.estimate(ctx, &self.logical.root))
    }

    /// The planned row source.
    pub(crate) fn source(&self, ctx: &PlanContext<'_>) -> Result<&Arc<RowSource>> {
        if let Some(source) = self.source.get() {
            return Ok(source);
        }
        let source = if ctx.live_rows() == 0 {
            RowSource::Empty
        } else {
            self.with_estimator(ctx, |e| plan_rows(ctx, &self.params, e, &self.logical.root))?
        };
        Ok(self.source.get_or_init(|| Arc::new(source)))
    }

    /// The query's filter as a node of a query plan.
    pub(crate) fn as_source(&self, ctx: &PlanContext<'_>) -> Result<RowSource> {
        Ok(RowSource::Filter(Arc::clone(self.source(ctx)?)))
    }

    /// Execute the planned source, once, and record its summary in `stats`.
    pub(crate) fn execute(
        &self,
        ctx: &PlanContext<'_>,
        stats: &mut ExecStats,
    ) -> Result<&RowOutcome> {
        if let Some(outcome) = self.outcome.get() {
            return Ok(outcome);
        }
        let source = Arc::clone(self.source(ctx)?);
        stats.range_zones_checked = 0;
        stats.range_segments_pruned = 0;
        stats.range_segments_visited = 0;
        stats.bsi_segments_evaluated = 0;
        stats.materialize_limit = self.params.materialize_limit(ctx.live_rows());
        #[cfg(test)]
        super::test_hooks::run_between_plan_and_exec();
        let outcome = exec_row_source(ctx, &source, stats)?;
        (stats.estimated_cardinality, stats.materialized_rows) = match &outcome {
            RowOutcome::All => (ctx.live_rows(), None),
            RowOutcome::Empty => (0, Some(0)),
            RowOutcome::Rows(rows) => (rows.len(), Some(rows.len())),
            RowOutcome::Lazy { seed, estimate, .. } => (*estimate, seed.as_ref().map(RowSet::len)),
        };
        stats.is_lazy = matches!(outcome, RowOutcome::Lazy { .. });
        stats.has_seed = matches!(outcome, RowOutcome::Lazy { seed: Some(_), .. });
        Ok(self.outcome.get_or_init(|| outcome))
    }

    /// Record the filter summary of a plan that evaluates the filter without producing its
    /// rows (leaf-colocated traversal).
    pub(crate) fn record_estimate(
        &self,
        ctx: &PlanContext<'_>,
        stats: &mut ExecStats,
    ) -> Result<()> {
        stats.estimated_cardinality = self.estimate(ctx)?;
        if let Some(source) = self.source.get()
            && let RowSource::Residual { input, .. } = &**source
        {
            // Planned as lazy; its seed is never loaded on this path.
            stats.is_lazy = true;
            stats.has_seed = !matches!(**input, RowSource::AllLive);
        }
        stats.materialize_limit = self.params.materialize_limit(ctx.live_rows());
        if ctx.live_rows() > 0 {
            let mut counts = (0, 0, 0);
            count_range_zones(ctx, &self.logical.root, &mut counts)?;
            stats.range_zones_checked += counts.0;
            stats.range_segments_pruned += counts.1;
            stats.range_segments_visited += counts.2;
        }
        Ok(())
    }
}

fn adaptive(source: RowSource, arms: Vec<Arm>, otherwise: PlanNode) -> PlanNode {
    PlanNode::Adaptive {
        source,
        arms,
        otherwise: Box::new(otherwise),
        on_all: None,
        on_empty: None,
    }
}

fn with_on_empty(node: PlanNode, plan: PlanNode) -> PlanNode {
    match node {
        PlanNode::Adaptive {
            source,
            arms,
            otherwise,
            on_all,
            ..
        } => PlanNode::Adaptive {
            source,
            arms,
            otherwise,
            on_all,
            on_empty: Some(Box::new(plan)),
        },
        other => other,
    }
}

fn with_on_all(node: PlanNode, plan: PlanNode) -> PlanNode {
    match node {
        PlanNode::Adaptive {
            source,
            arms,
            otherwise,
            on_empty,
            ..
        } => PlanNode::Adaptive {
            source,
            arms,
            otherwise,
            on_all: Some(Box::new(plan)),
            on_empty,
        },
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Vector search
// ---------------------------------------------------------------------------

/// Verifier for the candidates of a post-filtered traversal.
fn plan_verifier(ctx: &PlanContext<'_>, filter: &Filter) -> Result<Verifier> {
    let mut residual = plan_residual(ctx, filter.clone());
    if PostingMembership::for_filter(ctx.schema, filter)?.is_some() {
        residual.eval.fill(ResidualEval::PostingMembership);
    }
    Ok(Verifier::Residual(Box::new(residual)))
}

/// The size-guarded brute-force arms: exact distances for small populations, then the RaBitQ
/// scan for populations that are both bounded and selective.
fn scan_arms(params: &CostParams, opts: &SearchOptions, num_vectors: u64) -> Vec<Arm> {
    let mut arms = vec![Arm {
        rule: SizeRule::rows(params.exact_scan_max as u64),
        plan: PlanNode::Vector(VectorPlan::ExactScan {
            population: RowSource::Input,
        }),
    }];
    if params.rabitq_scan_max > params.exact_scan_max {
        arms.push(Arm {
            rule: SizeRule {
                max_rows: params.rabitq_scan_max as u64,
                max_selectivity: Some((params.rabitq_scan_max_sel, num_vectors)),
            },
            plan: PlanNode::Vector(VectorPlan::RabitqScan {
                population: RowSource::Input,
                rerank: opts.rerank_candidates,
            }),
        });
    }
    arms
}

/// Plan a filtered or unfiltered vector search. `ctx.ann` must be set.
pub(crate) fn plan_vector(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    opts: &SearchOptions,
    filter: Option<&FilterQuery>,
) -> Result<PlanNode> {
    let num_vectors = ctx.ann.map_or(0, |a| a.num_vectors);
    if opts.k == 0 || num_vectors == 0 {
        return Ok(PlanNode::Empty);
    }
    let unfiltered = PlanNode::Vector(VectorPlan::Unfiltered);
    let Some(query) = filter else {
        return Ok(unfiltered);
    };
    let summary_pruning = opts.summary_pruning;
    let selectivity = |rows: u64, floor: f64| (rows as f64 / num_vectors as f64).clamp(floor, 1.0);

    // Fixed-width inline scalar filters need no postings or columns on the traversal path:
    // the compiled predicate runs over each leaf's colocated columns.
    if let Some(leaf) = LeafAttrFilter::new(ctx.schema, ctx.leaf_specs().to_vec(), query.filter()) {
        let leaf = Arc::new(leaf);
        let est = query.estimate(ctx)?;
        let est_sel = selectivity(est, 1e-6);
        let s = selectivity(est, 1e-4);
        let traversal = PlanNode::Vector(if s <= params.masked_max_sel {
            VectorPlan::MaskedTraversal {
                mask: TraversalMask::Leaf(leaf),
                selectivity: Selectivity::Fixed(s),
                summary_pruning,
            }
        } else {
            VectorPlan::PostFilter {
                seed: None,
                verifier: Verifier::Leaf(leaf),
                selectivity: Selectivity::Fixed(s),
            }
        });
        let may_scan = (est as usize) <= params.exact_scan_max
            || (params.rabitq_scan_max > params.exact_scan_max
                && (est as usize) <= params.rabitq_scan_max
                && est_sel <= params.rabitq_scan_max_sel);
        if !may_scan {
            return Ok(traversal);
        }
        let source = query.as_source(ctx)?;
        if matches!(**query.source(ctx)?, RowSource::Residual { .. }) {
            return Ok(traversal);
        }
        return Ok(with_on_all(
            adaptive(source, scan_arms(params, opts, num_vectors), traversal),
            unfiltered,
        ));
    }

    let source = query.source(ctx)?;
    Ok(match &**source {
        RowSource::AllLive => unfiltered,
        RowSource::Empty => PlanNode::Empty,
        RowSource::Residual {
            input,
            residual,
            est,
            ..
        } => {
            let verifier = plan_verifier(ctx, &residual.filter)?;
            if matches!(**input, RowSource::AllLive) {
                PlanNode::Vector(VectorPlan::PostFilter {
                    seed: None,
                    verifier,
                    selectivity: Selectivity::Fixed(selectivity((*est).max(1), 1e-4)),
                })
            } else {
                let exact = Arm {
                    rule: SizeRule::rows(params.exact_scan_max as u64),
                    plan: PlanNode::Vector(VectorPlan::ExactScan {
                        population: RowSource::Input,
                    }),
                };
                adaptive(
                    query.as_source(ctx)?,
                    vec![exact],
                    PlanNode::Vector(VectorPlan::PostFilter {
                        seed: Some(RowSource::Input),
                        verifier,
                        selectivity: Selectivity::LazyEstimate,
                    }),
                )
            }
        }
        _ => {
            let mut arms = scan_arms(params, opts, num_vectors);
            arms.push(Arm {
                rule: SizeRule {
                    max_rows: u64::MAX,
                    max_selectivity: Some((params.masked_max_sel, num_vectors)),
                },
                plan: PlanNode::Vector(VectorPlan::MaskedTraversal {
                    mask: TraversalMask::Rows(RowSource::Input),
                    selectivity: Selectivity::Population,
                    summary_pruning,
                }),
            });
            let post = PlanNode::Vector(VectorPlan::PostFilter {
                seed: Some(RowSource::Input),
                verifier: Verifier::SeedOnly,
                selectivity: Selectivity::Population,
            });
            with_on_all(adaptive(query.as_source(ctx)?, arms, post), unfiltered)
        }
    })
}

// ---------------------------------------------------------------------------
// ORDER BY, lexical and rank queries
// ---------------------------------------------------------------------------

/// Plan how `ORDER BY` gets its rows in order.
pub(crate) fn plan_order(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    filter: Option<&FilterQuery>,
) -> Result<PlanNode> {
    let stream = |population| PlanNode::OrderBy(OrderPlan::StreamPostings { population });
    let Some(query) = filter else {
        return Ok(stream(RowSource::AllLive));
    };
    let sorted = || {
        vec![Arm {
            rule: SizeRule::rows(params.order_in_memory_max),
            plan: PlanNode::OrderBy(OrderPlan::InMemorySort {
                population: RowSource::Input,
            }),
        }]
    };
    Ok(match &**query.source(ctx)? {
        RowSource::Empty => PlanNode::Empty,
        RowSource::AllLive => stream(RowSource::AllLive),
        source @ RowSource::Residual { .. } if source.is_free() => stream(query.as_source(ctx)?),
        RowSource::Residual { .. } => {
            adaptive(query.as_source(ctx)?, sorted(), stream(RowSource::Input))
        }
        _ => with_on_all(
            adaptive(query.as_source(ctx)?, sorted(), stream(RowSource::Input)),
            stream(RowSource::AllLive),
        ),
    })
}

/// Plan the row mask and post-filter of a MAXSCORE query.
pub(crate) fn plan_lexical(
    ctx: &PlanContext<'_>,
    filter: Option<&FilterQuery>,
) -> Result<PlanNode> {
    let mut plan = (None, None);
    if let Some(query) = filter {
        match &**query.source(ctx)? {
            RowSource::Empty => return Ok(PlanNode::Empty),
            RowSource::AllLive => {}
            RowSource::Residual {
                input, residual, ..
            } => {
                let mask = (!matches!(**input, RowSource::AllLive)).then(|| (**input).clone());
                plan = (mask, Some(residual.clone()));
            }
            _ => plan = (Some(query.as_source(ctx)?), None),
        }
    }
    Ok(PlanNode::Lexical {
        mask: plan.0,
        post_filter: plan.1,
    })
}

/// How a `Filter` leaf of a rank expression is scored: as a constant, a row set, or per row.
pub(crate) fn plan_rank_leaf(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    query: &FilterQuery,
) -> Result<LeafResolution> {
    Ok(match &**query.source(ctx)? {
        RowSource::Empty => LeafResolution::Const(0.0),
        RowSource::AllLive => LeafResolution::Const(1.0),
        RowSource::Residual { .. } => LeafResolution::PerRow,
        _ => LeafResolution::RowSet {
            source: Box::new(query.as_source(ctx)?),
            max_rows: params.rank_rowset_max,
        },
    })
}

// ---------------------------------------------------------------------------
// Facets
// ---------------------------------------------------------------------------

/// The filter whose complement `filter` is, when it is written as a negation.
fn complement_inner(filter: &Filter) -> Option<Filter> {
    match filter {
        Filter::Not(inner) => Some((**inner).clone()),
        Filter::NotEq(a, v) => Some(Filter::Eq(a.clone(), v.clone())),
        Filter::NotIn(a, vs) => Some(Filter::In(a.clone(), vs.clone())),
        Filter::And(children) if children.len() == 1 => complement_inner(&children[0]),
        _ => None,
    }
}

fn has_complement_or_null(filter: &Filter) -> bool {
    match filter {
        Filter::Not(_) | Filter::NotEq(_, _) | Filter::NotIn(_, _) | Filter::IsNull(_) => true,
        Filter::And(ch) | Filter::Or(ch) => ch.iter().any(has_complement_or_null),
        _ => false,
    }
}

/// Plan one facet group: the facets that share an effective `filter`.
///
/// `rank` is the set of full-text matches the facets are also restricted to. `array_ranges`
/// says whether the group has range facets over array attributes, which cannot be derived
/// from global counts.
pub(crate) fn plan_facet_group(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    filter: Option<&FilterQuery>,
    rank: Option<&Arc<RowSet>>,
    array_ranges: bool,
) -> Result<PlanNode> {
    let facet = PlanNode::FacetGroup;
    if ctx.live_rows() == 0 || rank.is_some_and(|r| r.is_empty()) {
        return Ok(PlanNode::Empty);
    }
    if filter.is_none() && rank.is_none() && !array_ranges {
        return Ok(facet(FacetGroupPlan::Global));
    }
    let forward_max = params.facet_forward_max as u64;
    let given = |rows: &Arc<RowSet>| RowSource::Given {
        rows: Arc::clone(rows),
        what: "full-text matches",
    };
    if filter.is_none()
        && let Some(rank) = rank
        && rank.len() <= forward_max
    {
        return Ok(facet(FacetGroupPlan::ForwardDocs {
            population: given(rank),
        }));
    }

    // The general path: size the group's exact population.
    let general = |population: RowSource| {
        let views = filter.is_some_and(|f| has_complement_or_null(f.filter()));
        adaptive(
            RowSource::Materialize(Box::new(population)),
            vec![Arm {
                rule: SizeRule::rows(forward_max),
                plan: facet(FacetGroupPlan::ForwardDocs {
                    population: RowSource::Input,
                }),
            }],
            facet(FacetGroupPlan::PostingIntersect {
                population: RowSource::Input,
                views,
            }),
        )
    };
    let filtered = |filter: Option<&FilterQuery>| -> Result<RowSource> {
        Ok(match (filter, rank) {
            (Some(query), Some(rank)) => {
                let source = query.as_source(ctx)?;
                RowSource::Intersect {
                    est: query.estimate(ctx)?.min(rank.len()),
                    children: vec![source, given(rank)],
                }
            }
            (Some(query), None) => query.as_source(ctx)?,
            (None, Some(rank)) => RowSource::Given {
                rows: Arc::new(rank.and_live(&*ctx.snap)),
                what: "full-text matches",
            },
            (None, None) => RowSource::AllLive,
        })
    };

    // A small excluded set is cheaper to subtract from the global counts.
    if rank.is_none()
        && !array_ranges
        && let Some(inner) = filter.and_then(|f| complement_inner(f.filter()))
    {
        let inner = FilterQuery::new(ctx, *params, &inner)?;
        let inner = Arc::clone(inner.source(ctx)?);
        let complement = |inner| Arm {
            rule: SizeRule::rows(forward_max),
            plan: facet(FacetGroupPlan::Complement { inner }),
        };
        // Nothing excluded: the complement is the global counts themselves.
        let nothing_excluded = || {
            facet(FacetGroupPlan::Complement {
                inner: RowSource::Empty,
            })
        };
        let fallback = general(filtered(filter)?);
        return Ok(match &*inner {
            RowSource::Empty => nothing_excluded(),
            RowSource::AllLive => fallback,
            source @ RowSource::Residual { .. } if source.is_free() => fallback,
            RowSource::Residual { .. } => {
                // The seed fits; apply the residual and size the result again.
                let applied = with_on_empty(
                    adaptive(
                        RowSource::Materialize(Box::new(RowSource::Input)),
                        vec![complement(RowSource::Input)],
                        fallback.clone(),
                    ),
                    nothing_excluded(),
                );
                let seeded = Arm {
                    rule: SizeRule::rows(forward_max),
                    plan: applied,
                };
                with_on_empty(
                    with_on_all(
                        adaptive((*inner).clone(), vec![seeded], fallback.clone()),
                        fallback,
                    ),
                    nothing_excluded(),
                )
            }
            _ => with_on_empty(
                with_on_all(
                    adaptive(
                        (*inner).clone(),
                        vec![complement(RowSource::Input)],
                        fallback.clone(),
                    ),
                    fallback,
                ),
                nothing_excluded(),
            ),
        });
    }

    Ok(general(filtered(filter)?))
}

/// Plan facets over an already materialized population.
pub(crate) fn plan_facet_rows(params: &CostParams, rows: &Arc<RowSet>) -> PlanNode {
    if rows.is_empty() {
        return PlanNode::Empty;
    }
    let population = RowSource::Given {
        rows: Arc::clone(rows),
        what: "result rows",
    };
    PlanNode::FacetGroup(if rows.len() <= params.facet_forward_max as u64 {
        FacetGroupPlan::ForwardDocs { population }
    } else {
        FacetGroupPlan::PostingIntersect {
            population,
            views: false,
        }
    })
}

/// Facet specs grouped by their effective filter, in first-use order. The first group is the
/// query's own filter, whose size is the response's hit total.
pub(crate) fn facet_groups(
    filter: Option<&Filter>,
    specs: &[FacetSpec],
) -> Vec<(Option<Filter>, Vec<usize>)> {
    let mut groups: Vec<(Option<Filter>, Vec<usize>)> = vec![(filter.cloned(), Vec::new())];
    for (i, spec) in specs.iter().enumerate() {
        let effective = spec.effective_filter(filter);
        match groups.iter_mut().find(|(f, _)| *f == effective) {
            Some((_, indices)) => indices.push(i),
            None => groups.push((effective, vec![i])),
        }
    }
    groups
}

/// Plan a rank query: its shape, row mask, and filter leaves.
pub(crate) fn plan_rank(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    norm: &RankBy,
    filter: Option<&FilterQuery>,
) -> Result<PlanNode> {
    let population = |filter: Option<&FilterQuery>| -> Result<Option<RowSource>> {
        filter.map(|f| f.as_source(ctx)).transpose()
    };
    Ok(match rank_shape(ctx.schema, norm) {
        RankShape::Lexical => plan_lexical(ctx, filter)?,
        RankShape::Rescored { mult, add, .. } => {
            let mut leaves = Vec::new();
            for expr in mult.iter().chain(&add) {
                plan_rank_leaves(ctx, params, expr, &mut leaves)?;
            }
            PlanNode::Rescored {
                lexical: Box::new(plan_lexical(ctx, filter)?),
                filter_leaves: leaves,
            }
        }
        RankShape::Monotone { attr, descending } => {
            let population = population(filter)?.unwrap_or(RowSource::AllLive);
            PlanNode::MonotoneStream {
                attr,
                descending,
                population,
            }
        }
        RankShape::General => {
            let mut leaves = Vec::new();
            plan_rank_leaves(ctx, params, norm, &mut leaves)?;
            PlanNode::RankGeneral {
                filter: population(filter)?,
                filter_leaves: leaves,
            }
        }
    })
}

fn plan_rank_leaves(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    expr: &RankBy,
    out: &mut Vec<(Filter, LeafResolution)>,
) -> Result<()> {
    match expr {
        RankBy::Filter(filter) => {
            let query = FilterQuery::new(ctx, *params, filter)?;
            let resolution = match plan_rank_leaf(ctx, params, &query)? {
                // The report shows the leaf's own source, not the query's filter.
                LeafResolution::RowSet { max_rows, .. } => LeafResolution::RowSet {
                    source: Box::new((**query.source(ctx)?).clone()),
                    max_rows,
                },
                other => other,
            };
            out.push(((**filter).clone(), resolution));
        }
        RankBy::Sum(children) | RankBy::Max(children) | RankBy::Product(children) => {
            for child in children {
                plan_rank_leaves(ctx, params, child, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Grouped aggregation
// ---------------------------------------------------------------------------

/// Whether `spec` can be answered from value counts alone: one filterable group attribute and
/// aggregations that are functions of the group's row count and key.
pub(crate) fn group_counts_only(ctx: &PlanContext<'_>, spec: &GroupAggregateSpec) -> bool {
    let [attr] = spec.attrs.as_slice() else {
        return false;
    };
    ctx.schema.get_by_name(attr).is_some_and(|e| e.filterable)
        && spec.aggregates.iter().all(|a| match &a.kind {
            AggregateKind::Count => true,
            AggregateKind::CountPresent(x) | AggregateKind::Min(x) | AggregateKind::Max(x) => {
                x == attr
            }
            AggregateKind::Sum(_) | AggregateKind::Avg(_) => false,
        })
}

/// Plan a standalone grouped aggregation.
///
/// Count-only aggregations over one filterable attribute read global value counts when there
/// is no filter, and intersect each value's postings with a large filtered population. Every
/// other query hashes the population row by row.
pub(crate) fn plan_group_aggregate(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    filter: Option<&FilterQuery>,
    spec: &GroupAggregateSpec,
) -> Result<PlanNode> {
    let agg = PlanNode::GroupAgg;
    if ctx.live_rows() == 0 {
        return Ok(PlanNode::Empty);
    }
    let counts_only = group_counts_only(ctx, spec);
    let unfiltered = || {
        if counts_only {
            agg(GroupAggPlan::GlobalCounts)
        } else {
            agg(GroupAggPlan::HashAggregate {
                population: RowSource::AllLive,
            })
        }
    };
    let Some(query) = filter else {
        return Ok(unfiltered());
    };
    let source = query.source(ctx)?;
    Ok(match &**source {
        RowSource::Empty => PlanNode::Empty,
        RowSource::AllLive => unfiltered(),
        _ if !counts_only => agg(GroupAggPlan::HashAggregate {
            population: query.as_source(ctx)?,
        }),
        _ => {
            let hash = Arm {
                rule: SizeRule::rows(params.group_forward_max as u64),
                plan: agg(GroupAggPlan::HashAggregate {
                    population: RowSource::Input,
                }),
            };
            let postings = agg(GroupAggPlan::PostingIntersect {
                population: RowSource::Materialize(Box::new(RowSource::Input)),
            });
            with_on_all(
                adaptive(query.as_source(ctx)?, vec![hash], postings),
                unfiltered(),
            )
        }
    })
}

/// Exact live rows matching `filter`, planned and executed against `ctx`.
pub(crate) fn materialize_filter(ctx: &PlanContext<'_>, filter: &Filter) -> Result<RowSet> {
    let query = FilterQuery::new(ctx, CostParams::DEFAULT, filter)?;
    let mut stats = ExecStats::default();
    let outcome = query.execute(ctx, &mut stats)?;
    Ok(materialize(ctx, outcome)?.into_owned())
}
