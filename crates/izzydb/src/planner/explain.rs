//! Human-readable plan reports.

use std::fmt;

use izzydb_core::facet::FacetSpec;
use izzydb_core::filter::{Filter, TokenQuery};
use izzydb_core::group_by::{
    AggregateScope, GroupAggregateSpec, GroupBySpec, GroupedAggregateResponse, GroupedSearchResponse,
};
use izzydb_core::rank::{OrderBySpec, RankBy};
use izzydb_core::schema::ScalarValue;
use izzydb_fts::Bm25Result;

use super::context::PlanContext;
use super::physical::{
    FacetGroupPlan, GroupAggPlan, GroupByStrategy, LeafResolution, OrderPlan, PlanNode, RangeAccess, ResidualEval, ResidualPlan,
    RowSource, Selectivity, SizeRule, TraversalMask, VectorPlan, Verifier,
};
use super::stats::ExecStats;
use crate::facet::FacetResults;
use crate::{
    DocId, HybridSearchOptions, HybridSearchResult, OrderedResult, SearchOptions, SearchResult,
};

/// A request that can be planned with [`crate::Collection::explain`] or run with a trace
/// through [`crate::Collection::run_with_trace`].
///
/// ```text
/// let request = QueryRequest::Search { vector: &query, options: SearchOptions::new(10, 16),
///                                      filter: Some(&filter) };
/// println!("{}", collection.explain(&request)?);
/// ```
#[derive(Debug, Clone, Copy)]
pub enum QueryRequest<'a> {
    /// [`crate::Collection::search`].
    Search {
        /// Query vector.
        vector: &'a [f32],
        /// Search options, including any threshold overrides.
        options: SearchOptions,
        /// Optional filter.
        filter: Option<&'a Filter>,
    },
    /// [`crate::Collection::query`].
    Rank {
        /// Rank expression.
        rank_by: &'a RankBy,
        /// Optional filter.
        filter: Option<&'a Filter>,
        /// Number of results.
        top_k: usize,
    },
    /// [`crate::Collection::order_by`].
    OrderBy {
        /// Sort keys.
        order_by: &'a [OrderBySpec],
        /// Optional filter.
        filter: Option<&'a Filter>,
        /// Number of results.
        top_k: usize,
    },
    /// [`crate::Collection::hybrid_search`].
    Hybrid {
        /// Query vector.
        vector: &'a [f32],
        /// Rank expression of the lexical leg.
        rank_by: &'a RankBy,
        /// Fusion and vector options.
        options: HybridSearchOptions,
        /// Optional filter shared by both legs.
        filter: Option<&'a Filter>,
    },
    /// [`crate::Collection::facet`].
    Facet {
        /// Optional filter.
        filter: Option<&'a Filter>,
        /// Facets to compute.
        facets: &'a [FacetSpec],
    },
    /// [`crate::Collection::search_grouped`].
    SearchGrouped {
        /// Query vector.
        vector: &'a [f32],
        /// Search options, including any threshold overrides.
        options: SearchOptions,
        /// Optional filter.
        filter: Option<&'a Filter>,
        /// Grouping.
        group_by: &'a GroupBySpec,
    },
    /// [`crate::Collection::query_grouped`].
    RankGrouped {
        /// Rank expression.
        rank_by: &'a RankBy,
        /// Optional filter.
        filter: Option<&'a Filter>,
        /// Grouping.
        group_by: &'a GroupBySpec,
    },
    /// [`crate::Collection::order_by_grouped`].
    OrderByGrouped {
        /// Sort keys.
        order_by: &'a [OrderBySpec],
        /// Optional filter.
        filter: Option<&'a Filter>,
        /// Grouping.
        group_by: &'a GroupBySpec,
    },
    /// [`crate::Collection::hybrid_search_grouped`].
    HybridGrouped {
        /// Query vector.
        vector: &'a [f32],
        /// Rank expression of the lexical leg.
        rank_by: &'a RankBy,
        /// Fusion and vector options.
        options: HybridSearchOptions,
        /// Optional filter shared by both legs.
        filter: Option<&'a Filter>,
        /// Grouping.
        group_by: &'a GroupBySpec,
    },
    /// [`crate::Collection::group_by`].
    GroupAggregate {
        /// Optional filter.
        filter: Option<&'a Filter>,
        /// Grouping and aggregations.
        spec: &'a GroupAggregateSpec,
    },
    /// [`crate::Collection::resolve_filter_doc_ids`], which `update_by_filter` and
    /// `delete_by_filter` use to find their targets.
    Filter {
        /// The filter to resolve.
        filter: &'a Filter,
    },
}

/// The result of a [`QueryRequest`], matching its variant.
///
/// ```text
/// let (QueryOutput::Search(hits), trace) = collection.run_with_trace(&request)? else { .. };
/// ```
#[derive(Debug, Clone)]
pub enum QueryOutput {
    /// Vector search hits.
    Search(Vec<SearchResult>),
    /// Ranked hits.
    Rank(Vec<Bm25Result>),
    /// Ordered hits.
    OrderBy(Vec<OrderedResult>),
    /// Fused hits.
    Hybrid(Vec<HybridSearchResult>),
    /// Facet results.
    Facet(FacetResults),
    /// Matching document ids, ascending.
    Filter(Vec<DocId>),
    /// Grouped vector search hits.
    SearchGrouped(GroupedSearchResponse<SearchResult>),
    /// Grouped ranked hits.
    RankGrouped(GroupedSearchResponse<Bm25Result>),
    /// Grouped ordered hits.
    OrderByGrouped(GroupedSearchResponse<OrderedResult>),
    /// Grouped fused hits.
    HybridGrouped(GroupedSearchResponse<HybridSearchResult>),
    /// Standalone grouped aggregation.
    GroupAggregate(GroupedAggregateResponse),
}

/// One line of a rendered plan and the lines nested under it.
///
/// ```text
/// ReportNode { label: "Intersect  est 98_120", children: [postings, range] }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReportNode {
    /// Text of this line.
    label: String,
    /// Nested lines.
    children: Vec<ReportNode>,
}

impl ReportNode {
    fn leaf(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            children: Vec::new(),
        }
    }

    fn with(label: impl Into<String>, children: Vec<ReportNode>) -> Self {
        Self {
            label: label.into(),
            children,
        }
    }

    fn prefixed(mut self, prefix: &str) -> Self {
        self.label = format!("{prefix}{}", self.label);
        self
    }

    fn write(&self, f: &mut fmt::Formatter<'_>, indent: &str) -> fmt::Result {
        for (i, child) in self.children.iter().enumerate() {
            let last = i + 1 == self.children.len();
            let (branch, below) = if last {
                ("└─ ", "   ")
            } else {
                ("├─ ", "│  ")
            };
            writeln!(f, "{indent}{branch}{}", child.label)?;
            child.write(f, &format!("{indent}{below}"))?;
        }
        Ok(())
    }
}

/// A planned query, printable with `Display`.
///
/// The report is built from the same plan the executor runs. An `Adaptive` node is a switch
/// point: its source is produced first and the first arm whose size rule accepts the actual
/// row count runs.
///
/// ```text
/// Vector k=10 beam=16
/// └─ Adaptive on filter
///    ├─ source: Postings tenant = 7  est 412
///    ├─ rows <= 4096: ExactScan
///    └─ otherwise: PostFilter sel=population verifier=seed
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryPlanReport {
    /// The root line (the request) and the plan under it.
    root: ReportNode,
}

impl fmt::Display for QueryPlanReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.root.label)?;
        self.root.write(f, "")
    }
}

/// A query's plan together with what happened when it ran.
///
/// ```text
/// let (_, trace) = collection.run_with_trace(&request)?;
/// println!("{}\nregime: {:?}", trace.plan, trace.stats.regime);
/// ```
#[derive(Debug, Clone)]
pub struct QueryTrace {
    /// The plan the query was executed from.
    pub plan: QueryPlanReport,
    /// Counters and per-node row counts collected during execution.
    pub stats: ExecStats,
}

impl QueryTrace {
    /// The filtered-search view of this trace.
    pub fn filter_trace(&self) -> crate::FilterPlanTrace {
        self.stats.filter_trace()
    }
}

/// Builds reports for plans made against one [`PlanContext`].
///
/// ```text
/// let report = Renderer::new(&ctx).report("Vector k=10 beam=16".into(), &plan);
/// ```
pub(crate) struct Renderer<'c, 'a> {
    /// Supplies the segment classes and live row count that report lines summarize.
    ctx: &'c PlanContext<'a>,
}

impl<'c, 'a> Renderer<'c, 'a> {
    pub(crate) fn new(ctx: &'c PlanContext<'a>) -> Self {
        Self { ctx }
    }

    /// A report titled `header` for `plan`.
    pub(crate) fn report(&self, header: String, plan: &PlanNode) -> QueryPlanReport {
        QueryPlanReport {
            root: ReportNode::with(header, vec![self.node(plan)]),
        }
    }

    /// A report titled `header` for a bare row source.
    pub(crate) fn source_report(&self, header: String, source: &RowSource) -> QueryPlanReport {
        QueryPlanReport {
            root: ReportNode::with(header, vec![self.source(source)]),
        }
    }

    fn node(&self, plan: &PlanNode) -> ReportNode {
        match plan {
            PlanNode::Empty => ReportNode::leaf("Empty"),
            PlanNode::Vector(vector) => self.vector(vector),
            PlanNode::Lexical { mask, post_filter } => {
                let mut children = Vec::new();
                if let Some(mask) = mask {
                    children.push(self.source(mask).prefixed("mask: "));
                }
                if let Some(residual) = post_filter {
                    children.push(self.residual(residual).prefixed("post-filter: "));
                }
                ReportNode::with("Lexical (MAXSCORE)", children)
            }
            PlanNode::Rescored {
                lexical,
                filter_leaves,
            } => {
                let mut children = vec![self.node(lexical)];
                children.extend(self.rank_leaves(filter_leaves));
                ReportNode::with("Rescored", children)
            }
            PlanNode::RankGeneral {
                filter,
                filter_leaves,
            } => {
                let mut children = Vec::new();
                if let Some(filter) = filter {
                    children.push(self.source(filter).prefixed("candidates: "));
                }
                children.extend(self.rank_leaves(filter_leaves));
                ReportNode::with("RankGeneral", children)
            }
            PlanNode::MonotoneStream {
                attr,
                descending,
                population,
            } => ReportNode::with(
                format!(
                    "MonotoneStream {attr} {}",
                    if *descending { "desc" } else { "asc" }
                ),
                vec![self.source(population).prefixed("population: ")],
            ),
            PlanNode::OrderBy(order) => {
                let (name, population) = match order {
                    OrderPlan::InMemorySort { population } => ("InMemorySort", population),
                    OrderPlan::StreamPostings { population } => ("StreamPostings", population),
                };
                ReportNode::with(name, vec![self.source(population).prefixed("population: ")])
            }
            PlanNode::FacetGroup(group) => {
                let population = match group {
                    FacetGroupPlan::Global => None,
                    FacetGroupPlan::ForwardDocs { population }
                    | FacetGroupPlan::PostingIntersect { population, .. } => {
                        Some(self.source(population).prefixed("population: "))
                    }
                    FacetGroupPlan::Complement { inner } => {
                        Some(self.source(inner).prefixed("excluded: "))
                    }
                };
                ReportNode::with(
                    format!("Facet {}", group.name()),
                    population.into_iter().collect(),
                )
            }
            PlanNode::Facets(groups) => ReportNode::with(
                "Facets",
                groups
                    .iter()
                    .map(|(label, plan)| {
                        ReportNode::with(format!("group [{label}]"), vec![self.node(plan)])
                    })
                    .collect(),
            ),
            PlanNode::GroupAgg(group) => {
                let population = match group {
                    GroupAggPlan::GlobalCounts => None,
                    GroupAggPlan::PostingIntersect { population }
                    | GroupAggPlan::HashAggregate { population } => {
                        Some(self.source(population).prefixed("population: "))
                    }
                };
                ReportNode::with(
                    format!("GroupAgg {}", group.name()),
                    population.into_iter().collect(),
                )
            }
            PlanNode::GroupBy {
                inner,
                group,
                aggregates,
            } => {
                let strategy = match group.strategy {
                    GroupByStrategy::Stream { aligned: true } => {
                        "exact stream, key is the sort key".to_string()
                    }
                    GroupByStrategy::Stream { aligned: false } => "exact stream".to_string(),
                    GroupByStrategy::Exact { oversample } => {
                        format!("exact prefix x{oversample}")
                    }
                    GroupByStrategy::Oversample { factor, max_rounds } => {
                        format!("oversample x{factor} rounds<={max_rounds}")
                    }
                };
                let mut children = vec![self.node(inner).prefixed("inner: ")];
                if let Some(attach) = aggregates {
                    let how = match attach.scope {
                        AggregateScope::GroupHits => "group hits",
                        AggregateScope::MatchedPopulation if attach.key_filter => {
                            "matched population via key filter"
                        }
                        AggregateScope::MatchedPopulation => "matched population scan",
                    };
                    children.push(ReportNode::leaf(format!(
                        "aggregates [{}] over {how}",
                        attach.aggregates.join(", ")
                    )));
                }
                ReportNode::with(
                    format!(
                        "GroupBy [{}] max_groups={} group_size={} null={:?} {strategy}",
                        group.attrs.join(", "),
                        group.max_groups,
                        group.group_size,
                        group.null_policy
                    ),
                    children,
                )
            }
            PlanNode::Hybrid {
                shared_filter,
                vector,
                lexical,
            } => {
                let mut children = Vec::new();
                if let Some(filter) = shared_filter {
                    children.push(self.source(filter).prefixed("shared filter: "));
                }
                children.push(self.node(vector).prefixed("vector leg: "));
                children.push(self.node(lexical).prefixed("lexical leg: "));
                ReportNode::with("Hybrid", children)
            }
            PlanNode::Adaptive {
                source,
                arms,
                otherwise,
                on_all,
                on_empty,
            } => {
                let mut children = vec![self.source(source).prefixed("source: ")];
                children.extend(arms.iter().map(|arm| {
                    self.node(&arm.plan)
                        .prefixed(&format!("{}: ", describe_rule(&arm.rule)))
                }));
                if let Some(on_all) = on_all {
                    children.push(self.node(on_all).prefixed("all rows: "));
                }
                if let Some(on_empty) = on_empty {
                    children.push(self.node(on_empty).prefixed("no rows: "));
                }
                children.push(self.node(otherwise).prefixed("otherwise: "));
                ReportNode::with("Adaptive", children)
            }
        }
    }

    fn vector(&self, plan: &VectorPlan) -> ReportNode {
        match plan {
            VectorPlan::Unfiltered => ReportNode::leaf("Unfiltered"),
            VectorPlan::ExactScan { population } => ReportNode::with(
                "ExactScan",
                self.population_child(population).into_iter().collect(),
            ),
            VectorPlan::RabitqScan { population, rerank } => ReportNode::with(
                match rerank {
                    Some(n) => format!("RabitqScan rerank={n}"),
                    None => "RabitqScan".to_string(),
                },
                self.population_child(population).into_iter().collect(),
            ),
            VectorPlan::MaskedTraversal {
                mask,
                selectivity,
                summary_pruning,
            } => {
                let (mask_label, child) = match mask {
                    TraversalMask::Leaf(_) => ("leaf columns", None),
                    TraversalMask::Rows(rows) => ("rows", self.population_child(rows)),
                };
                ReportNode::with(
                    format!(
                        "MaskedTraversal {} mask={mask_label} summary_pruning={}",
                        describe_selectivity(selectivity),
                        if *summary_pruning { "on" } else { "off" }
                    ),
                    child.into_iter().collect(),
                )
            }
            VectorPlan::PostFilter {
                seed,
                verifier,
                selectivity,
            } => {
                let mut children = Vec::new();
                if let Some(seed) = seed {
                    children.extend(self.population_child(seed));
                }
                let verifier = match verifier {
                    Verifier::SeedOnly => "seed",
                    Verifier::Leaf(_) => "leaf columns",
                    Verifier::Residual(residual) => {
                        children.push(self.residual(residual).prefixed("verify: "));
                        "residual"
                    }
                };
                ReportNode::with(
                    format!(
                        "PostFilter {} verifier={verifier}",
                        describe_selectivity(selectivity)
                    ),
                    children,
                )
            }
        }
    }

    /// A child line for a population, omitted when it is just the adaptive input.
    fn population_child(&self, source: &RowSource) -> Option<ReportNode> {
        (!matches!(source, RowSource::Input)).then(|| self.source(source))
    }

    fn rank_leaves(&self, leaves: &[(Filter, LeafResolution)]) -> Vec<ReportNode> {
        leaves
            .iter()
            .map(|(filter, resolution)| {
                let label = format!("filter leaf {}", describe_filter(filter));
                match resolution {
                    LeafResolution::Const(c) => ReportNode::leaf(format!("{label}: const {c}")),
                    LeafResolution::PerRow => ReportNode::leaf(format!("{label}: per row")),
                    LeafResolution::RowSet { source, max_rows } => ReportNode::with(
                        format!("{label}: row set if <= {max_rows} rows, else per row"),
                        vec![self.source(source)],
                    ),
                }
            })
            .collect()
    }

    fn source(&self, source: &RowSource) -> ReportNode {
        match source {
            RowSource::AllLive => {
                ReportNode::leaf(format!("AllLive  est {}", self.ctx.live_rows()))
            }
            RowSource::Empty => ReportNode::leaf("Empty"),
            RowSource::Postings { filter, est, .. } => {
                ReportNode::leaf(format!("Postings {}  est {est}", describe_filter(filter)))
            }
            RowSource::Fts { filter, est, .. } => {
                ReportNode::leaf(format!("Fts {}  est {est}", describe_filter(filter)))
            }
            RowSource::Range {
                filter,
                access,
                est,
                ..
            } => {
                let mut paths: Vec<String> = self
                    .ctx
                    .seg_classes()
                    .iter()
                    .filter_map(|(id, class, members)| {
                        let path = access.by_class.get(id)?;
                        let count = (&access.eligible & members).len();
                        (*path != RangeAccess::ZonePruned)
                            .then(|| format!("{class}: {path:?} x{count}"))
                    })
                    .collect();
                paths.push(format!("pruned {}", access.pruned));
                ReportNode::leaf(format!(
                    "Range {}  est {est}  [{}]",
                    describe_filter(filter),
                    paths.join(", ")
                ))
            }
            RowSource::Intersect { est, children, .. } => ReportNode::with(
                format!("Intersect  est {est}"),
                children.iter().map(|c| self.source(c)).collect(),
            ),
            RowSource::Union { est, children, .. } => ReportNode::with(
                format!("Union  est {est}"),
                children.iter().map(|c| self.source(c)).collect(),
            ),
            RowSource::Complement { est, inner, .. } => {
                ReportNode::with(format!("Complement  est {est}"), vec![self.source(inner)])
            }
            RowSource::Residual {
                input,
                residual,
                est,
                ..
            } => ReportNode::with(
                format!("{}  est {est}", self.residual(residual).label),
                vec![self.source(input).prefixed("input: ")],
            ),
            RowSource::Filter(inner) => self.source(inner),
            RowSource::Input => ReportNode::leaf("(adaptive input)"),
            RowSource::Materialize(inner) => {
                ReportNode::with("Materialize", vec![self.source(inner)])
            }
            RowSource::Given { rows, what } => {
                ReportNode::leaf(format!("Given {what}  rows {}", rows.len()))
            }
        }
    }

    fn residual(&self, residual: &ResidualPlan) -> ReportNode {
        let mut evals: Vec<String> = self
            .ctx
            .seg_classes()
            .iter()
            .filter_map(|(id, class, _)| {
                let eval: &ResidualEval = residual.eval.get(id)?;
                Some(format!("{class}: {eval:?}"))
            })
            .collect();
        evals.dedup();
        ReportNode::leaf(format!(
            "Residual {}  [{}]",
            describe_filter(&residual.filter),
            evals.join(", ")
        ))
    }
}

fn describe_rule(rule: &SizeRule) -> String {
    let mut parts = Vec::new();
    if rule.max_rows != u64::MAX {
        parts.push(format!("rows <= {}", rule.max_rows));
    }
    if let Some((max, _)) = rule.max_selectivity {
        parts.push(format!("sel <= {max}"));
    }
    parts.join(", ")
}

fn describe_selectivity(selectivity: &Selectivity) -> String {
    match selectivity {
        Selectivity::Fixed(s) => format!("sel={s:.4}"),
        Selectivity::Population => "sel=population".to_string(),
        Selectivity::LazyEstimate => "sel=lazy estimate".to_string(),
    }
}

fn describe_value(value: &ScalarValue) -> String {
    match value {
        ScalarValue::Null => "null".to_string(),
        ScalarValue::Bool(v) => v.to_string(),
        ScalarValue::Int(v) => v.to_string(),
        ScalarValue::Uint(v) => v.to_string(),
        ScalarValue::Float(v) => format!("{v:?}"),
        ScalarValue::String(v) => format!("{v:?}"),
    }
}

/// A compact infix rendering of a filter.
pub(crate) fn describe_filter(filter: &Filter) -> String {
    let list = |values: &[ScalarValue]| {
        values
            .iter()
            .map(describe_value)
            .collect::<Vec<_>>()
            .join(", ")
    };
    let joined = |children: &[Filter], op: &str| {
        let parts: Vec<String> = children.iter().map(describe_filter).collect();
        format!("({})", parts.join(op))
    };
    let compare = |a: &str, op: &str, v: &ScalarValue| format!("{a} {op} {}", describe_value(v));
    if let Some((kind, attr, query, prefix)) = filter.as_fts_predicate() {
        let query = match query {
            TokenQuery::Text(text) => format!("{text:?}"),
            TokenQuery::PreTokenized(tokens) => format!("{tokens:?}"),
        };
        let prefix = if prefix { " prefix" } else { "" };
        return format!("{attr} {kind:?} {query}{prefix}");
    }
    match filter {
        Filter::And(ch) => joined(ch, " AND "),
        Filter::Or(ch) => joined(ch, " OR "),
        Filter::Not(child) => format!("NOT {}", describe_filter(child)),
        Filter::Eq(a, v) => compare(a, "=", v),
        Filter::NotEq(a, v) => compare(a, "!=", v),
        Filter::Lt(a, v) => compare(a, "<", v),
        Filter::Lte(a, v) => compare(a, "<=", v),
        Filter::Gt(a, v) => compare(a, ">", v),
        Filter::Gte(a, v) => compare(a, ">=", v),
        Filter::In(a, vs) => format!("{a} IN [{}]", list(vs)),
        Filter::NotIn(a, vs) => format!("{a} NOT IN [{}]", list(vs)),
        Filter::Contains(a, v) => compare(a, "CONTAINS", v),
        Filter::ContainsAny(a, vs) => format!("{a} CONTAINS ANY [{}]", list(vs)),
        Filter::IsNull(a) => format!("{a} IS NULL"),
        Filter::IsNotNull(a) => format!("{a} IS NOT NULL"),
        Filter::ContainsAllTokens { .. }
        | Filter::ContainsAnyToken { .. }
        | Filter::ContainsTokenSequence { .. } => unreachable!("FTS predicates return above"),
    }
}

/// Trace label and estimate of a source that answers a predicate.
pub(crate) fn source_label(source: &RowSource) -> Option<(String, u64)> {
    Some(match source {
        RowSource::Postings { filter, est, .. } => {
            (format!("Postings {}", describe_filter(filter)), *est)
        }
        RowSource::Range { filter, est, .. } => {
            (format!("Range {}", describe_filter(filter)), *est)
        }
        RowSource::Fts { filter, est, .. } => (format!("Fts {}", describe_filter(filter)), *est),
        RowSource::Intersect { est, .. } => ("Intersect".to_string(), *est),
        RowSource::Union { est, .. } => ("Union".to_string(), *est),
        RowSource::Complement { est, .. } => ("Complement".to_string(), *est),
        RowSource::Residual { residual, est, .. } => (
            format!("Residual {}", describe_filter(&residual.filter)),
            *est,
        ),
        _ => return None,
    })
}
