//! `GroupBy` request and response types: grouped search (result collapsing) and standalone
//! grouped aggregation (`GROUP BY ... AGGREGATE`).
//!
//! These types are plain data plus validation. The executors live in `izzydb::group_by`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use crate::error::{Result, TreeError};
use crate::facet::cmp_scalar_value;
use crate::schema::{AttributeType, CollectionSchema, ScalarValue};

/// How documents missing one or more group-by attributes (or holding `Null`) are handled.
///
/// A document is "null-keyed" when at least one attribute of its group key is missing or
/// `Null`. The policy decides which group such a document lands in, if any.
///
/// ```text
/// // attrs = ["tenant", "category"]; doc 7 has tenant = "a" and no category
/// Group     -> doc 7 joins the group key ("a", Null) shared with every doc of that pattern
/// Exclude   -> doc 7 is dropped from the query
/// Singleton -> doc 7 forms its own one-document group
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupNullPolicy {
    /// Treat `Null` as a regular key value: documents with the same null pattern share a group.
    #[default]
    Group,
    /// Exclude any document where at least one group-by attribute is missing or `Null`.
    Exclude,
    /// Grouped search only: each document with any missing/`Null` group-by attribute forms
    /// its own 1-document group instead of collapsing with other null documents.
    /// Rejected on standalone [`GroupAggregateSpec`] aggregations.
    Singleton,
}

/// Aggregation function computed per group.
///
/// Every variant that names an attribute requires a scalar attribute of a suitable type;
/// see [`AggregateSpec`] for validation.
///
/// ```text
/// Count                        -> COUNT(*)
/// CountPresent("price")        -> COUNT(price)
/// Avg("price")                 -> AVG(price)
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AggregateKind {
    /// Number of matching rows in the group (`COUNT(*)`).
    Count,
    /// Number of rows in the group where `attr` is present and non-null (`COUNT(attr)`).
    CountPresent(String),
    /// Sum of a numeric scalar attribute (`Int` / `Uint` / `Float`).
    Sum(String),
    /// Arithmetic mean of a numeric scalar attribute (`Int` / `Uint` / `Float`).
    Avg(String),
    /// Minimum of an ordered scalar attribute (`Int` / `Uint` / `Float` / `String`).
    Min(String),
    /// Maximum of an ordered scalar attribute (`Int` / `Uint` / `Float` / `String`).
    Max(String),
}

impl AggregateKind {
    /// The attribute this aggregation reads, or `None` for [`AggregateKind::Count`].
    pub fn attr(&self) -> Option<&str> {
        match self {
            Self::Count => None,
            Self::CountPresent(a) | Self::Sum(a) | Self::Avg(a) | Self::Min(a) | Self::Max(a) => {
                Some(a)
            }
        }
    }
}

/// One named per-group aggregation request.
///
/// Built with the convenience constructors, each of which picks a default alias.
///
/// ```text
/// AggregateSpec::count()              // alias "count"
/// AggregateSpec::avg("price")         // alias "avg(price)"
/// AggregateSpec::max("price").with_alias("top_price")
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateSpec {
    /// Output key in the group's `aggregates` map (must be unique per request).
    pub alias: String,
    /// Aggregation function and target attribute.
    pub kind: AggregateKind,
}

impl AggregateSpec {
    fn named(alias: String, kind: AggregateKind) -> Self {
        Self { alias, kind }
    }

    /// `COUNT(*)`, aliased `"count"`.
    pub fn count() -> Self {
        Self::named("count".into(), AggregateKind::Count)
    }

    /// `COUNT(attr)`, aliased `"count(<attr>)"`.
    pub fn count_present(attr: impl Into<String>) -> Self {
        let attr = attr.into();
        Self::named(format!("count({attr})"), AggregateKind::CountPresent(attr))
    }

    /// `SUM(attr)`, aliased `"sum(<attr>)"`.
    pub fn sum(attr: impl Into<String>) -> Self {
        let attr = attr.into();
        Self::named(format!("sum({attr})"), AggregateKind::Sum(attr))
    }

    /// `AVG(attr)`, aliased `"avg(<attr>)"`.
    pub fn avg(attr: impl Into<String>) -> Self {
        let attr = attr.into();
        Self::named(format!("avg({attr})"), AggregateKind::Avg(attr))
    }

    /// `MIN(attr)`, aliased `"min(<attr>)"`.
    pub fn min(attr: impl Into<String>) -> Self {
        let attr = attr.into();
        Self::named(format!("min({attr})"), AggregateKind::Min(attr))
    }

    /// `MAX(attr)`, aliased `"max(<attr>)"`.
    pub fn max(attr: impl Into<String>) -> Self {
        let attr = attr.into();
        Self::named(format!("max({attr})"), AggregateKind::Max(attr))
    }

    /// Override the output key.
    pub fn with_alias(mut self, alias: impl Into<String>) -> Self {
        self.alias = alias.into();
        self
    }
}

/// Computed value of one [`AggregateSpec`] for a single group.
///
/// ```text
/// group.aggregates["count"]      == AggregateValue::Count(3)
/// group.aggregates["avg(price)"] == AggregateValue::Avg(Some(12.5))
/// group.aggregates["min(price)"] == AggregateValue::Min(None)   // every price was null
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum AggregateValue {
    /// Result of [`AggregateKind::Count`] or [`AggregateKind::CountPresent`].
    Count(u64),
    /// Result of [`AggregateKind::Sum`]; `0.0` when the group has no values.
    Sum(f64),
    /// Result of [`AggregateKind::Avg`]; `None` when the group has no values.
    Avg(Option<f64>),
    /// Result of [`AggregateKind::Min`]; `None` when the group has no values.
    Min(Option<ScalarValue>),
    /// Result of [`AggregateKind::Max`]; `None` when the group has no values.
    Max(Option<ScalarValue>),
}

impl AggregateValue {
    fn as_option_ref(&self) -> Option<&ScalarValue> {
        match self {
            Self::Min(v) | Self::Max(v) => v.as_ref(),
            _ => None,
        }
    }
}

/// Total order over [`AggregateValue`]s used by [`GroupSort::AggregateAsc`] and
/// [`GroupSort::AggregateDesc`].
///
/// Values of the same variant compare naturally; `None` (no values) sorts before every
/// present value; values of different variants order by variant.
pub fn cmp_aggregate_value(a: &AggregateValue, b: &AggregateValue) -> Ordering {
    use AggregateValue::{Avg, Count, Max, Min, Sum};
    match (a, b) {
        (Count(x), Count(y)) => x.cmp(y),
        (Sum(x), Sum(y)) => cmp_f64(*x, *y),
        (Avg(x), Avg(y)) => match (x, y) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
            (Some(x), Some(y)) => cmp_f64(*x, *y),
        },
        (Min(_), Min(_)) | (Max(_), Max(_)) => match (a.as_option_ref(), b.as_option_ref()) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
            (Some(x), Some(y)) => cmp_scalar_value(x, y),
        },
        _ => variant_rank(a).cmp(&variant_rank(b)),
    }
}

fn cmp_f64(x: f64, y: f64) -> Ordering {
    // `-0.0` and `+0.0` are the same sum.
    let norm = |v: f64| if v == 0.0 { 0.0 } else { v };
    norm(x).total_cmp(&norm(y))
}

fn variant_rank(v: &AggregateValue) -> u8 {
    match v {
        AggregateValue::Count(_) => 0,
        AggregateValue::Sum(_) => 1,
        AggregateValue::Avg(_) => 2,
        AggregateValue::Min(_) => 3,
        AggregateValue::Max(_) => 4,
    }
}

/// Which rows per-group aggregations cover when attached to a grouped search query.
///
/// ```text
/// // query_grouped(rank_by, filter, spec.with_aggregates([count()]))
/// MatchedPopulation -> count = every document matching filter and rank_by in the group
/// GroupHits         -> count = at most group_size (only the returned hits)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AggregateScope {
    /// Aggregate over all documents matching the query's filter (and `rank_by` for lexical
    /// queries) that belong to each returned group.
    #[default]
    MatchedPopulation,
    /// Aggregate only over the up-to-`group_size` hits returned inside each group.
    GroupHits,
}

/// Configuration for grouped search (`search_grouped`, `query_grouped`,
/// `hybrid_search_grouped`, `order_by_grouped`).
///
/// A grouped search collapses the ranked hits of an ordinary query into at most
/// `max_groups` groups, each holding its `group_size` best hits. It is for deduplicating
/// chunked corpora (many vectors per document) and for "top N per category" results.
///
/// ```text
/// let spec = GroupBySpec::new("doc_id", 10)        // 10 groups
///     .with_group_size(3)                          // best 3 chunks per document
///     .with_aggregates(vec![AggregateSpec::count()]);
/// let resp = collection.search_grouped(&query, opts, None, &spec)?;
/// resp.groups[0].key      == vec![ScalarValue::Uint(42)]
/// resp.groups[0].hits.len() <= 3
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GroupBySpec {
    /// One or more scalar attribute names forming the composite group key.
    pub attrs: Vec<String>,
    /// Maximum number of groups to return.
    pub max_groups: usize,
    /// Maximum number of hits returned per group (default: `1`, must be `>= 1`).
    pub group_size: usize,
    /// How missing/`Null` group keys are handled (default: [`GroupNullPolicy::Group`]).
    pub null_policy: GroupNullPolicy,
    /// Optional per-group aggregations computed for each returned group.
    pub aggregates: Vec<AggregateSpec>,
    /// Population covered by `aggregates` (default: [`AggregateScope::MatchedPopulation`]).
    pub aggregate_scope: AggregateScope,
    /// Optional candidate oversampling multiplier for ANN / lexical / hybrid grouping.
    /// When `None`, uses the planner default (`4.0`).
    pub oversample_factor: Option<f32>,
}

impl GroupBySpec {
    /// Group by one attribute, returning at most `max_groups` groups of one hit each.
    pub fn new(attr: impl Into<String>, max_groups: usize) -> Self {
        Self::composite(vec![attr.into()], max_groups)
    }

    /// Group by the composite key formed by `attrs`.
    pub fn composite(attrs: Vec<String>, max_groups: usize) -> Self {
        Self {
            attrs,
            max_groups,
            group_size: 1,
            null_policy: GroupNullPolicy::default(),
            aggregates: Vec::new(),
            aggregate_scope: AggregateScope::default(),
            oversample_factor: None,
        }
    }

    /// Return up to `group_size` hits per group.
    pub fn with_group_size(mut self, group_size: usize) -> Self {
        self.group_size = group_size;
        self
    }

    /// Choose how missing/`Null` keys are handled.
    pub fn with_null_policy(mut self, null_policy: GroupNullPolicy) -> Self {
        self.null_policy = null_policy;
        self
    }

    /// Attach per-group aggregations.
    pub fn with_aggregates(mut self, aggregates: Vec<AggregateSpec>) -> Self {
        self.aggregates = aggregates;
        self
    }

    /// Choose the population the aggregations cover.
    pub fn with_aggregate_scope(mut self, scope: AggregateScope) -> Self {
        self.aggregate_scope = scope;
        self
    }

    /// Override the candidate oversampling multiplier.
    pub fn with_oversample_factor(mut self, factor: f32) -> Self {
        self.oversample_factor = Some(factor);
        self
    }

    /// Check the spec against `schema`.
    ///
    /// `attrs` must be non-empty, unique, existing scalar attributes; `group_size >= 1`;
    /// `oversample_factor`, when set, must be finite and `>= 1.0`; and the aggregations must
    /// pass [`validate_aggregates`].
    pub fn validate(&self, schema: &CollectionSchema) -> Result<()> {
        validate_group_attrs(schema, &self.attrs)?;
        if self.group_size == 0 {
            return Err(invalid("group_size must be >= 1".into()));
        }
        if let Some(f) = self.oversample_factor
            && !(f.is_finite() && f >= 1.0)
        {
            return Err(invalid(format!(
                "oversample_factor must be finite and >= 1.0, got {f}"
            )));
        }
        validate_aggregates(schema, &self.aggregates)
    }
}

/// One group in a [`GroupedSearchResponse`].
///
/// ```text
/// SearchGroup {
///     key: [Uint(42)],
///     hits: [SearchResult { id: 7, distance: 0.12 }, SearchResult { id: 9, distance: 0.30 }],
///     aggregates: { "count": Count(5) },
/// }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SearchGroup<H> {
    /// Group key tuple, aligned with `GroupBySpec::attrs`.
    pub key: Vec<ScalarValue>,
    /// Up to `group_size` best-scoring hits in this group, in query rank order.
    pub hits: Vec<H>,
    /// Per-group aggregation results (empty when `GroupBySpec::aggregates` is empty).
    pub aggregates: BTreeMap<String, AggregateValue>,
}

/// Response returned by grouped search entry points.
///
/// ```text
/// let resp = collection.query_grouped(&rank_by, None, &spec)?;
/// for group in &resp.groups { println!("{:?}: {} hits", group.key, group.hits.len()); }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GroupedSearchResponse<H> {
    /// Up to `max_groups` groups, ordered by each group's best hit (tie-breaking by
    /// the best hit's `DocId` ascending, then key order).
    pub groups: Vec<SearchGroup<H>>,
}

/// Ordering of groups returned by `Collection::group_by`.
///
/// ```text
/// GroupSort::AggregateDesc("count".into())   // biggest groups first, ties by key ascending
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum GroupSort {
    /// Ascending by group key tuple (`cmp_scalar_value`).
    #[default]
    KeyAsc,
    /// Descending by group key tuple.
    KeyDesc,
    /// Descending by the named aggregate alias, tie-breaking by `KeyAsc`.
    AggregateDesc(String),
    /// Ascending by the named aggregate alias, tie-breaking by `KeyAsc`.
    AggregateAsc(String),
}

/// Configuration for standalone grouped aggregation (`Collection::group_by`).
///
/// This is SQL-style `GROUP BY` over the documents matching a filter (or every live
/// document), computing the requested aggregations per group.
///
/// ```text
/// let spec = GroupAggregateSpec::new(
///         vec!["tenant".into()],
///         vec![AggregateSpec::count(), AggregateSpec::avg("price")])
///     .with_sort(GroupSort::AggregateDesc("count".into()))
///     .with_limit(5);
/// let resp = collection.group_by(Some(&filter), &spec)?;
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GroupAggregateSpec {
    /// One or more scalar attribute names forming the composite group key.
    pub attrs: Vec<String>,
    /// One or more aggregations to compute per group.
    pub aggregates: Vec<AggregateSpec>,
    /// How missing/`Null` group keys are handled (`Group` or `Exclude`; `Singleton` rejected).
    pub null_policy: GroupNullPolicy,
    /// Ordering of returned groups.
    pub sort: GroupSort,
    /// Optional cap on the number of returned groups (`None` = return all).
    pub limit: Option<usize>,
    /// Minimum matching rows required for a group to be included (default: `1`).
    pub min_count: u64,
}

impl GroupAggregateSpec {
    /// Group by `attrs` computing `aggregates`, sorted by key ascending, with no limit.
    pub fn new(attrs: Vec<String>, aggregates: Vec<AggregateSpec>) -> Self {
        Self {
            attrs,
            aggregates,
            null_policy: GroupNullPolicy::default(),
            sort: GroupSort::default(),
            limit: None,
            min_count: 1,
        }
    }

    /// Choose how missing/`Null` keys are handled.
    pub fn with_null_policy(mut self, null_policy: GroupNullPolicy) -> Self {
        self.null_policy = null_policy;
        self
    }

    /// Choose the group ordering.
    pub fn with_sort(mut self, sort: GroupSort) -> Self {
        self.sort = sort;
        self
    }

    /// Return at most `limit` groups.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Drop groups with fewer than `min_count` matching rows.
    pub fn with_min_count(mut self, min_count: u64) -> Self {
        self.min_count = min_count;
        self
    }

    /// Check the spec against `schema`: valid group attributes and aggregations, a non-empty
    /// aggregation list, no `Singleton` policy, and a sort alias that names an aggregation.
    pub fn validate(&self, schema: &CollectionSchema) -> Result<()> {
        validate_group_attrs(schema, &self.attrs)?;
        if self.aggregates.is_empty() {
            return Err(invalid(
                "group_by requires at least one aggregate (use AggregateSpec::count())".into(),
            ));
        }
        if self.null_policy == GroupNullPolicy::Singleton {
            return Err(invalid(
                "GroupNullPolicy::Singleton is only valid for grouped search, not group_by".into(),
            ));
        }
        validate_aggregates(schema, &self.aggregates)?;
        if let GroupSort::AggregateAsc(alias) | GroupSort::AggregateDesc(alias) = &self.sort
            && !self.aggregates.iter().any(|a| &a.alias == alias)
        {
            return Err(invalid(format!(
                "sort references unknown aggregate alias '{alias}'"
            )));
        }
        Ok(())
    }
}

/// One aggregated group returned by `Collection::group_by`.
///
/// ```text
/// AggregateGroup { key: [String("acme")], aggregates: { "count": Count(120), "avg(price)": Avg(Some(9.5)) } }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateGroup {
    /// Group key tuple, aligned with `GroupAggregateSpec::attrs`.
    pub key: Vec<ScalarValue>,
    /// Aggregation results keyed by alias.
    pub aggregates: BTreeMap<String, AggregateValue>,
}

/// Response returned by `Collection::group_by`.
///
/// ```text
/// GroupedAggregateResponse { groups: [..5 groups..], total_groups: 41, total_rows: 9_870 }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GroupedAggregateResponse {
    /// The returned groups, in `GroupAggregateSpec::sort` order, capped by `limit`.
    pub groups: Vec<AggregateGroup>,
    /// Total distinct groups passing `min_count` before `limit`.
    pub total_groups: u64,
    /// Matching rows in those `total_groups` groups (after `null_policy` exclusion).
    pub total_rows: u64,
}

fn invalid(msg: String) -> TreeError {
    TreeError::InvalidQuery(msg)
}

/// Check that `attrs` is a non-empty list of distinct, existing scalar attributes.
pub fn validate_group_attrs(schema: &CollectionSchema, attrs: &[String]) -> Result<()> {
    if attrs.is_empty() {
        return Err(invalid("group-by attrs must not be empty".into()));
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(attrs.len());
    for attr in attrs {
        if !seen.insert(attr) {
            return Err(invalid(format!("duplicate group-by attribute '{attr}'")));
        }
        let entry = schema
            .get_by_name(attr)
            .ok_or_else(|| invalid(format!("unknown group-by attribute '{attr}'")))?;
        if entry.attr_type.is_array() {
            return Err(invalid(format!(
                "group-by attribute '{attr}' must be a scalar, got {:?}",
                entry.attr_type
            )));
        }
    }
    Ok(())
}

/// Check that aliases are unique and every aggregation targets a suitable attribute.
pub fn validate_aggregates(schema: &CollectionSchema, aggregates: &[AggregateSpec]) -> Result<()> {
    let mut aliases: HashSet<&str> = HashSet::with_capacity(aggregates.len());
    for spec in aggregates {
        if !aliases.insert(&spec.alias) {
            return Err(invalid(format!(
                "duplicate aggregate alias '{}'",
                spec.alias
            )));
        }
        let Some(attr) = spec.kind.attr() else {
            continue;
        };
        let entry = schema
            .get_by_name(attr)
            .ok_or_else(|| invalid(format!("unknown aggregate attribute '{attr}'")))?;
        let ty = entry.attr_type;
        if ty.is_array() {
            return Err(invalid(format!(
                "aggregate attribute '{attr}' must be a scalar, got {ty:?}"
            )));
        }
        let ok = match &spec.kind {
            AggregateKind::Count | AggregateKind::CountPresent(_) => true,
            AggregateKind::Sum(_) | AggregateKind::Avg(_) => matches!(
                ty,
                AttributeType::Int | AttributeType::Uint | AttributeType::Float
            ),
            AggregateKind::Min(_) | AggregateKind::Max(_) => ty.is_ordered(),
        };
        if !ok {
            return Err(invalid(format!(
                "aggregate '{}' is not valid on attribute '{attr}' of type {ty:?}",
                spec.alias
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DistanceMetric, TreeConfig};
    use crate::schema::CollectionConfig;

    fn schema() -> CollectionSchema {
        let config = CollectionConfig::new(TreeConfig {
            dim: 2,
            metric: DistanceMetric::L2Squared,
            vector_storage_dtype: Default::default(),
            rabitq_bits: 1,
            min_internal_fanout: 2,
            max_internal_fanout: 6,
            min_leaf_size: 2,
            max_leaf_size: 8,
            insert_beam_width: 4,
            lire_neighbor_count: 4,
            enable_lire: true,
            centroid_drift_eps: 1e-4,
            max_replicas: 1,
            boundary_epsilon: 0.0,
            soar_lambda: 0.0,
            enable_rng_pruning: false,
        })
        .with_attribute("doc", AttributeType::Uint, true)
        .with_attribute("price", AttributeType::Float, false)
        .with_attribute("name", AttributeType::String, false)
        .with_attribute("flag", AttributeType::Bool, true)
        .with_attribute("tags", AttributeType::StringArray, true);
        CollectionSchema::from_config(&config).unwrap()
    }

    #[test]
    fn group_spec_validation() {
        let s = schema();
        assert!(GroupBySpec::new("doc", 3).validate(&s).is_ok());
        assert!(
            GroupBySpec::composite(vec!["doc".into(), "name".into()], 3)
                .validate(&s)
                .is_ok()
        );
        let bad = [
            GroupBySpec::composite(vec![], 3),
            GroupBySpec::new("missing", 3),
            GroupBySpec::new("tags", 3),
            GroupBySpec::composite(vec!["doc".into(), "doc".into()], 3),
            GroupBySpec::new("doc", 3).with_group_size(0),
            GroupBySpec::new("doc", 3).with_oversample_factor(0.5),
            GroupBySpec::new("doc", 3).with_oversample_factor(f32::NAN),
            GroupBySpec::new("doc", 3).with_aggregates(vec![AggregateSpec::sum("name")]),
            GroupBySpec::new("doc", 3).with_aggregates(vec![AggregateSpec::min("flag")]),
            GroupBySpec::new("doc", 3)
                .with_aggregates(vec![AggregateSpec::count(), AggregateSpec::count()]),
        ];
        for spec in bad {
            assert!(
                matches!(spec.validate(&s), Err(TreeError::InvalidQuery(_))),
                "{spec:?} should be rejected"
            );
        }
        // max_groups == 0 is valid (the executor returns an empty response).
        assert!(GroupBySpec::new("doc", 0).validate(&s).is_ok());
        assert!(
            GroupBySpec::new("doc", 1)
                .with_aggregates(vec![
                    AggregateSpec::count_present("flag"),
                    AggregateSpec::min("name"),
                    AggregateSpec::avg("price"),
                ])
                .validate(&s)
                .is_ok()
        );
    }

    #[test]
    fn aggregate_spec_validation() {
        let s = schema();
        let ok = GroupAggregateSpec::new(vec!["doc".into()], vec![AggregateSpec::count()]);
        assert!(ok.validate(&s).is_ok());
        let bad = [
            GroupAggregateSpec::new(vec!["doc".into()], vec![]),
            ok.clone().with_null_policy(GroupNullPolicy::Singleton),
            ok.clone()
                .with_sort(GroupSort::AggregateDesc("nope".into())),
        ];
        for spec in bad {
            assert!(spec.validate(&s).is_err(), "{spec:?} should be rejected");
        }
        assert!(
            ok.clone()
                .with_sort(GroupSort::AggregateAsc("count".into()))
                .validate(&s)
                .is_ok()
        );
    }

    #[test]
    fn aggregate_value_order() {
        use AggregateValue::*;
        assert_eq!(cmp_aggregate_value(&Count(1), &Count(2)), Ordering::Less);
        assert_eq!(
            cmp_aggregate_value(&Avg(None), &Avg(Some(-1.0))),
            Ordering::Less
        );
        assert_eq!(
            cmp_aggregate_value(
                &Max(Some(ScalarValue::Int(3))),
                &Max(Some(ScalarValue::Int(2)))
            ),
            Ordering::Greater
        );
        assert_eq!(cmp_aggregate_value(&Min(None), &Min(None)), Ordering::Equal);
        assert_eq!(cmp_aggregate_value(&Sum(0.0), &Sum(-0.0)), Ordering::Equal);
    }

    #[test]
    fn default_aliases() {
        assert_eq!(AggregateSpec::count().alias, "count");
        assert_eq!(AggregateSpec::count_present("a").alias, "count(a)");
        assert_eq!(AggregateSpec::sum("a").alias, "sum(a)");
        assert_eq!(AggregateSpec::avg("a").alias, "avg(a)");
        assert_eq!(AggregateSpec::min("a").alias, "min(a)");
        assert_eq!(AggregateSpec::max("a").with_alias("m").alias, "m");
    }
}
